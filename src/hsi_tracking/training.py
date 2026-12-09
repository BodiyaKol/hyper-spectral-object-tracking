"""Minimal pairwise training loop for the HSI projector and CNN prompt adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from hsi_tracking.data.dataset import HSI_EXTENSIONS, load_hsi_sequence
from hsi_tracking.models.tracker import build_hsi_adapted_vipt, resolve_device

# ViPT's own search-region augmentation (experiments/vipt/deep_rgbt.yaml).
DEFAULT_CENTER_JITTER = 3.0
DEFAULT_SCALE_JITTER = 0.25


def _valid_box(box):
    return (
        box is not None
        and all(np.isfinite(value) for value in box)
        and box[0] >= 0
        and box[1] >= 0
        and box[2] > 0
        and box[3] > 0
    )


def jitter_box(box, center_jitter, scale_jitter):
    """ViPT-style jitter: random log-normal size change and uniform center shift.

    The shift is at most ``center_jitter / 2`` times the jittered box's
    geometric-mean side, so with ViPT's search factor 4 the target stays inside
    the crop while no longer sitting in its middle.
    """
    x, y, width, height = (float(value) for value in box)
    size = torch.tensor([width, height]) * torch.exp(torch.randn(2) * scale_jitter)
    max_offset = float(size.prod().sqrt()) * center_jitter
    center = torch.tensor([x + width / 2, y + height / 2]) + max_offset * (torch.rand(2) - 0.5)
    corner = center - size / 2
    return [float(corner[0]), float(corner[1]), float(size[0]), float(size[1])]


class HSIFramePairDataset(Dataset):
    """Template/search frame pairs from labeled HSI sequences.

    The template is a valid frame ``t``; the search frame is a random valid
    frame in ``(t, t + max_frame_gap]``. With jitter enabled, the search crop is
    centered on a jittered copy of the search GT box (as in ViPT training), so
    the target is not always in the middle of the crop. With both jitters set
    to 0 the crop is centered on the template GT box (previous behavior).
    """

    def __init__(
        self,
        sequence_dirs,
        sensor,
        template_size,
        search_size,
        template_factor,
        search_factor,
        center_jitter=DEFAULT_CENTER_JITTER,
        scale_jitter=DEFAULT_SCALE_JITTER,
        max_frame_gap=1,
    ):
        from lib.train.data.processing_utils import sample_target, transform_image_to_crop

        if max_frame_gap < 1:
            raise ValueError("max_frame_gap must be at least 1")
        if center_jitter < 0 or scale_jitter < 0:
            raise ValueError("Jitter factors must be non-negative")

        self.sample_target = sample_target
        self.transform_image_to_crop = transform_image_to_crop
        self.sensor = sensor
        self.template_size = template_size
        self.search_size = search_size
        self.template_factor = template_factor
        self.search_factor = search_factor
        self.center_jitter = float(center_jitter)
        self.scale_jitter = float(scale_jitter)
        self.max_frame_gap = int(max_frame_gap)
        self.sequences = []
        self.valid = []
        self.pairs = []

        for sequence_dir in sequence_dirs:
            sequence = load_hsi_sequence(sequence_dir, sensor)
            if sequence.annotation_kind != "groundtruth":
                raise ValueError(f"Training needs groundtruth_rect.txt: {sequence_dir}")
            sequence_index = len(self.sequences)
            self.sequences.append(sequence)
            valid = [_valid_box(box) for box in sequence.boxes]
            self.valid.append(valid)
            for frame_index in range(len(sequence) - 1):
                if valid[frame_index] and self._search_candidates(sequence_index, frame_index):
                    self.pairs.append((sequence_index, frame_index))

        if not self.pairs:
            raise ValueError("No template/search frame pairs with valid ground-truth boxes found")

    def _search_candidates(self, sequence_index, template_index):
        valid = self.valid[sequence_index]
        last = min(len(valid) - 1, template_index + self.max_frame_gap)
        return [index for index in range(template_index + 1, last + 1) if valid[index]]

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _to_chw(crop):
        return torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float()

    def __getitem__(self, pair_index):
        sequence_index, template_index = self.pairs[pair_index]
        candidates = self._search_candidates(sequence_index, template_index)
        search_index = candidates[int(torch.randint(len(candidates), (1,)))]
        sequence = self.sequences[sequence_index]
        template_cube = sequence.load_cube(template_index)
        search_cube = sequence.load_cube(search_index)
        template_box = [float(value) for value in sequence.boxes[template_index]]
        search_box = [float(value) for value in sequence.boxes[search_index]]

        if self.center_jitter > 0 or self.scale_jitter > 0:
            crop_box = jitter_box(search_box, self.center_jitter, self.scale_jitter)
        else:
            crop_box = template_box

        template_crop, _, _ = self.sample_target(
            template_cube,
            template_box,
            self.template_factor,
            output_sz=self.template_size,
        )
        search_crop, resize_factor, _ = self.sample_target(
            search_cube,
            crop_box,
            self.search_factor,
            output_sz=self.search_size,
        )
        target_xywh = self.transform_image_to_crop(
            torch.tensor(search_box, dtype=torch.float32),
            torch.tensor(crop_box, dtype=torch.float32),
            resize_factor,
            torch.tensor([self.search_size, self.search_size], dtype=torch.float32),
            normalize=True,
        )
        return self._to_chw(template_crop), self._to_chw(search_crop), target_xywh


def estimate_input_scale(sequences, frames_per_sequence=3, percentile=99.5):
    """Estimate the raw-intensity scale from mosaic frames.

    Returns the given percentile of raw values over a few evenly spaced frames
    per sequence. Dividing by it maps most pixels into [0, 1] whatever the
    sensor's bit depth (8-bit, 10-bit in a 16-bit PNG, ...).
    """
    samples = []
    for sequence in sequences:
        if not len(sequence):
            continue
        count = min(frames_per_sequence, len(sequence))
        for index in np.linspace(0, len(sequence) - 1, count, dtype=int):
            mosaic = sequence.load_mosaic(int(index))
            samples.append(np.asarray(mosaic[::4, ::4], dtype=np.float32).ravel())
    if not samples:
        raise ValueError("Cannot estimate input scale: no frames")
    return max(float(np.percentile(np.concatenate(samples), percentile)), 1.0)


def resolve_input_scale(input_scale, sequences):
    """Turn ``"auto"`` (or None) into an estimated scale; pass numbers through."""
    if input_scale is None or str(input_scale).lower() == "auto":
        return estimate_input_scale(sequences)
    value = float(input_scale)
    if value <= 0:
        raise ValueError("input_scale must be positive or 'auto'")
    return value


def discover_training_sequences(data_root):
    """Accept either one sequence folder or a root containing sequence folders."""
    data_root = Path(data_root).expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Training data folder does not exist: {data_root}")
    if (data_root / "groundtruth_rect.txt").is_file() and any(
        path.suffix.lower() in HSI_EXTENSIONS for path in data_root.iterdir()
    ):
        return [data_root]
    sequences = sorted(
        path.parent
        for path in data_root.rglob("groundtruth_rect.txt")
        if any(frame.suffix.lower() in HSI_EXTENSIONS for frame in path.parent.iterdir())
    )
    if not sequences:
        raise ValueError(
            f"No HSI sequence folders with groundtruth_rect.txt found under {data_root}"
        )
    return sequences


def _cxcywh_to_xyxy(boxes):
    center = boxes[..., :2]
    half_size = boxes[..., 2:] / 2
    return torch.cat((center - half_size, center + half_size), dim=-1)


def _xyxy_to_cxcywh(boxes):
    return torch.cat(((boxes[..., :2] + boxes[..., 2:]) / 2, boxes[..., 2:] - boxes[..., :2]), -1)


def _giou_loss(prediction, target):
    pred_xyxy = _cxcywh_to_xyxy(prediction)
    target_xyxy = _cxcywh_to_xyxy(target)
    intersection_lt = torch.maximum(pred_xyxy[..., :2], target_xyxy[..., :2])
    intersection_rb = torch.minimum(pred_xyxy[..., 2:], target_xyxy[..., 2:])
    intersection_wh = (intersection_rb - intersection_lt).clamp(min=0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]

    pred_wh = (pred_xyxy[..., 2:] - pred_xyxy[..., :2]).clamp(min=0)
    target_wh = (target_xyxy[..., 2:] - target_xyxy[..., :2]).clamp(min=0)
    union = pred_wh[..., 0] * pred_wh[..., 1] + target_wh[..., 0] * target_wh[..., 1] - intersection
    iou = intersection / union.clamp(min=1e-6)

    enclosing_lt = torch.minimum(pred_xyxy[..., :2], target_xyxy[..., :2])
    enclosing_rb = torch.maximum(pred_xyxy[..., 2:], target_xyxy[..., 2:])
    enclosing_wh = (enclosing_rb - enclosing_lt).clamp(min=0)
    enclosing = enclosing_wh[..., 0] * enclosing_wh[..., 1]
    giou = iou - (enclosing - union) / enclosing.clamp(min=1e-6)
    return 1 - giou, iou


def gaussian_center_maps(target_xywh, search_size, stride):
    """ViPT's CenterNet-style GT heat map for the score-map focal loss.

    ``target_xywh`` is ``B x 4`` normalized (x, y, w, h) in the search crop.
    Returns a ``B x 1 x S x S`` CPU tensor, ``S = search_size // stride``.
    """
    from lib.utils.heapmap_utils import generate_heatmap

    boxes = target_xywh.detach().float().cpu().clone()
    # Keep the center strictly inside the map; generate_heatmap silently draws
    # nothing for a center that rounds onto the outer edge.
    centers = (boxes[:, :2] + boxes[:, 2:] / 2).clamp(0.0, 1.0 - 1e-3)
    boxes[:, :2] = centers - boxes[:, 2:] / 2
    return generate_heatmap(boxes.unsqueeze(0), search_size, stride)[-1].unsqueeze(1)


def tracking_losses(outputs, target_xywh, focal_loss, search_size, stride):
    """ViPT's training objective: GIoU + L1 on boxes and focal loss on the score map.

    Box losses alone only train the size/offset at the argmax cell; without the
    focal term nothing teaches the score map where the target is.
    """
    prediction = outputs["pred_boxes"].reshape(-1, 4)
    target_xyxy = torch.cat(
        (target_xywh[:, :2], target_xywh[:, :2] + target_xywh[:, 2:]), dim=-1
    ).clamp(0.0, 1.0)
    giou, iou = _giou_loss(prediction, _xyxy_to_cxcywh(target_xyxy))
    l1 = F.l1_loss(_cxcywh_to_xyxy(prediction), target_xyxy)
    heat_maps = gaussian_center_maps(target_xywh, search_size, stride).to(prediction.device)
    focal = focal_loss(outputs["score_map"], heat_maps)
    return {"giou": giou.mean(), "l1": l1, "focal": focal, "iou": iou.detach().mean()}


def train_hsi_adapters(
    data_root,
    sensor,
    base_checkpoint,
    output_dir,
    epochs=1,
    batch_size=1,
    learning_rate=1e-4,
    giou_weight=2.0,
    l1_weight=5.0,
    focal_weight=1.0,
    center_jitter=DEFAULT_CENTER_JITTER,
    scale_jitter=DEFAULT_SCALE_JITTER,
    max_frame_gap=1,
    max_steps=0,
    max_sequences=None,
    input_scale="auto",
    num_workers=0,
    device="auto",
):
    """Train only the spectral projector and CNN prompt adapter; return history.

    Loss weights follow ViPT (GIoU 2, L1 5, focal 1). ``input_scale="auto"``
    estimates the raw-intensity scale from the training frames; the value used
    is stored in the adapter checkpoint and reused at inference.
    """
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")

    device = resolve_device(device)
    sequence_dirs = discover_training_sequences(data_root)
    if max_sequences is not None:
        if max_sequences < 1:
            raise ValueError("max_sequences must be positive or None")
        sequence_dirs = sequence_dirs[:max_sequences]
        if not sequence_dirs:
            raise ValueError("No training sequences selected")
    model, cfg = build_hsi_adapted_vipt(
        sensor=sensor,
        checkpoint=base_checkpoint,
        device=device,
        input_scale=1.0,
    )
    from lib.utils.focal_loss import FocalLoss

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = model.trainable_parameter_count()
    trainable_ratio = trainable_parameters / float(total_parameters)
    if trainable_ratio >= 0.03:
        raise ValueError(
            f"Trainable parameter budget is {trainable_ratio:.2%}; proposal limit is below 3%"
        )
    print(
        f"Sensor={sensor} sequences={len(sequence_dirs)} trainable={trainable_parameters:,}/{total_parameters:,} ({trainable_ratio:.3%})"
    )
    model.train()
    dataset = HSIFramePairDataset(
        sequence_dirs,
        sensor,
        cfg.DATA.TEMPLATE.SIZE,
        cfg.DATA.SEARCH.SIZE,
        cfg.DATA.TEMPLATE.FACTOR,
        cfg.DATA.SEARCH.FACTOR,
        center_jitter=center_jitter,
        scale_jitter=scale_jitter,
        max_frame_gap=max_frame_gap,
    )
    model.input_scale = resolve_input_scale(input_scale, dataset.sequences)
    print(
        f"Input scale={model.input_scale:.1f} jitter(center={center_jitter}, scale={scale_jitter}) max_frame_gap={max_frame_gap}"
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    print(
        f"Training pairs={len(dataset)} batch_size={batch_size} optimizer=AdamW lr={learning_rate} "
        f"loss={giou_weight}*GIoU + {l1_weight}*L1 + {focal_weight}*focal"
    )
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=learning_rate)
    focal_loss = FocalLoss()
    search_size = cfg.DATA.SEARCH.SIZE
    stride = cfg.MODEL.BACKBONE.STRIDE
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_stats = {"loss": [], "giou": [], "l1": [], "focal": [], "iou": []}
        for template, search, target in loader:
            template = template.to(device)
            search = search.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            outputs = model(template, search)
            losses = tracking_losses(outputs, target, focal_loss, search_size, stride)
            loss = (
                giou_weight * losses["giou"]
                + l1_weight * losses["l1"]
                + focal_weight * losses["focal"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {global_step + 1}: {losses}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=0.1)
            optimizer.step()

            epoch_stats["loss"].append(float(loss.detach().cpu()))
            for name in ("giou", "l1", "focal", "iou"):
                epoch_stats[name].append(float(losses[name].detach().cpu()))
            global_step += 1
            if global_step % 10 == 0 or global_step == 1:
                print(
                    f"epoch {epoch + 1}/{epochs} step {global_step}/{len(loader) * epochs} "
                    f"loss={epoch_stats['loss'][-1]:.4f} giou={epoch_stats['giou'][-1]:.4f} "
                    f"l1={epoch_stats['l1'][-1]:.4f} focal={epoch_stats['focal'][-1]:.4f} "
                    f"iou={epoch_stats['iou'][-1]:.3f}"
                )
            if max_steps and global_step >= max_steps:
                break

        record = {
            "epoch": epoch + 1,
            "steps": len(epoch_stats["loss"]),
            "mean_loss": float(np.mean(epoch_stats["loss"])) if epoch_stats["loss"] else None,
            "mean_giou": float(np.mean(epoch_stats["giou"])) if epoch_stats["giou"] else None,
            "mean_l1": float(np.mean(epoch_stats["l1"])) if epoch_stats["l1"] else None,
            "mean_focal": float(np.mean(epoch_stats["focal"])) if epoch_stats["focal"] else None,
            "mean_train_iou": float(np.mean(epoch_stats["iou"])) if epoch_stats["iou"] else None,
            "input_scale": model.input_scale,
            "trainable_parameters": trainable_parameters,
            "trainable_parameter_ratio": trainable_ratio,
        }
        history.append(record)
        model.save_adapters(
            output_dir / "adapter_latest.pth",
            extra={
                "sensor": sensor,
                "epoch": epoch + 1,
                "history": history,
                "loss_weights": {"giou": giou_weight, "l1": l1_weight, "focal": focal_weight},
                "center_jitter": center_jitter,
                "scale_jitter": scale_jitter,
                "max_frame_gap": max_frame_gap,
            },
        )
        print("Saved adapter checkpoint; epoch summary:", record)
        if max_steps and global_step >= max_steps:
            break

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return history
