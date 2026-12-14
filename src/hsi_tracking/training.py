"""Minimal pairwise training loop for the HSI projector and CNN prompt adapter."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from hsi_tracking.data.dataset import HSI_EXTENSIONS, load_hsi_sequence
from hsi_tracking.data.x2cube import get_sensor_spec
from hsi_tracking.models.tracker import build_hsi_adapted_vipt, resolve_device

# ViPT's own search-region augmentation (experiments/vipt/deep_rgbt.yaml).
DEFAULT_CENTER_JITTER = 3.0
DEFAULT_SCALE_JITTER = 0.25
DEFAULT_MAX_FRAME_GAP_BY_SENSOR = {"VIS": 23, "NIR": 11, "RedNIR": 22}
DEFAULT_JITTER_BY_SENSOR = {"VIS": (3.0, 0.25), "NIR": (3.0, 0.3), "RedNIR": (3.0, 0.25)}


def estimate_sequence_input_scale(sequence_or_array, percentile: float = 99.5) -> float:
    values = np.asarray(
        sequence_or_array if isinstance(sequence_or_array, np.ndarray)
        else sequence_or_array.load_mosaic(0)
    )
    valid = values[(values != 65535) & np.isfinite(values)]
    return max(float(np.percentile(valid, percentile)), 1.0) if valid.size else 1.0


def clip_bbox_to_frame(box, width: int, height: int) -> tuple[float, float, float, float] | None:
    if box is None or len(box) != 4 or not all(np.isfinite(value) for value in box):
        return None
    x, y, box_width, box_height = map(float, box)
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(width), x + box_width), min(float(height), y + box_height)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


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
        sequence_dirs=None,
        sensor=None,
        template_size=None,
        search_size=None,
        template_factor=None,
        search_factor=None,
        center_jitter=DEFAULT_CENTER_JITTER,
        scale_jitter=DEFAULT_SCALE_JITTER,
        max_frame_gap=1,
        jitter_by_sensor=None,
        per_video_scale=False,
        return_meta=False,
        sequence_items=None,
    ):
        from lib.train.data.processing_utils import sample_target, transform_image_to_crop

        if max_frame_gap == "auto":
            max_frame_gap = DEFAULT_MAX_FRAME_GAP_BY_SENSOR
        if isinstance(max_frame_gap, dict):
            if any(value < 1 for value in max_frame_gap.values()):
                raise ValueError("max_frame_gap must be at least 1")
        elif not isinstance(max_frame_gap, int) or max_frame_gap < 1:
            raise ValueError("max_frame_gap must be at least 1")
        if center_jitter < 0 or scale_jitter < 0:
            raise ValueError("Jitter factors must be non-negative")

        if sequence_items is not None:
            if sequence_dirs is not None or sensor is not None:
                raise ValueError("Pass sequence_items or sequence_dirs with sensor, not both")
            sequence_dirs = sequence_items
        if sequence_dirs is None:
            raise ValueError("Training sequences are required")
        self.sample_target = sample_target
        self.transform_image_to_crop = transform_image_to_crop
        self.sensor = sensor
        self.template_size = template_size
        self.search_size = search_size
        self.template_factor = template_factor
        self.search_factor = search_factor
        self.center_jitter = float(center_jitter)
        self.scale_jitter = float(scale_jitter)
        self.max_frame_gap = max_frame_gap
        self.jitter_by_sensor = jitter_by_sensor or {}
        self.return_meta = return_meta
        self.sequences = []
        self.valid = []
        self.pairs = []
        self.sequence_sensors = []
        self.original_indices = []
        self.sequence_gaps = []
        self.sequence_scales = []

        for item in sequence_dirs:
            sequence_dir, sequence_sensor = (item, sensor) if sensor is not None else item
            sequence_dir = Path(sequence_dir)
            sequence_sensor = get_sensor_spec(sequence_sensor).name
            sequence = load_hsi_sequence(sequence_dir, sequence_sensor)
            if sequence.annotation_kind != "groundtruth":
                raise ValueError(f"Training needs groundtruth_rect.txt: {sequence_dir}")
            meta_path = sequence_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            width, height = meta.get("frame_width"), meta.get("frame_height")
            if not width or not height:
                mosaic_height, mosaic_width = sequence.load_mosaic(0).shape[:2]
                block_size = get_sensor_spec(sequence_sensor).block_size
                width, height = mosaic_width // block_size, mosaic_height // block_size
            sequence.boxes = [clip_bbox_to_frame(box, width, height) for box in sequence.boxes]
            index_path = sequence_dir / "frame_index.txt"
            indices = (
                [
                    int(line) for line in index_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if index_path.is_file() else list(range(len(sequence)))
            )
            if len(indices) != len(sequence) or any(
                indices[index - 1] >= indices[index] for index in range(1, len(indices))
            ):
                raise ValueError(f"Invalid frame_index.txt for {sequence_dir}")
            sequence_index = len(self.sequences)
            self.sequences.append(sequence)
            self.sequence_sensors.append(sequence_sensor)
            self.original_indices.append(indices)
            self.sequence_gaps.append(
                max_frame_gap[sequence_sensor] if isinstance(max_frame_gap, dict) else max_frame_gap
            )
            self.sequence_scales.append(
                estimate_sequence_input_scale(sequence) if per_video_scale else 1.0
            )
            valid = [_valid_box(box) for box in sequence.boxes]
            self.valid.append(valid)
            for frame_index in range(len(sequence) - 1):
                if valid[frame_index] and self._search_candidates(sequence_index, frame_index):
                    self.pairs.append((sequence_index, frame_index))

        if not self.pairs:
            raise ValueError("No template/search frame pairs with valid ground-truth boxes found")

    def _search_candidates(self, sequence_index, template_index):
        valid = self.valid[sequence_index]
        indices = self.original_indices[sequence_index]
        gap = self.sequence_gaps[sequence_index]
        candidates = []
        for index in range(template_index + 1, len(valid)):
            if indices[index] - indices[template_index] > gap:
                break
            if valid[index]:
                candidates.append(index)
        return candidates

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

        sequence_sensor = self.sequence_sensors[sequence_index]
        center_jitter, scale_jitter = self.jitter_by_sensor.get(
            sequence_sensor, (self.center_jitter, self.scale_jitter)
        )
        if center_jitter > 0 or scale_jitter > 0:
            crop_box = jitter_box(search_box, center_jitter, scale_jitter)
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
        result = self._to_chw(template_crop), self._to_chw(search_crop), target_xywh
        if self.return_meta:
            return (*result, sequence_sensor, self.sequence_scales[sequence_index])
        return result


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
            values = np.asarray(mosaic[::4, ::4], dtype=np.float32).ravel()
            samples.append(values[(values != 65535) & np.isfinite(values)])
    if not samples:
        raise ValueError("Cannot estimate input scale: no frames")
    values = np.concatenate(samples)
    return max(float(np.percentile(values, percentile)), 1.0) if values.size else 1.0


class SensorGroupedBatchSampler(Sampler):
    """Produce sensor-homogeneous batches, optionally oversampling smaller sensors."""

    def __init__(self, dataset, batch_size, balance=True, seed=42):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.balance = balance
        self.seed = seed
        self.epoch = 0
        self.groups = {}
        for index, (sequence_index, _) in enumerate(dataset.pairs):
            sensor = dataset.sequence_sensors[sequence_index]
            self.groups.setdefault(sensor, []).append(index)
        if not self.groups:
            raise ValueError("No frame pairs to sample")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        target = max(map(len, self.groups.values())) if self.balance else None
        batches = []
        for indices in self.groups.values():
            chosen = list(indices)
            rng.shuffle(chosen)
            if target is not None:
                chosen.extend(rng.choices(indices, k=target - len(chosen)))
            batches.extend(
                chosen[start:start + self.batch_size]
                for start in range(0, len(chosen), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        target = max(map(len, self.groups.values())) if self.balance else None
        return sum(
            math.ceil((target or len(group)) / self.batch_size) for group in self.groups.values()
        )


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


def track_sequences(model, cfg, sequence_items, device, auto_scale=True):
    """Track sequences and aggregate frame-weighted metrics for labeled frames."""
    from hsi_tracking.evaluation import calculate_auc, calculate_dp20, calculate_iou
    from hsi_tracking.models.tracker import HSISequenceTracker

    predictions = {}
    labeled = {}
    for sequence_dir, sensor in sequence_items:
        sensor = get_sensor_spec(sensor).name
        sequence = load_hsi_sequence(sequence_dir, sensor)
        video_id = f"{sensor.lower()}-{Path(sequence_dir).name}"
        if video_id in predictions:
            raise ValueError(f"Duplicate video ID: {video_id}")
        first_cube = sequence.load_cube(0)
        height, width = first_cube.shape[:2]
        initial_box = (
            clip_bbox_to_frame(sequence.boxes[0], width, height) if sequence.boxes else None
        )
        if initial_box is None:
            raise ValueError(f"Valid initial box required: {sequence_dir}")
        tracker = HSISequenceTracker(
            model, cfg, device=device, sensor=sensor, auto_scale=auto_scale
        )
        tracker.initialize(first_cube, initial_box)
        boxes = [list(initial_box)]
        boxes.extend(
            tracker.track(sequence.load_cube(index))["target_bbox"]
            for index in range(1, len(sequence))
        )
        predictions[video_id] = boxes
        if sequence.annotation_kind == "groundtruth":
            ground_truth, predicted = labeled.setdefault(sensor, ([], []))
            for gt_box, pred_box in zip(sequence.boxes, boxes):
                clipped = clip_bbox_to_frame(gt_box, width, height)
                if clipped is not None:
                    ground_truth.append(clipped)
                    predicted.append(pred_box)

    def metrics(ground_truth, predicted):
        return {
            "AUC": calculate_auc(ground_truth, predicted),
            "DP@20": calculate_dp20(ground_truth, predicted),
            "mean_IoU": float(
                np.mean([calculate_iou(gt, pred) for gt, pred in zip(ground_truth, predicted)])
            ),
            "frames": len(ground_truth),
        }

    by_sensor = {sensor: metrics(gt, pred) for sensor, (gt, pred) in labeled.items() if gt}
    all_gt = [box for gt, _ in labeled.values() for box in gt]
    all_pred = [box for _, pred in labeled.values() for box in pred]
    return predictions, {
        "per_sensor": by_sensor,
        "overall": metrics(all_gt, all_pred) if all_gt else None,
    }


def evaluate_sequences(model, cfg, val_items, device, auto_scale=True):
    _, metrics = track_sequences(model, cfg, val_items, device, auto_scale=auto_scale)
    return metrics


def train_universal(
    sequence_items,
    base_checkpoint,
    output_dir,
    val_items=None,
    vipt_root=None,
    epochs=1,
    batch_size=1,
    learning_rate=1e-4,
    max_hours=None,
    max_steps=0,
    num_workers=0,
    device="auto",
    resume=None,
    seed=42,
):
    """Train shared adapters across homogeneous sensor batches."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or max_steps < 0:
        raise ValueError("Invalid training parameters")
    if max_hours is not None and max_hours <= 0:
        raise ValueError("max_hours must be positive")
    started = time.monotonic()
    device = resolve_device(device)
    builder_kwargs = {"sensor": None, "checkpoint": base_checkpoint, "device": device}
    if vipt_root is not None:
        builder_kwargs["vipt_root"] = vipt_root
    model, cfg = build_hsi_adapted_vipt(**builder_kwargs)
    from lib.utils.focal_loss import FocalLoss

    dataset = HSIFramePairDataset(
        sequence_items,
        template_size=cfg.DATA.TEMPLATE.SIZE,
        search_size=cfg.DATA.SEARCH.SIZE,
        template_factor=cfg.DATA.TEMPLATE.FACTOR,
        search_factor=cfg.DATA.SEARCH.FACTOR,
        max_frame_gap="auto",
        jitter_by_sensor=DEFAULT_JITTER_BY_SENSOR,
        per_video_scale=True,
        return_meta=True,
    )
    sampler = SensorGroupedBatchSampler(dataset, batch_size=batch_size, seed=seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=learning_rate)
    focal_loss = FocalLoss()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    start_epoch, skip_batches, global_step = 0, 0, 0
    best_score = None
    if resume:
        state = model.load_adapters(resume)
        optimizer.load_state_dict(state["optimizer"])
        history = state.get("history", [])
        start_epoch = state["epoch"]
        skip_batches = state.get("batch_in_epoch", 0)
        global_step = state.get("global_step", 0)
        best_score = state.get("best_score")

    for epoch in range(start_epoch, epochs):
        model.train()
        sampler.set_epoch(epoch)
        losses_in_epoch = []
        batches_done = 0
        stopped = False
        for batch_index, (template, search, target, sensors, scales) in enumerate(loader):
            batches_done = batch_index + 1
            if epoch == start_epoch and batch_index < skip_batches:
                continue
            if (max_steps and global_step >= max_steps) or (
                max_hours is not None and time.monotonic() - started >= max_hours * 3600
            ):
                batches_done = batch_index
                stopped = True
                break
            if len(set(sensors)) != 1:
                raise ValueError("A batch contains multiple sensors")
            optimizer.zero_grad()
            outputs = model(
                template.to(device), search.to(device),
                sensor=sensors[0], input_scale=scales.to(device),
            )
            parts = tracking_losses(
                outputs, target.to(device), focal_loss,
                cfg.DATA.SEARCH.SIZE, cfg.MODEL.BACKBONE.STRIDE,
            )
            loss = 2 * parts["giou"] + 5 * parts["l1"] + parts["focal"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {global_step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 0.1)
            optimizer.step()
            global_step += 1
            losses_in_epoch.append(float(loss.detach().cpu()))
            if (max_steps and global_step >= max_steps) or (
                max_hours is not None and time.monotonic() - started >= max_hours * 3600
            ):
                stopped = True
                break

        if not losses_in_epoch:
            if stopped:
                state = {
                    "sensor": None,
                    "input_scale": model.input_scale,
                    "projector": model.projector.state_dict(),
                    "prompt_adapter": model.prompt_adapter.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "batch_in_epoch": batches_done,
                    "global_step": global_step,
                    "history": history,
                    "best_score": best_score,
                }
                torch.save(state, str(output_dir / "latest.pt"))
                (output_dir / "training_history.json").write_text(
                    json.dumps(history, indent=2), encoding="utf-8"
                )
            break
        epoch_complete = batches_done >= len(loader)
        has_time = max_hours is None or time.monotonic() - started < max_hours * 3600
        validation = (
            evaluate_sequences(model, cfg, val_items, device)
            if val_items and epoch_complete and has_time else None
        )
        mean_loss = float(np.mean(losses_in_epoch))
        record = {
            "epoch": epoch + 1,
            "steps": len(losses_in_epoch),
            "global_step": global_step,
            "mean_loss": mean_loss,
            "complete": epoch_complete,
            "validation": validation,
        }
        history.append(record)
        score = validation["overall"]["AUC"] if validation and validation["overall"] else -mean_loss
        improved = (not val_items or validation is not None) and (
            best_score is None or score > best_score
        )
        if improved:
            best_score = score
        state = {
            "sensor": None,
            "input_scale": model.input_scale,
            "projector": model.projector.state_dict(),
            "prompt_adapter": model.prompt_adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1 if epoch_complete else epoch,
            "batch_in_epoch": 0 if epoch_complete else batches_done,
            "global_step": global_step,
            "history": history,
            "best_score": best_score,
        }
        torch.save(state, str(output_dir / "latest.pt"))
        if improved:
            torch.save(state, str(output_dir / "best.pt"))
        (output_dir / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        if stopped:
            break
    return history
