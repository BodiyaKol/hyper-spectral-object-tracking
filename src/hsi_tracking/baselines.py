"""Static-box, false-color SAMURAI, and HSI tracker baselines.

``track_video`` is the SAMURAI core shared by
``scripts/samurai_baseline_scripts/run_samurai.py`` (one video) and
``scripts/submission/run_samurai_batch.py`` (all validation videos). SAMURAI and
torch are imported lazily, so the rest of the package works without them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMURAI_CHECKPOINT_DIR = PROJECT_ROOT / "third_party" / "SAMURAI" / "sam2" / "checkpoints"
# The SAMURAI paper reports base_plus/large; tiny is only for quick CPU checks.
SAMURAI_MODELS = {
	"tiny": ("sam2.1_hiera_tiny.pt", "configs/samurai/sam2.1_hiera_t.yaml"),
	"small": ("sam2.1_hiera_small.pt", "configs/samurai/sam2.1_hiera_s.yaml"),
	"base_plus": ("sam2.1_hiera_base_plus.pt", "configs/samurai/sam2.1_hiera_b+.yaml"),
	"large": ("sam2.1_hiera_large.pt", "configs/samurai/sam2.1_hiera_l.yaml"),
}
FRAME_SUFFIXES = {".jpg", ".jpeg"}


def mask_to_bbox(mask: np.ndarray) -> list[float] | None:
	"""(x, y, w, h) of a binary mask's pixels, or None for an empty mask."""
	ys, xs = np.where(mask)
	if len(xs) == 0:
		return None
	x1, x2 = int(xs.min()), int(xs.max()) + 1
	y1, y2 = int(ys.min()), int(ys.max()) + 1
	return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def list_frames(frames_dir: str | Path) -> list[Path]:
	"""JPG frames named by number (``0001.jpg``, ``00000001.jpg``), in numeric order.

	SAMURAI's video loader needs exactly this layout.
	"""
	frames = [p for p in Path(frames_dir).iterdir() if p.suffix.lower() in FRAME_SUFFIXES]
	if not frames:
		raise ValueError(f"No JPG frames in {frames_dir}")
	if not all(frame.stem.isdigit() for frame in frames):
		raise ValueError(f"Frame file names in {frames_dir} must be numbers")
	return sorted(frames, key=lambda frame: int(frame.stem))


def static_track(n_frames: int, init_box) -> list[list[float]]:
	"""The initial box on every frame: a lower bound and a format check."""
	return [[float(value) for value in init_box] for _ in range(n_frames)]


def resolve_torch_device(device: str = "auto") -> str:
	"""``auto`` -> CUDA when available, else CPU (MPS is never chosen)."""
	import torch

	if device == "auto":
		return "cuda" if torch.cuda.is_available() else "cpu"
	if device == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested, but no CUDA device is available")
	return device


def build_samurai(
	model: str = "base_plus", device: str = "auto", checkpoint_dir: str | Path | None = None
):
	"""A SAMURAI video predictor (SAM 2.1 in SAMURAI mode); reuse it across videos."""
	from sam2.build_sam import build_sam2_video_predictor

	if model not in SAMURAI_MODELS:
		raise ValueError(f"Unknown SAMURAI model {model!r}; choose from {sorted(SAMURAI_MODELS)}")
	checkpoint_name, config = SAMURAI_MODELS[model]
	checkpoint = Path(checkpoint_dir or SAMURAI_CHECKPOINT_DIR) / checkpoint_name
	if not checkpoint.is_file():
		raise FileNotFoundError(f"Missing SAMURAI checkpoint: {checkpoint}")
	predictor = build_sam2_video_predictor(
		config, str(checkpoint), device=resolve_torch_device(device)
	)
	if not predictor.samurai_mode:
		raise RuntimeError("SAMURAI mode is not enabled in this sam2 build")
	return predictor


def track_video(
	frames_dir: str | Path,
	init_box,
	model: str = "base_plus",
	device: str = "auto",
	predictor=None,
	progress=None,
) -> list[list[float]]:
	"""Track one object through numbered JPG frames with SAMURAI; one (x, y, w, h) per frame.

	Frame 0 is the given initial box. When SAMURAI returns an empty mask, the
	previous box is repeated (never ``0 0 0 0``). Pass ``predictor`` (from
	``build_samurai``) to avoid reloading the model for every video;
	``progress(done, total)`` is called every 25 frames.
	"""
	import torch

	frames = list_frames(frames_dir)
	x, y, w, h = (float(value) for value in init_box)
	if w <= 0 or h <= 0:
		raise ValueError(f"Initial box must have positive size, got {init_box}")
	predictor = predictor or build_samurai(model, device)
	predictions: list[list[float] | None] = [None] * len(frames)
	predictions[0] = [x, y, w, h]
	with torch.inference_mode():
		state = predictor.init_state(
			video_path=str(frames_dir),
			offload_video_to_cpu=True,
			offload_state_to_cpu=True,
			async_loading_frames=False,
		)
		predictor.add_new_points_or_box(
			inference_state=state,
			frame_idx=0,
			obj_id=0,
			box=np.array([x, y, x + w, y + h], dtype=np.float32),
		)
		for frame_idx, object_ids, masks in predictor.propagate_in_video(state):
			if frame_idx == 0:
				continue
			if len(object_ids) != 1 or len(masks) != 1:
				raise RuntimeError("Expected one tracked object")
			predictions[frame_idx] = mask_to_bbox(masks[0, 0].detach().cpu().numpy() > 0)
			if progress is not None and (frame_idx + 1) % 25 == 0:
				progress(frame_idx + 1, len(frames))
		predictor.reset_state(state)
	for index in range(1, len(predictions)):
		if predictions[index] is None:
			predictions[index] = list(predictions[index - 1])
	return predictions
