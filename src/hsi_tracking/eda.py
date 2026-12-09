"""Exploratory data analysis of HOT2026 training videos and derived training parameters.

Inputs come from the inventory (``results/inventory``):

- ``sequences.csv``: which videos to use (effective training/update versions with GT);
- ``inventory.csv``: frame sizes, remote paths and HSI value ranges;
- ``gt/<split>/<sensor_folder>/<sequence>.txt``: the raw boxes.

False-color frames have the HSI cube's size, so boxes from either source are
in cube coordinates.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hsi_tracking.data.dataset import parse_bbox_text
from hsi_tracking.data.inventory import latest_by_path, load_listing, read_rows_csv
from hsi_tracking.data.x2cube import SENSORS

USED_SPLITS = ("training", "update")
SENSOR_ORDER = tuple(SENSORS)
GAPS = (1, 5, 10, 25, 50, 100)
MAX_GAP = 100
SIZE_PERCENTILES = (5, 25, 50, 75, 95)
MOTION_PERCENTILES = (50, 90, 99)

# Tracker crop settings these recommendations are derived from (ViPT defaults).
SEARCH_FACTOR = 4.0
CENTER_JITTER = 3.0
SCALE_JITTER = 0.25
MAX_SHIFT_P90 = SEARCH_FACTOR / 2
MIN_STRIDE_SHIFT = 0.1
MAX_STRIDE = 10
MIN_CROP_PX = 64
MAX_CROP_PX = 320
FRAMES_PER_VIDEO = (50, 100, 200)
BYTES_PER_VALUE = 2  # uint16
COMPRESSION_FACTOR = 0.5
# ViPT shifts the search center by up to +/- 0.5 * CENTER_JITTER * s' and the search
# half-side is 0.5 * SEARCH_FACTOR * s', where s' = sqrt(w*h) after a scale jitter of
# up to exp(2 * SCALE_JITTER) (2 sigma). A stored crop holding every such search region
# needs the sum of the two, times two: (SEARCH_FACTOR + CENTER_JITTER) * exp(2 * sigma).
CROP_CONTEXT = (SEARCH_FACTOR + CENTER_JITTER) * math.exp(2 * SCALE_JITTER)


# --------------------------------------------------------------------------- loading


def valid_mask(boxes: np.ndarray) -> np.ndarray:
	"""Boxes with finite values and positive width and height."""
	boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
	return np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > 0) & (boxes[:, 3] > 0)


def out_of_frame_mask(boxes: np.ndarray, width: int | None, height: int | None) -> np.ndarray:
	"""Valid boxes reaching more than 1 px outside a ``width x height`` frame."""
	boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
	if not width or not height:
		return np.zeros(len(boxes), dtype=bool)
	with np.errstate(invalid="ignore"):
		outside = (
			(boxes[:, 0] < -1)
			| (boxes[:, 1] < -1)
			| (boxes[:, 0] + boxes[:, 2] > width + 1)
			| (boxes[:, 1] + boxes[:, 3] > height + 1)
		)
	return outside & valid_mask(boxes)


@dataclass
class Video:
	"""One effective training/update video with its raw boxes (cube coordinates)."""

	sensor: str
	sequence: str
	split: str
	version: str
	origin: str
	gt_source: str
	boxes: np.ndarray
	frame_width: int | None
	frame_height: int | None
	remote_path_hsi: str | None = None
	remote_path_false_color: str | None = None
	gt_path: Path | None = None

	@property
	def n_frames(self) -> int:
		return len(self.boxes)

	@property
	def valid(self) -> np.ndarray:
		return valid_mask(self.boxes)

	@property
	def n_invalid(self) -> int:
		return int((~self.valid).sum())

	@property
	def n_out_of_frame(self) -> int:
		return int(out_of_frame_mask(self.boxes, self.frame_width, self.frame_height).sum())

	@property
	def out_of_frame_fraction(self) -> float:
		return self.n_out_of_frame / self.n_frames if self.n_frames else 0.0

	@property
	def sqrt_areas(self) -> np.ndarray:
		good = self.boxes[self.valid]
		return np.sqrt(good[:, 2] * good[:, 3])


def gt_file_path(gt_root: str | Path, row: dict) -> Path:
	"""Raw GT path the inventory writes: ``<gt_root>/<split>/<sensor_folder>/<sequence>.txt``."""
	safe = [re.sub(r"[^\w.\-]+", "_", str(row[key])) for key in ("split", "sensor_folder")]
	return Path(gt_root) / safe[0] / safe[1] / f"{row['sequence']}.txt"


def _index_rows(rows) -> dict[tuple, dict]:
	index = {}
	for row in rows:
		if not row.get("sequence") or not row.get("sensor"):
			continue
		side = "false_color" if row.get("is_false_color") else "hsi"
		index[(row["split"], row["sensor"], str(row["sequence"]).casefold(), side)] = row
	return index


def _inventory_index(inventory_dir: Path) -> dict[tuple, dict]:
	"""Inspected rows of inventory.csv (frame sizes) by (split, sensor, name, side)."""
	return _index_rows(latest_by_path(read_rows_csv(inventory_dir / "inventory.csv")).values())


def _listing_index(inventory_dir: Path) -> dict[tuple, dict]:
	"""Every listed video (inspected or not) by (split, sensor, name, side); {} without listing."""
	try:
		rows = load_listing(inventory_dir)
	except FileNotFoundError:
		return {}
	return _index_rows(row for row in rows if row.get("kind") in ("zip", "folder"))


def load_videos(
	inventory_dir: str | Path,
	gt_dir: str | Path | None = None,
	warn: Callable[[str], None] = print,
) -> list[Video]:
	"""Effective training/update videos with GT, boxes read from the raw GT files.

	Rows of ``sequences.csv`` with ``is_effective``, split training/update and
	``has_groundtruth`` are used. The GT file is the one of the sequence's
	``gt_source`` side (HSI, false color, or ``csv`` = restored from
	2026training.csv into the HSI sensor folder); a video whose file is missing or
	unreadable is skipped with a warning. ``gt_dir`` defaults to
	``<inventory_dir>/gt``.
	"""
	inventory_dir = Path(inventory_dir)
	gt_root = Path(gt_dir) if gt_dir is not None else inventory_dir / "gt"
	sequences = read_rows_csv(inventory_dir / "sequences.csv")
	if not sequences:
		raise FileNotFoundError(f"No sequences in {inventory_dir / 'sequences.csv'}")
	index = _inventory_index(inventory_dir)
	# Remote paths come from the full Drive listing: inventory.csv only has the
	# videos that were inspected (most HSI archives never were).
	listed = _listing_index(inventory_dir)

	videos = []
	for entry in sequences:
		if not (
			entry.get("is_effective")
			and entry.get("split") in USED_SPLITS
			and entry.get("has_groundtruth")
		):
			continue
		name = str(entry["sequence"])
		key = (entry["split"], entry["sensor"], name.casefold())
		side = entry.get("gt_source") or "hsi"
		label = f"{entry['split']}/{entry['sensor']}/{name}"
		hsi = listed.get((*key, "hsi")) or index.get((*key, "hsi"))
		false_color = listed.get((*key, "false_color")) or index.get((*key, "false_color"))
		if side == "csv":
			# GT restored from 2026training.csv, written to the HSI sensor folder.
			folder = hsi["sensor_folder"] if hsi else f"HSI-{entry['sensor']}"
			source = {"split": entry["split"], "sensor_folder": folder, "sequence": name}
		else:
			source = index.get((*key, side))
		if source is None:
			warn(f"skip {label}: no inventory row for its GT source ({side})")
			continue
		path = gt_file_path(gt_root, source)
		if not path.is_file():
			warn(f"skip {label}: GT file not found: {path}")
			continue
		try:
			boxes = parse_bbox_text(path.read_text(encoding="utf-8-sig"), source=path)
		except ValueError as exc:
			warn(f"skip {label}: {exc}")
			continue
		width, height = _cube_size(side, source, index, key)
		videos.append(
			Video(
				sensor=entry["sensor"],
				sequence=name,
				split=entry["split"],
				version=entry.get("version") or entry["split"],
				origin=entry.get("origin") or "unknown",
				gt_source=side,
				boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
				frame_width=int(width) if width else None,
				frame_height=int(height) if height else None,
				remote_path_hsi=hsi["remote_path"] if hsi else None,
				remote_path_false_color=false_color["remote_path"] if false_color else None,
				gt_path=path,
			)
		)
	return videos


def _cube_size(side: str, source: dict, index: dict, key: tuple) -> tuple:
	"""Frame size in box coordinates for a GT source (HSI cube = false-color frame)."""
	if side == "hsi":
		return source.get("cube_width"), source.get("cube_height")
	if side == "false_color":
		return source.get("frame_width"), source.get("frame_height")
	false_color = index.get((*key, "false_color"))
	if false_color and false_color.get("frame_width"):
		return false_color.get("frame_width"), false_color.get("frame_height")
	hsi = index.get((*key, "hsi"))
	return (hsi.get("cube_width"), hsi.get("cube_height")) if hsi else (None, None)


def sensors_of(videos: list[Video]) -> list[str]:
	present = {video.sensor for video in videos}
	return [sensor for sensor in SENSOR_ORDER if sensor in present] + sorted(
		present - set(SENSOR_ORDER)
	)


# --------------------------------------------------------------------------- statistics


def _percentiles(values, percentiles, prefix: str) -> dict:
	array = np.asarray(values, dtype=np.float64).ravel()
	array = array[np.isfinite(array)]
	return {
		f"{prefix}_p{p}": float(np.percentile(array, p)) if array.size else None
		for p in percentiles
	}


def _size_arrays(videos: list[Video]) -> dict[str, np.ndarray]:
	"""Per-frame box measures over the valid boxes of ``videos``."""
	widths, heights, ratios = [], [], []
	for video in videos:
		good = video.boxes[video.valid]
		widths.append(good[:, 2])
		heights.append(good[:, 3])
		if video.frame_width and video.frame_height:
			ratios.append(good[:, 2] * good[:, 3] / float(video.frame_width * video.frame_height))
	width = np.concatenate(widths) if widths else np.empty(0)
	height = np.concatenate(heights) if heights else np.empty(0)
	return {
		"w": width,
		"h": height,
		"sqrt_area": np.sqrt(width * height),
		"area_ratio": np.concatenate(ratios) if ratios else np.empty(0),
		"aspect": width / height if height.size else np.empty(0),
	}


SIZE_METRICS = ("w", "h", "sqrt_area", "area_ratio", "aspect")


def sensor_summary(videos: list[Video]) -> list[dict]:
	"""One row per sensor: counts, video length, box-size percentiles, invalid/out-of-frame shares.

	Size percentiles pool all valid frames (long videos weigh more).
	``out_of_frame_fraction`` is relative to valid frames.
	"""
	rows = []
	for sensor in sensors_of(videos):
		group = [video for video in videos if video.sensor == sensor]
		lengths = np.array([video.n_frames for video in group])
		frames = int(lengths.sum())
		valid_frames = sum(int(video.valid.sum()) for video in group)
		invalid = sum(video.n_invalid for video in group)
		out_of_frame = sum(video.n_out_of_frame for video in group)
		row = {
			"sensor": sensor,
			"videos": len(group),
			"frames": frames,
			"length_min": int(lengths.min()),
			"length_median": float(np.median(lengths)),
			"length_max": int(lengths.max()),
			"invalid_fraction": invalid / frames if frames else None,
			"out_of_frame_fraction": out_of_frame / valid_frames if valid_frames else None,
		}
		for metric, values in _size_arrays(group).items():
			row.update(_percentiles(values, SIZE_PERCENTILES, metric))
		rows.append(row)
	return rows


def size_table(videos: list[Video]) -> list[dict]:
	"""Long-format size percentiles: one row per (sensor, metric)."""
	rows = []
	for sensor in sensors_of(videos):
		arrays = _size_arrays([video for video in videos if video.sensor == sensor])
		for metric in SIZE_METRICS:
			percentiles = _percentiles(arrays[metric], SIZE_PERCENTILES, "p")
			rows.append(
				{
					"sensor": sensor,
					"metric": metric,
					**{key.replace("p_p", "p"): value for key, value in percentiles.items()},
				}
			)
	return rows


def origin_summary(videos: list[Video]) -> list[dict]:
	"""Videos and frames per (sensor, origin)."""
	counts: Counter = Counter()
	frames: Counter = Counter()
	for video in videos:
		counts[(video.sensor, video.origin)] += 1
		frames[(video.sensor, video.origin)] += video.n_frames
	order = {sensor: index for index, sensor in enumerate(sensors_of(videos))}
	return [
		{
			"sensor": sensor,
			"origin": origin,
			"videos": counts[(sensor, origin)],
			"frames": frames[(sensor, origin)],
		}
		for sensor, origin in sorted(counts, key=lambda key: (order[key[0]], key[1]))
	]


def relative_motion(boxes: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
	"""Relative center shift and scale change between frames ``gap`` apart (both valid).

	Shift is the center distance over the earlier box's ``sqrt(w * h)``; scale
	change is ``max(r, 1 / r)`` for the ratio ``r`` of the two ``sqrt(w * h)``.
	"""
	boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
	if gap < 1 or len(boxes) <= gap:
		return np.empty(0), np.empty(0)
	valid = valid_mask(boxes)
	pairs = valid[:-gap] & valid[gap:]
	if not pairs.any():
		return np.empty(0), np.empty(0)
	centers = boxes[:, :2] + boxes[:, 2:] / 2
	with np.errstate(invalid="ignore"):
		sizes = np.sqrt(boxes[:, 2] * boxes[:, 3])
	delta = centers[gap:][pairs] - centers[:-gap][pairs]
	base = sizes[:-gap][pairs]
	ratio = sizes[gap:][pairs] / base
	return np.hypot(delta[:, 0], delta[:, 1]) / base, np.maximum(ratio, 1.0 / ratio)


def motion_curves(videos: list[Video], max_gap: int = MAX_GAP) -> dict[str, dict[int, dict]]:
	"""Per sensor and gap 1..``max_gap``: pooled shift/scale percentiles and pair count."""
	curves: dict[str, dict[int, dict]] = {}
	for sensor in sensors_of(videos):
		group = [video for video in videos if video.sensor == sensor]
		curves[sensor] = {}
		for gap in range(1, max_gap + 1):
			pairs = [relative_motion(video.boxes, gap) for video in group]
			shift = np.concatenate([pair[0] for pair in pairs])
			scale = np.concatenate([pair[1] for pair in pairs])
			curves[sensor][gap] = {
				"pairs": int(shift.size),
				**_percentiles(shift, MOTION_PERCENTILES, "shift"),
				**_percentiles(scale, MOTION_PERCENTILES, "scale"),
			}
	return curves


def motion_table(curves: dict[str, dict[int, dict]], gaps=GAPS) -> list[dict]:
	return [
		{"sensor": sensor, "gap": gap, **curve[gap]}
		for sensor, curve in curves.items()
		for gap in gaps
		if gap in curve
	]


def value_ranges(inventory_dir: str | Path) -> list[dict]:
	"""HSI value ranges per sensor from inventory.csv.

	Values come from first frames decoded with ``inspect --decode-frame``.
	"""
	rows = [
		row
		for row in latest_by_path(read_rows_csv(Path(inventory_dir) / "inventory.csv")).values()
		if row.get("sensor") and not row.get("is_false_color")
	]
	table = []
	present = {row["sensor"] for row in rows}
	for sensor in [sensor for sensor in SENSOR_ORDER if sensor in present]:
		group = [row for row in rows if row["sensor"] == sensor]
		depths = Counter(str(row["frame_bit_depth"]) for row in group if row.get("frame_bit_depth"))
		decoded = [row for row in group if row.get("value_max") is not None]
		maxima = np.array([row["value_max"] for row in decoded], dtype=np.float64)
		p99 = np.array([row["value_p99"] for row in decoded if row.get("value_p99") is not None])
		bits = Counter(
			str(int(row["effective_bits"])) for row in decoded if row.get("effective_bits")
		)
		table.append(
			{
				"sensor": sensor,
				"inspected": sum(depths.values()),
				"bit_depths": dict(depths),
				"decoded": len(decoded),
				"value_max_median": float(np.median(maxima)) if maxima.size else None,
				"value_max_max": float(maxima.max()) if maxima.size else None,
				"value_p99_median": float(np.median(p99)) if p99.size else None,
				"value_p99_p95": float(np.percentile(p99, 95)) if p99.size else None,
				"effective_bits": dict(bits),
			}
		)
	return table


# --------------------------------------------------------------------------- recommendations


def recommend_params(videos: list[Video], curve: dict[int, dict]) -> dict:
	"""Training parameters for one sensor from its videos and motion curve.

	- ``max_frame_gap``: the largest gap ``g`` such that the p90 relative shift is
	  <= 2.0 for every gap up to ``g`` (2.0 = half of ViPT's search factor 4, so
	  90 % of template/search pairs keep the target inside the search crop),
	  clamped to [1, 100].
	- ``frame_stride``: the smallest gap whose median relative shift is >= 0.1
	  (closer frames are near duplicates), clamped to [1, 10].
	- ``crop_context``: side of a stored crop in units of ``sqrt(w * h)``:
	  ``(4 + 3.0) * exp(2 * 0.25)`` ~ 11.5, i.e. twice (search half-side 2 +
	  max center jitter 1.5) for a box enlarged by a 2-sigma scale jitter; crop
	  sides are clamped to [64, 320] px.
	- ``dataset_size``: ``frames x mean crop area x bands x 2 bytes`` for 50,
	  100 and 200 frames per video, raw and with a 0.5 compression factor.
	"""
	gaps = sorted(curve)
	max_gap = 1
	for gap in gaps:
		p90 = curve[gap]["shift_p90"]
		if p90 is None or p90 > MAX_SHIFT_P90:
			break
		max_gap = gap
	max_gap = int(np.clip(max_gap, 1, MAX_GAP))

	stride = MAX_STRIDE
	for gap in gaps:
		if gap > MAX_STRIDE:
			break
		p50 = curve[gap]["shift_p50"]
		if p50 is not None and p50 >= MIN_STRIDE_SHIFT:
			stride = gap
			break
	stride = int(np.clip(stride, 1, MAX_STRIDE))

	sqrt_area = np.concatenate([video.sqrt_areas for video in videos]) if videos else np.empty(0)
	crop_side = np.clip(CROP_CONTEXT * sqrt_area, MIN_CROP_PX, MAX_CROP_PX)
	mean_crop_area = float(np.mean(crop_side**2)) if crop_side.size else 0.0
	sensor = videos[0].sensor if videos else None
	channels = SENSORS[sensor].expected_bands if sensor in SENSORS else 0
	sizes = {}
	for per_video in FRAMES_PER_VIDEO:
		frames = sum(min(per_video, video.n_frames) for video in videos)
		raw_gb = frames * mean_crop_area * channels * BYTES_PER_VALUE / 1e9
		sizes[str(per_video)] = {
			"frames": frames,
			"raw_gb": round(raw_gb, 3),
			"compressed_gb": round(raw_gb * COMPRESSION_FACTOR, 3),
		}

	p90_at_gap = curve.get(max_gap, {}).get("shift_p90")
	p50_at_stride = curve.get(stride, {}).get("shift_p50")
	median_side = float(np.median(crop_side)) if crop_side.size else None
	return {
		"max_frame_gap": max_gap,
		"frame_stride": stride,
		"crop_context": round(CROP_CONTEXT, 3),
		"min_crop_px": MIN_CROP_PX,
		"max_crop_px": MAX_CROP_PX,
		"crop_side_median_px": round(median_side, 1) if median_side is not None else None,
		"crop_side_clipped_fraction": (
			float(np.mean((crop_side <= MIN_CROP_PX) | (crop_side >= MAX_CROP_PX)))
			if crop_side.size
			else None
		),
		"mean_crop_area_px": round(mean_crop_area, 1),
		"channels": channels,
		"dataset_size": sizes,
		"why": {
			"max_frame_gap": (
				f"largest gap g with p90(shift / sqrt(w*h)) <= {MAX_SHIFT_P90} for all gaps <= g "
				f"(half of search factor {SEARCH_FACTOR}); p90 at g={max_gap} is "
				f"{_fmt(p90_at_gap)}; clamped to [1, {MAX_GAP}]"
			),
			"frame_stride": (
				f"smallest gap with p50(shift / sqrt(w*h)) >= {MIN_STRIDE_SHIFT}; p50 at "
				f"g={stride} is {_fmt(p50_at_stride)}; clamped to [1, {MAX_STRIDE}]"
			),
			"crop_context": (
				f"({SEARCH_FACTOR} + {CENTER_JITTER}) * exp(2 * {SCALE_JITTER}) = "
				f"{CROP_CONTEXT:.3f} target sizes per crop side: 2 x (search half-side "
				f"{SEARCH_FACTOR / 2} + max center shift {CENTER_JITTER / 2}) for a box grown "
				f"by a 2-sigma scale jitter; side clamped to [{MIN_CROP_PX}, {MAX_CROP_PX}] px"
			),
			"dataset_size": (
				f"sum(min(N, video length)) x mean crop area {mean_crop_area:.0f} px x "
				f"{channels} bands x {BYTES_PER_VALUE} bytes (uint16); compressed = raw x "
				f"{COMPRESSION_FACTOR}"
			),
		},
	}


def _fmt(value) -> str:
	return "n/a" if value is None else f"{value:.3f}"


# --------------------------------------------------------------------------- output


def markdown_table(rows: list[dict], columns: list[str] | None = None) -> str:
	"""A GitHub markdown table (no extra dependency); floats with 4 significant digits."""
	if not rows:
		return "_(no data)_\n"
	columns = columns or list(rows[0])

	def cell(value) -> str:
		if value is None or (isinstance(value, float) and math.isnan(value)):
			return ""
		if isinstance(value, float):
			return f"{value:.4g}"
		if isinstance(value, dict):
			return ", ".join(f"{key}: {item}" for key, item in value.items())
		return str(value).replace("|", "\\|")

	lines = [
		"| " + " | ".join(columns) + " |",
		"|" + "|".join("---" for _ in columns) + "|",
	]
	lines += ["| " + " | ".join(cell(row.get(column)) for column in columns) + " |" for row in rows]
	return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict]) -> None:
	frame = pd.DataFrame(rows)
	for column in frame.columns:
		if frame[column].map(lambda value: isinstance(value, dict)).any():
			frame[column] = frame[column].map(json.dumps)
	frame.to_csv(path, index=False)


def _pyplot():
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	return plt


def make_plots(videos: list[Video], curves: dict[str, dict[int, dict]], plot_dir: Path) -> dict:
	"""Save the EDA figures; return ``{name: file name}``."""
	plt = _pyplot()
	plot_dir.mkdir(parents=True, exist_ok=True)
	sensors = sensors_of(videos)
	by_sensor = {sensor: [v for v in videos if v.sensor == sensor] for sensor in sensors}
	files = {}

	def save(figure, name: str, title: str) -> None:
		figure.suptitle(title)
		figure.tight_layout()
		figure.savefig(plot_dir / name, dpi=120)
		plt.close(figure)
		files[title] = name

	figure, axis = plt.subplots(figsize=(7, 4))
	for sensor in sensors:
		axis.hist([video.n_frames for video in by_sensor[sensor]], bins=30, alpha=0.5, label=sensor)
	axis.set_xlabel("frames per video")
	axis.set_ylabel("videos")
	axis.legend()
	save(figure, "video_length_hist.png", "Video length")

	figure, axis = plt.subplots(figsize=(7, 4))
	for sensor in sensors:
		values = _size_arrays(by_sensor[sensor])["sqrt_area"]
		axis.hist(values, bins=50, alpha=0.5, density=True, label=sensor)
	axis.set_xlabel("sqrt(w * h), px (cube)")
	axis.set_ylabel("density of frames")
	axis.legend()
	save(figure, "sqrt_area_hist.png", "Target size")

	figure, axis = plt.subplots(figsize=(7, 4))
	ratios = {sensor: _size_arrays(by_sensor[sensor])["area_ratio"] for sensor in sensors}
	positive = np.concatenate([values[values > 0] for values in ratios.values()] or [np.empty(0)])
	if positive.size:
		low, high = np.log10(positive.min()), np.log10(positive.max())
		if high - low < 1e-6:  # all equal: give the bins a width
			low, high = low - 0.5, high + 0.5
		bins = np.logspace(low, high, 50)
		for sensor, values in ratios.items():
			axis.hist(values[values > 0], bins=bins, alpha=0.5, density=True, label=sensor)
		axis.set_xscale("log")
	axis.set_xlabel("box area / frame area")
	axis.set_ylabel("density of frames")
	axis.legend()
	save(figure, "area_ratio_hist.png", "Target area ratio")

	figure, axis = plt.subplots(figsize=(7, 4))
	for sensor, curve in curves.items():
		gaps = [gap for gap in sorted(curve) if curve[gap]["shift_p50"] is not None]
		line = axis.plot(gaps, [curve[gap]["shift_p50"] for gap in gaps], label=f"{sensor} p50")
		axis.plot(
			gaps,
			[curve[gap]["shift_p90"] for gap in gaps],
			linestyle="--",
			color=line[0].get_color(),
			label=f"{sensor} p90",
		)
	axis.axhline(MAX_SHIFT_P90, color="gray", linewidth=1, label="search half-width (2.0)")
	axis.set_xlabel("frame gap")
	axis.set_ylabel("center shift / sqrt(w * h)")
	axis.set_yscale("log")
	axis.legend(fontsize=8)
	save(figure, "relative_shift_vs_gap.png", "Relative shift vs gap")
	return files


def _report(
	videos: list[Video],
	tables: dict[str, list[dict]],
	params: dict,
	plots: dict,
	warnings: list[str],
) -> str:
	lines = [
		"# HOT2026 training data: EDA",
		"",
		(
			"Generated by `scripts/eda/run_eda.py` from `results/inventory`. Used: effective "
			"versions (update replaces training) of training/update videos with full GT. "
			f"{len(videos)} videos, {sum(video.n_frames for video in videos)} frames. Boxes are "
			"in HSI cube coordinates (false-color frames have the cube's size)."
		),
		"",
	]
	if warnings:
		lines += [f"Skipped {len(warnings)} videos:", ""]
		lines += [f"- {warning}" for warning in warnings[:50]]
		lines.append("")
	count_columns = [
		"sensor",
		"videos",
		"frames",
		"length_min",
		"length_median",
		"length_max",
		"invalid_fraction",
		"out_of_frame_fraction",
	]
	lines += ["## Videos per sensor", "", markdown_table(tables["sensors"], count_columns)]
	lines += [
		"## Box size (all valid frames, percentiles)",
		"",
		"`sqrt_area` = sqrt(w*h) in px, `area_ratio` = box area / frame area, `aspect` = w/h.",
		"",
		markdown_table(tables["sizes"]),
	]
	lines += ["## Origin", "", markdown_table(tables["origins"])]
	lines += [
		"## Target motion",
		"",
		(
			"Relative shift = center distance / sqrt(w*h) of the earlier box; "
			"scale = max(r, 1/r) of the size ratio. All frame pairs `gap` apart with both "
			"boxes valid."
		),
		"",
		markdown_table(tables["motion"]),
	]
	lines += [
		"## HSI value ranges (first frames, `inventory.csv`)",
		"",
		markdown_table(tables["values"]),
	]
	param_columns = [
		"sensor",
		"max_frame_gap",
		"frame_stride",
		"crop_context",
		"crop_side_median_px",
		"crop_side_clipped_fraction",
		"channels",
	]
	param_rows = [
		{"sensor": sensor, **values} for sensor, values in params.items() if sensor in SENSORS
	]
	lines += ["## Recommended parameters", "", markdown_table(param_rows, param_columns)]
	size_rows = [
		{
			"sensor": sensor,
			"frames_per_video": per_video,
			**params[sensor]["dataset_size"][per_video],
		}
		for sensor in params
		if sensor in SENSORS
		for per_video in params[sensor]["dataset_size"]
	]
	lines += ["Crop dataset size estimate:", "", markdown_table(size_rows)]
	if params.get("total"):
		total = params["total"]["dataset_size"]
		lines += [
			"Total over sensors: "
			+ ", ".join(
				f"{key} frames/video: {value['raw_gb']} GB raw, "
				f"{value['compressed_gb']} GB compressed"
				for key, value in total.items()
			),
			"",
		]
	for sensor in (sensor for sensor in params if sensor in SENSORS):
		lines.append(f"**{sensor}**")
		lines += [f"- `{name}`: {text}" for name, text in params[sensor]["why"].items()]
		lines.append("")
	lines += ["## Plots", ""]
	lines += [f"![{title}](plots/{name})" for title, name in plots.items()]
	lines.append("")
	return "\n".join(lines)


def run_eda(
	inventory_dir: str | Path,
	out_dir: str | Path,
	gt_dir: str | Path | None = None,
	warn: Callable[[str], None] = print,
	plots: bool = True,
) -> dict:
	"""Write EDA tables (CSV), recommended_params.json, plots and eda_report.md to ``out_dir``."""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	warnings: list[str] = []

	def collect(message: str) -> None:
		warnings.append(message)
		warn(message)

	videos = load_videos(inventory_dir, gt_dir, warn=collect)
	if not videos:
		raise ValueError("No usable videos (effective training/update with GT files)")
	curves = motion_curves(videos)
	tables = {
		"sensors": sensor_summary(videos),
		"sizes": size_table(videos),
		"origins": origin_summary(videos),
		"motion": motion_table(curves),
		"values": value_ranges(inventory_dir),
	}
	for name, rows in tables.items():
		_write_csv(out_dir / f"{name}.csv", rows)

	params: dict = {
		sensor: recommend_params([v for v in videos if v.sensor == sensor], curves[sensor])
		for sensor in sensors_of(videos)
	}
	params["total"] = {"dataset_size": {}}
	for per_video in map(str, FRAMES_PER_VIDEO):
		params["total"]["dataset_size"][per_video] = {
			key: round(sum(params[sensor]["dataset_size"][per_video][key] for sensor in curves), 3)
			for key in ("frames", "raw_gb", "compressed_gb")
		}
	(out_dir / "recommended_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
	plot_files = make_plots(videos, curves, out_dir / "plots") if plots else {}
	report_path = out_dir / "eda_report.md"
	report_path.write_text(_report(videos, tables, params, plot_files, warnings), encoding="utf-8")
	return {
		"videos": videos,
		"tables": tables,
		"params": params,
		"plots": plot_files,
		"warnings": warnings,
		"report": report_path,
	}
