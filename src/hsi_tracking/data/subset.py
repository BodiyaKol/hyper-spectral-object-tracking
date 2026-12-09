"""Compact HOT2026 subset of ORIGINAL HSI frames (no re-encoding) for Kaggle.

Three steps:

- ``make_plan``: choose frames per video within a byte budget per sensor.
  Train videos get windows of ``window`` frames spaced ``frame_stride`` apart
  (from the EDA), spread evenly over the video, the first one at frame 0; the
  number of windows per video is raised level by level (water-filling) while
  the sensor stays within budget. Val videos keep their first ``val_frames``
  frames; test videos are left out unless asked for.
- ``run_build``: open each HSI zip remotely, copy the chosen PNG members byte
  for byte and write ``groundtruth_rect.txt`` (chosen frames, boxes clipped to
  the frame), ``frame_index.txt`` (original 0-based indices) and ``meta.json``.
- ``run_verify``: check the built folders.

The plan embeds the chosen frames' boxes, so building needs only the plan and
the Drive remote (no local inventory), e.g. on Kaggle.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import math
import struct
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from hsi_tracking.data.dataset import HSI_EXTENSIONS, load_hsi_sequence, read_bbox_file
from hsi_tracking.data.gt_csv import anomaly_mask
from hsi_tracking.data.inventory import list_frame_members, load_listing, read_rows_csv
from hsi_tracking.data.remote_drive import DEFAULT_TAIL_BYTES, RemoteRangeFile
from hsi_tracking.data.x2cube import SENSORS, mosaic_to_cube
from hsi_tracking.eda import load_videos, markdown_table, valid_mask

GB = 1e9
SATURATED = 65535
META_FILE = "meta.json"
GT_FILE = "groundtruth_rect.txt"
INDEX_FILE = "frame_index.txt"
EVAL_SPLITS = ("val", "test")


@dataclass
class SubsetVideo:
	"""One video of the split manifest with what planning needs."""

	sensor: str
	sequence: str
	split: str
	origin: str
	version: str
	remote_path: str
	archive_bytes: int
	boxes: np.ndarray
	frame_width: int | None
	frame_height: int | None

	@property
	def n_frames(self) -> int:
		return len(self.boxes)

	@property
	def bytes_per_frame(self) -> float:
		return self.archive_bytes / self.n_frames if self.n_frames else 0.0


# --------------------------------------------------------------------------- inputs


def _archive_sizes(inventory_dir: Path) -> dict[str, int]:
	"""Remote path -> archive bytes, from listing.json (all files) or inventory.csv."""
	try:
		rows = load_listing(inventory_dir)
	except FileNotFoundError:
		rows = read_rows_csv(inventory_dir / "inventory.csv")
	return {
		row["remote_path"]: int(row["archive_bytes"])
		for row in rows
		if row.get("remote_path") and row.get("archive_bytes")
	}


def load_plan_inputs(
	manifest_path: str | Path,
	inventory_dir: str | Path,
	gt_dir: str | Path | None = None,
	warn=print,
) -> list[SubsetVideo]:
	"""Videos of ``split_manifest.csv`` joined with their boxes and HSI archive size.

	Boxes come from the raw GT files (as in the EDA); archive sizes from the
	Drive listing. Videos without an HSI archive, GT or size are skipped with a
	warning. ``n_frames`` is the GT length (one box per frame).
	"""
	inventory_dir = Path(inventory_dir)
	with Path(manifest_path).open(encoding="utf-8", newline="") as file:
		manifest = list(csv.DictReader(file))
	videos = {
		(video.sensor, video.sequence.casefold()): video
		for video in load_videos(inventory_dir, gt_dir, warn=lambda message: None)
	}
	sizes = _archive_sizes(inventory_dir)
	inputs = []
	for row in manifest:
		label = f"{row['sensor']}/{row['split']}/{row['sequence']}"
		video = videos.get((row["sensor"], row["sequence"].casefold()))
		remote_path = row.get("remote_path_hsi") or (video.remote_path_hsi if video else "") or ""
		size = sizes.get(remote_path, 0)
		if not remote_path:
			warn(f"skip {label}: no HSI archive")
		elif video is None:
			warn(f"skip {label}: no GT")
		elif size <= 0:
			warn(f"skip {label}: unknown archive size for {remote_path}")
		else:
			inputs.append(
				SubsetVideo(
					sensor=row["sensor"],
					sequence=row["sequence"],
					split=row["split"],
					origin=row.get("origin") or "unknown",
					version=row.get("version") or "",
					remote_path=remote_path,
					archive_bytes=size,
					boxes=video.boxes,
					frame_width=video.frame_width,
					frame_height=video.frame_height,
				)
			)
	return inputs


# --------------------------------------------------------------------------- selection


def window_frames(start: int, window: int, stride: int, n_frames: int) -> list[int]:
	"""``window`` frame indices from ``start``, ``stride`` apart, cut at the video end."""
	return [start + i * stride for i in range(window) if start + i * stride < n_frames]


def max_windows(n_frames: int, window: int, stride: int) -> int:
	"""How many non-overlapping full windows fit (at least 1)."""
	span = (window - 1) * stride
	last_start = n_frames - 1 - span
	return 1 if last_start < 0 else last_start // (span + 1) + 1


def window_starts(
	n_frames: int, window: int, stride: int, count: int, valid: np.ndarray
) -> list[int]:
	"""Start frames of ``count`` windows: frame 0 first, the rest spread evenly.

	Each further start is the valid-GT frame closest to its evenly spaced target
	(ties: earlier frame) that keeps the windows from overlapping. A video
	shorter than one window gets a single window from frame 0.
	"""
	span = (window - 1) * stride
	last_start = n_frames - 1 - span
	if last_start < 0 or count <= 1:
		return [0]
	candidates = [start for start in range(last_start + 1) if valid[start]]
	starts = [0]
	for target in np.linspace(0, last_start, count)[1:]:
		free = [
			start
			for start in candidates
			if all(abs(start - chosen) > span for chosen in starts)
		]
		if not free:
			break
		starts.append(min(free, key=lambda start, target=target: (abs(start - target), start)))
	return sorted(starts)


def train_selection(
	video: SubsetVideo, count: int, window: int, stride: int
) -> tuple[list[list[int]], list[int]]:
	"""Windows and sorted unique frames for ``count`` windows of a train video.

	Invalid and anomalous frames (see ``gt_csv.anomaly_mask``) never start a window.
	"""
	can_start = valid_mask(video.boxes) & ~anomaly_mask(video.boxes)
	starts = window_starts(video.n_frames, window, stride, count, can_start)
	windows = [window_frames(start, window, stride, video.n_frames) for start in starts]
	return windows, sorted({frame for frames in windows for frame in frames})


def _box_list(boxes: np.ndarray, frames: list[int]) -> list[list[float | None]]:
	return [
		[float(value) if math.isfinite(value) else None for value in boxes[frame]]
		for frame in frames
	]


def _entry(video: SubsetVideo, windows, frames, stride: int, window: int) -> dict:
	return {
		"sensor": video.sensor,
		"sequence": video.sequence,
		"split": video.split,
		"origin": video.origin,
		"version": video.version,
		"remote_path": video.remote_path,
		"archive_bytes": video.archive_bytes,
		"n_frames": video.n_frames,
		"bytes_per_frame": video.bytes_per_frame,
		"stride": stride,
		"window": window,
		"windows": windows,
		"frames": frames,
		"boxes": _box_list(video.boxes, frames),
		"frame_width": video.frame_width,
		"frame_height": video.frame_height,
		"estimated_bytes": round(len(frames) * video.bytes_per_frame),
	}


def make_plan(
	videos: list[SubsetVideo],
	params: dict,
	budget_gb: float = 18.0,
	val_frames: int = 150,
	window: int = 4,
	include_test: bool = False,
	test_frames: int = 0,
	sensors=None,
) -> dict:
	"""Choose frames per video so each sensor fits ``budget_gb`` (train + val [+ test]).

	``params`` is recommended_params.json (``frame_stride``, ``max_frame_gap``
	per sensor). Eval videos are fixed: val keeps the first ``val_frames``
	frames, test (only with ``include_test``) the first ``test_frames`` (0 =
	all). Every train video starts with one window at frame 0; then, level by
	level, each train video below its maximum (cheapest bytes/frame first) gets
	one more window if the sensor stays within budget.
	"""
	if window < 1 or val_frames < 1:
		raise ValueError("window and val_frames must be positive")
	budget = budget_gb * GB
	chosen = {sensor.casefold() for sensor in sensors} if sensors else None
	present = [sensor for sensor in SENSORS if any(video.sensor == sensor for video in videos)]
	plan: dict = {
		"settings": {
			"budget_gb": budget_gb,
			"val_frames": val_frames,
			"window": window,
			"include_test": include_test,
			"test_frames": test_frames,
		},
		"sensors": {},
	}
	for sensor in present:
		if chosen is not None and sensor.casefold() not in chosen:
			continue
		stride = int(params.get(sensor, {}).get("frame_stride", 1))
		max_gap = int(params.get(sensor, {}).get("max_frame_gap", (window - 1) * stride))
		group = sorted(
			(video for video in videos if video.sensor == sensor),
			key=lambda video: (video.split, video.sequence),
		)
		entries = []
		used = 0.0
		for video in group:
			if video.split == "val" or (video.split == "test" and include_test):
				limit = val_frames if video.split == "val" else test_frames
				count = video.n_frames if limit <= 0 else min(limit, video.n_frames)
				frames = list(range(count))
				entries.append(_entry(video, [frames], frames, 1, count))
				used += count * video.bytes_per_frame

		train = [video for video in group if video.split == "train"]
		state = {}
		for video in train:
			windows, frames = train_selection(video, 1, window, stride)
			state[video.sequence] = {"count": 1, "windows": windows, "frames": frames}
			used += len(frames) * video.bytes_per_frame
		limits = {video.sequence: max_windows(video.n_frames, window, stride) for video in train}
		order = sorted(train, key=lambda video: (video.bytes_per_frame, video.sequence))
		level = 1
		while True:
			added = False
			for video in order:
				current = state[video.sequence]
				if current["count"] != level or level >= limits[video.sequence]:
					continue
				windows, frames = train_selection(video, level + 1, window, stride)
				delta = (len(frames) - len(current["frames"])) * video.bytes_per_frame
				if delta <= 0 or used + delta > budget:
					continue
				state[video.sequence] = {"count": level + 1, "windows": windows, "frames": frames}
				used += delta
				added = True
			if not added:
				break
			level += 1
		for video in train:
			current = state[video.sequence]
			entries.append(_entry(video, current["windows"], current["frames"], stride, window))

		plan["sensors"][sensor] = {
			"stride": stride,
			"max_frame_gap": max_gap,
			"window_span": (window - 1) * stride,
			"budget_bytes": budget,
			"estimated_bytes": round(used),
			"videos": sorted(entries, key=lambda entry: (entry["split"], entry["sequence"])),
		}
	plan["checks"] = plan_checks(plan)
	return plan


# --------------------------------------------------------------------------- report


def _gaps(entry: dict) -> list[int]:
	return [
		later - earlier
		for frames in entry["windows"]
		for earlier, later in itertools.pairwise(frames)
	]


def plan_checks(plan: dict) -> list[str]:
	"""PASS/FAIL lines: budget, train windows, val length, test exclusion, window span."""
	checks = []
	settings = plan["settings"]

	def check(ok: bool, text: str, detail: str = "") -> None:
		suffix = f" ({detail})" if detail and not ok else ""
		checks.append(f"{'PASS' if ok else 'FAIL'}: {text}{suffix}")

	for sensor, info in plan["sensors"].items():
		videos = info["videos"]
		check(
			info["estimated_bytes"] <= info["budget_bytes"],
			f"{sensor} within budget: {info['estimated_bytes'] / GB:.2f} of "
			f"{info['budget_bytes'] / GB:.2f} GB",
		)
		no_window = [v["sequence"] for v in videos if v["split"] == "train" and not v["windows"]]
		check(not no_window, f"{sensor} every train video has >= 1 window", ", ".join(no_window))
		short = [
			v["sequence"]
			for v in videos
			if v["split"] == "val" and len(v["frames"]) < min(settings["val_frames"], v["n_frames"])
		]
		check(
			not short,
			f"{sensor} every val video has min(val_frames, n_frames) frames",
			", ".join(short),
		)
		if not settings["include_test"]:
			test = [v["sequence"] for v in videos if v["split"] == "test"]
			check(not test, f"{sensor} test videos not included", ", ".join(test))
		check(
			info["window_span"] <= info["max_frame_gap"],
			f"{sensor} window span {info['window_span']} <= max_frame_gap {info['max_frame_gap']}",
		)
	return checks


def plan_rows(plan: dict) -> list[dict]:
	"""Per (sensor, split): videos, frames, GB, frames/video, coverage, real gaps."""
	rows = []
	for sensor, info in plan["sensors"].items():
		for split in ("train", "val", "test"):
			entries = [entry for entry in info["videos"] if entry["split"] == split]
			if not entries:
				continue
			counts = np.array([len(entry["frames"]) for entry in entries])
			coverage = [len(entry["frames"]) / entry["n_frames"] for entry in entries]
			span = [
				(entry["frames"][-1] - entry["frames"][0] + 1) / entry["n_frames"]
				for entry in entries
				if entry["frames"]
			]
			gaps = [gap for entry in entries for gap in _gaps(entry)]
			rows.append(
				{
					"sensor": sensor,
					"split": split,
					"videos": len(entries),
					"frames": int(counts.sum()),
					"gb": sum(entry["estimated_bytes"] for entry in entries) / GB,
					"frames_min": int(counts.min()),
					"frames_median": float(np.median(counts)),
					"frames_max": int(counts.max()),
					"frame_fraction": float(np.mean(coverage)),
					"span_coverage": float(np.mean(span)) if span else None,
					"windows_median": float(np.median([len(e["windows"]) for e in entries])),
					"gap_min": min(gaps) if gaps else None,
					"gap_max": max(gaps) if gaps else None,
				}
			)
	return rows


def plan_report(plan: dict) -> str:
	settings = plan["settings"]
	lines = [
		"# HOT2026 HSI subset plan",
		"",
		(
			f"Budget {settings['budget_gb']} GB per sensor; train windows of "
			f"{settings['window']} frames spaced `frame_stride` apart, first window at frame 0; "
			f"val: first {settings['val_frames']} frames; test "
			+ ("included" if settings["include_test"] else "excluded")
			+ ". Sizes are estimated as frames x archive bytes / frame."
		),
		"",
		"## CHECKS",
		"",
		*[f"- {line}" for line in plan["checks"]],
		"",
		"## Per sensor and split",
		"",
		(
			"`frame_fraction`: mean share of a video's frames kept; `span_coverage`: mean "
			"share of the video between the first and last kept frame; `gap_*`: real frame "
			"gaps inside windows."
		),
		"",
		markdown_table(plan_rows(plan)),
	]
	settings_rows = [
		{
			"sensor": sensor,
			"stride": info["stride"],
			"window_span": info["window_span"],
			"max_frame_gap": info["max_frame_gap"],
			"estimated_gb": info["estimated_bytes"] / GB,
		}
		for sensor, info in plan["sensors"].items()
	]
	lines += ["## Sensor settings", "", markdown_table(settings_rows)]
	return "\n".join(lines)


def write_plan(plan: dict, out_dir: str | Path) -> tuple[Path, Path]:
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	plan_path = out_dir / "plan.json"
	report_path = out_dir / "plan_report.md"
	plan_path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
	report_path.write_text(plan_report(plan), encoding="utf-8")
	return plan_path, report_path


def exit_code(checks: list[str]) -> int:
	return int(any(line.startswith("FAIL") for line in checks))


# --------------------------------------------------------------------------- build


def clip_box(box, width: int | None, height: int | None) -> tuple[float, float, float, float]:
	"""Box clipped to the frame; invalid or fully outside boxes become ``0 0 0 0``."""
	if box is None or any(value is None or not math.isfinite(value) for value in box):
		return (0.0, 0.0, 0.0, 0.0)
	x, y, w, h = (float(value) for value in box)
	if w <= 0 or h <= 0:
		return (0.0, 0.0, 0.0, 0.0)
	if not width or not height:
		return (x, y, w, h)
	left, top = max(0.0, x), max(0.0, y)
	right, bottom = min(float(width), x + w), min(float(height), y + h)
	if right <= left or bottom <= top:
		return (0.0, 0.0, 0.0, 0.0)
	return (left, top, right - left, bottom - top)


def _format_box(box) -> str:
	return "\t".join(f"{value:.6g}" for value in box)


def first_frame_input_scale(data: bytes, sensor: str) -> float:
	"""p99.5 of the X2Cube values of one mosaic frame, ignoring 65535, at least 1."""
	with Image.open(io.BytesIO(data)) as image:
		mosaic = np.asarray(image)
	if mosaic.ndim == 3 and mosaic.shape[2] == 1:
		mosaic = mosaic[..., 0]
	cube = mosaic_to_cube(mosaic, sensor)
	values = cube[cube != SATURATED]
	return max(float(np.percentile(values, 99.5)) if values.size else 1.0, 1.0)


def video_dir(out_dir: str | Path, entry: dict) -> Path:
	return Path(out_dir) / entry["sensor"] / entry["split"] / entry["sequence"]


def is_complete(target: Path, entry: dict) -> bool:
	"""True if ``target`` holds a valid meta.json for these frames and all its files."""
	try:
		meta = json.loads((target / META_FILE).read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return False
	if meta.get("frames") != entry["frames"] or len(meta.get("files", [])) != len(entry["frames"]):
		return False
	needed = [*meta["files"], GT_FILE, INDEX_FILE]
	return all((target / name).is_file() for name in needed)


_LOCAL_HEADER = struct.Struct("<4s5H3L2H")  # zip local file header, 30 bytes
_LOCAL_SIGNATURE = b"PK\x03\x04"
MEMBER_SLACK = 4096  # covers a local "extra" field longer than the central one


def read_member(remote, path: str, size: int, info: zipfile.ZipInfo) -> tuple[bytes, int]:
	"""Bytes of one zip member fetched with (normally) ONE range request.

	The range starts at the member's local header (offset from the central
	directory) and covers header + name + extra + compressed data; the data is
	inflated for deflate members and checked against the CRC. Unlike reading
	through ``zipfile`` (1 MB blocks), this is one request per frame and is safe
	to call from several threads. Returns the bytes and the request count.
	"""
	start = info.header_offset
	name_length = len(info.filename.encode("utf-8"))
	count = min(
		_LOCAL_HEADER.size + name_length + len(info.extra) + info.compress_size + MEMBER_SLACK,
		size - start,
	)
	raw = remote.read_range(path, start, count)
	requests = 1
	fields = _LOCAL_HEADER.unpack_from(raw)
	if fields[0] != _LOCAL_SIGNATURE:
		raise ValueError(f"{path}: no local header for {info.filename} at {start}")
	data_start = _LOCAL_HEADER.size + fields[9] + fields[10]
	data_end = data_start + info.compress_size
	if data_end > len(raw):
		raw += remote.read_range(path, start + len(raw), data_end - len(raw))
		requests += 1
	payload = raw[data_start:data_end]
	if info.compress_type == zipfile.ZIP_STORED:
		data = payload
	elif info.compress_type == zipfile.ZIP_DEFLATED:
		data = zlib.decompress(payload, -15)
	else:
		raise NotImplementedError(f"{path}: compression {info.compress_type} of {info.filename}")
	if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
		raise ValueError(f"{path}: CRC mismatch for {info.filename}")
	return data, requests


def build_video(remote, entry: dict, out_dir: str | Path, frame_workers: int = 4) -> dict:
	"""Copy one video's chosen frames and write its GT, frame index and meta.json.

	The zip directory is read with one request for the archive's tail; each
	chosen frame is then fetched with one range request, ``frame_workers`` at a
	time. meta.json is written last, so an interrupted video is redone on resume.
	"""
	target = video_dir(out_dir, entry)
	if is_complete(target, entry):
		return {"status": "skipped", "dir": str(target)}
	path, size = entry["remote_path"], entry["archive_bytes"]
	with (
		RemoteRangeFile(remote, path, size, prefetch_tail=DEFAULT_TAIL_BYTES) as file,
		zipfile.ZipFile(file) as archive,
	):
		infos = {info.filename: info for info in archive.infolist() if not info.is_dir()}
		requests = file.requests
	prefix, members = list_frame_members(list(infos))
	if len(members) != entry["n_frames"]:
		raise ValueError(f"{path}: {len(members)} frames in zip, {entry['n_frames']} GT boxes")
	target.mkdir(parents=True, exist_ok=True)
	(target / META_FILE).unlink(missing_ok=True)
	chosen = [members[index] for index in entry["frames"]]

	def fetch(member: str) -> int:
		data, calls = read_member(remote, path, size, infos[member])
		(target / PurePosixPath(member).name).write_bytes(data)
		return calls

	with ThreadPoolExecutor(max_workers=max(1, frame_workers)) as executor:
		requests += sum(executor.map(fetch, chosen))
	files = [PurePosixPath(member).name for member in chosen]
	input_scale = first_frame_input_scale((target / files[0]).read_bytes(), entry["sensor"])

	width, height = entry.get("frame_width"), entry.get("frame_height")
	boxes = [clip_box(box, width, height) for box in entry["boxes"]]
	(target / GT_FILE).write_text(
		"".join(f"{_format_box(box)}\n" for box in boxes), encoding="utf-8"
	)
	(target / INDEX_FILE).write_text(
		"".join(f"{index}\n" for index in entry["frames"]), encoding="utf-8"
	)
	meta = {
		"sensor": entry["sensor"],
		"sequence": entry["sequence"],
		"split": entry["split"],
		"origin": entry["origin"],
		"version": entry["version"],
		"remote_path": entry["remote_path"],
		"inner_prefix": prefix,
		"n_frames_original": entry["n_frames"],
		"stride": entry["stride"],
		"window": entry["window"],
		"windows": entry["windows"],
		"frames": entry["frames"],
		"files": files,
		"frame_width": width,
		"frame_height": height,
		"input_scale": input_scale,
	}
	(target / META_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
	return {"status": "built", "dir": str(target), "rclone_calls": requests}


def _dir_bytes(target: Path) -> int:
	return sum(path.stat().st_size for path in target.iterdir() if path.is_file())


def write_manifest(plan_entries: list[dict], out_dir: Path) -> list[dict]:
	rows = []
	for entry in plan_entries:
		target = video_dir(out_dir, entry)
		if not is_complete(target, entry):
			continue
		meta = json.loads((target / META_FILE).read_text(encoding="utf-8"))
		rows.append(
			{
				"sensor": meta["sensor"],
				"split": meta["split"],
				"sequence": meta["sequence"],
				"origin": meta["origin"],
				"version": meta["version"],
				"n_frames": len(meta["frames"]),
				"n_frames_original": meta["n_frames_original"],
				"bytes": _dir_bytes(target),
				"input_scale": meta["input_scale"],
				"path": str(target.relative_to(out_dir)),
			}
		)
	columns = [
		"sensor",
		"split",
		"sequence",
		"origin",
		"version",
		"n_frames",
		"n_frames_original",
		"bytes",
		"input_scale",
		"path",
	]
	with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=columns)
		writer.writeheader()
		writer.writerows(rows)
	return rows


def write_kaggle_metadata(out_dir: Path, sensors: list[str], user: str) -> dict:
	"""Kaggle ``dataset-metadata.json``: one dataset per sensor (or a combined one)."""
	name = f"hot2026-subset-{sensors[0].lower()}" if len(sensors) == 1 else "hot2026-subset"
	title = f"hot2026-subset-{sensors[0]}" if len(sensors) == 1 else "hot2026-subset"
	metadata = {
		"title": title,
		"id": f"{user}/{name}",
		"isPrivate": True,
		"licenses": [{"name": "other"}],
	}
	(out_dir / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
	return metadata


def select_entries(plan: dict, sensors=None, videos=None, limit: int | None = None) -> list[dict]:
	"""Plan entries filtered by sensor, sequence names and a per (sensor, split) limit."""
	chosen = {sensor.casefold() for sensor in sensors} if sensors else None
	names = {name.casefold() for name in videos} if videos else None
	if limit is not None and limit < 1:
		raise ValueError("limit must be positive")
	entries = []
	taken: dict[tuple[str, str], int] = {}
	for sensor, info in plan["sensors"].items():
		if chosen is not None and sensor.casefold() not in chosen:
			continue
		for entry in info["videos"]:
			if names is not None and entry["sequence"].casefold() not in names:
				continue
			key = (sensor, entry["split"])
			if limit is not None and taken.get(key, 0) >= limit:
				continue
			taken[key] = taken.get(key, 0) + 1
			entries.append(entry)
	return entries


def run_build(
	plan: dict,
	out_dir: str | Path,
	remote,
	sensors=None,
	workers: int = 8,
	kaggle_user: str = "<USERNAME>",
	log=print,
	videos=None,
	limit: int | None = None,
	frame_workers: int = 4,
	retry_failed: int = 2,
) -> dict:
	"""Build planned videos (in parallel, resumable); write manifest and Kaggle metadata.

	``videos`` keeps only these sequence names (case-insensitive); ``limit`` keeps
	the first N videos of each (sensor, split) in plan order. manifest.csv and
	dataset-metadata.json cover only the selected videos. Videos that fail
	(e.g. a dropped connection) are retried in up to ``retry_failed`` extra passes;
	``errors`` lists only those still failing at the end.
	"""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	entries = select_entries(plan, sensors=sensors, videos=videos, limit=limit)
	if not entries:
		raise ValueError("No planned videos match the given --sensors/--videos/--limit")
	selected = list(dict.fromkeys(entry["sensor"] for entry in entries))
	results = {"built": 0, "skipped": 0, "errors": []}
	lock = threading.Lock()
	pending = list(entries)
	for attempt in range(1 + max(0, retry_failed)):
		if attempt:
			log(f"Retrying {len(pending)} failed videos (pass {attempt + 1})")
		failed, errors = [], []
		with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
			futures = {
				executor.submit(build_video, remote, entry, out_dir, frame_workers): entry
				for entry in pending
			}
			for future in as_completed(futures):
				entry = futures[future]
				label = f"{entry['sensor']}/{entry['split']}/{entry['sequence']}"
				try:
					outcome = future.result()
				except Exception as exc:  # noqa: BLE001 - reported per video, the run continues
					with lock:
						failed.append(entry)
						errors.append(f"{label}: {type(exc).__name__}: {exc}")
					log(f"ERROR {label}: {exc}")
					continue
				with lock:
					results[outcome["status"]] += 1
				if outcome["status"] == "built":
					calls = outcome["rclone_calls"]
					log(f"{label}: {len(entry['frames'])} frames, {calls} rclone calls")
		pending = failed
		results["errors"] = errors
		if not pending:
			break
	results["manifest"] = write_manifest(entries, out_dir)
	results["kaggle_metadata"] = write_kaggle_metadata(out_dir, selected, kaggle_user)
	return results


# --------------------------------------------------------------------------- verify


def run_verify(out_dir: str | Path) -> dict:
	"""Check every built video folder (anything holding meta.json) under ``out_dir``.

	Frames == GT rows == frame_index rows == meta files, meta frame indices
	match frame_index.txt, and ``load_hsi_sequence`` opens the folder.
	"""
	out_dir = Path(out_dir)
	checks = []
	total_bytes = 0
	folders = sorted(path.parent for path in out_dir.rglob(META_FILE))
	for target in folders:
		label = str(target.relative_to(out_dir))
		problems = []
		try:
			meta = json.loads((target / META_FILE).read_text(encoding="utf-8"))
			frames = [path for path in target.iterdir() if path.suffix.lower() in HSI_EXTENSIONS]
			boxes = read_bbox_file(target / GT_FILE)
			indices = [
				int(line) for line in (target / INDEX_FILE).read_text().split() if line.strip()
			]
			counts = {
				"frames": len(frames),
				"gt": len(boxes),
				"frame_index": len(indices),
				"meta": len(meta.get("files", [])),
			}
			if len(set(counts.values())) != 1:
				problems.append(", ".join(f"{key}={value}" for key, value in counts.items()))
			if indices != meta.get("frames"):
				problems.append("frame_index.txt differs from meta.json frames")
			load_hsi_sequence(target, meta["sensor"])
		except (OSError, ValueError, KeyError) as exc:
			problems.append(f"{type(exc).__name__}: {exc}")
		total_bytes += _dir_bytes(target)
		checks.append(
			f"FAIL: {label} ({'; '.join(problems)})" if problems else f"PASS: {label}"
		)
	if not folders:
		checks.append(f"FAIL: no built videos (meta.json) under {out_dir}")
	return {"checks": checks, "videos": len(folders), "total_bytes": total_bytes}
