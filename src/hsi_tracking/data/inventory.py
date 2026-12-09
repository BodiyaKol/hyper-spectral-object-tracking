"""HOT2026 dataset inventory from a Drive listing, remote zips or a local copy.

Workflow (see scripts/data_inventory/inventory_hot2026.py):

1. ``parse_listing`` turns ``rclone lsjson`` entries into one row per video:
   a ``.zip`` archive or an already unpacked folder of frames.
   ``scan_local`` does the same for a local copy of the folder tree.
2. ``inspect_zip`` / ``inspect_folder`` read a video's file list, bbox file
   and first-frame header; ``bbox_stats`` summarizes its boxes.
3. ``run_inspect`` does this for many videos in parallel, appending to
   ``inventory.csv`` so an interrupted run can resume.
4. ``summarize`` aggregates rows per split/sensor, merges each HSI video with
   its false-color twin and cross-checks update/sensor/scene overlaps.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import html
import json
import math
import re
import threading
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from hsi_tracking.data.dataset import (
	GROUNDTRUTH_FILE,
	INIT_RECT_FILE,
	_frame_sort_key,
	parse_bbox_text,
)
from hsi_tracking.data.remote_drive import (
	DEFAULT_TAIL_BYTES,
	RemoteRangeFile,
	is_broken_link_error,
)
from hsi_tracking.data.x2cube import get_sensor_spec

SPLITS = ("training", "update", "validation", "ranking", "other")
SENSOR_NAMES = ("VIS", "NIR", "RedNIR")
FRAME_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
BBOX_FILES = (GROUNDTRUTH_FILE, INIT_RECT_FILE)
VIDEO_KINDS = ("zip", "folder")
STAT_GAPS = (1, 10, 50)

LISTING_COLUMNS = [
	"kind",
	"split",
	"sensor_folder",
	"sensor",
	"is_false_color",
	"sequence",
	"remote_path",
	"archive_bytes",
	"mod_time",
	"is_zip",
]
INSPECT_COLUMNS = [
	"source",
	"inspected",
	"broken",
	"n_frames",
	"frame_ext",
	"inner_prefix",
	"has_groundtruth",
	"has_init_rect",
	"frame_width",
	"frame_height",
	"frame_mode",
	"frame_bit_depth",
	"value_min",
	"value_max",
	"value_p99",
	"effective_bits",
	"cube_width",
	"cube_height",
	"gt_sha1",
	"rclone_calls",
	"bytes_read",
	"error",
]
STATS_COLUMNS = [
	"n_gt",
	"n_invalid",
	"n_out_of_frame",
	"mean_w",
	"mean_h",
	"median_w",
	"median_h",
	"area_ratio_median",
	"area_ratio_min",
	"area_ratio_max",
	"aspect_median",
	*(
		f"{kind}_gap{gap}_{stat}"
		for gap in STAT_GAPS
		for kind in ("shift_px", "shift_rel", "scale")
		for stat in ("median", "p90")
	),
]
INVENTORY_COLUMNS = LISTING_COLUMNS + INSPECT_COLUMNS + STATS_COLUMNS
SEQUENCE_COLUMNS = [
	"split",
	"sensor",
	"sequence",
	"version",
	"effective_version",
	"is_effective",
	"origin",
	"has_hsi",
	"has_false_color",
	"n_frames_hsi",
	"n_frames_false_color",
	"frames_match",
	"gt_source",
	"has_groundtruth",
	"has_init_rect",
	*STATS_COLUMNS,
]

_BOOL_COLUMNS = {
	"is_false_color",
	"is_zip",
	"inspected",
	"broken",
	"is_effective",
	"has_groundtruth",
	"has_init_rect",
	"has_hsi",
	"has_false_color",
	"frames_match",
}
_INT_COLUMNS = {
	"archive_bytes",
	"n_frames",
	"frame_width",
	"frame_height",
	"frame_bit_depth",
	"effective_bits",
	"cube_width",
	"cube_height",
	"rclone_calls",
	"bytes_read",
	"n_gt",
	"n_invalid",
	"n_out_of_frame",
	"n_frames_hsi",
	"n_frames_false_color",
}
_STRING_COLUMNS = {
	"kind",
	"split",
	"sensor_folder",
	"sensor",
	"sequence",
	"remote_path",
	"mod_time",
	"source",
	"frame_ext",
	"inner_prefix",
	"frame_mode",
	"gt_sha1",
	"gt_source",
	"version",
	"effective_version",
	"origin",
	"error",
}

# Bits per channel for PIL modes, used when the file is not a PNG.
_MODE_BIT_DEPTH = {
	"1": 1,
	"L": 8,
	"P": 8,
	"LA": 8,
	"RGB": 8,
	"RGBA": 8,
	"CMYK": 8,
	"YCbCr": 8,
	"I;16": 16,
	"I;16B": 16,
	"I;16L": 16,
	"I;16N": 16,
	"I": 32,
	"F": 32,
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MISMATCH_KEYS = ("split", "sensor", "sequence", "n_frames_hsi", "n_frames_false_color")


# --------------------------------------------------------------------------- paths


def _folder_sensor(name: str) -> tuple[str | None, bool]:
	"""Sensor and false-color flag from a folder name like ``HSI-RedNIR-FalseColor``."""
	compact = re.sub(r"[^a-z]", "", name.casefold())
	is_false_color = "falsecolor" in compact
	if "rednir" in compact:
		return "RedNIR", is_false_color
	if "nir" in compact:
		return "NIR", is_false_color
	if "vis" in compact:
		return "VIS", is_false_color
	return None, is_false_color


def _split_of(parts: list[str]) -> str:
	lowered = [part.casefold() for part in parts]
	if "update" in lowered:
		return "update"
	for split in ("training", "validation", "ranking"):
		if lowered and lowered[0] == split:
			return split
	return "other"


def classify_path(rel_path: str, is_dir: bool = False) -> dict:
	"""Split, sensor and sequence name from a path relative to the HOT2026 root.

	``training/update/HSI-VIS-FalseColor/ball.zip`` gives split ``update``,
	sensor folder ``HSI-VIS-FalseColor``, sensor ``VIS``, false color, sequence
	``ball``. The sensor comes from the nearest parent folder whose name
	mentions VIS, NIR or RedNIR. ``sequence`` is the zip name without ``.zip``,
	the folder name for an unpacked video folder (``is_dir=True``), and None
	for any other file.
	"""
	path = PurePosixPath(rel_path)
	folders = list(path.parts[:-1])
	sensor_folder, sensor, is_false_color = None, None, False
	for folder in reversed(folders):
		folder_sensor, folder_false_color = _folder_sensor(folder)
		if folder_sensor is not None:
			sensor_folder, sensor, is_false_color = folder, folder_sensor, folder_false_color
			break
	if sensor_folder is None and folders:
		sensor_folder = folders[-1]
	if is_dir:
		kind, sequence = "folder", path.name
	elif path.suffix.casefold() == ".zip":
		kind, sequence = "zip", path.stem
	else:
		kind, sequence = "file", None
	return {
		"kind": kind,
		"split": _split_of(folders),
		"sensor_folder": sensor_folder,
		"sensor": sensor,
		"is_false_color": is_false_color,
		"sequence": sequence,
		"remote_path": str(path),
		"is_zip": kind == "zip",
	}


def _is_frame(name: str) -> bool:
	return PurePosixPath(name).suffix.casefold() in FRAME_EXTENSIONS


def _is_bbox_file(name: str) -> bool:
	return PurePosixPath(name).name.casefold() in BBOX_FILES


def _folder_fields(names: list[str]) -> dict:
	"""Fields of an unpacked video folder known from its file names alone."""
	frames = [name for name in names if _is_frame(name)]
	extensions = Counter(PurePosixPath(name).suffix.casefold() for name in frames)
	lowered = {PurePosixPath(name).name.casefold() for name in names}
	return {
		"n_frames": len(frames),
		"frame_ext": extensions.most_common(1)[0][0] if frames else None,
		"has_groundtruth": GROUNDTRUTH_FILE in lowered,
		"has_init_rect": INIT_RECT_FILE in lowered,
	}


def parse_listing(entries: list[dict]) -> list[dict]:
	"""Turn ``rclone lsjson`` entries into inventory rows.

	Each ``.zip`` becomes a ``zip`` row. A folder that directly holds frame
	images becomes one ``folder`` row (an unpacked video, e.g. validation
	NIR/RedNIR), with frame count and bbox-file presence taken from the
	listing. Every remaining file becomes a ``file`` row.
	"""
	rows = []
	folder_members: dict[str, list[dict]] = defaultdict(list)
	for entry in entries:
		path = PurePosixPath(entry["Path"])
		if path.suffix.casefold() != ".zip" and len(path.parts) > 1:
			folder_members[str(path.parent)].append(entry)
	video_folders = {
		folder
		for folder, members in folder_members.items()
		if any(_is_frame(member["Path"]) for member in members)
	}

	for entry in entries:
		path = PurePosixPath(entry["Path"])
		if path.suffix.casefold() != ".zip" and str(path.parent) in video_folders:
			continue
		rows.append(
			{
				**classify_path(entry["Path"]),
				"archive_bytes": int(entry.get("Size", -1)),
				"mod_time": entry.get("ModTime"),
			}
		)

	for folder in sorted(video_folders):
		members = folder_members[folder]
		names = [PurePosixPath(member["Path"]).name for member in members]
		rows.append(
			{
				**classify_path(folder, is_dir=True),
				"archive_bytes": sum(max(0, int(member.get("Size", 0))) for member in members),
				"mod_time": max((member.get("ModTime") or "" for member in members), default=None),
				**_folder_fields(names),
				# Used by remote inspection; not written to CSV.
				"_members": {
					PurePosixPath(member["Path"]).name: int(member.get("Size", -1))
					for member in members
				},
			}
		)
	return rows


def scan_local(root: str | Path) -> list[dict]:
	"""Rows for a local copy of the HOT2026 tree: zips and unpacked video folders.

	Paths are relative to ``root``, so a copy made by the ``download`` command
	gets the same ``remote_path`` keys as the Drive listing. A folder counts as
	a video when it directly holds frame images and a bbox file. An unpacked
	folder with the same sequence name as a zip in the same sensor folder is
	skipped as a duplicate.
	"""
	root = Path(root).expanduser().resolve()
	if not root.is_dir():
		raise FileNotFoundError(f"Local root does not exist: {root}")
	rows = []
	zip_keys = set()
	for path in sorted(root.rglob("*.zip")):
		row = classify_path(path.relative_to(root).as_posix())
		row.update({"archive_bytes": path.stat().st_size, "local_path": str(path)})
		zip_keys.add((row["split"], row["sensor_folder"], row["sequence"]))
		rows.append(row)

	for directory in sorted({path.parent for path in root.rglob("*") if path.is_file()}):
		if directory == root:
			continue
		files = [path for path in directory.iterdir() if path.is_file()]
		names = [path.name for path in files]
		if not any(_is_frame(name) for name in names) or not any(map(_is_bbox_file, names)):
			continue
		row = classify_path(directory.relative_to(root).as_posix(), is_dir=True)
		if (row["split"], row["sensor_folder"], row["sequence"]) in zip_keys:
			continue
		row.update(
			{
				"archive_bytes": sum(path.stat().st_size for path in files),
				"local_path": str(directory),
				**_folder_fields(names),
			}
		)
		rows.append(row)
	return rows


# --------------------------------------------------------------------------- one video


def _png_bit_depth(header: bytes) -> int | None:
	"""Bit depth from a PNG IHDR chunk (first 26 bytes of the file)."""
	if len(header) >= 26 and header[:8] == _PNG_SIGNATURE and header[12:16] == b"IHDR":
		return header[24]
	return None


def _is_junk(name: str) -> bool:
	path = PurePosixPath(name)
	return "__MACOSX" in path.parts or path.name.startswith("._")


def _empty_inspection() -> dict:
	return {
		"n_frames": 0,
		"frame_ext": None,
		"inner_prefix": None,
		"has_groundtruth": False,
		"has_init_rect": False,
		"boxes": [],
		"bbox_text": None,
		"gt_sha1": None,
		"frame_width": None,
		"frame_height": None,
		"frame_mode": None,
		"frame_bit_depth": None,
		"value_min": None,
		"value_max": None,
		"value_p99": None,
		"effective_bits": None,
		"error": None,
	}


def _find_bbox_member(names: list[str], prefix: str, file_name: str) -> str | None:
	"""Prefer the bbox file next to the frames, otherwise any file with that name."""
	preferred = f"{prefix}{file_name}"
	if preferred in names:
		return preferred
	matches = [name for name in names if PurePosixPath(name).name.casefold() == file_name]
	return min(matches, key=len) if matches else None


def list_frame_members(names: list[str]) -> tuple[str, list[str]]:
	"""Frame folder inside a zip/folder and its frames, sorted like the dataset loader.

	The frame folder is the one holding the most frame images (``""`` = root);
	``__MACOSX`` and ``._*`` entries are ignored. Returns ``("", [])`` without frames.
	"""
	frames_by_folder: dict[str, list[str]] = defaultdict(list)
	for name in names:
		if _is_frame(name) and not _is_junk(name):
			folder = str(PurePosixPath(name).parent)
			frames_by_folder["" if folder == "." else f"{folder}/"].append(name)
	if not frames_by_folder:
		return "", []
	prefix = max(frames_by_folder, key=lambda key: (len(frames_by_folder[key]), -len(key)))
	frames = sorted(
		frames_by_folder[prefix], key=lambda name: _frame_sort_key(PurePosixPath(name))
	)
	return prefix, frames


def _inspect_members(names: list[str], open_member: Callable, sample_values: bool) -> dict:
	"""Inspect a video given its member names and a ``name -> binary file`` opener."""
	result = _empty_inspection()
	errors = []
	names = [name for name in names if not _is_junk(name)]
	prefix, frames = list_frame_members(names)
	if not frames:
		errors.append("no frames")
	result["inner_prefix"] = prefix
	result["n_frames"] = len(frames)
	if frames:
		extensions = Counter(PurePosixPath(name).suffix.casefold() for name in frames)
		result["frame_ext"] = extensions.most_common(1)[0][0]

	groundtruth = _find_bbox_member(names, prefix, GROUNDTRUTH_FILE)
	init_rect = _find_bbox_member(names, prefix, INIT_RECT_FILE)
	result["has_groundtruth"] = groundtruth is not None
	result["has_init_rect"] = init_rect is not None
	bbox_member = groundtruth or init_rect
	if bbox_member is None:
		errors.append("no groundtruth_rect.txt or init_rect.txt")
	else:
		try:
			with open_member(bbox_member) as bbox_file:
				raw = bbox_file.read()
			result["gt_sha1"] = hashlib.sha1(raw).hexdigest()
			text = raw.decode("utf-8-sig", errors="replace")
			result["bbox_text"] = text
			result["boxes"] = parse_bbox_text(text, source=bbox_member)
		except Exception as exc:  # noqa: BLE001 - reported per video
			errors.append(str(exc))

	if frames:
		first = frames[0]
		try:
			with open_member(first) as frame_file:
				header = frame_file.read(26)
			with open_member(first) as frame_file, Image.open(frame_file) as image:
				result["frame_width"], result["frame_height"] = image.size
				result["frame_mode"] = image.mode
				result["frame_bit_depth"] = _png_bit_depth(header) or _MODE_BIT_DEPTH.get(
					image.mode
				)
				if sample_values:
					values = np.asarray(image)
					value_max = float(values.max())
					result["value_min"] = float(values.min())
					result["value_max"] = value_max
					result["value_p99"] = float(np.percentile(values, 99))
					# Bits actually used, e.g. 10 for a 10-bit sensor stored in 16-bit PNG.
					result["effective_bits"] = math.ceil(math.log2(value_max + 1))
		except Exception as exc:  # noqa: BLE001 - any decoder error is reported
			errors.append(f"cannot read frame {first}: {exc}")

	result["error"] = "; ".join(errors) or None
	return result


def inspect_zip(file_obj, sample_values: bool = False) -> dict:
	"""Describe one sequence archive without extracting it.

	Reads the zip directory, the bbox file and the first frame's header (PIL
	``Image.open`` without ``load()``). Frames are taken from the folder inside
	the archive that holds the most frames (``inner_prefix``, ``""`` for the
	archive root). With ``sample_values=True`` the first frame is also decoded to
	report ``value_min``, ``value_max``, ``value_p99`` and ``effective_bits``
	(``ceil(log2(value_max + 1))``). Problems are reported in ``error`` instead
	of raising.
	"""
	try:
		with zipfile.ZipFile(file_obj) as archive:
			names = [info.filename for info in archive.infolist() if not info.is_dir()]
			return _inspect_members(names, archive.open, sample_values)
	except (zipfile.BadZipFile, OSError, ValueError, RuntimeError) as exc:
		return {**_empty_inspection(), "error": f"{type(exc).__name__}: {exc}"}


def inspect_folder(directory: str | Path, sample_values: bool = False) -> dict:
	"""Describe an unpacked local video folder, like ``inspect_zip``."""
	directory = Path(directory)
	names = sorted(
		path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
	)
	return _inspect_members(names, lambda name: (directory / name).open("rb"), sample_values)


# --------------------------------------------------------------------------- bbox stats


def _is_valid(box) -> bool:
	return all(math.isfinite(value) for value in box) and box[2] > 0 and box[3] > 0


def _median_p90(values: list[float], prefix: str) -> dict:
	if not values:
		return {f"{prefix}_median": None, f"{prefix}_p90": None}
	array = np.asarray(values, dtype=np.float64)
	return {
		f"{prefix}_median": float(np.median(array)),
		f"{prefix}_p90": float(np.percentile(array, 90)),
	}


def bbox_stats(boxes, frame_w: int | None = None, frame_h: int | None = None) -> dict:
	"""Size, motion and scale statistics of one sequence's (x, y, w, h) boxes.

	Invalid boxes (w <= 0, h <= 0 or NaN, e.g. the target is absent) are counted
	and left out of every statistic. ``frame_w``/``frame_h`` must be in the same
	coordinates as the boxes (cube size for HSI); ``n_out_of_frame`` counts
	boxes reaching more than 1 px past the frame, a sign of a coordinate
	mismatch. Motion uses frame pairs ``gap`` apart where both boxes are valid:
	``shift_px`` is the center shift in pixels, ``shift_rel`` the same shift in
	units of the earlier box's ``sqrt(w * h)`` (ViPT's crop is 4 such units
	wide), and ``scale`` is ``max(r, 1 / r)`` for the size ratio ``r``.
	"""
	stats: dict = {"n_gt": len(boxes)}
	array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
	valid = np.array([_is_valid(box) for box in array], dtype=bool)
	stats["n_invalid"] = int((~valid).sum())
	good = array[valid]

	if len(good):
		widths, heights = good[:, 2], good[:, 3]
		stats.update(
			{
				"mean_w": float(widths.mean()),
				"mean_h": float(heights.mean()),
				"median_w": float(np.median(widths)),
				"median_h": float(np.median(heights)),
				"aspect_median": float(np.median(widths / heights)),
			}
		)
	else:
		stats.update(
			{key: None for key in ("mean_w", "mean_h", "median_w", "median_h", "aspect_median")}
		)

	if len(good) and frame_w and frame_h:
		areas = good[:, 2] * good[:, 3] / float(frame_w * frame_h)
		stats["area_ratio_median"] = float(np.median(areas))
		stats["area_ratio_min"] = float(areas.min())
		stats["area_ratio_max"] = float(areas.max())
		outside = (
			(good[:, 0] < -1)
			| (good[:, 1] < -1)
			| (good[:, 0] + good[:, 2] > frame_w + 1)
			| (good[:, 1] + good[:, 3] > frame_h + 1)
		)
		stats["n_out_of_frame"] = int(outside.sum())
	else:
		stats.update(
			{
				"area_ratio_median": None,
				"area_ratio_min": None,
				"area_ratio_max": None,
				"n_out_of_frame": None,
			}
		)

	centers = array[:, :2] + array[:, 2:] / 2
	sizes = np.sqrt(np.clip(array[:, 2] * array[:, 3], 0, None))
	for gap in STAT_GAPS:
		shift_px, shift_rel, scale = [], [], []
		for index in range(len(array) - gap):
			later = index + gap
			if not (valid[index] and valid[later]):
				continue
			distance = float(np.hypot(*(centers[later] - centers[index])))
			ratio = float(sizes[later] / sizes[index])
			shift_px.append(distance)
			shift_rel.append(distance / float(sizes[index]))
			scale.append(max(ratio, 1.0 / ratio))
		stats.update(_median_p90(shift_px, f"shift_px_gap{gap}"))
		stats.update(_median_p90(shift_rel, f"shift_rel_gap{gap}"))
		stats.update(_median_p90(scale, f"scale_gap{gap}"))
	return stats


def cube_size(row: dict) -> tuple[int | None, int | None]:
	"""Frame size in bbox coordinates: mosaic / block size for HSI videos.

	False-color frames are assumed to already be at cube resolution; check
	``n_out_of_frame`` if that assumption is in doubt.
	"""
	width, height = row.get("frame_width"), row.get("frame_height")
	if not width or not height:
		return None, None
	if row.get("is_false_color") or not row.get("sensor"):
		return width, height
	block = get_sensor_spec(row["sensor"]).block_size
	return width // block, height // block


# --------------------------------------------------------------------------- summary


def _scene_name(sequence: str) -> str:
	stripped = re.sub(r"[\s_\-]*\d+$", "", sequence)
	return (stripped or sequence).casefold()


def _known(value) -> bool:
	return value is not None and not (isinstance(value, float) and math.isnan(value))


def _is_video(row: dict) -> bool:
	kind = row.get("kind")
	return kind in VIDEO_KINDS if kind else bool(row.get("is_zip"))


def _was_inspected(row: dict) -> bool:
	return bool(row.get("inspected")) or _known(row.get("frame_mode")) or _known(row.get("error"))


def merge_modalities(rows: list[dict]) -> list[dict]:
	"""One row per (split, sensor, sequence), joining HSI and false-color videos.

	GT fields and bbox statistics come from whichever side has them, preferring
	HSI (``gt_source`` = ``hsi`` or ``false_color``, None if neither was
	inspected). ``frames_match`` compares the two frame counts when both are known.
	"""
	pairs: dict[tuple, dict] = {}
	for row in rows:
		if not _is_video(row) or not row.get("sensor") or not row.get("sequence"):
			continue
		if row.get("broken"):
			continue
		key = (row["split"], row["sensor"], row["sequence"].casefold())
		side = "false_color" if row.get("is_false_color") else "hsi"
		pairs.setdefault(key, {})[side] = row

	merged = []
	for (split, sensor, _), sides in sorted(pairs.items()):
		hsi, false_color = sides.get("hsi"), sides.get("false_color")
		frames_hsi = hsi.get("n_frames") if hsi else None
		frames_fc = false_color.get("n_frames") if false_color else None
		frames_match = None
		if _known(frames_hsi) and _known(frames_fc):
			frames_match = int(frames_hsi) == int(frames_fc)
		gt_source, source_row = None, None
		for name, side in (("hsi", hsi), ("false_color", false_color)):
			if side is not None and _known(side.get("n_gt")):
				gt_source, source_row = name, side
				break
		entry = {
			"split": split,
			"sensor": sensor,
			"sequence": (hsi or false_color)["sequence"],
			"has_hsi": hsi is not None,
			"has_false_color": false_color is not None,
			"n_frames_hsi": frames_hsi,
			"n_frames_false_color": frames_fc,
			"frames_match": frames_match,
			"gt_source": gt_source,
		}
		for column in ("has_groundtruth", "has_init_rect", *STATS_COLUMNS):
			entry[column] = source_row.get(column) if source_row is not None else None
		merged.append(entry)
	return merged


_ORIGIN_YEAR = re.compile(r"whispers\s*(\d{4})", re.IGNORECASE)
_ENTITY = re.compile(r"&#?\w+;")
ORIGIN_SPLITS = ("training", "update")


def parse_readme(text: str) -> dict[str, str]:
	"""Map sequence name (casefolded, without ``.zip``) to its origin, from a readme.txt.

	The HOT2026 sensor-folder readmes look like::

		The following videos come from the competition of Whispers2023.
			Training
				ball&mirror7.zip
			Validation
				cards16.zip
		The others come from the competition of Whispers2024.
				dashcam6.zip

	A line mentioning ``WhispersYYYY`` starts a section; ``Training`` and
	``Validation`` start subsections. Origins: ``whispers2023_train``,
	``whispers2023_val``, ``whispers2024`` (``whispersYYYY_train/val`` whenever a
	subsection is given). HTML entities ending in ``;`` (``&amp;``) are decoded;
	a bare ``&`` as in ``ball&mirror7`` is kept.
	"""
	origins: dict[str, str] = {}
	year, subsection = None, None
	for raw_line in text.splitlines():
		line = _ENTITY.sub(lambda match: html.unescape(match.group()), raw_line).strip()
		if not line:
			continue
		match = _ORIGIN_YEAR.search(line)
		if match:
			year, subsection = match.group(1), None
			continue
		lowered = line.casefold().rstrip(":")
		if lowered in ("training", "train"):
			subsection = "train"
		elif lowered in ("validation", "val"):
			subsection = "val"
		elif lowered.endswith(".zip") and year is not None:
			name = line[: -len(".zip")].strip().casefold()
			origins[name] = f"whispers{year}" + (f"_{subsection}" if subsection else "")
	return origins


def load_readmes(out_dir: str | Path, local_root: str | Path | None = None) -> dict[str, str]:
	"""``{path relative to the HOT2026 root: text}`` of readme.txt files.

	Looks in ``<out_dir>/readme/`` (saved by ``run_list``) and under ``local_root``.
	"""
	roots = [Path(out_dir) / "readme"]
	if local_root is not None:
		roots.append(Path(local_root))
	texts: dict[str, str] = {}
	for root in roots:
		if not root.is_dir():
			continue
		for path in sorted(root.rglob("*")):
			if path.is_file() and path.name.casefold() == "readme.txt":
				rel_path = path.relative_to(root).as_posix()
				texts.setdefault(rel_path, path.read_text(encoding="utf-8-sig", errors="replace"))
	return texts


def readme_origins(readmes: dict[str, str]) -> dict[str, dict[str, str]]:
	"""Per sensor, ``name -> origin`` from all its readmes.

	A false-color folder's readme wins over the HSI folder's readme of the
	same sensor; either one is used when the other is missing.
	"""
	per_sensor: dict[str, dict[bool, dict[str, str]]] = defaultdict(lambda: {False: {}, True: {}})
	for rel_path, text in sorted(readmes.items()):
		info = classify_path(rel_path)
		if info["sensor"] is not None:
			per_sensor[info["sensor"]][info["is_false_color"]].update(parse_readme(text))
	return {sensor: {**sides[False], **sides[True]} for sensor, sides in per_sensor.items()}


def _trailing_number(name: str) -> str:
	match = re.search(r"(\d+)$", name)
	return match.group(1) if match else ""


def assign_origins(
	sequences: list[dict],
	origins_by_sensor: dict[str, dict[str, str]],
	cutoff: float = 0.85,
) -> list[dict]:
	"""Set ``origin`` on training/update sequences; return the fuzzy matches used.

	Exact (case-insensitive) readme names win. Otherwise the closest readme
	name not matched exactly by another sequence is used (``difflib``, ratio
	>= ``cutoff``) when its trailing number is the same, which catches typos like
	``basketaball3`` without mixing ``rider11`` and ``rider21``. Names missing from
	the sensor's readme are ``hot2026``; sensors without any readme get
	``unknown``; other splits get None.
	"""
	fuzzy = []
	for sensor in sorted({entry["sensor"] for entry in sequences}):
		entries = [entry for entry in sequences if entry["sensor"] == sensor]
		origins = origins_by_sensor.get(sensor)
		names = {entry["sequence"].casefold() for entry in entries}
		unused = [name for name in origins or {} if name not in names]
		for entry in entries:
			if entry["split"] not in ORIGIN_SPLITS:
				entry["origin"] = None
				continue
			if origins is None:
				entry["origin"] = "unknown"
				continue
			name = entry["sequence"].casefold()
			if name in origins:
				entry["origin"] = origins[name]
				continue
			number = _trailing_number(name)
			candidates = [other for other in unused if _trailing_number(other) == number]
			match = difflib.get_close_matches(name, candidates, n=1, cutoff=cutoff)
			if match:
				entry["origin"] = origins[match[0]]
				fuzzy.append(
					{
						"sensor": sensor,
						"split": entry["split"],
						"sequence": entry["sequence"],
						"readme_name": match[0],
						"origin": entry["origin"],
					}
				)
			else:
				entry["origin"] = "hot2026"
	return fuzzy


def build_sequences(
	rows: list[dict], origins_by_sensor: dict[str, dict[str, str]] | None = None
) -> tuple[list[dict], list[dict]]:
	"""Merged sequences with update versions and origins; also the fuzzy origin matches.

	A training sequence whose sensor and name also exist in ``update`` is
	superseded: ``effective_version`` is ``update`` for both, ``is_effective`` is
	False for the training one, so GT is taken from the update version.
	``version`` is the sequence's own split.
	"""
	sequences = merge_modalities(rows)
	updated = {
		(entry["sensor"], entry["sequence"].casefold())
		for entry in sequences
		if entry["split"] == "update"
	}
	for entry in sequences:
		in_update = (
			entry["split"] in ORIGIN_SPLITS
			and (entry["sensor"], entry["sequence"].casefold()) in updated
		)
		entry["version"] = entry["split"]
		entry["effective_version"] = "update" if in_update else entry["split"]
		entry["is_effective"] = not (entry["split"] == "training" and in_update)
		hsi_frames = entry["n_frames_hsi"]
		entry["n_frames"] = hsi_frames if _known(hsi_frames) else entry["n_frames_false_color"]
		entry["origin"] = None
	fuzzy = assign_origins(sequences, origins_by_sensor) if origins_by_sensor is not None else []
	return sequences, fuzzy


def summarize(
	rows: list[dict], origins_by_sensor: dict[str, dict[str, str]] | None = None
) -> dict:
	"""Aggregate inventory rows (listing-only rows are fine; they count as uninspected).

	- ``groups``: per ``split/sensor_folder`` video, frame and size totals.
	- ``update``: each update video marked ``replaces`` (a training video with
	  the same sensor folder and name exists) or ``new``; ``gt_changed`` compares
	  bbox-file SHA-1s (None when either side was not inspected).
	- ``sequences``: HSI and false-color videos merged, with update versions and
	  readme origins (see ``build_sequences``), plus ``frame_count_mismatches``,
	  ``gt_source_counts``, ``superseded``, ``origin_counts`` and
	  ``origin_fuzzy_matches``.
	- ``broken``: dangling shortcuts / missing files found during inspection.
	- ``cross_sensor_scenes``: sequence names present for several sensors
	  (effective versions only, as are the scene groups).
	- ``scene_groups``: names grouped after dropping trailing digits
	  (automobile1..4 -> automobile).
	- ``extra_files``: other files (e.g. annotation CSVs).
	"""
	videos = [row for row in rows if _is_video(row)]

	groups: dict[str, dict] = {}
	for row in videos:
		key = f"{row['split']}/{row['sensor_folder']}"
		group = groups.setdefault(
			key,
			{
				"split": row["split"],
				"sensor_folder": row["sensor_folder"],
				"sensor": row.get("sensor"),
				"is_false_color": bool(row.get("is_false_color")),
				"videos": 0,
				"zips": 0,
				"folders": 0,
				"inspected": 0,
				"broken": 0,
				"errors": 0,
				"frames": 0,
				"bytes": 0,
				"with_groundtruth": 0,
				"with_init_rect": 0,
				"bit_depths": Counter(),
				"frame_sizes": Counter(),
			},
		)
		group["videos"] += 1
		group["folders" if row.get("kind") == "folder" else "zips"] += 1
		if row.get("archive_bytes") and row["archive_bytes"] > 0:
			group["bytes"] += row["archive_bytes"]
		if _was_inspected(row):
			group["inspected"] += 1
		group["broken"] += bool(row.get("broken"))
		if _known(row.get("error")) and row["error"]:
			group["errors"] += 1
		if _known(row.get("n_frames")):
			group["frames"] += int(row["n_frames"])
		group["with_groundtruth"] += bool(row.get("has_groundtruth"))
		group["with_init_rect"] += bool(row.get("has_init_rect"))
		if _known(row.get("frame_bit_depth")):
			group["bit_depths"][str(int(row["frame_bit_depth"]))] += 1
		if _known(row.get("frame_width")) and _known(row.get("frame_height")):
			size = f"{int(row['frame_width'])}x{int(row['frame_height'])}"
			group["frame_sizes"][size] += 1
	for group in groups.values():
		group["gb"] = round(group.pop("bytes") / 1e9, 3)
		group["bit_depths"] = dict(group["bit_depths"])
		group["frame_sizes"] = dict(group["frame_sizes"])

	training = {
		(row["sensor_folder"], row["sequence"]): row for row in videos if row["split"] == "training"
	}
	update = []
	for row in videos:
		if row["split"] != "update":
			continue
		previous = training.get((row["sensor_folder"], row["sequence"]))
		gt_changed = None
		both_inspected = _known(row.get("gt_sha1")) and _known(
			previous.get("gt_sha1") if previous is not None else None
		)
		if both_inspected:
			gt_changed = row["gt_sha1"] != previous["gt_sha1"]
		update.append(
			{
				"sensor_folder": row["sensor_folder"],
				"sequence": row["sequence"],
				"status": "replaces" if previous is not None else "new",
				"gt_changed": gt_changed,
				"n_frames": row.get("n_frames"),
				"n_frames_training": previous.get("n_frames") if previous is not None else None,
			}
		)

	sequences, fuzzy = build_sequences(videos, origins_by_sensor)
	effective = [entry for entry in sequences if entry["is_effective"]]

	by_name: dict[str, list[dict]] = defaultdict(list)
	for entry in effective:
		by_name[entry["sequence"].casefold()].append(entry)
	cross_sensor = []
	for name, members in sorted(by_name.items()):
		sensors = sorted({member["sensor"] for member in members})
		if len(sensors) < 2:
			continue
		frame_counts = [member["n_frames"] for member in members]
		same_frames = None
		if all(_known(count) for count in frame_counts):
			same_frames = len({int(count) for count in frame_counts}) == 1
		cross_sensor.append(
			{
				"sequence": name,
				"sensors": sensors,
				"members": [
					{"split": m["split"], "sensor": m["sensor"], "n_frames": m["n_frames"]}
					for m in members
				],
				"same_n_frames": same_frames,
			}
		)

	scenes: dict[str, list[dict]] = defaultdict(list)
	for entry in effective:
		scenes[_scene_name(entry["sequence"])].append(entry)
	scene_groups = [
		{
			"scene": scene,
			"n_videos": len(members),
			"sequences": sorted({m["sequence"] for m in members}),
			"sensors": sorted({m["sensor"] for m in members}),
			"splits": sorted({m["split"] for m in members}),
		}
		for scene, members in sorted(scenes.items(), key=lambda item: (-len(item[1]), item[0]))
	]

	return {
		"n_videos": len(videos),
		"groups": [groups[key] for key in sorted(groups)],
		"update": update,
		"sequences": sequences,
		"frame_count_mismatches": [
			{key: entry[key] for key in _MISMATCH_KEYS}
			for entry in sequences
			if entry["frames_match"] is False
		],
		"gt_source_counts": dict(Counter(str(entry["gt_source"]) for entry in effective)),
		"superseded": [
			{"sensor": entry["sensor"], "sequence": entry["sequence"]}
			for entry in sequences
			if not entry["is_effective"]
		],
		"origin_counts": dict(
			Counter(
				str(entry["origin"])
				for entry in effective
				if entry["split"] in ORIGIN_SPLITS
			)
		),
		"origin_fuzzy_matches": fuzzy,
		"broken": sorted(row["remote_path"] for row in videos if row.get("broken")),
		"cross_sensor_scenes": cross_sensor,
		"scene_groups": scene_groups,
		"extra_files": [
			{"remote_path": row["remote_path"], "archive_bytes": row.get("archive_bytes")}
			for row in rows
			if row.get("kind") == "file" or (row.get("kind") is None and not row.get("is_zip"))
		],
	}


# --------------------------------------------------------------------------- CSV I/O


def _convert(column: str, value: str):
	if value is None or value == "":
		return None
	if column in _BOOL_COLUMNS:
		return value.strip().casefold() in {"true", "1", "yes"}
	if column in _STRING_COLUMNS:
		return value
	try:
		number = float(value)
	except ValueError:
		return value
	if column in _INT_COLUMNS and math.isfinite(number):
		return int(number)
	return number


def read_rows_csv(path: str | Path) -> list[dict]:
	"""Read listing/inventory CSV rows back with typed values (empty -> None)."""
	path = Path(path)
	if not path.is_file():
		return []
	with path.open(encoding="utf-8", newline="") as file:
		return [
			{column: _convert(column, value) for column, value in row.items()}
			for row in csv.DictReader(file)
		]


def write_rows_csv(path: str | Path, rows: list[dict], columns: list[str]) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
		writer.writeheader()
		writer.writerows(
			{key: value for key, value in row.items() if value is not None} for row in rows
		)


def _ensure_inventory_header(path: Path) -> None:
	"""Rewrite an inventory.csv written with older columns so new rows line up."""
	if not path.is_file() or path.stat().st_size == 0:
		return
	with path.open(encoding="utf-8", newline="") as file:
		header = next(csv.reader(file), [])
	if header != INVENTORY_COLUMNS:
		write_rows_csv(path, read_rows_csv(path), INVENTORY_COLUMNS)


def latest_by_path(rows: list[dict]) -> dict[str, dict]:
	"""Last row per ``remote_path`` (a retried video appends a newer row)."""
	return {row["remote_path"]: row for row in rows}


def merge_inventory(listing_rows: list[dict], inventory_rows: list[dict]) -> list[dict]:
	"""Listing rows updated with the latest inspection result for each video.

	Empty inspection values never overwrite listing values.
	"""
	inspected = latest_by_path(inventory_rows)
	merged = []
	for row in listing_rows:
		update = inspected.get(row["remote_path"], {})
		merged.append({**row, **{key: value for key, value in update.items() if value is not None}})
	listed = {row["remote_path"] for row in listing_rows}
	merged.extend(row for path, row in inspected.items() if path not in listed)
	return merged


# --------------------------------------------------------------------------- commands


def run_list(remote, out_dir: str | Path) -> list[dict]:
	"""Save the raw listing (listing.json), parsed rows (listing.csv) and readme files.

	Every ``readme.txt`` (small, lists each video's competition of origin) is
	copied to ``<out_dir>/readme/<same path>``.
	"""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	entries = remote.list_recursive()
	(out_dir / "listing.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
	rows = parse_listing(entries)
	write_rows_csv(out_dir / "listing.csv", rows, LISTING_COLUMNS)
	for entry in entries:
		path = PurePosixPath(entry["Path"])
		if path.name.casefold() != "readme.txt" or int(entry.get("Size", -1)) <= 0:
			continue
		try:
			data = remote.read_range(str(path), 0, int(entry["Size"]))
		except Exception as exc:  # noqa: BLE001 - a missing readme only loses origins
			print(f"Could not read {path}: {exc}")
			continue
		target = out_dir / "readme" / path
		target.parent.mkdir(parents=True, exist_ok=True)
		target.write_bytes(data)
	return rows


def load_listing(out_dir: str | Path) -> list[dict]:
	path = Path(out_dir) / "listing.json"
	if not path.is_file():
		raise FileNotFoundError(f"{path} not found; run the `list` command first")
	return parse_listing(json.loads(path.read_text(encoding="utf-8")))


def select_archives(
	rows: list[dict],
	splits=("training", "update", "validation"),
	sensors=SENSOR_NAMES,
	include_false_color: bool = False,
	false_color_only: bool = False,
	per_sensor: int | None = None,
) -> list[dict]:
	"""Video rows (zips and folders) of the chosen splits and sensors, in a stable order.

	``per_sensor`` keeps only the first N videos (by path) of each
	``(split, sensor_folder)``.
	"""
	split_set = {split.casefold() for split in splits}
	sensor_set = {sensor.casefold() for sensor in sensors}
	selected = sorted(
		(
			row
			for row in rows
			if _is_video(row)
			and row["split"].casefold() in split_set
			and row["sensor"] is not None
			and row["sensor"].casefold() in sensor_set
			and (include_false_color or false_color_only or not row["is_false_color"])
			and (row["is_false_color"] or not false_color_only)
		),
		key=lambda row: row["remote_path"],
	)
	if per_sensor is not None:
		counts: Counter = Counter()
		kept = []
		for row in selected:
			key = (row["split"], row["sensor_folder"])
			if counts[key] < per_sensor:
				counts[key] += 1
				kept.append(row)
		selected = kept
	return selected


def inspect_archive(remote, row: dict, sample_values: bool = False) -> tuple[dict, str | None]:
	"""Inspect one video (local or remote, zip or folder); return its row and raw bbox text.

	``sample_values`` decodes the first frame of HSI videos only. A remote file
	that turns out to be a dangling shortcut (404 / "shortcut" / "object not
	found" error, or an empty zip) is marked ``broken`` with no ``error``, so it
	is not retried and does not count as a failed run.
	"""
	inspection = {"error": None}
	broken = False
	decode = sample_values and not row.get("is_false_color")
	opened: list[RemoteRangeFile] = []

	def open_remote(path: str, size: int, tail: int = 0) -> RemoteRangeFile:
		handle = RemoteRangeFile(remote, path, size, prefetch_tail=tail)
		opened.append(handle)
		return handle

	try:
		local_path = row.get("local_path")
		if local_path and row["kind"] == "zip":
			with open(local_path, "rb") as file:
				inspection = inspect_zip(file, sample_values=decode)
		elif local_path:
			inspection = inspect_folder(local_path, sample_values=decode)
		elif remote is None:
			raise ValueError("no rclone remote given for a remote video")
		elif row["kind"] == "zip" and (row.get("archive_bytes") or 0) <= 0:
			# Dangling shortcuts are listed with size -1 or 0; probe once.
			broken = not remote.read_range(row["remote_path"], 0, 1)
			if not broken:
				inspection = {**_empty_inspection(), "error": "zip listed with unknown size"}
		elif row["kind"] == "zip":
			size = row["archive_bytes"]
			with open_remote(row["remote_path"], size, DEFAULT_TAIL_BYTES) as remote_file:
				inspection = inspect_zip(remote_file, sample_values=decode)
		else:
			members = row.get("_members") or {}
			folder = row["remote_path"]
			inspection = _inspect_members(
				sorted(members),
				lambda name: open_remote(f"{folder}/{name}", members[name]),
				decode,
			)
	except Exception as exc:  # noqa: BLE001 - recorded per video, the run continues
		if is_broken_link_error(exc):
			broken = True
		else:
			inspection = {**_empty_inspection(), "error": f"{type(exc).__name__}: {exc}"}
	if broken:
		inspection = {**_empty_inspection(), "n_frames": None}

	result = {key: value for key, value in row.items() if not key.startswith("_")}
	result.update(inspection)
	result["source"] = "local" if row.get("local_path") else "remote"
	result["inspected"] = True
	result["broken"] = broken
	if opened:
		result["rclone_calls"] = sum(handle.requests for handle in opened)
		result["bytes_read"] = sum(handle.bytes_fetched for handle in opened)
	result["cube_width"], result["cube_height"] = cube_size(result)
	if inspection.get("boxes"):
		result.update(bbox_stats(inspection["boxes"], result["cube_width"], result["cube_height"]))
	bbox_text = result.pop("bbox_text", None)
	result.pop("boxes", None)
	result.pop("local_path", None)
	return result, bbox_text


def _gt_path(out_dir: Path, row: dict) -> Path:
	safe = [re.sub(r"[^\w.\-]+", "_", str(part)) for part in (row["split"], row["sensor_folder"])]
	return out_dir / "gt" / safe[0] / safe[1] / f"{row['sequence']}.txt"


def run_inspect(
	remote,
	out_dir: str | Path,
	splits=("training", "update", "validation"),
	sensors=SENSOR_NAMES,
	include_false_color: bool = False,
	limit: int | None = None,
	workers: int = 8,
	sample_values: bool = False,
	progress: bool = True,
	local_root: str | Path | None = None,
	per_sensor: int | None = None,
	only_missing_gt: bool = False,
) -> list[dict]:
	"""Inspect videos in parallel, appending rows to inventory.csv.

	Videos come from ``local_root`` (no rclone at all) when given, otherwise
	from listing.json and are read remotely. Videos already in inventory.csv
	without an error are skipped (resume); ones that failed are retried.
	``per_sensor`` keeps the first N videos of each split/sensor folder and
	``limit`` caps how many videos this run inspects. ``only_missing_gt``
	keeps only HSI videos of effective sequences (update wins over training)
	that have no GT yet from either the HSI or the false-color video. Raw bbox
	files go to ``gt/<split>/<sensor_folder>/<sequence>.txt``. Returns the rows
	written.
	"""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	inventory_path = out_dir / "inventory.csv"
	_ensure_inventory_header(inventory_path)
	inventory_rows = read_rows_csv(inventory_path)
	done = {path for path, row in latest_by_path(inventory_rows).items() if not row.get("error")}
	candidates = scan_local(local_root) if local_root is not None else load_listing(out_dir)
	pending = [
		row
		for row in select_archives(
			candidates, splits, sensors, include_false_color, per_sensor=per_sensor
		)
		if row["remote_path"] not in done
	]
	if only_missing_gt:
		sequences, _ = build_sequences(merge_inventory(candidates, inventory_rows))
		missing = {
			(entry["split"], entry["sensor"], entry["sequence"].casefold())
			for entry in sequences
			if entry["is_effective"] and entry["gt_source"] is None
		}
		pending = [
			row
			for row in pending
			if not row["is_false_color"]
			and (row["split"], row["sensor"], row["sequence"].casefold()) in missing
		]
	if limit is not None:
		pending = pending[: max(0, limit)]
	if not pending:
		return []

	write_header = not inventory_path.is_file() or inventory_path.stat().st_size == 0
	lock = threading.Lock()
	written = []
	bar = None
	if progress:
		try:
			from tqdm import tqdm

			bar = tqdm(total=len(pending), unit="video")
		except ImportError:
			bar = None
	log = bar.write if bar is not None else (print if progress else None)

	with inventory_path.open("a", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=INVENTORY_COLUMNS, extrasaction="ignore")
		if write_header:
			writer.writeheader()
			file.flush()
		with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
			futures = [
				executor.submit(inspect_archive, remote, row, sample_values) for row in pending
			]
			for future in as_completed(futures):
				result, bbox_text = future.result()
				with lock:
					if bbox_text is not None:
						gt_file = _gt_path(out_dir, result)
						gt_file.parent.mkdir(parents=True, exist_ok=True)
						gt_file.write_text(bbox_text, encoding="utf-8")
					writer.writerow(result)
					file.flush()
					written.append(result)
				if bar is not None:
					bar.update(1)
				if log is not None:
					message = result["remote_path"]
					if result.get("rclone_calls") is not None:
						message += (
							f": {result['rclone_calls']} rclone calls, "
							f"{result['bytes_read'] / 1e6:.1f} MB"
						)
					if result.get("error"):
						message += f" ERROR {result['error']}"
					log(message)
	if bar is not None:
		bar.close()
	return written


def run_summary(out_dir: str | Path, local_root: str | Path | None = None) -> dict:
	"""Write summary.json and sequences.csv from listing.json plus inventory.csv.

	The per-video ``sequences`` table goes to sequences.csv only, keeping
	summary.json small. Without listing.json (local-only workflow) the summary
	uses inventory.csv alone. Origins come from readme files saved by
	``run_list`` and, if given, found under ``local_root``. Returns the full
	summary.
	"""
	out_dir = Path(out_dir)
	try:
		listing = load_listing(out_dir)
	except FileNotFoundError:
		listing = []
	rows = merge_inventory(listing, read_rows_csv(out_dir / "inventory.csv"))
	readmes = load_readmes(out_dir, local_root)
	summary = summarize(rows, readme_origins(readmes) if readmes else None)
	compact = {key: value for key, value in summary.items() if key != "sequences"}
	(out_dir / "summary.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
	write_rows_csv(out_dir / "sequences.csv", summary["sequences"], SEQUENCE_COLUMNS)
	return summary


# --------------------------------------------------------------------------- download


def sensor_folder_path(row: dict) -> str:
	"""Remote path of the sensor folder holding a video (e.g. ``training/update/HSI-VIS``)."""
	parts = PurePosixPath(row["remote_path"]).parts[:-1]
	for index in range(len(parts) - 1, -1, -1):
		if parts[index] == row["sensor_folder"]:
			return "/".join(parts[: index + 1])
	return "/".join(parts)


def download_plan(
	rows: list[dict],
	splits=("training", "update"),
	sensors=SENSOR_NAMES,
	false_color_only: bool = True,
) -> list[dict]:
	"""Sensor folders to copy, with their video count and size, from listing rows."""
	folders: dict[str, dict] = {}
	selected = select_archives(
		rows,
		splits,
		sensors,
		include_false_color=True,
		false_color_only=false_color_only,
	)
	for row in selected:
		folder = sensor_folder_path(row)
		entry = folders.setdefault(folder, {"remote_folder": folder, "videos": 0, "bytes": 0})
		entry["videos"] += 1
		entry["bytes"] += max(0, row.get("archive_bytes") or 0)
	return [folders[key] for key in sorted(folders)]
