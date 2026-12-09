"""Ground truth from the challenge CSV (``data/2026training.csv``) versus the Drive inventory.

The CSV has one row per frame: ``ID,x,y,width,height`` with
``ID = "<sensor>-<sequence>_<index>"`` (e.g. ``nir-paper_crane_12``,
``rednir-ball&mirror10_7``). The index is a running counter per sensor, not a
per-video frame number: a video's rows are its frames in index order, and the
counter may jump between rows of one video.

``run_gt_csv``:

1. matches every CSV video to an inventory sequence (sensor from the ID prefix;
   without a prefix, by name and by row count == archive frames);
2. compares CSV boxes with the Drive GT files (training and update versions);
3. restores full GT for sequences that only have ``init_rect`` on Drive when the
   CSV video is unambiguous, has no numbering gap and as many rows as the
   archive has frames (written as a normal raw GT file, ``gt_source=csv``);
4. flags annotation anomalies (box area x3 or center jump > 2 sqrt(w*h) versus
   the previous valid frame) for every sequence with GT;
5. writes ``gt_csv_report.md`` with CHECKS.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hsi_tracking.data.dataset import read_bbox_file
from hsi_tracking.data.inventory import (
	SEQUENCE_COLUMNS,
	bbox_stats,
	latest_by_path,
	load_listing,
	read_rows_csv,
	write_rows_csv,
)
from hsi_tracking.eda import gt_file_path, markdown_table, valid_mask

SENSOR_PREFIXES = {"vis": "VIS", "nir": "NIR", "rednir": "RedNIR"}
GT_SPLITS = ("training", "update")
ANOMALY_AREA_RATIO = 3.0
ANOMALY_SHIFT = 2.0
RESTORED_FILE = "gt_csv_restored.json"
REPORT_FILE = "gt_csv_report.md"
GAP_REFERENCE = 73_386  # gaps reported by the annotation EDA (scripts/eda_annotations)


def normalize_name(name: str) -> str:
	return str(name).replace("&amp;", "&").strip().casefold()


# --------------------------------------------------------------------------- CSV


@dataclass
class CsvVideo:
	"""One video of the CSV: boxes in index order and its numbering."""

	csv_id: str
	name: str
	sensor: str | None
	indices: np.ndarray
	boxes: np.ndarray
	matched_sensor: str | None = None
	match_note: str = ""

	@property
	def n_rows(self) -> int:
		return len(self.indices)

	@property
	def missing_indices(self) -> int:
		"""Indices skipped inside the video's range (max - min + 1 - rows)."""
		if not self.n_rows:
			return 0
		return int(self.indices.max() - self.indices.min() + 1 - self.n_rows)

	@property
	def n_gaps(self) -> int:
		"""Places where the index jumps by more than 1."""
		return int((np.diff(self.indices) > 1).sum()) if self.n_rows > 1 else 0


def split_id(row_id: str) -> tuple[str, str | None, str, int]:
	"""``"nir-paper_crane_12"`` -> (``"nir-paper_crane"``, ``"NIR"``, ``"paper_crane"``, 12).

	The index follows the LAST ``_`` (names may contain ``_`` and ``&``). The
	sensor is the prefix before the first ``-`` when it is vis/nir/rednir;
	otherwise the sensor is None and the whole part is the name.
	"""
	video, separator, index = str(row_id).strip().rpartition("_")
	if not separator or not video or not index.isdigit():
		raise ValueError(f"Bad CSV ID {row_id!r}: expected '<video>_<frame index>'")
	prefix, dash, rest = video.partition("-")
	sensor = SENSOR_PREFIXES.get(prefix.casefold()) if dash and rest else None
	name = rest if sensor else video
	return video, sensor, name, int(index)


def parse_csv(path: str | Path) -> list[CsvVideo]:
	"""Group the CSV rows by video; rows sorted by their index."""
	rows: dict[str, list] = defaultdict(list)
	meta: dict[str, tuple] = {}
	with Path(path).open(encoding="utf-8-sig", newline="") as file:
		for row in csv.DictReader(file):
			video, sensor, name, index = split_id(row["ID"])
			box = [float(row[key]) for key in ("x", "y", "width", "height")]
			rows[video].append((index, box))
			meta[video] = (sensor, name)
	videos = []
	for video, items in rows.items():
		items.sort(key=lambda item: item[0])
		sensor, name = meta[video]
		videos.append(
			CsvVideo(
				csv_id=video,
				name=name,
				sensor=sensor,
				indices=np.array([item[0] for item in items], dtype=np.int64),
				boxes=np.array([item[1] for item in items], dtype=np.float64).reshape(-1, 4),
			)
		)
	return sorted(videos, key=lambda video: video.csv_id)


# --------------------------------------------------------------------------- inventory side


def archive_frames(entry: dict) -> int | None:
	value = entry.get("n_frames_hsi") or entry.get("n_frames_false_color")
	return int(value) if value else None


def match_videos(videos: list[CsvVideo], sequences: list[dict]) -> None:
	"""Set ``matched_sensor`` (or a ``match_note``) for every CSV video, in place.

	With a sensor prefix, the name must exist for that sensor. Without one, a
	name found for a single sensor matches it; a name found for several sensors
	matches the one whose archive frame count equals the CSV row count, else it
	is ambiguous.
	"""
	by_name: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
	for entry in sequences:
		if entry.get("split") in GT_SPLITS and entry.get("sensor"):
			by_name[normalize_name(entry["sequence"])][entry["sensor"]].append(entry)
	for video in videos:
		sensors = by_name.get(normalize_name(video.name), {})
		if video.sensor is not None:
			if video.sensor in sensors:
				video.matched_sensor = video.sensor
			else:
				video.match_note = f"no {video.sensor} sequence named {video.name}"
			continue
		if not sensors:
			video.match_note = "name not in inventory"
		elif len(sensors) == 1:
			video.matched_sensor = next(iter(sensors))
		else:
			fitting = [
				sensor
				for sensor, entries in sensors.items()
				if any(archive_frames(entry) == video.n_rows for entry in entries)
			]
			if len(fitting) == 1:
				video.matched_sensor = fitting[0]
			else:
				video.match_note = f"ambiguous: {', '.join(sorted(sensors))}"


def _source_rows(inventory_dir: Path) -> tuple[dict, dict]:
	"""Inspected inventory rows and listed rows by (split, sensor, name, side)."""

	def index(rows) -> dict:
		result = {}
		for row in rows:
			if row.get("sequence") and row.get("sensor"):
				side = "false_color" if row.get("is_false_color") else "hsi"
				key = (row["split"], row["sensor"], normalize_name(row["sequence"]), side)
				result[key] = row
		return result

	inspected = index(latest_by_path(read_rows_csv(inventory_dir / "inventory.csv")).values())
	try:
		listed = index(row for row in load_listing(inventory_dir) if row.get("kind") != "file")
	except FileNotFoundError:
		listed = {}
	return inspected, listed


def hsi_gt_path(gt_root: Path, entry: dict, inspected: dict, listed: dict) -> Path:
	"""Where a CSV-restored GT is written: the HSI sensor folder of the sequence."""
	key = (entry["split"], entry["sensor"], normalize_name(entry["sequence"]), "hsi")
	row = listed.get(key) or inspected.get(key)
	folder = row["sensor_folder"] if row else f"HSI-{entry['sensor']}"
	return gt_file_path(gt_root, {"split": entry["split"], "sensor_folder": folder, **entry})


def frame_size(entry: dict, inspected: dict) -> tuple[int | None, int | None]:
	"""Cube size of a sequence: false-color frame size, else the HSI cube size."""
	key = (entry["split"], entry["sensor"], normalize_name(entry["sequence"]))
	false_color = inspected.get((*key, "false_color"))
	if false_color and false_color.get("frame_width"):
		return int(false_color["frame_width"]), int(false_color["frame_height"])
	hsi = inspected.get((*key, "hsi"))
	if hsi and hsi.get("cube_width"):
		return int(hsi["cube_width"]), int(hsi["cube_height"])
	return None, None


def sequence_gt_path(gt_root: Path, entry: dict, inspected: dict, listed: dict) -> Path | None:
	"""Raw GT file of a sequence with ``has_groundtruth`` (by its ``gt_source``)."""
	if not entry.get("has_groundtruth"):
		return None
	source = entry.get("gt_source")
	if source == "csv":
		return hsi_gt_path(gt_root, entry, inspected, listed)
	side = source or "hsi"
	key = (entry["split"], entry["sensor"], normalize_name(entry["sequence"]), side)
	row = inspected.get(key)
	return gt_file_path(gt_root, row) if row else None


def read_boxes(path: Path | None) -> np.ndarray | None:
	if path is None or not path.is_file():
		return None
	return np.asarray(read_bbox_file(path), dtype=np.float64).reshape(-1, 4)


# --------------------------------------------------------------------------- anomalies


def anomaly_mask(
	boxes: np.ndarray, area_ratio: float = ANOMALY_AREA_RATIO, max_shift: float = ANOMALY_SHIFT
) -> np.ndarray:
	"""Frames whose box jumps versus the previous valid frame.

	A valid frame is anomalous when its area is more than ``area_ratio`` times
	larger or smaller than the previous valid box, or its center moved more than
	``max_shift * sqrt(w * h)`` of the previous box. Invalid frames are never
	anomalous (they are handled as invalid).
	"""
	boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
	mask = np.zeros(len(boxes), dtype=bool)
	valid = np.flatnonzero(valid_mask(boxes))
	if len(valid) < 2:
		return mask
	previous, current = boxes[valid[:-1]], boxes[valid[1:]]
	previous_area = previous[:, 2] * previous[:, 3]
	ratio = current[:, 2] * current[:, 3] / previous_area
	shift = np.hypot(
		*(current[:, :2] + current[:, 2:] / 2 - previous[:, :2] - previous[:, 2:] / 2).T
	)
	jump = (ratio > area_ratio) | (ratio < 1 / area_ratio) | (shift > max_shift * np.sqrt(previous_area))
	mask[valid[1:]] = jump
	return mask


# --------------------------------------------------------------------------- run


def _sequences_columns(rows: list[dict], path: Path) -> list[str]:
	with path.open(encoding="utf-8", newline="") as file:
		header = next(csv.reader(file), [])
	columns = list(header)
	columns += [column for column in SEQUENCE_COLUMNS if column not in columns]
	if "n_anomalous" not in columns:
		columns.append("n_anomalous")
	return columns


def apply_csv_gt(inventory_dir: str | Path, gt_dir: str | Path | None = None) -> dict:
	"""(Re)apply restored CSV GT and anomaly counts to sequences.csv.

	Restored sequences (listed in gt_csv_restored.json) get
	``has_groundtruth=True``, ``gt_source=csv`` and bbox statistics recomputed
	with ``inventory.bbox_stats``. Every sequence with a readable GT file gets
	``n_anomalous``. Call again after ``inventory_hot2026.py summary``, which
	rewrites sequences.csv.
	"""
	inventory_dir = Path(inventory_dir)
	gt_root = Path(gt_dir) if gt_dir is not None else inventory_dir / "gt"
	path = inventory_dir / "sequences.csv"
	sequences = read_rows_csv(path)
	restored_path = inventory_dir / RESTORED_FILE
	restored = (
		{
			(item["split"], item["sensor"], normalize_name(item["sequence"]))
			for item in json.loads(restored_path.read_text(encoding="utf-8"))
		}
		if restored_path.is_file()
		else set()
	)
	inspected, listed = _source_rows(inventory_dir)
	anomalies = {}
	for entry in sequences:
		key = (entry.get("split"), entry.get("sensor"), normalize_name(entry.get("sequence", "")))
		if key in restored:
			boxes = read_boxes(hsi_gt_path(gt_root, entry, inspected, listed))
			if boxes is None:
				continue
			width, height = frame_size(entry, inspected)
			entry.update(bbox_stats(boxes, width, height))
			entry.update({"has_groundtruth": True, "gt_source": "csv"})
		boxes = read_boxes(sequence_gt_path(gt_root, entry, inspected, listed))
		if boxes is not None and entry.get("has_groundtruth"):
			mask = anomaly_mask(boxes)
			entry["n_anomalous"] = int(mask.sum())
			anomalies[key] = mask
	write_rows_csv(path, sequences, _sequences_columns(sequences, path))
	return {"sequences": sequences, "anomalies": anomalies, "restored": restored}


def run_gt_csv(
	csv_path: str | Path, inventory_dir: str | Path, gt_dir: str | Path | None = None
) -> dict:
	"""Match, compare, restore and report; returns the report data and CHECKS."""
	inventory_dir = Path(inventory_dir)
	gt_root = Path(gt_dir) if gt_dir is not None else inventory_dir / "gt"
	videos = parse_csv(csv_path)
	sequences = read_rows_csv(inventory_dir / "sequences.csv")
	match_videos(videos, sequences)
	inspected, listed = _source_rows(inventory_dir)
	by_key = {
		(entry["split"], entry["sensor"], normalize_name(entry["sequence"])): entry
		for entry in sequences
		if entry.get("split") in GT_SPLITS
	}
	csv_by_sensor_name = {
		(video.matched_sensor, normalize_name(video.name)): video
		for video in videos
		if video.matched_sensor
	}

	comparisons = []
	for (split, sensor, name), entry in sorted(by_key.items()):
		video = csv_by_sensor_name.get((sensor, name))
		if video is None or not entry.get("has_groundtruth") or entry.get("gt_source") == "csv":
			continue
		drive = read_boxes(sequence_gt_path(gt_root, entry, inspected, listed))
		if drive is None:
			continue
		same_length = len(drive) == video.n_rows
		max_diff = (
			float(np.max(np.abs(np.nan_to_num(drive) - np.nan_to_num(video.boxes))))
			if same_length
			else None
		)
		comparisons.append(
			{
				"split": split,
				"sensor": sensor,
				"sequence": entry["sequence"],
				"drive_rows": len(drive),
				"csv_rows": video.n_rows,
				"max_abs_diff": max_diff,
			}
		)

	restored, not_restored = [], []
	for (split, sensor, name), entry in sorted(by_key.items()):
		if entry.get("has_groundtruth") and entry.get("gt_source") != "csv":
			continue
		if not entry.get("is_effective", True):
			continue
		video = csv_by_sensor_name.get((sensor, name))
		frames = archive_frames(entry)
		label = {"split": split, "sensor": sensor, "sequence": entry["sequence"]}
		if video is None:
			reason = "no unambiguous CSV video"
		elif video.n_gaps:
			reason = f"numbering gap ({video.missing_indices} missing indices)"
		elif frames is None:
			reason = "archive frame count unknown"
		elif video.n_rows != frames:
			reason = f"{video.n_rows} CSV rows != {frames} archive frames"
		else:
			target = hsi_gt_path(gt_root, entry, inspected, listed)
			target.parent.mkdir(parents=True, exist_ok=True)
			target.write_text(
				"".join("\t".join(f"{value:g}" for value in box) + "\n" for box in video.boxes),
				encoding="utf-8",
			)
			restored.append({**label, "frames": frames, "path": str(target.relative_to(inventory_dir))})
			continue
		not_restored.append({**label, "reason": reason})
	(inventory_dir / RESTORED_FILE).write_text(json.dumps(restored, indent=1), encoding="utf-8")

	applied = apply_csv_gt(inventory_dir, gt_dir)
	numbering = [
		{
			"csv_video": video.csv_id,
			"sensor": video.matched_sensor or "",
			"rows": video.n_rows,
			"min_index": int(video.indices.min()),
			"max_index": int(video.indices.max()),
			"gaps": video.n_gaps,
			"missing_indices": video.missing_indices,
			"rows_eq_archive": _rows_vs_archive(video, by_key, "rows"),
			"max_index_eq_archive": _rows_vs_archive(video, by_key, "max"),
		}
		for video in videos
	]
	anomaly_rows = sorted(
		(
			{
				"split": entry["split"],
				"sensor": entry["sensor"],
				"sequence": entry["sequence"],
				"n_anomalous": entry.get("n_anomalous"),
				"n_gt": entry.get("n_gt"),
			}
			for entry in applied["sequences"]
			if entry.get("n_anomalous")
		),
		key=lambda row: (-row["n_anomalous"], row["sequence"]),
	)
	result = {
		"videos": videos,
		"unmatched_csv": [v for v in videos if not v.matched_sensor],
		"missing_in_csv": [
			{"split": key[0], "sensor": key[1], "sequence": entry["sequence"]}
			for key, entry in sorted(by_key.items())
			if entry.get("is_effective") and (key[1], key[2]) not in csv_by_sensor_name
		],
		"comparisons": comparisons,
		"restored": restored,
		"not_restored": not_restored,
		"numbering": numbering,
		"anomalies": anomaly_rows,
	}
	result["checks"] = gt_csv_checks(result)
	(inventory_dir / REPORT_FILE).write_text(gt_csv_report(result), encoding="utf-8")
	return result


def _rows_vs_archive(video: CsvVideo, by_key: dict, mode: str) -> bool | None:
	if not video.matched_sensor:
		return None
	counts = {
		archive_frames(entry)
		for (split, sensor, name), entry in by_key.items()
		if sensor == video.matched_sensor and name == normalize_name(video.name)
	} - {None}
	if not counts:
		return None
	value = video.n_rows if mode == "rows" else int(video.indices.max())
	return value in counts


def gt_csv_checks(result: dict) -> list[str]:
	checks = []

	def check(ok: bool, text: str, detail: str = "") -> None:
		suffix = f" ({detail})" if detail and not ok else ""
		checks.append(f"{'PASS' if ok else 'FAIL'}: {text}{suffix}")

	unmatched = result["unmatched_csv"]
	check(
		not unmatched,
		"every CSV video matches one inventory sequence",
		"; ".join(f"{v.csv_id}: {v.match_note}" for v in unmatched[:10]),
	)
	missing = result["missing_in_csv"]
	check(
		not missing,
		"every effective training/update sequence has CSV GT",
		", ".join(f"{m['sensor']}/{m['sequence']}" for m in missing[:10]),
	)
	for split in GT_SPLITS:
		rows = [row for row in result["comparisons"] if row["split"] == split]
		differing = [row for row in rows if row["max_abs_diff"] != 0]
		check(
			not differing,
			f"{split} versions: CSV GT identical to Drive GT ({len(rows) - len(differing)}/{len(rows)})",
			", ".join(f"{r['sensor']}/{r['sequence']}" for r in differing[:10]),
		)
	check(
		bool(result["restored"]) or not result["not_restored"],
		f"full GT restored from CSV for {len(result['restored'])} init-only sequences",
		f"{len(result['not_restored'])} not restorable",
	)
	return checks


def gt_csv_report(result: dict) -> str:
	numbering = result["numbering"]
	total_missing = sum(row["missing_indices"] for row in numbering)
	identical = sum(1 for row in result["comparisons"] if row["max_abs_diff"] == 0)
	rows_equal = sum(1 for row in numbering if row["rows_eq_archive"])
	max_equal = sum(1 for row in numbering if row["max_index_eq_archive"])
	unmatched = [
		{"csv_video": v.csv_id, "rows": v.n_rows, "note": v.match_note}
		for v in result["unmatched_csv"]
	]
	jumps = [row for row in numbering if row["gaps"]]
	lines = [
		"# GT from 2026training.csv vs the Drive inventory",
		"",
		"Generated by `scripts/data_inventory/inventory_hot2026.py gt-csv`.",
		"",
		"## CHECKS",
		"",
		*[f"- {line}" for line in result["checks"]],
		"",
		(
			"Differences in update versions are expected (update fixes the GT); differences "
			"in training versions are worth a look."
		),
		"",
		f"## Matching ({len(result['videos'])} CSV videos)",
		"",
		"CSV videos without a match:",
		"",
		markdown_table(unmatched),
		"Effective training/update sequences without CSV GT:",
		"",
		markdown_table(result["missing_in_csv"]),
		"## CSV GT vs Drive GT",
		"",
		markdown_table([row for row in result["comparisons"] if row["max_abs_diff"] != 0]),
		f"{identical} of {len(result['comparisons'])} compared sequences are identical.",
		"",
		"## Frame numbering",
		"",
		(
			"The index after the last `_` is a running counter per sensor, not a per-video "
			"frame number; rows of a video are its frames in index order. "
			f"Missing indices inside the videos' ranges: **{total_missing}** "
			f"(the annotation EDA reports {GAP_REFERENCE:,} gaps). They come from "
			f"{len(jumps)} videos whose counter jumps (videos sharing a name or an "
			"interleaved counter), not from missing frames: elsewhere the row count "
			"equals the archive frame count."
		),
		"",
		markdown_table(jumps),
		(
			f"Rows == archive frames: {rows_equal}; max index == archive frames: "
			f"{max_equal}; of {len(numbering)} CSV videos."
		),
		"",
		"## GT restored from the CSV",
		"",
		markdown_table(result["restored"]),
		"Not restored:",
		"",
		markdown_table(result["not_restored"]),
		"## Annotation anomalies (top 20)",
		"",
		(
			f"A frame is anomalous when the box area changes more than {ANOMALY_AREA_RATIO:g}x "
			f"or the center moves more than {ANOMALY_SHIFT:g} sqrt(w*h) versus the previous "
			"valid frame. Such frames never start a train window in the subset."
		),
		"",
		markdown_table(result["anomalies"][:20]),
	]
	return "\n".join(lines)
