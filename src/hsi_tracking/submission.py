"""Kaggle submission for HOT2026: read the sample, write and validate predictions.

The submission has one row per frame, ``ID,x,y,width,height``, with
``ID = "<sensor>-<sequence>_<frame>"`` (sensor vis/nir/rednir, frame from 1),
in HSI cube coordinates, in the row order of ``sample_submission.csv``.

``run_batch`` tracks every prepared validation video (see
``hsi_tracking.data.validation_prep``) and writes the submission.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import OrderedDict
from pathlib import Path

from hsi_tracking.baselines import static_track
from hsi_tracking.data.dataset import parse_bbox_text

SENSOR_PREFIXES = {"vis": "VIS", "nir": "NIR", "rednir": "RedNIR"}
INIT_TOLERANCE = 0.5


def split_row_id(row_id: str) -> tuple[str, int]:
	"""``"nir-bee3_12"`` -> (``"nir-bee3"``, 12): the frame follows the LAST ``_``."""
	video, separator, frame = str(row_id).strip().rpartition("_")
	if not separator or not video or not frame.isdigit():
		raise ValueError(f"Bad submission ID {row_id!r}")
	return video, int(frame)


def split_video_id(video_id: str) -> tuple[str, str]:
	"""``"nir-bee3"`` -> (``"NIR"``, ``"bee3"``)."""
	prefix, dash, sequence = video_id.partition("-")
	sensor = SENSOR_PREFIXES.get(prefix.casefold())
	if not dash or not sequence or sensor is None:
		raise ValueError(f"Bad video ID {video_id!r}: expected vis-/nir-/rednir-<sequence>")
	return sensor, sequence


def read_sample_ids(path: str | Path) -> list[str]:
	with Path(path).open(encoding="utf-8-sig", newline="") as file:
		return [row["ID"] for row in csv.DictReader(file)]


def read_sample_submission(path: str | Path) -> OrderedDict[str, int]:
	"""``{video_id: number of frames}`` in the sample's order."""
	counts: OrderedDict[str, int] = OrderedDict()
	for row_id in read_sample_ids(path):
		video, _ = split_row_id(row_id)
		counts[video] = counts.get(video, 0) + 1
	return counts


def _format(value: float) -> str:
	return f"{value:.2f}"


def write_submission(
	predictions: dict[str, list], sample_path: str | Path, out_path: str | Path
) -> int:
	"""Write ``out_path`` in the sample's row order; returns the number of rows.

	Each video needs at least as many boxes as the sample has frames; extra
	boxes are ignored. Raises ValueError listing the videos that are missing or
	short.
	"""
	ids = read_sample_ids(sample_path)
	counts = read_sample_submission(sample_path)
	short = [
		f"{video} ({len(predictions.get(video, []))}/{count})"
		for video, count in counts.items()
		if len(predictions.get(video, [])) < count
	]
	if short:
		raise ValueError(f"Missing or short predictions: {', '.join(short[:10])}")
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with out_path.open("w", encoding="utf-8", newline="") as file:
		writer = csv.writer(file)
		writer.writerow(["ID", "x", "y", "width", "height"])
		for row_id in ids:
			video, frame = split_row_id(row_id)
			box = predictions[video][frame - 1]
			writer.writerow([row_id, *(_format(float(value)) for value in box)])
	return len(ids)


def validate_submission(
	path: str | Path,
	sample_path: str | Path,
	init_rects: dict[str, list[float]] | None = None,
	frame_sizes: dict[str, tuple[int, int]] | None = None,
) -> list[str]:
	"""PASS/FAIL lines: IDs and order, finite numbers, w and h > 0, first frame == init box
	(within 0.5 px; needs ``init_rects``), coordinates within -W..2W / -H..2H (needs
	``frame_sizes`` = {video_id: (W, H)})."""
	checks = []

	def check(ok: bool, text: str, detail: str = "") -> None:
		suffix = f" ({detail})" if detail and not ok else ""
		checks.append(f"{'PASS' if ok else 'FAIL'}: {text}{suffix}")

	sample_ids = read_sample_ids(sample_path)
	with Path(path).open(encoding="utf-8-sig", newline="") as file:
		rows = list(csv.DictReader(file))
	ids = [row.get("ID") for row in rows]
	first_diff = next((i for i, (a, b) in enumerate(zip(ids, sample_ids, strict=False)) if a != b), None)
	check(
		ids == sample_ids,
		f"same {len(sample_ids)} IDs in the sample's order",
		f"{len(ids)} rows; first difference at row {first_diff}"
		if first_diff is not None
		else f"{len(ids)} rows",
	)

	bad_numbers, bad_sizes, out_of_range, init_mismatch = [], [], [], []
	for row in rows:
		try:
			x, y, w, h = (float(row[key]) for key in ("x", "y", "width", "height"))
		except (KeyError, TypeError, ValueError):
			bad_numbers.append(row.get("ID"))
			continue
		if not all(math.isfinite(value) for value in (x, y, w, h)):
			bad_numbers.append(row["ID"])
			continue
		if w <= 0 or h <= 0:
			bad_sizes.append(row["ID"])
		video, frame = split_row_id(row["ID"])
		if frame_sizes and video in frame_sizes:
			width, height = frame_sizes[video]
			if not (-width <= x <= 2 * width and -height <= y <= 2 * height):
				out_of_range.append(row["ID"])
		if init_rects and frame == 1 and video in init_rects:
			expected = init_rects[video]
			if any(abs(a - b) > INIT_TOLERANCE for a, b in zip((x, y, w, h), expected, strict=True)):
				init_mismatch.append(row["ID"])
	check(not bad_numbers, "all values are finite numbers", ", ".join(map(str, bad_numbers[:5])))
	check(not bad_sizes, "width and height > 0", f"{len(bad_sizes)} rows, e.g. {bad_sizes[:3]}")
	if init_rects is not None:
		check(
			not init_mismatch,
			f"first frame equals init_rect (+/- {INIT_TOLERANCE} px)",
			", ".join(init_mismatch[:5]),
		)
	if frame_sizes is not None:
		check(
			not out_of_range,
			"boxes within -W..2W and -H..2H",
			f"{len(out_of_range)} rows, e.g. {out_of_range[:3]}",
		)
	return checks


def exit_code(checks: list[str]) -> int:
	return int(any(line.startswith("FAIL") for line in checks))


# --------------------------------------------------------------------------- batch tracking


def read_boxes(path: str | Path) -> list[list[float]]:
	return [list(box) for box in parse_bbox_text(Path(path).read_text(encoding="utf-8"), source=path)]


def write_boxes(path: Path, boxes: list) -> None:
	tmp = path.with_suffix(".tmp")
	tmp.write_text(
		"".join(",".join(_format(float(value)) for value in box) + "\n" for box in boxes),
		encoding="utf-8",
	)
	tmp.replace(path)  # complete files only: resume trusts every existing .txt


def read_prepared_manifest(prepared_dir: str | Path) -> list[dict]:
	with (Path(prepared_dir) / "manifest.csv").open(encoding="utf-8", newline="") as file:
		return list(csv.DictReader(file))


def run_batch(
	prepared_dir: str | Path,
	sample_path: str | Path,
	out_dir: str | Path,
	tracker: str = "samurai",
	model: str = "base_plus",
	device: str = "auto",
	videos=None,
	limit: int | None = None,
	log=print,
	allow_partial: bool = False,
) -> dict:
	"""Track every prepared video, write predictions/<video_id>.txt and submission.csv.

	``tracker`` is ``samurai`` or ``static`` (init box on every frame: a lower
	bound and a format check). Videos with an existing prediction file are
	skipped (resume). The submission is written and validated only when every
	sample video has predictions; with ``allow_partial`` a
	``submission_partial.csv`` covering just the tracked videos is written and
	validated instead (for local checks).
	"""
	if tracker not in ("samurai", "static"):
		raise ValueError("tracker must be 'samurai' or 'static'")
	prepared_dir, out_dir = Path(prepared_dir), Path(out_dir)
	predictions_dir = out_dir / "predictions"
	predictions_dir.mkdir(parents=True, exist_ok=True)
	manifest = read_prepared_manifest(prepared_dir)
	names = {name.casefold() for name in videos} if videos else None
	selected = [row for row in manifest if names is None or row["video_id"].casefold() in names]
	if limit is not None:
		selected = selected[:limit]

	predictor = None
	timings = []
	for row in selected:
		video_id = row["video_id"]
		target = predictions_dir / f"{video_id}.txt"
		if target.is_file():
			continue
		frames_dir = prepared_dir / row["sensor"] / row["sequence"]
		init_box = read_boxes(frames_dir / "init_rect.txt")[0]
		n_frames = int(row["n_frames"])
		started = time.perf_counter()
		if tracker == "static":
			boxes = static_track(n_frames, init_box)
		else:
			from hsi_tracking.baselines import build_samurai, track_video

			predictor = predictor or build_samurai(model, device)
			boxes = track_video(frames_dir, init_box, predictor=predictor)
		seconds = time.perf_counter() - started
		write_boxes(target, boxes)
		fps = n_frames / seconds if seconds > 0 else None
		timings.append({"video_id": video_id, "frames": n_frames, "seconds": seconds, "fps": fps})
		log(f"{video_id}: {n_frames} frames, {seconds:.1f} s" + (f", {fps:.1f} FPS" if fps else ""))

	(out_dir / "timings.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
	sample = read_sample_submission(sample_path)
	predictions = {
		video: read_boxes(predictions_dir / f"{video}.txt")
		for video in sample
		if (predictions_dir / f"{video}.txt").is_file()
	}
	result = {"tracked": len(timings), "with_predictions": len(predictions), "checks": []}
	missing = [video for video in sample if video not in predictions]
	if missing and not allow_partial:
		result["checks"] = [f"FAIL: predictions for every sample video ({len(missing)} missing)"]
		return result
	submission = out_dir / "submission.csv"
	if missing:
		if not predictions:
			result["checks"] = ["FAIL: no predictions at all"]
			return result
		partial_sample = out_dir / "sample_partial.csv"
		keep = set(predictions)
		with Path(sample_path).open(encoding="utf-8-sig") as source:
			lines = source.read().splitlines()
		partial_sample.write_text(
			"\n".join([lines[0], *(line for line in lines[1:] if split_row_id(line.split(",")[0])[0] in keep)])
			+ "\n",
			encoding="utf-8",
		)
		sample_path = partial_sample
		submission = out_dir / "submission_partial.csv"
		log(f"Partial submission: {len(keep)} of {len(sample)} videos")
	write_submission(predictions, sample_path, submission)
	init_rects = {
		row["video_id"]: read_boxes(prepared_dir / row["sensor"] / row["sequence"] / "init_rect.txt")[0]
		for row in manifest
	}
	sizes = {row["video_id"]: (int(row["width"]), int(row["height"])) for row in manifest}
	result["checks"] = validate_submission(submission, sample_path, init_rects, sizes)
	result["submission"] = submission
	return result
