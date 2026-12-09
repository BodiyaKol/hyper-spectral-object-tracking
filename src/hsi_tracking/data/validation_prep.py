"""Prepare the HOT2026 validation videos as numbered JPG frames for RGB trackers.

For every video of ``sample_submission.csv``:

- if Drive has a false-color (FC) copy with at least as many frames as the
  sample, its first n JPGs are copied byte for byte;
- otherwise the first n HSI mosaics are read, converted with X2Cube and
  rendered with ``hsi_tracking.false_color.render_false_color`` (JPG q95).

Frames are written as ``00000001.jpg``, ``00000002.jpg``, ... (the layout
SAMURAI reads) to ``OUT/<sensor>/<sequence>/`` with ``init_rect.txt``;
``prep.json`` is written last and marks a finished video (resume).
``render_all`` also renders FC-backed videos from HSI into
``OUT/_rendered/<sensor>/<sequence>/`` for comparison.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from hsi_tracking.data.inventory import list_frame_members, parse_listing
from hsi_tracking.data.remote_drive import DEFAULT_TAIL_BYTES, RemoteRangeFile
from hsi_tracking.data.subset import read_member
from hsi_tracking.data.x2cube import get_sensor_spec, mosaic_to_cube
from hsi_tracking.false_color import render_false_color
from hsi_tracking.submission import read_sample_submission, split_video_id

INIT_FILE = "init_rect.txt"
DONE_FILE = "prep.json"
RENDERED_DIR = "_rendered"
JPEG_QUALITY = 95
SOURCE_SPLITS = ("validation", "ranking")
MANIFEST_COLUMNS = ["video_id", "sensor", "sequence", "source", "n_frames", "width", "height"]


@dataclass
class Source:
	"""One video on Drive (a zip or a folder of frames) and how to read its members."""

	remote: object
	row: dict
	frames: list[str]
	init_member: str | None
	_infos: dict | None = None

	def read(self, member: str) -> bytes:
		if self.row["kind"] == "zip":
			data, _ = read_member(
				self.remote, self.row["remote_path"], self.row["archive_bytes"], self._infos[member]
			)
			return data
		size = self.row["_members"][member]
		return self.remote.read_range(f"{self.row['remote_path']}/{member}", 0, size)

	def head(self, member: str, count: int) -> bytes:
		"""First bytes of a member (whole member for zips)."""
		if self.row["kind"] == "zip":
			return self.read(member)
		return self.remote.read_range(f"{self.row['remote_path']}/{member}", 0, count)


def open_source(remote, row: dict) -> Source:
	if row["kind"] == "zip":
		path, size = row["remote_path"], row["archive_bytes"]
		with (
			RemoteRangeFile(remote, path, size, prefetch_tail=DEFAULT_TAIL_BYTES) as file,
			zipfile.ZipFile(file) as archive,
		):
			infos = {info.filename: info for info in archive.infolist() if not info.is_dir()}
		names = list(infos)
	else:
		infos, names = None, list(row["_members"])
	prefix, frames = list_frame_members(names)
	inits = [name for name in names if PurePosixPath(name).name.casefold() == INIT_FILE]
	init = f"{prefix}{INIT_FILE}" if f"{prefix}{INIT_FILE}" in inits else (inits[0] if inits else None)
	return Source(remote, row, frames, init, infos)


def find_sources(entries: list[dict], video_ids) -> dict[str, dict[str, dict]]:
	"""``{video_id: {"hsi": row, "fc": row}}`` from Drive listing entries (validation first)."""
	rows = [
		row
		for row in parse_listing(entries)
		if row["kind"] in ("zip", "folder") and row["split"] in SOURCE_SPLITS and row["sensor"]
	]
	rows.sort(key=lambda row: SOURCE_SPLITS.index(row["split"]))
	index: dict[tuple, dict] = {}
	for row in rows:
		side = "fc" if row["is_false_color"] else "hsi"
		index.setdefault((row["sensor"], row["sequence"].casefold(), side), row)
	sources = {}
	for video_id in video_ids:
		sensor, sequence = split_video_id(video_id)
		sources[video_id] = {
			side: index.get((sensor, sequence.casefold(), side)) for side in ("hsi", "fc")
		}
	return sources


def png_size(header: bytes) -> tuple[int, int] | None:
	if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
		return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
	return None


def cube_size(source: Source, sensor: str) -> tuple[int, int] | None:
	"""HSI cube size from the first mosaic's PNG header (mosaic size // block size)."""
	if not source.frames:
		return None
	size = png_size(source.head(source.frames[0], 33))
	if size is None:
		return None
	block = get_sensor_spec(sensor).block_size
	return size[0] // block, size[1] // block


def frame_name(index: int) -> str:
	return f"{index + 1:08d}.jpg"


def render_frames(
	source: Source, sensor: str, n_frames: int, target: Path, frame_workers: int = 4
) -> tuple[int, int]:
	"""Render the first ``n_frames`` HSI mosaics to JPGs; one color scale from frame 0."""

	def cube(index: int) -> np.ndarray:
		with Image.open(io.BytesIO(source.read(source.frames[index]))) as image:
			mosaic = np.asarray(image)
		if mosaic.ndim == 3 and mosaic.shape[2] == 1:
			mosaic = mosaic[..., 0]
		return mosaic_to_cube(mosaic, sensor)

	image, scale = render_false_color(cube(0), sensor)
	Image.fromarray(image).save(target / frame_name(0), quality=JPEG_QUALITY)

	def render(index: int) -> None:
		rendered, _ = render_false_color(cube(index), sensor, scale)
		Image.fromarray(rendered).save(target / frame_name(index), quality=JPEG_QUALITY)

	with ThreadPoolExecutor(max_workers=max(1, frame_workers)) as executor:
		list(executor.map(render, range(1, n_frames)))
	return image.shape[1], image.shape[0]


def copy_frames(source: Source, n_frames: int, target: Path, frame_workers: int = 4) -> tuple[int, int]:
	"""Copy the first ``n_frames`` JPGs byte for byte (renamed to 00000001.jpg, ...)."""

	def copy(index: int) -> None:
		(target / frame_name(index)).write_bytes(source.read(source.frames[index]))

	with ThreadPoolExecutor(max_workers=max(1, frame_workers)) as executor:
		list(executor.map(copy, range(n_frames)))
	with Image.open(target / frame_name(0)) as image:
		return image.size


def is_done(target: Path, n_frames: int) -> dict | None:
	try:
		meta = json.loads((target / DONE_FILE).read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return None
	if meta.get("n_frames") != n_frames or not (target / INIT_FILE).is_file():
		return None
	if not (target / frame_name(n_frames - 1)).is_file():
		return None
	return meta


def _prepare_one(
	video_id: str,
	sensor: str,
	sequence: str,
	n_frames: int,
	source: Source,
	render: bool,
	init_text: str,
	target: Path,
	cube: tuple[int, int] | None,
	frame_workers: int,
) -> dict:
	done = is_done(target, n_frames)
	if done is not None:
		return {**done, "status": "skipped"}
	target.mkdir(parents=True, exist_ok=True)
	(target / DONE_FILE).unlink(missing_ok=True)
	if render:
		width, height = render_frames(source, sensor, n_frames, target, frame_workers)
	else:
		width, height = copy_frames(source, n_frames, target, frame_workers)
	(target / INIT_FILE).write_text(init_text, encoding="utf-8")
	meta = {
		"video_id": video_id,
		"sensor": sensor,
		"sequence": sequence,
		"source": "rendered" if render else "fc",
		"n_frames": n_frames,
		"width": width,
		"height": height,
		"cube_width": cube[0] if cube else None,
		"cube_height": cube[1] if cube else None,
		"source_path": source.row["remote_path"],
	}
	(target / DONE_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
	return {**meta, "status": "prepared"}


def prepare_video(
	remote,
	video_id: str,
	n_frames: int,
	rows: dict[str, dict],
	out_dir: Path,
	render_all: bool = False,
	frame_workers: int = 4,
) -> dict:
	"""Prepare one sample video; returns its prep.json data plus ``status``."""
	sensor, sequence = split_video_id(video_id)
	hsi = open_source(remote, rows["hsi"]) if rows.get("hsi") else None
	fc = open_source(remote, rows["fc"]) if rows.get("fc") else None
	use_fc = fc is not None and len(fc.frames) >= n_frames
	if not use_fc and (hsi is None or len(hsi.frames) < n_frames):
		have = len(hsi.frames) if hsi else 0
		raise ValueError(f"{video_id}: no FC with {n_frames} frames and only {have} HSI frames")
	init_source = next((s for s in (fc, hsi) if s is not None and s.init_member), None)
	if init_source is None:
		raise ValueError(f"{video_id}: no {INIT_FILE} on Drive")
	init_text = init_source.read(init_source.init_member).decode("utf-8-sig")
	cube = cube_size(hsi, sensor) if hsi is not None else None

	result = _prepare_one(
		video_id, sensor, sequence, n_frames, fc if use_fc else hsi, not use_fc,
		init_text, out_dir / sensor / sequence, cube, frame_workers,
	)
	if render_all and use_fc and hsi is not None and len(hsi.frames) >= n_frames:
		_prepare_one(
			video_id, sensor, sequence, n_frames, hsi, True,
			init_text, out_dir / RENDERED_DIR / sensor / sequence, cube, frame_workers,
		)
	return result


def write_manifest(out_dir: Path, video_ids) -> list[dict]:
	"""manifest.csv of the finished videos (prep.json present), in sample order."""
	rows = []
	for video_id in video_ids:
		sensor, sequence = split_video_id(video_id)
		path = out_dir / sensor / sequence / DONE_FILE
		if path.is_file():
			rows.append(json.loads(path.read_text(encoding="utf-8")))
	with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
		writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
		writer.writeheader()
		writer.writerows(rows)
	return rows


def prepare_checks(rows: list[dict], sample: dict[str, int], out_dir: Path) -> list[str]:
	checks = []

	def check(ok: bool, text: str, detail: str = "") -> None:
		suffix = f" ({detail})" if detail and not ok else ""
		checks.append(f"{'PASS' if ok else 'FAIL'}: {text}{suffix}")

	by_id = {row["video_id"]: row for row in rows}
	missing = [video for video in sample if video not in by_id]
	check(not missing, f"all {len(sample)} sample videos prepared", ", ".join(missing[:10]))
	wrong_count = [
		f"{video}: {by_id[video]['n_frames']}/{count}"
		for video, count in sample.items()
		if video in by_id and by_id[video]["n_frames"] != count
	]
	check(not wrong_count, "frame counts equal the sample", ", ".join(wrong_count[:10]))
	wrong_size = [
		f"{row['video_id']}: {row['width']}x{row['height']} vs cube "
		f"{row.get('cube_width')}x{row.get('cube_height')}"
		for row in rows
		if (row["width"], row["height"]) != (row.get("cube_width"), row.get("cube_height"))
	]
	check(not wrong_size, "frame size equals the HSI cube size", "; ".join(wrong_size[:10]))
	no_init = [
		row["video_id"]
		for row in rows
		if not (out_dir / row["sensor"] / row["sequence"] / INIT_FILE).is_file()
	]
	check(not no_init, f"{INIT_FILE} present for every video", ", ".join(no_init[:10]))
	return checks


def run_prepare(
	remote,
	entries: list[dict],
	sample_path: str | Path,
	out_dir: str | Path,
	render_all: bool = False,
	workers: int = 4,
	frame_workers: int = 4,
	videos=None,
	limit: int | None = None,
	log: Callable[[str], None] = print,
) -> dict:
	"""Prepare the sample's videos in parallel; write manifest.csv; return results and CHECKS."""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	sample = read_sample_submission(sample_path)
	names = {name.casefold() for name in videos} if videos else None
	selected = [video for video in sample if names is None or video.casefold() in names]
	if limit is not None:
		selected = selected[:limit]
	sources = find_sources(entries, selected)
	results = {"prepared": 0, "skipped": 0, "errors": []}
	with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
		futures = {
			executor.submit(
				prepare_video, remote, video, sample[video], sources[video], out_dir,
				render_all, frame_workers,
			): video
			for video in selected
		}
		for future in as_completed(futures):
			video = futures[future]
			try:
				outcome = future.result()
			except Exception as exc:  # noqa: BLE001 - reported per video, the run continues
				results["errors"].append(f"{video}: {type(exc).__name__}: {exc}")
				log(f"ERROR {video}: {exc}")
				continue
			results[outcome["status"]] += 1
			if outcome["status"] == "prepared":
				log(f"{video}: {outcome['n_frames']} frames from {outcome['source']}")
	rows = write_manifest(out_dir, sample)
	results["manifest"] = rows
	results["checks"] = prepare_checks(rows, sample, out_dir)
	return results
