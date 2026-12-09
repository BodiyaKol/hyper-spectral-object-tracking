"""Group-aware, origin-stratified train/val/test split of HOT2026 training videos.

Uses the same videos as the EDA (effective training/update versions with GT).
Videos with the same normalized name form one group across all sensors, and a
group always lands in a single part, so the same scene never appears in both
train and evaluation. Per sensor, groups are assigned greedily so that the
share of *frames* in val and test is close to the requested fractions, with
origin (WHISPERS 2023/2024, HOT2026) used as the stratum.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from hsi_tracking.data.inventory import read_rows_csv
from hsi_tracking.eda import USED_SPLITS, Video, load_videos, markdown_table, sensors_of

PARTS = ("train", "val", "test")
EVAL_PARTS = ("val", "test")
MAX_OUT_OF_FRAME = 0.1
FRACTION_TOLERANCE = 0.03
MIN_VIDEOS = 3
MANIFEST_COLUMNS = [
	"sensor",
	"sequence",
	"group_key",
	"origin",
	"version",
	"remote_path_hsi",
	"remote_path_false_color",
	"n_frames",
	"split",
	"reason",
]


def group_key(name: str) -> str:
	"""Normalized video name: case-folded, ``&amp;`` -> ``&``, whitespace -> ``_``."""
	text = str(name).casefold().replace("&amp;", "&").strip()
	return "_".join(text.split())


class UnionFind:
	"""Minimal union-find over hashable items."""

	def __init__(self) -> None:
		self.parent: dict = {}

	def find(self, item):
		self.parent.setdefault(item, item)
		root = item
		while self.parent[root] != root:
			root = self.parent[root]
		while self.parent[item] != root:
			self.parent[item], item = root, self.parent[item]
		return root

	def union(self, first, second) -> None:
		first_root, second_root = self.find(first), self.find(second)
		if first_root != second_root:
			self.parent[max(first_root, second_root)] = min(first_root, second_root)


def build_groups(videos: list[Video]) -> list[str]:
	"""Group id per video: videos sharing a ``group_key`` (in any sensor) are joined."""
	union = UnionFind()
	first_with_key: dict[str, int] = {}
	for index, video in enumerate(videos):
		key = group_key(video.sequence)
		union.find(index)
		if key in first_with_key:
			union.union(first_with_key[key], index)
		else:
			first_with_key[key] = index
	roots = [union.find(index) for index in range(len(videos))]
	return [group_key(videos[root].sequence) for root in roots]


def allocate(
	videos: list[Video],
	groups: list[str],
	val_frac: float,
	test_frac: float,
	seed: int,
) -> tuple[dict[str, str], dict[int, str]]:
	"""Assign every group to train/val/test; return ``{group: part}`` and per-video reasons.

	1. Groups with a video whose out-of-frame share exceeds 10 % go to train.
	2. Sensors are processed from the smallest total frame count. Groups already
	   placed through another sensor stay where they are.
	3. Unplaced groups of the sensor are ordered deterministically (sorted, then
	   shuffled with ``seed``).
	4. Minimum: val and test each get at least 3 videos of the sensor, taking
	   the smallest groups first and preferring origins the part does not have yet.
	5. Fill: each remaining group goes to val or test when that part is below its
	   frame target and adding the group keeps it within target + 3 percentage
	   points of the sensor's frames; the part with the larger combined deficit
	   (overall and within the group's origin) wins. Everything else is train.
	"""
	targets_frac = {"val": val_frac, "test": test_frac}
	members: dict[str, list[int]] = defaultdict(list)
	for index, group in enumerate(groups):
		members[group].append(index)
	part_of: dict[str, str] = {}
	reasons: dict[int, str] = {}

	for group, indices in members.items():
		forced = [i for i in indices if videos[i].out_of_frame_fraction > MAX_OUT_OF_FRAME]
		if forced:
			part_of[group] = "train"
			for index in indices:
				reasons[index] = (
					"out_of_frame>10%" if index in forced else "group_with_out_of_frame_video"
				)

	rng = random.Random(seed)
	sensor_frames = Counter()
	for video in videos:
		sensor_frames[video.sensor] += video.n_frames
	for sensor in sorted(sensor_frames, key=lambda name: (sensor_frames[name], name)):
		indices = [i for i, video in enumerate(videos) if video.sensor == sensor]
		total = sensor_frames[sensor]
		origin_total = Counter()
		for i in indices:
			origin_total[videos[i].origin] += videos[i].n_frames
		frames_of: dict[str, int] = Counter()
		origin_frames: dict[str, Counter] = defaultdict(Counter)
		for i in indices:
			frames_of[groups[i]] += videos[i].n_frames
			origin_frames[groups[i]][videos[i].origin] += videos[i].n_frames
		origin_of = {group: counts.most_common(1)[0][0] for group, counts in origin_frames.items()}

		def frames_in(part: str, origin: str | None = None, indices=indices) -> int:
			return sum(
				videos[i].n_frames
				for i in indices
				if part_of.get(groups[i]) == part and (origin is None or videos[i].origin == origin)
			)

		def videos_in(part: str, indices=indices) -> list[int]:
			return [i for i in indices if part_of.get(groups[i]) == part]

		order = sorted(group for group in frames_of if group not in part_of)
		rng.shuffle(order)
		position = {group: rank for rank, group in enumerate(order)}

		while True:
			placed = False
			for part in EVAL_PARTS:
				if len(videos_in(part)) >= MIN_VIDEOS:
					continue
				pool = [group for group in order if group not in part_of]
				if not pool:
					break
				have = Counter(videos[i].origin for i in videos_in(part))
				ranked = sorted(
					(have[origin_of[group]], frames_of[group], position[group], group)
					for group in pool
				)
				choice = ranked[0][-1]
				part_of[choice] = part
				for i in members[choice]:
					reasons.setdefault(i, "min_videos")
				placed = True
			if not placed:
				break

		for group in order:
			if group in part_of:
				continue
			size, origin = frames_of[group], origin_of[group]
			best, best_score = None, 0.0
			for part in EVAL_PARTS:
				target = targets_frac[part] * total
				current = frames_in(part)
				if current >= target or current + size > target + FRACTION_TOLERANCE * total:
					continue
				stratum_target = targets_frac[part] * origin_total[origin]
				stratum_current = frames_in(part, origin)
				stratum_deficit = (stratum_target - stratum_current) / max(stratum_target, 1.0)
				score = (target - current) / max(target, 1.0) + stratum_deficit
				if best is None or score > best_score:
					best, best_score = part, score
			part_of[group] = best or "train"
	return part_of, reasons


# --------------------------------------------------------------------------- statistics


def ks_2samp(first, second) -> tuple[float, float]:
	"""Two-sample Kolmogorov-Smirnov statistic and p-value (scipy when available)."""
	first = np.asarray(first, dtype=np.float64)
	second = np.asarray(second, dtype=np.float64)
	first, second = first[np.isfinite(first)], second[np.isfinite(second)]
	if not first.size or not second.size:
		return math.nan, math.nan
	try:
		from scipy.stats import ks_2samp as scipy_ks_2samp
	except ImportError:
		return _ks_2samp(first, second)
	result = scipy_ks_2samp(first, second)
	return float(result.statistic), float(result.pvalue)


def _ks_2samp(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
	"""KS test without scipy: exact D, asymptotic Kolmogorov p-value (Stephens' correction)."""
	first, second = np.sort(first), np.sort(second)
	values = np.concatenate([first, second])
	cdf_first = np.searchsorted(first, values, side="right") / first.size
	cdf_second = np.searchsorted(second, values, side="right") / second.size
	statistic = float(np.max(np.abs(cdf_first - cdf_second)))
	effective = first.size * second.size / (first.size + second.size)
	lam = (math.sqrt(effective) + 0.12 + 0.11 / math.sqrt(effective)) * statistic
	if lam == 0:
		return statistic, 1.0
	p_value = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
	return statistic, float(min(max(p_value, 0.0), 1.0))


def _quartiles(values, prefix: str) -> dict:
	array = np.asarray(values, dtype=np.float64)
	return {
		f"{prefix}_p{p}": float(np.percentile(array, p)) if array.size else None
		for p in (25, 50, 75)
	}


def _median_sqrt_area(video: Video) -> float:
	values = video.sqrt_areas
	return float(np.median(values)) if values.size else math.nan


# --------------------------------------------------------------------------- checks


def run_checks(
	videos: list[Video],
	groups: list[str],
	parts: list[str],
	sequences: list[dict],
	val_frac: float,
	test_frac: float,
) -> list[str]:
	"""``PASS: ...`` / ``FAIL: ...`` lines for the split's invariants."""
	checks = []

	def check(ok: bool, text: str, detail: str = "") -> None:
		suffix = f" ({detail})" if detail and not ok else ""
		checks.append(f"{'PASS' if ok else 'FAIL'}: {text}{suffix}")

	parts_of_group: dict[str, set] = defaultdict(set)
	for group, part in zip(groups, parts, strict=True):
		parts_of_group[group].add(part)
	split_groups = sorted(group for group, found in parts_of_group.items() if len(found) > 1)
	check(not split_groups, "no group in more than one split", ", ".join(split_groups[:10]))

	for sensor in sensors_of(videos):
		counts = Counter(
			part for video, part in zip(videos, parts, strict=True) if video.sensor == sensor
		)
		short = [part for part in EVAL_PARTS if counts[part] < MIN_VIDEOS]
		check(
			not short,
			f"{sensor} has >= {MIN_VIDEOS} videos in val and test",
			", ".join(f"{part}={counts[part]}" for part in EVAL_PARTS),
		)
		total = sum(video.n_frames for video in videos if video.sensor == sensor)
		for part, target in (("val", val_frac), ("test", test_frac)):
			frames = sum(
				video.n_frames
				for video, found in zip(videos, parts, strict=True)
				if video.sensor == sensor and found == part
			)
			share = frames / total if total else 0.0
			check(
				abs(share - target) <= FRACTION_TOLERANCE + 1e-9,
				f"{sensor} {part} frame share {share:.3f} within "
				f"{target:.2f} +/- {FRACTION_TOLERANCE:.2f}",
				f"{frames}/{total} frames",
			)

	used = {(video.sensor, video.sequence.casefold()): video for video in videos}
	updates = {
		(row["sensor"], str(row["sequence"]).casefold())
		for row in sequences
		if row.get("split") == "update" and row.get("is_effective") and row.get("has_groundtruth")
	}
	missing_updates = sorted(f"{s}/{n}" for s, n in updates if (s, n) not in used)
	stale = sorted(
		f"{video.sensor}/{video.sequence}"
		for key, video in used.items()
		if key in updates and video.version != "update"
	)
	check(
		not missing_updates and not stale,
		"all update videos used instead of their training versions",
		"; ".join(
			filter(
				None,
				[
					f"missing: {', '.join(missing_updates[:10])}" if missing_updates else "",
					f"training version used: {', '.join(stale[:10])}" if stale else "",
				],
			)
		),
	)

	with_gt = {
		(row["sensor"], str(row["sequence"]).casefold(), row["split"])
		for row in sequences
		if row.get("has_groundtruth")
	}
	without_gt = sorted(
		f"{video.sensor}/{video.sequence}"
		for video in videos
		if (video.sensor, video.sequence.casefold(), video.split) not in with_gt
		or not video.valid.any()
	)
	check(not without_gt, "no video without GT in the split", ", ".join(without_gt[:10]))
	return checks


def exit_code(result: dict) -> int:
	"""1 if any check failed, else 0."""
	return int(any(line.startswith("FAIL") for line in result["checks"]))


# --------------------------------------------------------------------------- run


def _report(manifest: pd.DataFrame, videos: list[Video], parts: list[str], checks, args) -> str:
	lines = [
		"# HOT2026 train/val/test split",
		"",
		(
			f"Generated by `scripts/splits/make_splits.py` with val_frac={args['val_frac']}, "
			f"test_frac={args['test_frac']}, seed={args['seed']}. Groups: same normalized name "
			"in any sensor. Per sensor, val/test frame shares target the fractions within "
			f"+/- {FRACTION_TOLERANCE:.2f}, stratified by origin."
		),
		"",
		"## CHECKS",
		"",
		*[f"- {line}" for line in checks],
		"",
	]
	counts = (
		manifest.groupby(["sensor", "split", "origin"])
		.agg(videos=("sequence", "size"), frames=("n_frames", "sum"))
		.reset_index()
	)
	lines += [
		"## Videos and frames per sensor, split and origin",
		"",
		markdown_table(counts.to_dict("records")),
	]

	rows = []
	for sensor in sensors_of(videos):
		total = sum(video.n_frames for video in videos if video.sensor == sensor)
		for part in PARTS:
			chosen = [
				video
				for video, found in zip(videos, parts, strict=True)
				if video.sensor == sensor and found == part
			]
			frames = sum(video.n_frames for video in chosen)
			rows.append(
				{
					"sensor": sensor,
					"split": part,
					"videos": len(chosen),
					"frames": frames,
					"frame_share": frames / total if total else None,
					**_quartiles([_median_sqrt_area(video) for video in chosen], "sqrt_area"),
					**_quartiles([video.n_frames for video in chosen], "length"),
				}
			)
	lines += [
		"## Size and length per split",
		"",
		(
			"`sqrt_area_*`: quartiles over videos of each video's median sqrt(w*h); "
			"`length_*`: frames."
		),
		"",
		markdown_table(rows),
	]

	ks_rows = []
	for sensor in sensors_of(videos):
		sizes = {
			part: [
				_median_sqrt_area(video)
				for video, found in zip(videos, parts, strict=True)
				if video.sensor == sensor and found == part
			]
			for part in PARTS
		}
		for part in EVAL_PARTS:
			statistic, p_value = ks_2samp(sizes["train"], sizes[part])
			ks_rows.append(
				{
					"sensor": sensor,
					"comparison": f"train vs {part}",
					"ks_d": statistic,
					"p_value": p_value,
				}
			)
	lines += [
		"## KS test of target size (per-video median sqrt(w*h))",
		"",
		"A small p-value means the size distributions differ.",
		"",
		markdown_table(ks_rows),
	]
	reasons = manifest[manifest["reason"] != ""].groupby(["split", "reason"]).size()
	if len(reasons):
		reason_rows = [
			{"split": split, "reason": reason, "videos": int(count)}
			for (split, reason), count in reasons.items()
		]
		lines += ["## Placement reasons", "", markdown_table(reason_rows)]
	return "\n".join(lines)


def run_splits(
	inventory_dir: str | Path,
	out_dir: str | Path,
	val_frac: float = 0.1,
	test_frac: float = 0.1,
	seed: int = 2026,
	gt_dir: str | Path | None = None,
	warn: Callable[[str], None] = print,
) -> dict:
	"""Make the split; write split_manifest.csv, splits.json and split_report.md.

	Returns ``{"manifest": DataFrame, "splits": dict, "checks": [lines], ...}``.
	"""
	if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
		raise ValueError("val_frac and test_frac must be in (0, 1) and sum to less than 1")
	inventory_dir = Path(inventory_dir)
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	videos = load_videos(inventory_dir, gt_dir, warn=warn)
	if not videos:
		raise ValueError("No usable videos (effective training/update with GT files)")
	sequences = [
		row
		for row in read_rows_csv(inventory_dir / "sequences.csv")
		if row.get("split") in USED_SPLITS
	]
	groups = build_groups(videos)
	part_of, reasons = allocate(videos, groups, val_frac, test_frac, seed)
	parts = [part_of[group] for group in groups]

	manifest = pd.DataFrame(
		[
			{
				"sensor": video.sensor,
				"sequence": video.sequence,
				"group_key": group,
				"origin": video.origin,
				"version": video.version,
				"remote_path_hsi": video.remote_path_hsi or "",
				"remote_path_false_color": video.remote_path_false_color or "",
				"n_frames": video.n_frames,
				"split": part,
				"reason": reasons.get(index, ""),
			}
			for index, (video, group, part) in enumerate(zip(videos, groups, parts, strict=True))
		],
		columns=MANIFEST_COLUMNS,
	).sort_values(["sensor", "split", "sequence"], kind="stable")
	manifest.to_csv(out_dir / "split_manifest.csv", index=False)

	splits = {
		sensor: {
			part: sorted(
				video.sequence
				for video, found in zip(videos, parts, strict=True)
				if video.sensor == sensor and found == part
			)
			for part in PARTS
		}
		for sensor in sensors_of(videos)
	}
	(out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

	checks = run_checks(videos, groups, parts, sequences, val_frac, test_frac)
	args = {"val_frac": val_frac, "test_frac": test_frac, "seed": seed}
	report_path = out_dir / "split_report.md"
	report_path.write_text(_report(manifest, videos, parts, checks, args), encoding="utf-8")
	return {
		"manifest": manifest,
		"splits": splits,
		"checks": checks,
		"videos": videos,
		"groups": groups,
		"parts": parts,
		"report": report_path,
	}
