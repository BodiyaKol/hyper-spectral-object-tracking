"""IoU vs frame index on the 47 internal validation clips of the universal model.

Shows how tracking quality decays with the number of frames since
initialization, next to the length of the competition videos. Uses the
``val_eval/predictions/*.txt`` of ``best.pt`` and the repo ground truth in
``results/inventory/gt/``.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hsi_tracking.evaluation import calculate_iou

SENSORS = {"vis": "VIS", "nir": "NIR", "rednir": "RedNIR"}
RED = "#8b1e24"
GREY = "#9aa0a8"
INK = "#222222"
LOST_IOU = 0.1


def read_boxes(path):
	return [
		[float(x) for x in re.split(r"[,\s]+", line.strip())[:4]]
		for line in Path(path).read_text(encoding="utf-8").splitlines()
		if line.strip()
	]


def gt_path(gt_root, video_id, remote_path):
	sensor, sequence = video_id.split("-", 1)
	version = "update" if "/update/" in remote_path else "training"
	for folder in (f"HSI-{SENSORS[sensor]}", f"HSI-{SENSORS[sensor]}-FalseColor"):
		path = Path(gt_root) / version / folder / f"{sequence}.txt"
		if path.is_file():
			return path
	raise FileNotFoundError(f"No ground truth for {video_id}")


def frame_ious(predictions_dir, gt_root, plan_path):
	plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
	remote = {
		f"{sensor.lower()}-{video['sequence']}": video["remote_path"]
		for sensor, data in plan["sensors"].items()
		for video in data["videos"]
	}
	ious = {}
	for path in sorted(Path(predictions_dir).glob("*.txt")):
		truth = read_boxes(gt_path(gt_root, path.stem, remote[path.stem]))
		ious[path.stem] = np.array([
			calculate_iou(gt, box) if gt[2] > 0 and gt[3] > 0 else np.nan
			for gt, box in zip(truth, read_boxes(path))
		])
	return ious


def competition_lengths(sample_path):
	counts = {}
	with Path(sample_path).open(encoding="utf-8-sig") as file:
		for row in csv.DictReader(file):
			video = row["ID"].rsplit("_", 1)[0]
			counts[video] = counts.get(video, 0) + 1
	return np.array(sorted(counts.values()))


def plot(ious, lengths, out_path):
	matrix = np.vstack(list(ious.values()))
	frames = np.arange(1, matrix.shape[1] + 1)
	mean = np.nanmean(matrix, axis=0)
	lost = np.nanmean(matrix < LOST_IOU, axis=0)

	plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
	fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
	left.plot(frames, mean, color=RED, linewidth=2.2, label="mean IoU")
	left.set_ylim(0, 1.0)
	left.set_xlabel("Frames since initialization")
	left.set_ylabel("Mean IoU, 47 clips", color=RED)
	twin = left.twinx()
	twin.fill_between(frames, lost, color=GREY, alpha=0.5, label=f"share of clips lost (IoU < {LOST_IOU})")
	twin.set_ylim(0, 0.5)
	twin.set_ylabel("Share of clips lost", color="#555555")
	twin.spines["top"].set_visible(False)
	for start, end in ((1, 10), (51, 60)):
		segment = matrix[:, start - 1:end]
		left.annotate(
			f"frames {start}-{end}\nIoU {np.nanmean(segment):.3f}\nlost {np.nanmean(segment < LOST_IOU):.1%}",
			(np.mean((start, end)), np.nanmean(segment)), textcoords="offset points",
			xytext=(0, -62 if start == 1 else 18), ha="center", fontsize=9, color=INK,
		)
	left.set_title("Internal validation: quality decays with clip length", loc="left", fontweight="bold")
	handles = left.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
	left.legend(handles, [h.get_label() for h in handles], loc="lower left", frameon=False, fontsize=9)
	left.grid(alpha=0.25)

	right.hist(lengths, bins=20, color=GREY, edgecolor="white")
	right.axvline(matrix.shape[1], color=RED, linewidth=2, label=f"internal validation clip: {matrix.shape[1]} frames")
	right.axvline(np.median(lengths), color=INK, linestyle="--", linewidth=1.5,
		label=f"competition median: {int(np.median(lengths))} frames")
	right.set_xlabel("Frames per video")
	right.set_ylabel("Competition videos")
	right.set_title(f"Competition videos ({len(lengths)}) are much longer", loc="left", fontweight="bold")
	right.legend(frameon=False, fontsize=9)
	right.grid(alpha=0.25)
	fig.tight_layout()
	fig.savefig(out_path, dpi=200)
	plt.close(fig)
	return out_path


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--predictions", type=Path, default=ROOT / "outputs/train_universal/universal_run/val_eval/predictions"
	)
	parser.add_argument("--gt-root", type=Path, default=ROOT / "results/inventory/gt")
	parser.add_argument("--plan", type=Path, default=ROOT / "results/subset/plan.json")
	parser.add_argument("--sample", type=Path, default=ROOT / "data/sample_submission.csv")
	parser.add_argument("--out", type=Path, default=ROOT / "photos_for_readme/val_iou_by_frame.png")
	args = parser.parse_args(argv)
	ious = frame_ious(args.predictions, args.gt_root, args.plan)
	matrix = np.vstack(list(ious.values()))
	print(f"{len(ious)} clips, mean IoU {np.nanmean(matrix):.4f}")
	for start, end in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60)):
		segment = matrix[:, start - 1:end]
		print(f"frames {start}-{end}: IoU {np.nanmean(segment):.3f}, lost {np.nanmean(segment < LOST_IOU):.3f}")
	print("Saved", plot(ious, competition_lengths(args.sample), args.out))


if __name__ == "__main__":
	main()
