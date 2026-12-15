"""Compare the early VIS-only adapter experiment with the universal model.

Both were run on ``automobile4`` (VIS, 201 frames) without and with trained
adapters. Reads the per-frame ``predictions.csv`` files of each run and writes
four 200 DPI figures in the slide palette (grey = untrained, red = trained).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MINI_DIR = ROOT / "results" / "full-model" / "automobile4_VIS"
UNIVERSAL_DIR = ROOT / "results" / "universal_compare"
HISTORY = ROOT / "outputs" / "train_universal" / "universal_run" / "training_history.json"

GREY = "#9aa0a8"
RED = "#8b1e24"
INK = "#222222"
MUTED = "#666666"
DPI = 200
THRESHOLDS = np.linspace(0, 1, 101)
PIXELS = np.arange(0, 51)

# Training frames of automobile4 in the universal subset (results/subset/plan.json), 1-based.
UNIVERSAL_TRAIN_FRAMES = [1, 5, 9, 13, 189, 193, 197, 201]

# Setup of the two experiments (results/experiments.md, results/subset/plan_report.md,
# kaggle/train_universal/run.py, training_history.json).
SETUP = [
	("Training videos", 2, 310),
	("Sensors", 1, 3),
	("Training samples seen\n(steps x batch)", 1428 * 5, 357 * 15 * 8),
	("Validation frames", 0, 2804),
]


def style():
	plt.rcParams.update(
		{
			"font.family": "DejaVu Sans",
			"axes.spines.top": False,
			"axes.spines.right": False,
			"axes.edgecolor": "#bbbbbb",
			"axes.labelcolor": INK,
			"xtick.color": MUTED,
			"ytick.color": MUTED,
			"axes.titleweight": "bold",
			"axes.titlesize": 12,
			"axes.titlecolor": INK,
		}
	)


def read_run(path):
	with Path(path).open(encoding="utf-8") as file:
		rows = list(csv.DictReader(file))
	return {
		"iou": np.array([float(row["iou"]) for row in rows]),
		"center_error": np.array([float(row["center_error"]) for row in rows]),
	}


def success_rates(iou):
	"""Share of frames with IoU >= threshold (hsi_tracking.evaluation.calculate_success_curve)."""
	return np.array([(iou >= t).mean() for t in THRESHOLDS])


def summary(run):
	iou, error = run["iou"], run["center_error"]
	return {
		"AUC": float(np.trapezoid(success_rates(iou), THRESHOLDS)),
		"DP@20": float((error <= 20).mean()),
		"Mean IoU": float(iou.mean()),
	}


def load_runs(mini_dir, universal_dir):
	return {
		"mini": {
			"untrained": read_run(Path(mini_dir) / "test_untrained" / "predictions.csv"),
			"trained": read_run(Path(mini_dir) / "test_trained" / "predictions.csv"),
		},
		"universal": {
			"untrained": read_run(Path(universal_dir) / "predictions_untrained.csv"),
			"trained": read_run(Path(universal_dir) / "predictions_trained.csv"),
		},
	}


TITLES = {
	"mini": "Early experiment: VIS only, 2 videos, 5 epochs",
	"universal": "Universal model: 3 sensors, 310 videos, best.pt",
}


def plot_metric_bars(runs, out_path):
	fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
	for axis, key in zip(axes, ("mini", "universal")):
		scores = {name: summary(run) for name, run in runs[key].items()}
		metrics = list(scores["untrained"])
		y = np.arange(len(metrics))[::-1] * 1.0
		for offset, name, color in ((0.18, "untrained", GREY), (-0.18, "trained", RED)):
			values = [scores[name][metric] for metric in metrics]
			axis.barh(y + offset, values, 0.34, color=color, label=f"{name.capitalize()} adapters")
			for yy, value in zip(y + offset, values):
				axis.text(value + 0.01, yy, f"{value:.4f}", va="center", fontsize=9, color=INK)
		axis.set_yticks(y)
		axis.set_yticklabels(metrics, fontsize=11, color=INK, fontweight="bold")
		axis.set_xlim(0, 1.0)
		axis.set_title(TITLES[key], loc="left")
		axis.grid(axis="x", alpha=0.25)
	axes[0].legend(loc="lower right", frameon=False)
	fig.suptitle("automobile4 (VIS, 201 frames): untrained vs trained adapters", x=0.01, ha="left",
		fontsize=13, fontweight="bold", color=RED)
	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def plot_iou_per_frame(runs, out_path):
	fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
	for axis, key in zip(axes, ("mini", "universal")):
		for name, color in (("untrained", GREY), ("trained", RED)):
			iou = runs[key][name]["iou"]
			frames = np.arange(1, len(iou) + 1)
			axis.plot(frames, iou, color=color, linewidth=1.6, label=f"{name.capitalize()} adapters")
		if key == "universal":
			axis.scatter(UNIVERSAL_TRAIN_FRAMES, [1.04] * len(UNIVERSAL_TRAIN_FRAMES), marker="v", s=22,
				color=INK, label="frames used in training", clip_on=False)
		axis.set_ylim(0, 1.05)
		axis.set_ylabel("IoU with GT")
		axis.set_title(TITLES[key], loc="left")
		axis.grid(alpha=0.25)
		axis.legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
	axes[-1].set_xlabel("Frame")
	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def plot_curves(runs, out_path):
	fig, (success, precision) = plt.subplots(1, 2, figsize=(12, 4.4))
	for key, linestyle in (("mini", "--"), ("universal", "-")):
		label = "early" if key == "mini" else "universal"
		for name, color in (("untrained", GREY), ("trained", RED)):
			run = runs[key][name]
			scores = summary(run)
			success.plot(THRESHOLDS, success_rates(run["iou"]), linestyle=linestyle,
				color=color, linewidth=2, label=f"{label}, {name} (AUC {scores['AUC']:.3f})")
			precision.plot(PIXELS, [(run["center_error"] <= p).mean() for p in PIXELS], linestyle=linestyle,
				color=color, linewidth=2, label=f"{label}, {name} (DP@20 {scores['DP@20']:.3f})")
	precision.axvline(20, color=MUTED, linestyle=":", linewidth=1)
	success.set(title="Success plot", xlabel="IoU threshold", ylabel="Share of frames", ylim=(0, 1.02))
	precision.set(title="Precision plot", xlabel="Center error threshold, px", ylabel="Share of frames",
		ylim=(0, 1.02))
	for axis in (success, precision):
		axis.grid(alpha=0.25)
		axis.legend(frameon=False, fontsize=8.5)
	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def plot_setup(history_path, out_path):
	fig, (scale, curve) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
	labels = [label for label, _, _ in SETUP]
	y = np.arange(len(SETUP))[::-1] * 1.0
	for offset, index, color, name in ((0.18, 1, GREY, "Early experiment"), (-0.18, 2, RED, "Universal model")):
		values = [row[index] for row in SETUP]
		scale.barh(y + offset, [max(v, 0.8) for v in values], 0.34, color=color, label=name)
		for yy, value in zip(y + offset, values):
			scale.text(max(value, 0.8) * 1.15, yy, f"{value:,}" if value else "none", va="center", fontsize=9)
	scale.set_xscale("log")
	scale.set_xlim(0.7, 3e5)
	scale.set_yticks(y)
	scale.set_yticklabels(labels, fontsize=10, color=INK)
	scale.set_title("Training scale (log axis)", loc="left")
	scale.legend(loc="upper right", frameon=False)
	scale.grid(axis="x", alpha=0.25)

	history = [entry for entry in json.loads(Path(history_path).read_text(encoding="utf-8"))
		if entry.get("validation")]
	epochs = [entry["epoch"] for entry in history]
	auc = [entry["validation"]["overall"]["AUC"] for entry in history]
	best = max(history, key=lambda entry: entry["validation"]["overall"]["AUC"])
	curve.plot(epochs, auc, color=RED, marker="o", linewidth=2)
	curve.axvline(best["epoch"], color=MUTED, linestyle="--", linewidth=1)
	curve.annotate(f"best.pt, epoch {best['epoch']}\nAUC {best['validation']['overall']['AUC']:.4f}",
		(best["epoch"], best["validation"]["overall"]["AUC"]), textcoords="offset points", xytext=(10, -34),
		fontsize=9)
	curve.text(0.02, 0.95, "Early experiment: no validation loop", transform=curve.transAxes, color=MUTED,
		fontsize=9)
	curve.set(title="Validation AUC per epoch (universal only)", xlabel="Epoch", ylabel="AUC, 47 videos")
	curve.set_xticks(epochs)
	curve.grid(alpha=0.25)
	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--mini-dir", type=Path, default=MINI_DIR)
	parser.add_argument("--universal-dir", type=Path, default=UNIVERSAL_DIR)
	parser.add_argument("--history", type=Path, default=HISTORY)
	parser.add_argument("--out-dir", type=Path, default=ROOT / "photos_for_readme")
	args = parser.parse_args(argv)
	style()
	runs = load_runs(args.mini_dir, args.universal_dir)
	args.out_dir.mkdir(parents=True, exist_ok=True)
	paths = [
		plot_metric_bars(runs, args.out_dir / "mini_vs_universal_metrics.png"),
		plot_iou_per_frame(runs, args.out_dir / "mini_vs_universal_iou_per_frame.png"),
		plot_curves(runs, args.out_dir / "mini_vs_universal_success_precision.png"),
		plot_setup(args.history, args.out_dir / "mini_vs_universal_setup.png"),
	]
	for key, pair in runs.items():
		for name, run in pair.items():
			print(key, name, {k: round(v, 4) for k, v in summary(run).items()})
	for path in paths:
		print(f"Saved {path}")
	return paths


if __name__ == "__main__":
	main()
