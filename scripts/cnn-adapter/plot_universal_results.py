"""Plot training curves and per-sensor metrics of the universal HSI-ViPT run.

Reads ``training_history.json`` (one entry per epoch with ``mean_loss`` and
``validation``) and ``val_eval/metrics.json`` (metrics of ``best.pt``) and
writes two 200 DPI figures for the README.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_DIR = Path("outputs/train_universal/universal_run")
SENSORS = ("VIS", "NIR", "RedNIR")
SENSOR_COLORS = {"VIS": "#2a78c2", "NIR": "#c2452a", "RedNIR": "#3a9a4a", "Overall": "#555555"}
CHANNELS = {"VIS": 16, "NIR": 25, "RedNIR": 15}
DPI = 200


def parse_args(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--history", type=Path, default=RUN_DIR / "training_history.json")
	parser.add_argument("--metrics", type=Path, default=RUN_DIR / "val_eval" / "metrics.json")
	parser.add_argument("--out-dir", type=Path, default=Path("photos_for_readme"))
	return parser.parse_args(argv)


def load_history(path):
	"""Completed epochs that have validation metrics, sorted by epoch."""
	history = json.loads(Path(path).read_text(encoding="utf-8"))
	epochs = [entry for entry in history if entry.get("validation")]
	if not epochs:
		raise ValueError(f"No epochs with validation metrics in {path}")
	return sorted(epochs, key=lambda entry: entry["epoch"])


def best_epoch(history):
	"""Epoch with the highest overall validation AUC (how best.pt is chosen)."""
	return max(history, key=lambda entry: entry["validation"]["overall"]["AUC"])


def plot_training_curves(history, out_path):
	epochs = [entry["epoch"] for entry in history]
	loss = [entry["mean_loss"] for entry in history]
	auc = [entry["validation"]["overall"]["AUC"] for entry in history]
	dp20 = [entry["validation"]["overall"]["DP@20"] for entry in history]
	best = best_epoch(history)
	last = history[-1]

	fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
	left.plot(epochs, loss, marker="o", color="#2a78c2")
	left.axvline(best["epoch"], color="gray", linestyle="--", label=f"best.pt (epoch {best['epoch']})")
	left.annotate(f"{loss[0]:.4f}", (epochs[0], loss[0]), textcoords="offset points", xytext=(6, 4))
	left.annotate(f"{loss[-1]:.4f}", (epochs[-1], loss[-1]), textcoords="offset points", xytext=(-30, 8))
	left.set_title("Training loss (2·GIoU + 5·L1 + 1·focal)")
	left.set_xlabel("Epoch")
	left.set_ylabel("mean loss")
	left.legend()

	right.plot(epochs, auc, marker="o", label="AUC", color="#2a78c2")
	right.plot(epochs, dp20, marker="s", label="DP@20", color="#c2452a")
	right.axvline(best["epoch"], color="gray", linestyle="--")
	best_auc = best["validation"]["overall"]["AUC"]
	best_dp = best["validation"]["overall"]["DP@20"]
	right.annotate(
		f"epoch {best['epoch']}: AUC {best_auc:.4f}, DP@20 {best_dp:.4f}",
		(best["epoch"], best_dp),
		textcoords="offset points",
		xytext=(-120, 12),
	)
	if last["epoch"] != best["epoch"]:
		last_auc = last["validation"]["overall"]["AUC"]
		right.annotate(
			f"epoch {last['epoch']}: AUC {last_auc:.4f}",
			(last["epoch"], last_auc),
			textcoords="offset points",
			xytext=(-90, -18),
		)
	right.set_title("Validation, all sensors")
	right.set_xlabel("Epoch")
	right.set_ylabel("score")
	right.legend(loc="center right")

	for axis in (left, right):
		axis.set_xticks(epochs)
		axis.grid(alpha=0.3)
	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def plot_per_sensor(history, metrics, out_path):
	epochs = [entry["epoch"] for entry in history]
	best = best_epoch(history)

	fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
	for sensor in SENSORS:
		values = [entry["validation"]["per_sensor"][sensor]["AUC"] for entry in history]
		left.plot(epochs, values, marker="o", markersize=4, label=sensor, color=SENSOR_COLORS[sensor])
		left.plot(
			best["epoch"],
			best["validation"]["per_sensor"][sensor]["AUC"],
			marker="*",
			markersize=14,
			color=SENSOR_COLORS[sensor],
		)
	left.axvline(best["epoch"], color="gray", linestyle="--", label=f"best.pt (epoch {best['epoch']})")
	left.set_title("Validation AUC per sensor")
	left.set_xlabel("Epoch")
	left.set_ylabel("AUC")
	left.set_xticks(epochs)
	left.grid(alpha=0.3)
	left.legend()

	groups = [(sensor, metrics["per_sensor"][sensor]) for sensor in SENSORS]
	groups.append(("Overall", metrics["overall"]))
	labels = []
	for name, values in groups:
		channels = f"{CHANNELS[name]} ch, " if name in CHANNELS else ""
		labels.append(f"{name}\n({channels}{values['frames']:,} frames)")
	positions = range(len(groups))
	width = 0.38
	for offset, key, color in ((-width / 2, "AUC", "#2a78c2"), (width / 2, "DP@20", "#c2452a")):
		heights = [values[key] for _, values in groups]
		bars = right.bar([p + offset for p in positions], heights, width, label=key, color=color)
		right.bar_label(bars, labels=[f"{h:.4f}" for h in heights], fontsize=8, padding=2)
	right.set_xticks(list(positions))
	right.set_xticklabels(labels, fontsize=8)
	right.set_ylim(0, 1.08)
	right.set_title(f"best.pt (epoch {best['epoch']}) on validation clips")
	right.grid(axis="y", alpha=0.3)
	right.legend(loc="lower right")

	fig.tight_layout()
	fig.savefig(out_path, dpi=DPI)
	plt.close(fig)
	return out_path


def main(argv=None):
	args = parse_args(argv)
	history = load_history(args.history)
	metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
	args.out_dir.mkdir(parents=True, exist_ok=True)
	paths = [
		plot_training_curves(history, args.out_dir / "universal_training_curves.png"),
		plot_per_sensor(history, metrics, args.out_dir / "universal_per_sensor_metrics.png"),
	]
	for path in paths:
		print(f"Saved {path}")
	return paths


if __name__ == "__main__":
	main()
