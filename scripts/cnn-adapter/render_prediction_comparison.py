"""Side-by-side video from two saved per-frame prediction CSVs (no tracking).

Each CSV needs ``x, y, width, height`` columns, one row per frame, as written by
``run_hsi_vipt.py`` (``predictions.csv``) or ``compare_universal_video.py``.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_universal_video import PROJECT_ROOT, metrics, render

from hsi_tracking.data.dataset import load_hsi_sequence
from hsi_tracking.training import clip_bbox_to_frame

LEFT_COLOR = (255, 60, 60)
RIGHT_COLOR = (60, 140, 255)


def read_boxes(path):
	with Path(path).open(encoding="utf-8") as file:
		return [[float(row[key]) for key in ("x", "y", "width", "height")] for row in csv.DictReader(file)]


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "automobile4")
	parser.add_argument("--sensor", default="VIS", choices=("VIS", "NIR", "RedNIR"))
	parser.add_argument(
		"--left", type=Path,
		default=PROJECT_ROOT / "results/full-model/automobile4_VIS/test_trained/predictions.csv",
	)
	parser.add_argument("--left-label", default="Early adapters: VIS only, 2 videos, 5 epochs")
	parser.add_argument(
		"--right", type=Path, default=PROJECT_ROOT / "results/universal_compare/predictions_trained.csv"
	)
	parser.add_argument("--right-label", default="Universal: 3 sensors, best.pt (epoch 9 of 15)")
	parser.add_argument(
		"--out", type=Path, default=PROJECT_ROOT / "results/universal_compare/automobile4_early_vs_universal.mp4"
	)
	parser.add_argument("--gif", type=Path, default=PROJECT_ROOT / "photos_for_readme/early_vs_universal.gif")
	parser.add_argument("--fps", type=float, default=20.0)
	parser.add_argument("--gif-width", type=int, default=720)
	args = parser.parse_args(argv)

	sequence = load_hsi_sequence(args.data, args.sensor)
	if sequence.annotation_kind != "groundtruth" or len(sequence.boxes) != len(sequence):
		parser.error("The sequence needs groundtruth_rect.txt with one box per frame")
	height, width = sequence.load_cube(0).shape[:2]
	ground_truth = [clip_bbox_to_frame(box, width, height) or box for box in sequence.boxes]
	runs = [read_boxes(args.left), read_boxes(args.right)]
	for path, boxes in zip((args.left, args.right), runs):
		if len(boxes) != len(sequence):
			parser.error(f"{path} has {len(boxes)} rows, the sequence has {len(sequence)} frames")
	scores = [metrics(ground_truth, boxes) for boxes in runs]
	args.out.parent.mkdir(parents=True, exist_ok=True)
	args.gif.parent.mkdir(parents=True, exist_ok=True)
	panels = ((args.left_label, LEFT_COLOR), (args.right_label, RIGHT_COLOR))
	render(sequence, args.sensor, ground_truth, runs, scores, args.out, args.gif, args.fps, args.gif_width, panels)
	summary = {"left": {"source": str(args.left), **scores[0]}, "right": {"source": str(args.right), **scores[1]}}
	print(f"Saved {args.out}\nSaved {args.gif}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
	main()
