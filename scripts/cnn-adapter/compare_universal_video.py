"""Side-by-side video: untrained vs trained universal HSI-ViPT on one sequence.

Left panel: zero-initialized adapters (plain frozen ViPT on the initial band
projection). Right panel: the trained universal checkpoint. Green box is ground
truth, colored box is the prediction. Writes an MP4, a GIF and metrics.json.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.data.dataset import load_hsi_sequence
from hsi_tracking.data.x2cube import get_sensor_spec
from hsi_tracking.evaluation import (
	calculate_auc,
	calculate_center_distance,
	calculate_dp20,
	calculate_iou,
)
from hsi_tracking.models.tracker import HSISequenceTracker, build_hsi_adapted_vipt, resolve_device
from hsi_tracking.training import clip_bbox_to_frame, estimate_sequence_input_scale

GT_COLOR = (0, 255, 0)
PANELS = (("Untrained (zero-init adapters)", (255, 60, 60)), ("Trained universal (best.pt)", (60, 140, 255)))


def track(model, cfg, sequence, sensor, device):
	first = sequence.load_cube(0)
	height, width = first.shape[:2]
	initial = clip_bbox_to_frame(sequence.boxes[0], width, height)
	tracker = HSISequenceTracker(model, cfg, device=device, sensor=sensor, auto_scale=True)
	tracker.initialize(first, initial)
	boxes = [list(initial)]
	for index in range(1, len(sequence)):
		boxes.append([float(v) for v in tracker.track(sequence.load_cube(index))["target_bbox"]])
		if (index + 1) % 50 == 0:
			print(f"  {index + 1}/{len(sequence)} frames")
	return boxes


def metrics(ground_truth, predicted):
	return {
		"AUC": calculate_auc(ground_truth, predicted),
		"DP@20": calculate_dp20(ground_truth, predicted),
		"mean_IoU": float(np.mean([calculate_iou(g, p) for g, p in zip(ground_truth, predicted)])),
		"frames": len(ground_truth),
	}


def display_frame(cube, sensor, scale, lower, upper):
	spec = get_sensor_spec(sensor)
	bands = [spec.expected_bands - 1, spec.expected_bands // 2, 0]
	rgb = np.clip((cube[..., bands] / scale - lower) / (upper - lower), 0, 1)
	return np.ascontiguousarray((rgb * 255).astype(np.uint8))


def display_limits(sequence, sensor, scale):
	spec = get_sensor_spec(sensor)
	bands = [spec.expected_bands - 1, spec.expected_bands // 2, 0]
	indices = np.linspace(0, len(sequence) - 1, min(12, len(sequence)), dtype=int)
	pixels = np.concatenate(
		[(sequence.load_cube(int(i))[::8, ::8, bands] / scale).reshape(-1, 3) for i in indices]
	)
	lower = np.percentile(pixels, 1, axis=0)
	upper = np.maximum(np.percentile(pixels, 99, axis=0), lower + 1e-6)
	return lower, upper


def draw_box(frame, box, color, thickness):
	x, y, w, h = [round(v) for v in box]
	cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)


def render(sequence, sensor, ground_truth, runs, scores, out_mp4, out_gif, fps, gif_width, panels=PANELS):
	from PIL import Image

	scale = estimate_sequence_input_scale(sequence.load_cube(0))
	lower, upper = display_limits(sequence, sensor, scale)
	height, width = sequence.load_cube(0).shape[:2]
	zoom = max(1, round(480 / width))
	header = 46
	panel_w, panel_h = width * zoom, height * zoom + header
	writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (panel_w * len(panels), panel_h))
	gif_frames = []
	try:
		for index in range(len(sequence)):
			base = display_frame(sequence.load_cube(index), sensor, scale, lower, upper)
			base = cv2.resize(base, (width * zoom, height * zoom), interpolation=cv2.INTER_NEAREST)
			canvases = []
			for (title, color), boxes, score in zip(panels, runs, scores):
				frame = base.copy()
				draw_box(frame, [v * zoom for v in ground_truth[index]], GT_COLOR, 2)
				draw_box(frame, [v * zoom for v in boxes[index]], color, 2)
				canvas = np.full((panel_h, panel_w, 3), 255, np.uint8)
				canvas[header:] = frame
				iou = calculate_iou(ground_truth[index], boxes[index])
				cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
				cv2.putText(
					canvas,
					f"frame {index + 1}/{len(sequence)}  IoU {iou:.2f}  seq AUC {score['AUC']:.3f}",
					(8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA,
				)
				canvases.append(canvas)
			combined = np.hstack(canvases)
			cv2.line(combined, (panel_w, 0), (panel_w, panel_h), (0, 0, 0), 2)
			writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
			if index % 3 == 0:
				image = Image.fromarray(combined)
				image = image.resize((gif_width, round(gif_width * combined.shape[0] / combined.shape[1])))
				gif_frames.append(image.convert("P", palette=Image.ADAPTIVE, colors=64))
	finally:
		writer.release()
	gif_frames[0].save(
		out_gif, save_all=True, append_images=gif_frames[1:], duration=round(3000 / fps), loop=0, optimize=True
	)


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "automobile4")
	parser.add_argument("--sensor", default="VIS", choices=("VIS", "NIR", "RedNIR"))
	parser.add_argument(
		"--checkpoint", type=Path, default=PROJECT_ROOT / "outputs/train_universal/universal_run/best.pt"
	)
	parser.add_argument(
		"--base-checkpoint", type=Path, default=PROJECT_ROOT / "third_party/ViPT/models/ViPT_deep_rgbt.pth"
	)
	parser.add_argument("--vipt-root", type=Path, default=PROJECT_ROOT / "third_party" / "ViPT")
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "universal_compare")
	parser.add_argument("--gif", type=Path, default=PROJECT_ROOT / "photos_for_readme" / "universal_vs_untrained.gif")
	parser.add_argument("--fps", type=float, default=20.0)
	parser.add_argument("--gif-width", type=int, default=720)
	parser.add_argument("--threads", type=int, default=4)
	parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
	args = parser.parse_args(argv)

	torch.set_num_threads(max(1, args.threads))
	device = resolve_device(args.device)
	sequence = load_hsi_sequence(args.data, args.sensor)
	if sequence.annotation_kind != "groundtruth" or len(sequence.boxes) != len(sequence):
		parser.error("The sequence needs groundtruth_rect.txt with one box per frame")
	height, width = sequence.load_cube(0).shape[:2]
	ground_truth = [clip_bbox_to_frame(box, width, height) or box for box in sequence.boxes]

	runs, scores = [], []
	for trained in (False, True):
		model, cfg = build_hsi_adapted_vipt(
			sensor=None, checkpoint=args.base_checkpoint, vipt_root=args.vipt_root, device=device
		)
		if trained:
			model.load_adapters(args.checkpoint)
		model.eval()
		print(f"Tracking {'trained' if trained else 'untrained'} model...")
		with torch.no_grad():
			boxes = track(model, cfg, sequence, args.sensor, device)
		runs.append(boxes)
		scores.append(metrics(ground_truth, boxes))
		print(f"  {scores[-1]}")

	args.out_dir.mkdir(parents=True, exist_ok=True)
	args.gif.parent.mkdir(parents=True, exist_ok=True)
	out_mp4 = args.out_dir / f"{args.data.name}_untrained_vs_trained.mp4"
	render(sequence, args.sensor, ground_truth, runs, scores, out_mp4, args.gif, args.fps, args.gif_width)
	summary = {
		"sequence": args.data.name,
		"sensor": args.sensor,
		"checkpoint": str(args.checkpoint),
		"untrained": scores[0],
		"trained": scores[1],
	}
	(args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
	for name, boxes in zip(("untrained", "trained"), runs):
		with (args.out_dir / f"predictions_{name}.csv").open("w", newline="", encoding="utf-8") as file:
			writer = csv.writer(file)
			writer.writerow(["frame", "x", "y", "width", "height", "iou", "center_error"])
			for index, (box, gt) in enumerate(zip(boxes, ground_truth), start=1):
				iou = calculate_iou(gt, box)
				writer.writerow([index, *box, iou, calculate_center_distance(gt, box)])
	print(f"Saved {out_mp4}\nSaved {args.gif}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
	main()
