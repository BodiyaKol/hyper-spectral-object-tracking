"""Track HSI sequences using a universal adapter checkpoint."""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.data.dataset import HSI_EXTENSIONS
from hsi_tracking.models.tracker import build_hsi_adapted_vipt, resolve_device
from hsi_tracking.submission import read_sample_ids, split_row_id, write_boxes, write_submission
from hsi_tracking.training import track_sequences


def discover_sequences(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Sequence directory not found: {root}")
    annotation_files = ("groundtruth_rect.txt", "init_rect.txt")
    candidates = {path.parent for name in annotation_files for path in root.rglob(name)}
    if any((root / name).is_file() for name in annotation_files):
        candidates.add(root)
    return sorted(
        path for path in candidates
        if any(frame.suffix.lower() in HSI_EXTENSIONS for frame in path.iterdir())
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--vipt-root", type=Path, default=PROJECT_ROOT / "third_party" / "ViPT")
    for name in ("vis", "nir", "rednir"):
        parser.add_argument(f"--{name}-dir", type=Path)
    parser.add_argument("--sample-submission", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    items = []
    for name, sensor in (("vis", "VIS"), ("nir", "NIR"), ("rednir", "RedNIR")):
        root = getattr(args, f"{name}_dir")
        if root is not None:
            items.extend((path, sensor) for path in discover_sequences(root))
    if not items:
        parser.error("At least one sensor directory containing annotated HSI sequences is required")
    device = resolve_device(args.device)
    model, cfg = build_hsi_adapted_vipt(
        sensor=None, checkpoint=args.base_checkpoint, vipt_root=args.vipt_root, device=device
    )
    model.load_adapters(args.checkpoint)
    model.eval()
    predictions, metrics = track_sequences(model, cfg, items, device, auto_scale=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = args.output_dir / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    for video_id, boxes in predictions.items():
        write_boxes(predictions_dir / f"{video_id}.txt", boxes)
    if metrics["overall"] is not None:
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    if args.sample_submission:
        ids = read_sample_ids(args.sample_submission)
        missing = [
            row_id for row_id in ids
            if split_row_id(row_id)[0] not in predictions
            or split_row_id(row_id)[1] < 1
            or split_row_id(row_id)[1] > len(predictions[split_row_id(row_id)[0]])
        ]
        sample_path = args.sample_submission
        submission_path = args.output_dir / "submission.csv"
        if missing:
            if not args.allow_partial:
                raise ValueError(f"Missing predictions for {len(missing)} sample rows")
            keep = set(ids) - set(missing)
            if not keep:
                raise ValueError("No sample rows have predictions")
            sample_path = args.output_dir / "sample_partial.csv"
            with args.sample_submission.open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                with sample_path.open("w", encoding="utf-8", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    writer.writerows(row for row in reader if row["ID"] in keep)
            submission_path = args.output_dir / "submission_partial.csv"
        write_submission(predictions, sample_path, submission_path)
    return predictions, metrics


if __name__ == "__main__":
    main()