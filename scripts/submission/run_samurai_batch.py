"""Track every prepared validation video and write a Kaggle submission.

Reads OUT/manifest.csv from prepare_validation.py, writes
RESULTS/predictions/<video_id>.txt (resumable), RESULTS/timings.json and
RESULTS/submission.csv, then validates the submission (exit code 1 on FAIL).
--tracker static puts the initial box on every frame (baseline / format check).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.baselines import SAMURAI_MODELS
from hsi_tracking.submission import exit_code, run_batch


def _csv_list(value: str) -> list[str]:
	return [item.strip() for item in value.split(",") if item.strip()]


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--prepared", "--data", type=Path, required=True, help="prepare_validation.py --out"
	)
	parser.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
	parser.add_argument("--out", type=Path, required=True, help="results folder")
	parser.add_argument("--tracker", choices=("samurai", "static"), default="samurai")
	parser.add_argument("--model", choices=sorted(SAMURAI_MODELS), default="base_plus")
	parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
	parser.add_argument("--videos", type=_csv_list, help="only these video IDs")
	parser.add_argument("--limit", type=int, help="only the first N prepared videos")
	parser.add_argument(
		"--allow-partial",
		action="store_true",
		help="write and validate a submission for the tracked videos only "
		"(submission_partial.csv; for local checks, not for Kaggle)",
	)
	args = parser.parse_args()

	result = run_batch(
		args.prepared,
		args.sample,
		args.out,
		tracker=args.tracker,
		model=args.model,
		device=args.device,
		videos=args.videos,
		limit=args.limit,
		allow_partial=args.allow_partial,
	)
	print(f"Tracked {result['tracked']} videos; {result['with_predictions']} have predictions")
	for line in result["checks"]:
		print(line)
	if result.get("submission"):
		print(f"Submission: {result['submission']}")
	return exit_code(result["checks"])


if __name__ == "__main__":
	sys.exit(main())
