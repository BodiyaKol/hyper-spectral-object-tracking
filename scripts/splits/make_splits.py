"""Group-aware, origin-stratified train/val/test split of HOT2026 training videos.

Writes split_manifest.csv, splits.json and split_report.md; exits with code 1
if any check in the report's CHECKS section fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.splits import exit_code, run_splits


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--inventory-dir", type=Path, default=PROJECT_ROOT / "results" / "inventory"
	)
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "splits")
	parser.add_argument(
		"--gt-dir", type=Path, help="raw GT root (default: <inventory-dir>/gt)"
	)
	parser.add_argument("--val-frac", type=float, default=0.1)
	parser.add_argument("--test-frac", type=float, default=0.1)
	parser.add_argument("--seed", type=int, default=2026)
	args = parser.parse_args()
	try:
		result = run_splits(
			args.inventory_dir,
			args.out_dir,
			val_frac=args.val_frac,
			test_frac=args.test_frac,
			seed=args.seed,
			gt_dir=args.gt_dir,
		)
	except (FileNotFoundError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 2
	counts = result["manifest"].groupby(["sensor", "split"]).size().unstack(fill_value=0)
	print(counts.to_string())
	print()
	for line in result["checks"]:
		print(line)
	print(f"\nReport: {result['report']}")
	return exit_code(result)


if __name__ == "__main__":
	sys.exit(main())
