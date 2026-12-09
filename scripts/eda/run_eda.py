"""EDA of HOT2026 training videos from the inventory; writes results/eda.

Outputs: per-sensor tables (CSV), recommended_params.json, plots/*.png and
eda_report.md. Uses effective training/update videos with GT only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.eda import run_eda


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--inventory-dir", type=Path, default=PROJECT_ROOT / "results" / "inventory"
	)
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "eda")
	parser.add_argument(
		"--gt-dir", type=Path, help="raw GT root (default: <inventory-dir>/gt)"
	)
	args = parser.parse_args()
	try:
		result = run_eda(args.inventory_dir, args.out_dir, gt_dir=args.gt_dir)
	except (FileNotFoundError, ValueError) as exc:
		sys.exit(f"error: {exc}")
	print(f"Used {len(result['videos'])} videos; skipped {len(result['warnings'])}")
	for sensor, params in result["params"].items():
		if sensor == "total":
			continue
		print(
			f"{sensor}: max_frame_gap={params['max_frame_gap']} "
			f"frame_stride={params['frame_stride']} "
			f"crop_side_median={params['crop_side_median_px']} px"
		)
	print(f"Report: {result['report']}")


if __name__ == "__main__":
	main()
