"""Compact HOT2026 subset of original HSI frames for Kaggle.

Subcommands:
	plan    choose frames per video within a per-sensor budget -> results/subset/plan.json
	build   copy the chosen PNG frames byte for byte from Drive, write GT/frame_index/meta
	verify  check a built folder; exit code 1 on any FAIL
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.data.remote_drive import (
	DEFAULT_REMOTE,
	HOT2026_ROOT_FOLDER_ID,
	RcloneError,
	RcloneHttpRemote,
	RcloneRemote,
)
from hsi_tracking.data.subset import (
	exit_code,
	load_plan_inputs,
	make_plan,
	run_build,
	run_verify,
	write_plan,
)


def _csv_list(value: str) -> list[str]:
	return [item.strip() for item in value.split(",") if item.strip()]


def _plan(args) -> int:
	params = json.loads(args.params.read_text(encoding="utf-8"))
	videos = load_plan_inputs(args.manifest, args.inventory_dir, args.gt_dir)
	plan = make_plan(
		videos,
		params,
		budget_gb=args.budget_gb,
		val_frames=args.val_frames,
		window=args.window,
		include_test=args.include_test,
		test_frames=args.test_frames,
		sensors=args.sensors,
	)
	plan_path, report_path = write_plan(plan, args.out_dir)
	for sensor, info in plan["sensors"].items():
		print(f"{sensor}: {len(info['videos'])} videos, {info['estimated_bytes'] / 1e9:.2f} GB")
	for line in plan["checks"]:
		print(line)
	print(f"Plan: {plan_path}\nReport: {report_path}")
	return exit_code(plan["checks"])


def _build(args) -> int:
	plan = json.loads(args.plan.read_text(encoding="utf-8"))
	if args.backend == "http":
		remote = RcloneHttpRemote(
			remote=args.remote,
			root_folder_id=args.root_folder_id,
			startup_timeout=args.server_timeout,
		)
		print("Starting rclone serve http (takes ~30-40 s)...")
		context = remote
	else:
		remote = RcloneRemote(remote=args.remote, root_folder_id=args.root_folder_id)
		context = contextlib.nullcontext()
	with context:
		results = run_build(
			plan,
			args.out,
			remote,
			sensors=args.sensors,
			workers=args.workers,
			kaggle_user=args.kaggle_user,
			videos=args.videos,
			limit=args.limit,
			frame_workers=args.frame_workers,
		)
	print(
		f"Built {results['built']}, skipped {results['skipped']} (already complete), "
		f"errors {len(results['errors'])}; manifest: {len(results['manifest'])} videos"
	)
	for error in results["errors"]:
		print(f"  {error}")
	print(f"Kaggle metadata: {results['kaggle_metadata']}")
	return int(bool(results["errors"]))


def _verify(args) -> int:
	result = run_verify(args.out)
	for line in result["checks"]:
		print(line)
	print(f"{result['videos']} videos, {result['total_bytes'] / 1e9:.2f} GB")
	return exit_code(result["checks"])


def main() -> int:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawTextHelpFormatter
	)
	commands = parser.add_subparsers(dest="command", required=True)

	plan = commands.add_parser("plan", help="choose frames within a budget")
	plan.add_argument(
		"--manifest", type=Path, default=PROJECT_ROOT / "results/splits/split_manifest.csv"
	)
	plan.add_argument(
		"--params", type=Path, default=PROJECT_ROOT / "results/eda/recommended_params.json"
	)
	plan.add_argument("--inventory-dir", type=Path, default=PROJECT_ROOT / "results/inventory")
	plan.add_argument("--gt-dir", type=Path, help="raw GT root (default: <inventory-dir>/gt)")
	plan.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/subset")
	plan.add_argument("--sensors", type=_csv_list, help="e.g. NIR,RedNIR (default: all)")
	plan.add_argument("--budget-gb", type=float, default=18.0, help="per sensor, train + val")
	plan.add_argument("--val-frames", type=int, default=150)
	plan.add_argument("--window", type=int, default=4, help="frames per train window")
	plan.add_argument("--include-test", action="store_true")
	plan.add_argument(
		"--test-frames", type=int, default=0, help="with --include-test: first N frames (0 = all)"
	)

	build = commands.add_parser("build", help="copy the planned frames from Drive")
	build.add_argument("--plan", type=Path, default=PROJECT_ROOT / "results/subset/plan.json")
	build.add_argument("--out", type=Path, required=True)
	build.add_argument("--sensors", type=_csv_list)
	build.add_argument(
		"--videos", type=_csv_list, help="only these sequence names (as in plan.json)"
	)
	build.add_argument(
		"--limit", type=int, help="only the first N videos of each (sensor, split), plan order"
	)
	build.add_argument("--workers", type=int, default=8, help="videos built in parallel")
	build.add_argument(
		"--frame-workers",
		type=int,
		default=4,
		help="frames fetched in parallel per video (total requests in flight: workers x this)",
	)
	build.add_argument("--backend", choices=("http", "cat"), default="http")
	build.add_argument("--server-timeout", type=float, default=180.0)
	build.add_argument("--remote", default=DEFAULT_REMOTE)
	build.add_argument("--root-folder-id", default=HOT2026_ROOT_FOLDER_ID)
	build.add_argument(
		"--kaggle-user", default="<USERNAME>", help="Kaggle user name for dataset-metadata.json"
	)

	verify = commands.add_parser("verify", help="check a built subset")
	verify.add_argument("--out", type=Path, required=True)

	args = parser.parse_args()
	try:
		if args.command == "plan":
			return _plan(args)
		if args.command == "build":
			return _build(args)
		return _verify(args)
	except (RcloneError, FileNotFoundError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 2


if __name__ == "__main__":
	sys.exit(main())
