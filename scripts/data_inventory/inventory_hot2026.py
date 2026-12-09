"""Inventory the HOT2026 dataset from Google Drive (via rclone) or a local copy.

Subcommands:
	list      Drive metadata only -> listing.json + listing.csv
	download  rclone copy of whole sensor folders (false color by default)
	inspect   read each video's file list, bbox file and first-frame header
	          -> inventory.csv + gt/<split>/<sensor_folder>/<sequence>.txt (resumable);
	          --local-root reads a local copy instead of Drive
	summary   aggregate -> summary.json, sequences.csv and printed tables
	gt-csv    compare/restore GT from data/2026training.csv -> gt_csv_report.md

Recommended: download the false-color folders, then `inspect --local-root`;
inspect HSI remotely only with --per-sensor 2. See docs/data_inventory.md.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hsi_tracking.data.gt_csv import RESTORED_FILE, apply_csv_gt, run_gt_csv
from hsi_tracking.data.inventory import (
	SENSOR_NAMES,
	download_plan,
	load_listing,
	run_inspect,
	run_list,
	run_summary,
)
from hsi_tracking.data.remote_drive import (
	DEFAULT_REMOTE,
	HOT2026_ROOT_FOLDER_ID,
	RcloneError,
	RcloneHttpRemote,
	RcloneRemote,
)

DEFAULT_DEST = PROJECT_ROOT / "data" / "raw" / "HOT2026"


def _csv_list(value: str) -> list[str]:
	return [item.strip() for item in value.split(",") if item.strip()]


def _ensure_listing(remote: RcloneRemote, out_dir: Path) -> list[dict]:
	try:
		return load_listing(out_dir)
	except FileNotFoundError:
		print("No listing.json yet; running `list` first")
		return run_list(remote, out_dir)


def _print_summary(summary: dict) -> None:
	import pandas as pd

	groups = pd.DataFrame(summary["groups"])
	if groups.empty:
		print("No videos found.")
		return
	columns = [
		"split",
		"sensor_folder",
		"videos",
		"folders",
		"inspected",
		"broken",
		"errors",
		"frames",
		"gb",
		"with_groundtruth",
		"with_init_rect",
		"bit_depths",
		"frame_sizes",
	]
	with pd.option_context("display.width", 220, "display.max_colwidth", 40):
		print(groups[columns].to_string(index=False))
		print(f"\nVideos: {summary['n_videos']}")

		update = pd.DataFrame(summary["update"])
		if not update.empty:
			counts = update.groupby(["sensor_folder", "status"]).size().unstack(fill_value=0)
			print("\nUpdate videos (replaces = same name exists in training):")
			print(counts.to_string())
			changed = update[update["gt_changed"].eq(True)]  # None (not inspected) does not match
			if not changed.empty:
				print(f"GT changed in {len(changed)} replaced videos")

	print(f"\nGT source per sequence: {summary['gt_source_counts']}")
	print(f"Origins (training/update): {summary['origin_counts']}")
	for item in summary["origin_fuzzy_matches"]:
		print(
			f"  fuzzy origin: {item['sensor']}/{item['sequence']} ~ readme "
			f"{item['readme_name']} -> {item['origin']}"
		)
	print(f"Superseded by update: {len(summary['superseded'])}")
	if summary["broken"]:
		print(f"Broken links (dangling shortcuts): {', '.join(summary['broken'])}")
	mismatches = summary["frame_count_mismatches"]
	print(f"HSI/false-color frame count mismatches: {len(mismatches)}")
	for item in mismatches[:10]:
		print(
			f"  {item['split']}/{item['sensor']}/{item['sequence']}: "
			f"HSI {item['n_frames_hsi']} vs false color {item['n_frames_false_color']}"
		)
	print(f"Cross-sensor scenes: {len(summary['cross_sensor_scenes'])}")
	multi = [group for group in summary["scene_groups"] if group["n_videos"] > 1]
	print(f"Scene groups with >1 video: {len(multi)} of {len(summary['scene_groups'])}")
	for group in multi[:15]:
		where = f"{group['sensors']} {group['splits']}"
		print(f"  {group['scene']}: {group['n_videos']} videos {where}")
	if summary["extra_files"]:
		print(f"\nOther files: {len(summary['extra_files'])}")
		for item in summary["extra_files"][:20]:
			print(f"  {item['remote_path']} ({item['archive_bytes']} bytes)")


def _run_download(args, remote: RcloneRemote, out_dir: Path) -> None:
	plan = download_plan(
		_ensure_listing(remote, out_dir),
		splits=args.splits,
		sensors=args.sensors,
		false_color_only=args.false_color_only,
	)
	if not plan:
		print("Nothing to download for these options.")
		return
	total = sum(item["bytes"] for item in plan)
	print(f"Download plan -> {args.dest}")
	for item in plan:
		print(f"  {item['remote_folder']}: {item['videos']} videos, {item['bytes'] / 1e9:.1f} GB")
	print(f"Total: {total / 1e9:.1f} GB")
	for item in plan:
		destination = args.dest / item["remote_folder"]
		command = remote.copy(
			item["remote_folder"],
			destination,
			transfers=args.transfers,
			checkers=args.checkers,
			dry_run=args.dry_run,
		)
		if args.dry_run:
			print(" ".join(command))


def main() -> None:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawTextHelpFormatter
	)
	parser.add_argument("--remote", default=DEFAULT_REMOTE, help="rclone remote name")
	parser.add_argument("--root-folder-id", default=HOT2026_ROOT_FOLDER_ID)
	parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "inventory")
	commands = parser.add_subparsers(dest="command", required=True)
	commands.add_parser("list", help="save the Drive listing (metadata only)")

	download = commands.add_parser("download", help="rclone copy of sensor folders")
	download.add_argument("--splits", type=_csv_list, default=["training", "update"])
	download.add_argument("--sensors", type=_csv_list, default=list(SENSOR_NAMES))
	download.add_argument(
		"--false-color-only",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="copy only false-color folders (default); --no-false-color-only adds HSI",
	)
	download.add_argument("--dest", type=Path, default=DEFAULT_DEST)
	download.add_argument("--transfers", type=int, default=16)
	download.add_argument("--checkers", type=int, default=16)
	download.add_argument(
		"--dry-run", action="store_true", help="print the plan and commands only"
	)

	inspect = commands.add_parser("inspect", help="inspect videos (remote or --local-root)")
	inspect.add_argument("--splits", type=_csv_list, default=["training", "update", "validation"])
	inspect.add_argument("--sensors", type=_csv_list, default=list(SENSOR_NAMES))
	inspect.add_argument("--include-false-color", action="store_true")
	inspect.add_argument(
		"--local-root",
		type=Path,
		help="read zips/video folders under this local copy instead of Drive (no rclone)",
	)
	inspect.add_argument(
		"--per-sensor",
		type=int,
		help="only the first N videos of each split/sensor folder (e.g. 2 for remote HSI checks)",
	)
	inspect.add_argument("--limit", type=int, help="inspect at most N videos in this run")
	inspect.add_argument("--workers", type=int, default=8)
	inspect.add_argument(
		"--decode-frame",
		"--sample-values",
		dest="decode_frame",
		action="store_true",
		help="fully decode the first HSI frame: value_min/max/p99 and effective_bits "
		"(remote: one full frame per video; skipped for false color)",
	)
	inspect.add_argument(
		"--only-missing-gt",
		action="store_true",
		help="only HSI videos whose sequence has no GT yet from HSI or false color "
		"(update versions win over training)",
	)
	inspect.add_argument(
		"--backend",
		choices=("http", "cat"),
		default="http",
		help="remote reads: one `rclone serve http` process (default, fast) "
		"or one `rclone cat` process per read",
	)
	inspect.add_argument(
		"--server-timeout",
		type=float,
		default=180.0,
		help="seconds to wait for `rclone serve http` to start (it takes ~30-40 s)",
	)

	summary = commands.add_parser(
		"summary", help="write summary.json/sequences.csv and print tables"
	)
	gt_csv = commands.add_parser(
		"gt-csv", help="compare/restore GT from the challenge CSV, flag annotation anomalies"
	)
	gt_csv.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "2026training.csv")
	gt_csv.add_argument("--gt-dir", type=Path, help="raw GT root (default: <out-dir>/gt)")
	summary.add_argument(
		"--local-root",
		type=Path,
		help="also read readme.txt files (video origins) from this local copy",
	)
	args = parser.parse_args()

	remote = RcloneRemote(remote=args.remote, root_folder_id=args.root_folder_id)
	out_dir = args.out_dir.expanduser().resolve()
	try:
		if args.command == "list":
			rows = run_list(remote, out_dir)
			kinds = {kind: sum(row["kind"] == kind for row in rows) for kind in ("zip", "folder")}
			print(
				f"Listed {len(rows)} entries ({kinds['zip']} zip archives, "
				f"{kinds['folder']} unpacked video folders) -> {out_dir}"
			)
		elif args.command == "download":
			args.dest = args.dest.expanduser().resolve()
			_run_download(args, remote, out_dir)
		elif args.command == "inspect":
			local_root = args.local_root.expanduser().resolve() if args.local_root else None
			if local_root is None:
				_ensure_listing(remote, out_dir)
			reader = None
			if local_root is None:
				reader = remote
				if args.backend == "http":
					reader = RcloneHttpRemote(
						remote=args.remote,
						root_folder_id=args.root_folder_id,
						startup_timeout=args.server_timeout,
					)
					print("Starting rclone serve http (takes ~30-40 s)...")
			with reader if isinstance(reader, RcloneHttpRemote) else contextlib.nullcontext():
				written = run_inspect(
					reader,
					out_dir,
					splits=args.splits,
					sensors=args.sensors,
					# A local copy is usually the false-color download, so include it there.
					include_false_color=args.include_false_color or local_root is not None,
					limit=args.limit,
					workers=args.workers,
					sample_values=args.decode_frame,
					local_root=local_root,
					per_sensor=args.per_sensor,
					only_missing_gt=args.only_missing_gt,
				)
			errors = sum(1 for row in written if row.get("error"))
			broken = sum(1 for row in written if row.get("broken"))
			print(
				f"Inspected {len(written)} videos ({errors} with errors, "
				f"{broken} broken links) -> {out_dir}"
			)
		elif args.command == "gt-csv":
			result = run_gt_csv(args.csv, out_dir, args.gt_dir)
			print(
				f"CSV videos: {len(result['videos'])}, unmatched: {len(result['unmatched_csv'])}, "
				f"compared: {len(result['comparisons'])}, restored: {len(result['restored'])}, "
				f"not restored: {len(result['not_restored'])}, "
				f"sequences with anomalies: {len(result['anomalies'])}"
			)
			for line in result["checks"]:
				print(line)
			print(f"Report: {out_dir / 'gt_csv_report.md'}")
		else:
			local_root = args.local_root.expanduser().resolve() if args.local_root else None
			_print_summary(run_summary(out_dir, local_root=local_root))
			# summary rewrites sequences.csv: re-apply CSV-restored GT and anomaly counts.
			applied = apply_csv_gt(out_dir)
			if (out_dir / RESTORED_FILE).is_file():
				print(f"Re-applied CSV GT for {len(applied['restored'])} sequences")
			print(f"\nSaved {out_dir / 'summary.json'} and {out_dir / 'sequences.csv'}")
	except (RcloneError, FileNotFoundError) as exc:
		sys.exit(f"error: {exc}")


if __name__ == "__main__":
	main()
