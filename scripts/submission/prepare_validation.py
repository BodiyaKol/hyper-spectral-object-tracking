"""Prepare the HOT2026 validation videos as numbered JPGs for RGB trackers (CPU).

Per video of sample_submission.csv: copy the official false-color JPGs when Drive
has all frames, otherwise render false color from the HSI mosaics. Writes
OUT/<sensor>/<sequence>/{00000001.jpg, ..., init_rect.txt, prep.json} and
OUT/manifest.csv; resumable. Exits with code 1 if a CHECK fails.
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
from hsi_tracking.data.validation_prep import run_prepare


def _csv_list(value: str) -> list[str]:
	return [item.strip() for item in value.split(",") if item.strip()]


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--sample", type=Path, required=True, help="sample_submission.csv")
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument(
		"--listing",
		type=Path,
		default=PROJECT_ROOT / "results" / "inventory" / "listing.json",
		help="rclone lsjson listing (default: results/inventory/listing.json if it exists, "
		"otherwise validation/ is listed on Drive, which takes a few minutes)",
	)
	parser.add_argument(
		"--render-all",
		action="store_true",
		help="also render FC-backed videos from HSI into OUT/_rendered/ for comparison",
	)
	parser.add_argument("--videos", type=_csv_list, help="only these video IDs, e.g. nir-bee3")
	parser.add_argument("--limit", type=int, help="only the first N sample videos")
	parser.add_argument("--workers", type=int, default=4, help="videos in parallel")
	parser.add_argument("--frame-workers", type=int, default=4, help="frames in parallel per video")
	parser.add_argument("--backend", choices=("http", "cat"), default="http")
	parser.add_argument("--server-timeout", type=float, default=180.0)
	parser.add_argument("--remote", default=DEFAULT_REMOTE)
	parser.add_argument("--root-folder-id", default=HOT2026_ROOT_FOLDER_ID)
	args = parser.parse_args()

	lister = RcloneRemote(remote=args.remote, root_folder_id=args.root_folder_id)
	try:
		if args.listing and args.listing.is_file():
			print(f"Using listing {args.listing}")
			entries = json.loads(args.listing.read_text(encoding="utf-8"))
		else:
			print("Listing validation/ on Drive (a few minutes)...")
			entries = lister.list_recursive("validation")
		if args.backend == "http":
			remote = RcloneHttpRemote(
				remote=args.remote,
				root_folder_id=args.root_folder_id,
				startup_timeout=args.server_timeout,
			)
			print("Starting rclone serve http (takes ~30-40 s)...")
			context = remote
		else:
			remote, context = lister, contextlib.nullcontext()
		with context:
			results = run_prepare(
				remote,
				entries,
				args.sample,
				args.out,
				render_all=args.render_all,
				workers=args.workers,
				frame_workers=args.frame_workers,
				videos=args.videos,
				limit=args.limit,
			)
	except (RcloneError, FileNotFoundError, ValueError) as exc:
		print(f"error: {exc}", file=sys.stderr)
		return 2
	sources = {}
	for row in results["manifest"]:
		sources[row["source"]] = sources.get(row["source"], 0) + 1
	print(
		f"Prepared {results['prepared']}, skipped {results['skipped']}, "
		f"errors {len(results['errors'])}; sources: {sources}"
	)
	for error in results["errors"]:
		print(f"  {error}")
	for line in results["checks"]:
		print(line)
	limited = bool(args.videos or args.limit)
	failed = any(line.startswith("FAIL") for line in results["checks"])
	# With --videos/--limit the "all sample videos" check is expected to fail.
	return int(bool(results["errors"]) or (failed and not limited))


if __name__ == "__main__":
	sys.exit(main())
