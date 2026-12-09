import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SENSOR_DIRS = {
    "VIS": "HSI-VIS",
    "NIR": "HSI-NIR",
    "REDNIR": "HSI-RedNIR",
}

FRAME_EXTENSIONS = {".png", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "data/raw/HOT2026/training",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=ROOT / "results/eda_annotations/splits",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/eda_split",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.source.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {args.source}"
        )

    if not args.dry_run and args.output.exists():
        raise FileExistsError(
            "Output already exists. Choose a new output directory."
        )

    plan = []
    problems = []
    seen_groups = {}
    seen_sources = set()

    for split in ["train", "val"]:
        manifest = args.splits / split / "sequences.csv"
        sequences = pd.read_csv(manifest)

        for row in sequences.itertuples(index=False):
            sensor = str(row.sensor).upper()
            group = str(row.group)
            prefix = sensor + "-"
            sequence_id = str(row.sequence_id)

            if sensor not in SENSOR_DIRS:
                problems.append(f"Unknown sensor: {sensor}")
                continue

            if not sequence_id.startswith(prefix):
                problems.append(f"Invalid sequence ID: {sequence_id}")
                continue

            sequence = sequence_id[len(prefix):]

            if Path(sequence).name != sequence or sequence in {".", ".."}:
                problems.append(f"Invalid sequence name: {sequence}")
                continue

            if group in seen_groups and seen_groups[group] != split:
                raise ValueError(f"Group leakage: {group}")

            seen_groups[group] = split

            source = (
                args.source
                / SENSOR_DIRS[sensor]
                / sequence
            )

            destination = (
                args.output
                / split
                / SENSOR_DIRS[sensor]
                / sequence
            )

            if not source.is_dir():
                problems.append(f"Missing sequence: {source}")
                continue

            annotation = source / "groundtruth_rect.txt"

            if not annotation.is_file():
                problems.append(f"Missing annotation: {annotation}")
                continue

            frames = sorted(
                p for p in source.iterdir()
                if p.is_file()
                and p.suffix.lower() in FRAME_EXTENSIONS
            )

            if not frames:
                problems.append(f"No HSI frames: {source}")
                continue

            boxes = [
                line for line in annotation.read_text().splitlines()
                if line.strip()
            ]

            if len(frames) != len(boxes):
                problems.append(
                    f"Frame/annotation mismatch: {source} "
                    f"({len(frames)} frames, {len(boxes)} boxes)"
                )
                continue

            resolved = source.resolve()

            if resolved in seen_sources:
                problems.append(f"Repeated source: {source}")
                continue

            seen_sources.add(resolved)

            plan.append({
                "split": split,
                "sensor": sensor,
                "sequence": sequence,
                "source": source,
                "destination": destination,
                "files": frames + [annotation],
                "frames": len(frames),
            })

    if problems:
        for problem in problems:
            print(problem)

        raise RuntimeError(
            f"Dataset verification failed: {len(problems)} problems."
        )

    if not plan:
        raise RuntimeError("No sequences found")

    report = []

    for item in plan:
        destination = item["destination"]

        if not args.dry_run:
            destination.mkdir(parents=True, exist_ok=False)

            for file in item["files"]:
                (destination / file.name).symlink_to(
                    file.resolve()
                )

        report.append({
            "split": item["split"],
            "sensor": item["sensor"],
            "sequence": item["sequence"],
            "frames": item["frames"],
        })

    report = pd.DataFrame(report)

    summary = report.groupby(
        ["split", "sensor"]
    ).agg(
        sequences=("sequence", "size"),
        frames=("frames", "sum"),
    )

    print(summary.to_string())

    if args.dry_run:
        print("\nDry run completed. No files created.")
    else:
        report.to_csv(
            args.output / "preparation_report.csv",
            index=False,
        )
        print("\nDataset preparation completed.")
        print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
