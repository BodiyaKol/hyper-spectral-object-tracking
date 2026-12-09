import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "data/2026training.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/eda_annotations/splits",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=500,
    )

    args = parser.parse_args()

    if not 0 < args.val_size < 1:
        raise ValueError("val-size must be between 0 and 1")

    if args.trials < 1:
        raise ValueError("trials must be positive")

    args.output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    parsed = df["ID"].str.extract(
        r"^(?P<sensor>[^-]+)-(?P<sequence>.+)_(?P<frame>\d+)$"
    )

    if parsed.isna().any().any():
        raise ValueError("Unexpected ID format")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate IDs found")

    df = df.join(parsed)
    df["sensor"] = df["sensor"].str.upper()
    df["frame"] = df["frame"].astype(int)

    df["sequence_id"] = (
        df["sensor"] + "-" + df["sequence"]
    )

    df["group"] = (
        df["sequence"].str.strip().str.lower()
    )

    # Bounding box validity
    coordinates = ["x", "y", "width", "height"]

    df[coordinates] = df[coordinates].apply(
        pd.to_numeric, errors="coerce"
    )

    df["valid_bbox"] = (
        np.isfinite(df[coordinates]).all(axis=1)
        & (df["width"] > 0)
        & (df["height"] > 0)
    )

    sequences = df.groupby(
        ["sensor", "sequence_id", "group"]
    ).agg(
        frames=("ID", "size"),
        valid_boxes=("valid_bbox", "sum"),
    ).reset_index()

    sensors = sorted(sequences["sensor"].unique())

    total_frames = sequences.groupby(
        "sensor"
    )["frames"].sum().reindex(sensors)

    total_sequences = sequences.groupby(
        "sensor"
    ).size().reindex(sensors)

    splitter = GroupShuffleSplit(
        n_splits=args.trials,
        test_size=args.val_size,
        random_state=args.seed,
    )

    best_score = float("inf")
    best_train = None
    best_val = None

    # Search for a balanced group-level split
    for train_idx, val_idx in splitter.split(
        sequences,
        groups=sequences["group"],
    ):
        train = sequences.iloc[train_idx]
        val = sequences.iloc[val_idx]

        val_frames = val.groupby(
            "sensor"
        )["frames"].sum().reindex(
            sensors, fill_value=0
        )

        val_sequences = val.groupby(
            "sensor"
        ).size().reindex(
            sensors, fill_value=0
        )

        if (val_sequences == 0).any():
            continue

        if (val_sequences == total_sequences).any():
            continue

        frame_error = np.abs(
            val_frames / total_frames - args.val_size
        ).mean()

        sequence_error = np.abs(
            val_sequences / total_sequences
            - args.val_size
        ).mean()

        overall_error = abs(
            val["frames"].sum()
            / sequences["frames"].sum()
            - args.val_size
        )

        score = (
            frame_error
            + sequence_error
            + overall_error
        )

        if score < best_score:
            best_score = float(score)
            best_train = train.copy()
            best_val = val.copy()

    if best_train is None:
        raise RuntimeError("No suitable split found")

    train_groups = set(best_train["group"])
    val_groups = set(best_val["group"])

    # Check for data leakage
    assert train_groups.isdisjoint(val_groups)

    assert (
        train_groups | val_groups
        == set(sequences["group"])
    )

    train_df = df[
        df["group"].isin(train_groups)
    ].copy()

    val_df = df[
        df["group"].isin(val_groups)
    ].copy()

    assert set(train_df["ID"]).isdisjoint(
        set(val_df["ID"])
    )

    assert len(train_df) + len(val_df) == len(df)

    for name, subset, seq_subset in [
        ("train", train_df, best_train),
        ("val", val_df, best_val),
    ]:
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=True)

        subset.sort_values(
            ["sensor", "sequence_id", "frame"]
        ).to_csv(
            folder / "annotations.csv",
            index=False,
        )

        seq_subset.to_csv(
            folder / "sequences.csv",
            index=False,
        )

        for sensor in sensors:
            sensor_folder = folder / sensor
            sensor_folder.mkdir(
                parents=True, exist_ok=True
            )

            subset[
                subset["sensor"] == sensor
            ].to_csv(
                sensor_folder / "annotations.csv",
                index=False,
            )

            sensor_sequences = seq_subset[
                seq_subset["sensor"] == sensor
            ]

            sensor_sequences.to_csv(
                sensor_folder / "sequences.csv",
                index=False,
            )

    # Split statistics
    combined = pd.concat([
        best_train.assign(split="train"),
        best_val.assign(split="val"),
    ])

    statistics = combined.groupby(
        ["split", "sensor"]
    ).agg(
        sequences=("sequence_id", "size"),
        groups=("group", "nunique"),
        frames=("frames", "sum"),
        valid_boxes=("valid_boxes", "sum"),
    ).reset_index()

    statistics.to_csv(
        args.output / "split_statistics.csv",
        index=False,
    )

    summary = {
        "seed": args.seed,
        "trials": args.trials,
        "target_val_fraction": args.val_size,
        "actual_val_fraction": len(val_df) / len(df),
        "train_frames": len(train_df),
        "val_frames": len(val_df),
        "train_sequences": len(best_train),
        "val_sequences": len(best_val),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": len(
            train_groups & val_groups
        ),
        "balance_score": best_score,
    }

    with open(
        args.output / "split_summary.json", "w"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nSplit completed successfully.")
    print(json.dumps(summary, indent=2))
    print("\nSplit statistics:")
    print(statistics.to_string(index=False))
    print("\nGroup leakage checks passed.")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
