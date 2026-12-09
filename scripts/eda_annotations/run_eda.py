from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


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
        default=ROOT / "results/eda_annotations",
    )
    args = parser.parse_args()

    tables = args.output / "tables"
    plots = args.output / "plots"

    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    df = pd.read_csv(args.csv)

    # Parse sequence and frame identifiers
    parsed = df["ID"].str.extract(
        r"^(?P<sensor>[^-]+)-(?P<sequence>.+)_(?P<frame>\d+)$"
    )

    if parsed.isna().any().any():
        raise ValueError("Unexpected ID format")

    df = df.join(parsed)
    df["sensor"] = df["sensor"].str.upper()
    df["frame"] = df["frame"].astype(int)

    df["sequence_id"] = (
        df["sensor"] + "-" + df["sequence"]
    )

    # Bounding box statistics
    coordinates = ["x", "y", "width", "height"]

    df[coordinates] = df[coordinates].apply(
        pd.to_numeric, errors="coerce"
    )

    df["valid_bbox"] = (
        np.isfinite(df[coordinates]).all(axis=1)
        & (df["width"] > 0)
        & (df["height"] > 0)
    )

    df["area"] = (
        df["width"] * df["height"]
    ).where(df["valid_bbox"])

    df["aspect_ratio"] = (
        df["width"] / df["height"]
    ).where(df["valid_bbox"])

    df["center_x"] = (
        df["x"] + df["width"] / 2
    ).where(df["valid_bbox"])

    df["center_y"] = (
        df["y"] + df["height"] / 2
    ).where(df["valid_bbox"])

    # Motion between consecutive frames
    df = df.sort_values(
        ["sequence_id", "frame"]
    )

    groups = df.groupby("sequence_id")

    dx = groups["center_x"].diff()
    dy = groups["center_y"].diff()
    frame_gap = groups["frame"].diff()

    df["motion"] = np.sqrt(
        dx**2 + dy**2
    ).where(frame_gap == 1)

    # Sequence-level statistics
    sequences = df.groupby(
        ["sensor", "sequence", "sequence_id"]
    ).agg(
        frames=("ID", "size"),
        unique_frames=("frame", "nunique"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        valid_boxes=("valid_bbox", "sum"),
        mean_area=("area", "mean"),
        median_area=("area", "median"),
        mean_motion=("motion", "mean"),
    ).reset_index()

    sequences["invalid_boxes"] = (
        sequences["frames"] - sequences["valid_boxes"]
    )

    sequences["missing_frames"] = (
        sequences["last_frame"]
        - sequences["first_frame"]
        + 1
        - sequences["unique_frames"]
    )

    sequences["invalid_bbox_rate"] = (
        sequences["invalid_boxes"]
        / sequences["frames"]
    )

    # Sensor-level statistics
    sensors = sequences.groupby("sensor").agg(
        sequences=("sequence_id", "size"),
        frames=("frames", "sum"),
        valid_boxes=("valid_boxes", "sum"),
        invalid_boxes=("invalid_boxes", "sum"),
        median_sequence_length=("frames", "median"),
    ).reset_index()

    sensors["frame_share"] = (
        sensors["frames"] / len(df)
    )

    # Cross-sensor sequence overlap
    overlap = sequences.groupby("sequence").agg(
        sensor_count=("sensor", "nunique"),
        sensors=("sensor", lambda x: ",".join(sorted(set(x)))),
        frames=("frames", "sum"),
    ).reset_index()

    overlap = overlap[overlap["sensor_count"] > 1]

    # Data quality report
    summary = {
        "total_rows": int(len(df)),
        "total_sequences": int(len(sequences)),
        "unique_sequence_names": int(df["sequence"].nunique()),
        "missing_values": int(
            df[["ID"] + coordinates].isna().sum().sum()
        ),
        "duplicate_ids": int(df["ID"].duplicated().sum()),
        "valid_boxes": int(df["valid_bbox"].sum()),
        "invalid_boxes": int((~df["valid_bbox"]).sum()),
        "negative_position_boxes": int(
            ((df["x"] < 0) | (df["y"] < 0)).sum()
        ),
        "missing_internal_frames": int(
            sequences["missing_frames"].sum()
        ),
        "cross_sensor_sequence_names": int(len(overlap)),
    }

    # Save statistics
    sequences.to_csv(
        tables / "sequence_statistics.csv", index=False
    )

    sensors.to_csv(
        tables / "sensor_statistics.csv", index=False
    )

    overlap.to_csv(
        tables / "cross_sensor_overlap.csv", index=False
    )

    df.loc[~df["valid_bbox"]].to_csv(
        tables / "invalid_annotations.csv", index=False
    )

    df.loc[df["ID"].duplicated(keep=False)].to_csv(
        tables / "duplicate_ids.csv", index=False
    )

    with open(args.output / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Visualization helper
    def save_plot(filename, title, xlabel, ylabel):
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(plots / filename, dpi=150)
        plt.close()

    # 1. Frames per sensor
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=sensors, x="sensor", y="frames"
    )
    save_plot(
        "frames_per_sensor.png",
        "Frames per sensor",
        "Sensor", "Frames"
    )

    # 2. Sequences per sensor
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=sensors, x="sensor", y="sequences"
    )
    save_plot(
        "sequences_per_sensor.png",
        "Sequences per sensor",
        "Sensor", "Sequences"
    )

    # 3. Sequence lengths
    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=sequences,
        x="frames",
        hue="sensor",
        bins=40,
        element="step"
    )
    save_plot(
        "sequence_lengths.png",
        "Sequence length distribution",
        "Frames per sequence", "Count"
    )

    valid = df[df["valid_bbox"]]

    # 4. Bounding box area
    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=valid,
        x="area",
        hue="sensor",
        bins=50,
        log_scale=True,
        element="step"
    )
    save_plot(
        "bbox_area.png",
        "Bounding box area distribution",
        "Area (pixels squared)", "Count"
    )

    # 5. Bounding box dimensions
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=valid.sample(
            min(10000, len(valid)),
            random_state=42
        ),
        x="width",
        y="height",
        hue="sensor",
        alpha=0.35,
        s=15
    )
    save_plot(
        "bbox_dimensions.png",
        "Bounding box dimensions",
        "Width", "Height"
    )

    # 6. Aspect ratio
    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=valid,
        x="aspect_ratio",
        hue="sensor",
        bins=50,
        log_scale=True,
        element="step"
    )
    save_plot(
        "aspect_ratio.png",
        "Bounding box aspect ratio",
        "Width / Height", "Count"
    )

    # 7. Object motion
    plt.figure(figsize=(9, 5))
    sns.boxplot(
        data=df,
        x="sensor",
        y="motion",
        showfliers=False
    )
    save_plot(
        "object_motion.png",
        "Object motion between consecutive frames",
        "Sensor", "Center displacement (pixels)"
    )

    # 8. Invalid annotations
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=sensors,
        x="sensor",
        y="invalid_boxes"
    )
    save_plot(
        "invalid_boxes.png",
        "Invalid bounding boxes per sensor",
        "Sensor", "Invalid boxes"
    )

    print("\nEDA completed successfully.")
    print(json.dumps(summary, indent=2))
    print("\nSensor statistics:")
    print(sensors.to_string(index=False))
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
