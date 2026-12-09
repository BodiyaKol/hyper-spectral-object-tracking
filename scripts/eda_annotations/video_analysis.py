from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/2026training.csv"
OUTPUT = ROOT / "results/eda_annotations/video_analysis"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plots = OUTPUT / "plots"
    plots.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA)

    parsed = df["ID"].str.extract(
        r"^(?P<sensor>[^-]+)-(?P<sequence>.+)_(?P<frame>\d+)$"
    )

    if parsed.isna().any().any():
        raise ValueError("Unexpected ID format")

    df = df.join(parsed)
    df["sensor"] = df["sensor"].str.upper()
    df["frame"] = df["frame"].astype(int)
    df["sequence_id"] = df["sensor"] + "-" + df["sequence"]

    coordinates = ["x", "y", "width", "height"]
    df[coordinates] = df[coordinates].apply(
        pd.to_numeric, errors="coerce"
    )

    df = df.sort_values(["sequence_id", "frame"])

    df["valid"] = (
        np.isfinite(df[coordinates]).all(axis=1)
        & (df["width"] > 0)
        & (df["height"] > 0)
    )

    df["area"] = (
        df["width"] * df["height"]
    ).where(df["valid"])

    df["center_x"] = (
        df["x"] + df["width"] / 2
    ).where(df["valid"])

    df["center_y"] = (
        df["y"] + df["height"] / 2
    ).where(df["valid"])

    df["aspect_ratio"] = (
        df["width"] / df["height"]
    ).where(df["valid"])

    groups = df.groupby("sequence_id")

    frame_gap = groups["frame"].diff()

    dx = groups["center_x"].diff()
    dy = groups["center_y"].diff()

    df["motion"] = np.hypot(dx, dy).where(
        frame_gap == 1
    )

    previous_area = groups["area"].shift()

    df["relative_motion"] = (
        df["motion"] / np.sqrt(previous_area)
    )

    df["scale_change"] = np.abs(
        np.log(df["area"] / previous_area)
    ).where(frame_gap == 1)

    df["aspect_change"] = np.abs(
        np.log(df["aspect_ratio"])
        - np.log(groups["aspect_ratio"].shift())
    ).where(frame_gap == 1)

    videos = df.groupby(
        ["sensor", "sequence_id"]
    ).agg(
        frames=("ID", "size"),
        valid_frames=("valid", "sum"),
        median_area=("area", "median"),
        min_area=("area", "min"),
        max_area=("area", "max"),
        mean_motion=("motion", "mean"),
        p95_motion=("motion", lambda x: x.quantile(0.95)),
        mean_relative_motion=("relative_motion", "mean"),
        mean_scale_change=("scale_change", "mean"),
        mean_aspect_change=("aspect_change", "mean"),
        motion_pairs=("motion", "count"),
    ).reset_index()

    videos["scale_variation"] = (
        videos["max_area"] / videos["min_area"]
    )

    videos["invalid_rate"] = (
        1 - videos["valid_frames"] / videos["frames"]
    )

    # Relative difficulty indicators, not model performance
    indicators = [
        "mean_relative_motion",
        "mean_scale_change",
        "mean_aspect_change",
        "invalid_rate",
    ]

    videos["difficulty_proxy"] = np.nan

    for sensor, subset in videos.groupby("sensor"):
        eligible = subset.dropna(subset=indicators)

        ranks = eligible[indicators].rank(pct=True)

        videos.loc[
            eligible.index, "difficulty_proxy"
        ] = ranks.mean(axis=1)

    sensor_stats = videos.groupby("sensor").agg(
        sequences=("sequence_id", "size"),
        total_frames=("frames", "sum"),
        median_length=("frames", "median"),
        median_bbox_area=("median_area", "median"),
        median_motion=("mean_motion", "median"),
        median_relative_motion=("mean_relative_motion", "median"),
        median_scale_change=("mean_scale_change", "median"),
        median_scale_variation=("scale_variation", "median"),
        median_aspect_change=("mean_aspect_change", "median"),
        motion_pairs=("motion_pairs", "sum"),
    ).reset_index()

    videos.to_csv(
        OUTPUT / "video_statistics.csv", index=False
    )

    sensor_stats.to_csv(
        OUTPUT / "sensor_comparison.csv", index=False
    )

    difficult = (
        videos.dropna(subset=["difficulty_proxy"])
        .sort_values("difficulty_proxy", ascending=False)
        .groupby("sensor")
        .head(10)
    )

    difficult.to_csv(
        OUTPUT / "challenging_sequences.csv", index=False
    )

    metrics = {
        "median_area": "Median bounding box area",
        "mean_motion": "Mean object displacement",
        "mean_relative_motion": "Relative object motion",
        "mean_scale_change": "Frame-to-frame scale change",
        "scale_variation": "Scale variation within sequences",
        "mean_aspect_change": "Aspect ratio change",
    }

    for column, title in metrics.items():
        plt.figure(figsize=(9, 5))

        sns.boxplot(
            data=videos,
            x="sensor",
            y=column,
            showfliers=False,
        )

        plt.title(title)
        plt.xlabel("Sensor")
        plt.ylabel(title)
        plt.tight_layout()

        plt.savefig(
            plots / f"{column}.png", dpi=150
        )

        plt.close()

    print("\nVIDEO ANALYSIS COMPLETED")
    print("\nSENSOR COMPARISON:")
    print(sensor_stats.round(4).to_string(index=False))

    print("\nTOP CHALLENGING SEQUENCES PER SENSOR:")
    print(
        difficult[
            ["sensor", "sequence_id", "difficulty_proxy"]
        ].round(4).to_string(index=False)
    )

    print(f"\nResults saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
