import re
from pathlib import Path

import numpy as np
import pytest
from conftest import moving_boxes

from hsi_tracking.data.gt_csv import (
    CsvVideo,
    anomaly_mask,
    match_videos,
    parse_csv,
    run_gt_csv,
    split_id,
)
from hsi_tracking.data.inventory import read_rows_csv
from hsi_tracking.data.subset import SubsetVideo, train_selection
from hsi_tracking.eda import load_videos

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path, videos):
    """videos: {csv video id: [(index, (x, y, w, h)), ...]}"""
    lines = ["ID,x,y,width,height"]
    for video, rows in videos.items():
        lines += [f"{video}_{index},{x:g},{y:g},{w:g},{h:g}" for index, (x, y, w, h) in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _csv_video(name, rows, sensor=None):
    return CsvVideo(
        csv_id=name,
        name=name,
        sensor=sensor,
        indices=np.arange(1, rows + 1),
        boxes=np.zeros((rows, 4)),
    )


def test_split_id_uses_last_underscore_and_sensor_prefix():
    assert split_id("nir-paper_crane_12") == ("nir-paper_crane", "NIR", "paper_crane", 12)
    assert split_id("rednir-ball&mirror10_7") == ("rednir-ball&mirror10", "RedNIR", "ball&mirror10", 7)
    assert split_id("VIS-Rubber_duck_3") == ("VIS-Rubber_duck", "VIS", "Rubber_duck", 3)
    assert split_id("toy_car2_3") == ("toy_car2", None, "toy_car2", 3)
    with pytest.raises(ValueError):
        split_id("no-index")


def test_parse_csv_sorts_by_index_and_counts_gaps(tmp_path):
    path = _write_csv(
        tmp_path / "gt.csv",
        {"nir-a": [(3, (3, 0, 1, 1)), (1, (1, 0, 1, 1)), (2, (2, 0, 1, 1)), (7, (7, 0, 1, 1))]},
    )

    (video,) = parse_csv(path)

    assert video.indices.tolist() == [1, 2, 3, 7]
    assert video.boxes[:, 0].tolist() == [1, 2, 3, 7]
    assert (video.n_gaps, video.missing_indices) == (1, 3)


def test_match_sensor_by_frame_count_single_name_and_ambiguous():
    sequences = [
        {"split": "training", "sensor": "VIS", "sequence": "duck", "n_frames_hsi": 3},
        {"split": "training", "sensor": "RedNIR", "sequence": "duck", "n_frames_hsi": 5},
        {"split": "training", "sensor": "VIS", "sequence": "Cat", "n_frames_hsi": 9},
    ]
    videos = [
        _csv_video("duck", 5),
        _csv_video("duck", 4),
        _csv_video("cat", 2),
        _csv_video("ghost", 2, sensor="NIR"),
    ]

    match_videos(videos, sequences)

    assert videos[0].matched_sensor == "RedNIR"  # 5 rows == RedNIR archive frames
    assert videos[1].matched_sensor is None and videos[1].match_note.startswith("ambiguous")
    assert videos[2].matched_sensor == "VIS"  # the name exists for one sensor only
    assert videos[3].matched_sensor is None and "no NIR sequence" in videos[3].match_note


def test_anomaly_mask_flags_area_and_center_jumps():
    boxes = moving_boxes(10, step=1.0, size=10.0)
    boxes[3] = (13.0, 10.0, 40.0, 40.0)  # area x16
    boxes[6] = (66.0, 10.0, 10.0, 10.0)  # center jumps 50 px > 2 * 10
    boxes[8] = (18.0, 10.0, 0.0, 10.0)  # invalid, never anomalous

    mask = anomaly_mask(boxes)

    assert mask[3] and mask[6]
    assert not mask[[0, 1, 2, 5, 8]].any()
    assert not anomaly_mask(moving_boxes(20, step=1.0)).any()


def test_subset_window_never_starts_on_anomalous_frame():
    boxes = np.array(moving_boxes(100, step=0.0, size=10.0), dtype=float)
    boxes[45] = (60.0, 10.0, 10.0, 10.0)  # jump away (45) and back (46): both anomalous
    video = SubsetVideo("VIS", "v", "train", "hot2026", "training", "v.zip", 1000, boxes, 512, 256)

    windows, _ = train_selection(video, 3, 4, 3)

    assert [window[0] for window in windows] == [0, 44, 90]


def test_run_gt_csv_compares_restores_and_reports(make_inventory, tmp_path):
    root = make_inventory(
        [
            {"sensor": "VIS", "sequence": "same", "boxes": moving_boxes(5)},
            {"sensor": "VIS", "sequence": "changed", "boxes": moving_boxes(5)},
            {"sensor": "NIR", "sequence": "initonly", "boxes": moving_boxes(1), "has_groundtruth": False, "n_frames": 6},
            {"sensor": "NIR", "sequence": "gappy", "boxes": moving_boxes(1), "has_groundtruth": False, "n_frames": 3},
            {"sensor": "NIR", "sequence": "short", "boxes": moving_boxes(1), "has_groundtruth": False, "n_frames": 10},
            {"sensor": "RedNIR", "sequence": "nocsv", "boxes": moving_boxes(4)},
        ]
    )
    shifted = [(x + 2, y, w, h) for x, y, w, h in moving_boxes(5)]
    csv_path = _write_csv(
        tmp_path / "2026training.csv",
        {
            "vis-same": list(enumerate(moving_boxes(5), start=100)),
            "vis-changed": list(enumerate(shifted, start=200)),
            "nir-initonly": list(enumerate(moving_boxes(6), start=1)),
            "nir-gappy": [(1, (1, 1, 5, 5)), (2, (1, 1, 5, 5)), (5, (1, 1, 5, 5))],
            "nir-short": list(enumerate(moving_boxes(6), start=50)),
            "vis-ghost": [(1, (1, 1, 5, 5))],
        },
    )

    result = run_gt_csv(csv_path, root)

    assert [r["sequence"] for r in result["restored"]] == ["initonly"]
    gt_file = root / "gt" / "training" / "HSI-NIR" / "initonly.txt"
    assert len(gt_file.read_text().splitlines()) == 6
    reasons = {r["sequence"]: r["reason"] for r in result["not_restored"]}
    assert reasons["gappy"].startswith("numbering gap")
    assert reasons["short"] == "6 CSV rows != 10 archive frames"

    diffs = {r["sequence"]: r["max_abs_diff"] for r in result["comparisons"]}
    assert diffs == {"same": 0.0, "changed": 2.0}
    assert [v.csv_id for v in result["unmatched_csv"]] == ["vis-ghost"]
    assert [m["sequence"] for m in result["missing_in_csv"]] == ["nocsv"]

    rows = {row["sequence"]: row for row in read_rows_csv(root / "sequences.csv")}
    restored = rows["initonly"]
    assert (restored["has_groundtruth"], restored["gt_source"], restored["n_gt"]) == (True, "csv", 6)
    assert restored["n_anomalous"] == 0 and restored["median_w"] == 10.0
    assert rows["same"]["n_anomalous"] == 0

    checks = result["checks"]
    assert any(c.startswith("FAIL: every CSV video matches") for c in checks)
    assert any(c.startswith("FAIL: training versions: CSV GT identical") for c in checks)
    assert "## CHECKS" in (root / "gt_csv_report.md").read_text()

    videos = {video.sequence: video for video in load_videos(root, warn=lambda message: None)}
    assert videos["initonly"].gt_source == "csv" and videos["initonly"].n_frames == 6
    assert (videos["initonly"].frame_width, videos["initonly"].frame_height) == (512, 256)

    again = run_gt_csv(csv_path, root)  # idempotent
    assert [r["sequence"] for r in again["restored"]] == ["initonly"]


def test_restoration_needs_an_unambiguous_match(make_inventory, tmp_path):
    root = make_inventory(
        [
            {"sensor": "VIS", "sequence": "duck", "boxes": moving_boxes(1), "has_groundtruth": False, "n_frames": 4},
            {"sensor": "RedNIR", "sequence": "duck", "boxes": moving_boxes(1), "has_groundtruth": False, "n_frames": 4},
        ]
    )
    csv_path = _write_csv(tmp_path / "gt.csv", {"duck": list(enumerate(moving_boxes(4), start=1))})

    result = run_gt_csv(csv_path, root)

    assert result["restored"] == []
    assert {r["reason"] for r in result["not_restored"]} == {"no unambiguous CSV video"}


def test_annotation_eda_never_writes_into_results_eda():
    pattern = re.compile(r"results/eda(?!_)(?:[/\"']|$)", re.MULTILINE)
    offenders = [
        path.name
        for path in (PROJECT_ROOT / "scripts" / "eda_annotations").glob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
