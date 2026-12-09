import json
import math

import pytest
from conftest import moving_boxes

from hsi_tracking.eda import (
    CROP_CONTEXT,
    load_videos,
    motion_curves,
    recommend_params,
    relative_motion,
    run_eda,
    sensor_summary,
)


def test_relative_motion_known_shift():
    boxes = moving_boxes(30, step=2.0, size=10.0)

    shift, scale = relative_motion(boxes, gap=5)

    assert len(shift) == 25
    assert shift == pytest.approx([1.0] * 25)  # 5 frames * 2 px / sqrt(10 * 10)
    assert scale == pytest.approx([1.0] * 25)


def test_load_videos_filters_and_warns(make_inventory):
    root = make_inventory(
        [
            {"sensor": "VIS", "sequence": "kept", "boxes": moving_boxes(5)},
            {"sensor": "VIS", "sequence": "old", "boxes": moving_boxes(5), "is_effective": False},
            {"sensor": "VIS", "sequence": "val", "boxes": moving_boxes(5), "split": "validation"},
            {"sensor": "VIS", "sequence": "init", "boxes": moving_boxes(1), "has_groundtruth": False},
            {"sensor": "VIS", "sequence": "nogt", "boxes": moving_boxes(5), "write_gt": False},
            {"sensor": "NIR", "sequence": "hsi", "boxes": moving_boxes(5), "gt_source": "hsi"},
        ]
    )
    warnings = []

    videos = load_videos(root, warn=warnings.append)

    assert sorted(video.sequence for video in videos) == ["hsi", "kept"]
    assert len(warnings) == 1 and "nogt" in warnings[0] and "GT file not found" in warnings[0]
    hsi = next(video for video in videos if video.sequence == "hsi")
    assert hsi.gt_source == "hsi" and (hsi.frame_width, hsi.frame_height) == (512, 256)
    assert hsi.remote_path_hsi == "training/HSI-NIR/hsi.zip"
    assert hsi.remote_path_false_color == "training/HSI-NIR-FalseColor/hsi.zip"


def test_sensor_summary_invalid_and_out_of_frame(make_inventory):
    boxes = moving_boxes(10)
    boxes[2] = (10.0, 10.0, 0.0, 10.0)  # invalid: zero width
    boxes[3] = (float("nan"), 10.0, 10.0, 10.0)  # invalid: NaN
    boxes[4] = (600.0, 10.0, 10.0, 10.0)  # outside the 512 px wide frame
    root = make_inventory([{"sensor": "VIS", "sequence": "a", "boxes": boxes}])

    (row,) = sensor_summary(load_videos(root))

    assert (row["videos"], row["frames"]) == (1, 10)
    assert row["invalid_fraction"] == pytest.approx(0.2)
    assert row["out_of_frame_fraction"] == pytest.approx(1 / 8)
    assert row["sqrt_area_p50"] == pytest.approx(10.0)


def test_recommended_params_from_known_motion(make_inventory):
    # 0.5 px/frame with sqrt(w*h) = 10: relative shift at gap g is g / 20.
    videos = [
        {"sensor": "VIS", "sequence": f"v{index}", "boxes": moving_boxes(200, step=0.5), "frame": (1000, 100)}
        for index in range(2)
    ]
    loaded = load_videos(make_inventory(videos))

    params = recommend_params(loaded, motion_curves(loaded)["VIS"])

    assert params["max_frame_gap"] == 40  # p90 = 2.0 at g = 40, 2.05 at g = 41
    assert params["frame_stride"] == 2  # p50 = 0.05 at g = 1, 0.1 at g = 2
    assert params["crop_context"] == pytest.approx(7 * math.exp(0.5), abs=1e-3)  # ~11.54
    side = CROP_CONTEXT * 10
    assert params["crop_side_median_px"] == pytest.approx(side, abs=0.1)
    expected_gb = 2 * 50 * side**2 * 16 * 2 / 1e9  # 2 videos x 50 frames x area x 16 bands x 2 B
    assert params["dataset_size"]["50"]["raw_gb"] == pytest.approx(expected_gb, abs=1e-3)
    assert params["dataset_size"]["50"]["compressed_gb"] == pytest.approx(expected_gb / 2, abs=1e-3)
    assert params["dataset_size"]["200"]["frames"] == 400
    assert set(params["why"]) == {"max_frame_gap", "frame_stride", "crop_context", "dataset_size"}


def test_recommended_params_clamp_limits(make_inventory):
    # Fast motion: p90 already > 2 at gap 1 -> max_frame_gap 1; static -> stride 10.
    fast = [{"sensor": "NIR", "sequence": "fast", "boxes": moving_boxes(50, step=30.0), "frame": (5000, 100)}]
    static = [{"sensor": "RedNIR", "sequence": "still", "boxes": moving_boxes(50, step=0.0)}]
    loaded = load_videos(make_inventory(fast + static))
    curves = motion_curves(loaded)

    fast_params = recommend_params([v for v in loaded if v.sensor == "NIR"], curves["NIR"])
    still_params = recommend_params([v for v in loaded if v.sensor == "RedNIR"], curves["RedNIR"])

    assert fast_params["max_frame_gap"] == 1
    assert still_params["frame_stride"] == 10
    assert still_params["max_frame_gap"] == 49  # no pairs beyond the video length


def test_run_eda_writes_report_tables_and_plots(make_inventory, tmp_path):
    pytest.importorskip("matplotlib")
    root = make_inventory(
        [
            {"sensor": "VIS", "sequence": "a", "boxes": moving_boxes(60), "origin": "whispers2023_train",
             "value_max": 330, "value_p99": 200, "effective_bits": 9, "gt_source": "hsi"},
            {"sensor": "NIR", "sequence": "b", "boxes": moving_boxes(40, step=2.0)},
        ]
    )
    out_dir = tmp_path / "eda"

    result = run_eda(root, out_dir, warn=lambda message: None)

    for name in ("sensors.csv", "sizes.csv", "origins.csv", "motion.csv", "values.csv"):
        assert (out_dir / name).is_file()
    params = json.loads((out_dir / "recommended_params.json").read_text())
    assert set(params) == {"VIS", "NIR", "total"}
    assert params["total"]["dataset_size"]["50"]["frames"] == 50 + 40
    report = (out_dir / "eda_report.md").read_text()
    assert "## Recommended parameters" in report and "plots/relative_shift_vs_gap.png" in report
    assert len(result["plots"]) == 4
    assert all((out_dir / "plots" / name).is_file() for name in result["plots"].values())
    values = {row["sensor"]: row for row in result["tables"]["values"]}
    assert values["VIS"]["value_max_max"] == 330 and values["VIS"]["effective_bits"] == {"9": 1}
