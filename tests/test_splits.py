import json

import numpy as np
from conftest import moving_boxes

from hsi_tracking.splits import _ks_2samp, exit_code, group_key, ks_2samp, run_splits


def _videos(sensor, count, frames=100, origins=("whispers2023_train", "hot2026"), prefix=None):
    prefix = prefix or sensor.lower()
    return [
        {
            "sensor": sensor,
            "sequence": f"{prefix}{index}",
            "boxes": moving_boxes(frames),
            "origin": origins[index % len(origins)],
        }
        for index in range(count)
    ]


def _split_of(result, sensor, sequence):
    manifest = result["manifest"]
    rows = manifest[(manifest.sensor == sensor) & (manifest.sequence == sequence)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_group_key_normalization():
    assert group_key("Ball&amp;Mirror 7") == "ball&mirror_7"
    assert group_key("  Rubber  duck1 ") == "rubber_duck1"


def test_fractions_min_videos_stratification_and_files(make_inventory, tmp_path):
    root = make_inventory(_videos("VIS", 50) + _videos("NIR", 40) + _videos("RedNIR", 30))

    result = run_splits(root, tmp_path / "splits", seed=7, warn=lambda message: None)

    assert exit_code(result) == 0, result["checks"]
    assert all(line.startswith("PASS") for line in result["checks"])
    manifest = result["manifest"]
    for sensor in ("VIS", "NIR", "RedNIR"):
        rows = manifest[manifest.sensor == sensor]
        for part in ("val", "test"):
            chosen = rows[rows.split == part]
            assert len(chosen) >= 3
            assert abs(chosen.n_frames.sum() / rows.n_frames.sum() - 0.1) <= 0.03
            assert set(chosen.origin) == {"whispers2023_train", "hot2026"}  # both strata
    splits = json.loads((tmp_path / "splits" / "splits.json").read_text())
    assert set(splits) == {"VIS", "NIR", "RedNIR"}
    assert sum(len(names) for names in splits["VIS"].values()) == 50
    report = (tmp_path / "splits" / "split_report.md").read_text()
    assert "## CHECKS" in report and "FAIL" not in report
    assert (tmp_path / "splits" / "split_manifest.csv").is_file()


def test_same_name_in_two_sensors_is_one_group(make_inventory, tmp_path):
    shared = [
        {"sensor": "VIS", "sequence": "Pool5", "boxes": moving_boxes(100)},
        {"sensor": "RedNIR", "sequence": "pool5", "boxes": moving_boxes(100)},
    ]
    root = make_inventory(_videos("VIS", 30) + _videos("RedNIR", 30) + shared)

    for seed in range(5):
        result = run_splits(root, tmp_path / f"splits{seed}", seed=seed, warn=lambda message: None)
        vis, red = _split_of(result, "VIS", "Pool5"), _split_of(result, "RedNIR", "pool5")
        assert vis.group_key == red.group_key == "pool5"
        assert vis.split == red.split
        assert any(line == "PASS: no group in more than one split" for line in result["checks"])


def test_out_of_frame_video_and_its_group_go_to_train(make_inventory, tmp_path):
    outside = moving_boxes(100, start=(600.0, 10.0))[:20] + moving_boxes(80)  # 20 % out of frame
    flagged = [
        {"sensor": "VIS", "sequence": "drift1", "boxes": outside},
        {"sensor": "NIR", "sequence": "drift1", "boxes": moving_boxes(100)},
    ]
    root = make_inventory(_videos("VIS", 30) + _videos("NIR", 30) + flagged)

    result = run_splits(root, tmp_path / "splits", warn=lambda message: None)

    vis, nir = _split_of(result, "VIS", "drift1"), _split_of(result, "NIR", "drift1")
    assert (vis.split, vis.reason) == ("train", "out_of_frame>10%")
    assert (nir.split, nir.reason) == ("train", "group_with_out_of_frame_video")


def test_split_is_deterministic_for_a_seed(make_inventory, tmp_path):
    root = make_inventory(_videos("VIS", 40) + _videos("NIR", 40))

    def val_set(seed, name):
        result = run_splits(root, tmp_path / name, seed=seed, warn=lambda message: None)
        manifest = result["manifest"]
        return frozenset(manifest[manifest.split == "val"].sequence)

    first = val_set(2026, "a")
    assert val_set(2026, "b") == first
    assert any(val_set(seed, f"s{seed}") != first for seed in range(1, 6))


def test_too_few_videos_fails_check_and_exit_code(make_inventory, tmp_path):
    root = make_inventory(_videos("VIS", 30) + _videos("RedNIR", 4))

    result = run_splits(root, tmp_path / "splits", warn=lambda message: None)

    failed = [line for line in result["checks"] if line.startswith("FAIL")]
    assert any("RedNIR has >= 3 videos in val and test" in line for line in failed)
    assert exit_code(result) == 1
    assert "FAIL: RedNIR" in (tmp_path / "splits" / "split_report.md").read_text()


def test_update_versions_replace_training_and_missing_update_fails(make_inventory, tmp_path):
    update = [
        {"sensor": "VIS", "sequence": "duck1", "boxes": moving_boxes(100), "is_effective": False,
         "effective_version": "update"},
        {"sensor": "VIS", "sequence": "duck1", "boxes": moving_boxes(100), "split": "update"},
    ]
    root = make_inventory(_videos("VIS", 30) + update)

    result = run_splits(root, tmp_path / "ok", warn=lambda message: None)

    duck = _split_of(result, "VIS", "duck1")
    assert duck.version == "update"
    assert "PASS: all update videos used instead of their training versions" in result["checks"]

    missing = [dict(update[1], sequence="goose1", write_gt=False)]
    root = make_inventory(_videos("VIS", 30) + missing, name="missing")
    warnings = []
    result = run_splits(root, tmp_path / "missing", warn=warnings.append)
    assert any("goose1" in warning for warning in warnings)
    assert any(
        line.startswith("FAIL: all update videos") and "goose1" in line for line in result["checks"]
    )


def test_ks_without_scipy_matches_known_cases():
    same = np.array([1.0, 2.0, 3.0, 4.0])
    assert _ks_2samp(same, same) == (0.0, 1.0)
    statistic, p_value = _ks_2samp(np.arange(50.0), np.arange(100.0, 150.0))
    assert statistic == 1.0 and p_value < 1e-6
    statistic, _ = ks_2samp([1, 2, 3], [1, 2, 3])
    assert statistic == 0.0
