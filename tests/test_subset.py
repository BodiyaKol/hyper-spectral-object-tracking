import csv
import hashlib
import io
import json
import zipfile

import numpy as np
from conftest import moving_boxes
from PIL import Image

from hsi_tracking.data.subset import (
    SubsetVideo,
    clip_box,
    exit_code,
    load_plan_inputs,
    make_plan,
    run_build,
    run_verify,
    select_entries,
    train_selection,
    window_starts,
)

GB = 1e9
PARAMS = {"VIS": {"frame_stride": 3, "max_frame_gap": 20}}


class FakeRemote:
    """Serves local files under remote paths, like RcloneRemote.read_range."""

    def __init__(self, files):
        self.files = dict(files)

    def read_range(self, path, offset, count):
        with self.files[path].open("rb") as file:
            file.seek(offset)
            return file.read(count)


def _video(sequence, split="train", n=100, bytes_per_frame=1000, boxes=None, remote_path=None):
    boxes = np.asarray(
        boxes if boxes is not None else moving_boxes(n, step=0.0, size=1.0, start=(0.0, 0.0)),
        dtype=float,
    )
    return SubsetVideo(
        sensor="VIS",
        sequence=sequence,
        split=split,
        origin="hot2026",
        version="training",
        remote_path=remote_path or f"training/HSI-VIS/{sequence}.zip",
        archive_bytes=int(bytes_per_frame * len(boxes)),
        boxes=boxes,
        frame_width=2,
        frame_height=2,
    )


def _entries(plan, sensor="VIS"):
    return {entry["sequence"]: entry for entry in plan["sensors"][sensor]["videos"]}


def test_window_starts_begin_at_zero_spread_evenly_and_skip_invalid_gt():
    valid = np.ones(100, dtype=bool)
    assert window_starts(100, 4, 3, 3, valid) == [0, 45, 90]
    valid[45] = False
    assert window_starts(100, 4, 3, 3, valid) == [0, 44, 90]  # nearest valid, earlier on ties
    assert window_starts(5, 4, 3, 3, np.ones(5, dtype=bool)) == [0]  # shorter than one window

    windows, frames = train_selection(_video("short", n=5), 3, 4, 3)
    assert windows == [[0, 3]] and frames == [0, 3]


def test_water_filling_respects_budget_and_levels():
    videos = [
        _video("a", bytes_per_frame=1000),
        _video("b", bytes_per_frame=1000),
        _video("c", bytes_per_frame=5000),
    ]
    # Mandatory 1 window each = 4 + 4 + 20 kB; budget 60 kB.
    plan = make_plan(videos, PARAMS, budget_gb=60_000 / GB, window=4)

    entries = _entries(plan)
    assert [len(entries[name]["windows"]) for name in "abc"] == [3, 2, 2]
    assert all(entry["windows"][0][0] == 0 for entry in entries.values())
    assert plan["sensors"]["VIS"]["estimated_bytes"] <= 60_000
    assert exit_code(plan["checks"]) == 0
    assert entries["a"]["windows"] == [[0, 3, 6, 9], [45, 48, 51, 54], [90, 93, 96, 99]]


def test_val_first_frames_and_test_excluded_unless_asked():
    videos = [
        _video("t", n=100),
        _video("v_long", split="val", n=200),
        _video("v_short", split="val", n=100),
        _video("x", split="test", n=80),
    ]

    plan = make_plan(videos, PARAMS, budget_gb=1.0, val_frames=150)

    entries = _entries(plan)
    assert entries["v_long"]["frames"] == list(range(150))
    assert entries["v_short"]["frames"] == list(range(100))
    assert "x" not in entries
    assert "PASS: VIS test videos not included" in plan["checks"]

    with_test = _entries(make_plan(videos, PARAMS, budget_gb=1.0, include_test=True))
    assert with_test["x"]["frames"] == list(range(80))


def test_plan_checks_fail_on_budget_and_window_span():
    plan = make_plan([_video("a")], {"VIS": {"frame_stride": 3, "max_frame_gap": 5}}, budget_gb=1e-9)

    failed = [line for line in plan["checks"] if line.startswith("FAIL")]
    assert any("within budget" in line for line in failed)
    assert any("window span 9 <= max_frame_gap 5" in line for line in failed)
    assert exit_code(plan["checks"]) == 1


def test_clip_box():
    assert clip_box([1, 1, 5, 5], 2, 2) == (1.0, 1.0, 1.0, 1.0)
    assert clip_box([-1, -1, 2, 2], 2, 2) == (0.0, 0.0, 1.0, 1.0)
    assert clip_box([None, 1, 1, 1], 2, 2) == (0.0, 0.0, 0.0, 0.0)
    assert clip_box([5, 5, 1, 1], 2, 2) == (0.0, 0.0, 0.0, 0.0)
    assert clip_box([0, 0, 0, 1], 2, 2) == (0.0, 0.0, 0.0, 0.0)


def _frame_png(index):
    mosaic = (np.arange(64, dtype=np.uint16) + index).reshape(8, 8)  # VIS 8x8 -> cube 2x2x16
    if index == 0:
        mosaic[0, 0] = 65535  # saturated pixel, ignored by the input scale
    buffer = io.BytesIO()
    Image.fromarray(mosaic).save(buffer, format="PNG")
    return buffer.getvalue()


def _zip(path, n_frames=12):
    members = {f"seq/{index + 1:04d}.png": _frame_png(index) for index in range(n_frames)}
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("seq/groundtruth_rect.txt", "0 0 1 1\n" * n_frames)
        archive.writestr("__MACOSX/seq/._0001.png", b"junk")
    return members


def _built_plan(tmp_path):
    members = _zip(tmp_path / "a.zip")
    remote = FakeRemote(
        {"training/HSI-VIS/a.zip": tmp_path / "a.zip", "training/HSI-VIS/b.zip": tmp_path / "a.zip"}
    )
    boxes = moving_boxes(12, step=0.0, size=1.0, start=(0.0, 0.0))
    boxes[0] = (1.0, 1.0, 5.0, 5.0)  # sticks out of the 2x2 cube
    size = (tmp_path / "a.zip").stat().st_size
    videos = [
        _video("a", n=12, boxes=boxes, bytes_per_frame=size / 12),
        _video("b", split="val", n=12, bytes_per_frame=size / 12),
    ]
    for video in videos:
        video.archive_bytes = size
    plan = make_plan(videos, {"VIS": {"frame_stride": 3, "max_frame_gap": 20}}, window=2)
    return plan, remote, members


def test_build_copies_frames_byte_for_byte_with_matching_gt(tmp_path):
    plan, remote, members = _built_plan(tmp_path)
    out = tmp_path / "subset"

    results = run_build(plan, out, remote, workers=2, log=lambda message: None)

    assert (results["built"], results["skipped"], results["errors"]) == (2, 0, [])
    target = out / "VIS" / "train" / "a"
    meta = json.loads((target / "meta.json").read_text())
    assert meta["frames"] == [0, 3, 4, 7, 8, 11]
    assert meta["files"] == ["0001.png", "0004.png", "0005.png", "0008.png", "0009.png", "0012.png"]
    for name in meta["files"]:
        expected = hashlib.sha1(members[f"seq/{name}"]).hexdigest()
        assert hashlib.sha1((target / name).read_bytes()).hexdigest() == expected
    gt_lines = (target / "groundtruth_rect.txt").read_text().splitlines()
    assert len(gt_lines) == 6 and gt_lines[0] == "1\t1\t1\t1"  # clipped to the 2x2 cube
    assert (target / "frame_index.txt").read_text().split() == ["0", "3", "4", "7", "8", "11"]
    assert 60 < meta["input_scale"] < 64  # values 1..63; 65535 is ignored
    assert len(list((out / "VIS" / "val" / "b").glob("*.png"))) == 12

    with (out / "manifest.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 2
    metadata = json.loads((out / "dataset-metadata.json").read_text())
    assert metadata["title"] == "hot2026-subset-VIS"
    assert metadata["id"] == "<USERNAME>/hot2026-subset-vis"
    assert metadata["isPrivate"] is True and metadata["licenses"] == [{"name": "other"}]


def test_build_resumes_and_redoes_incomplete_videos(tmp_path):
    plan, remote, _ = _built_plan(tmp_path)
    out = tmp_path / "subset"
    run_build(plan, out, remote, log=lambda message: None)

    again = run_build(plan, out, remote, log=lambda message: None)
    assert (again["built"], again["skipped"]) == (0, 2)

    (out / "VIS" / "train" / "a" / "0004.png").unlink()
    redo = run_build(plan, out, remote, log=lambda message: None)
    assert (redo["built"], redo["skipped"]) == (1, 1)


def test_build_reports_frame_count_mismatch(tmp_path):
    plan, remote, _ = _built_plan(tmp_path)
    plan["sensors"]["VIS"]["videos"][0]["n_frames"] = 13

    results = run_build(plan, tmp_path / "subset", remote, log=lambda message: None)

    assert len(results["errors"]) == 1 and "13 GT boxes" in results["errors"][0]


def test_verify_passes_then_catches_desync(tmp_path):
    plan, remote, _ = _built_plan(tmp_path)
    out = tmp_path / "subset"
    run_build(plan, out, remote, log=lambda message: None)

    result = run_verify(out)
    assert result["videos"] == 2 and exit_code(result["checks"]) == 0
    assert result["total_bytes"] > 0

    index = out / "VIS" / "train" / "a" / "frame_index.txt"
    index.write_text("\n".join(index.read_text().split()[:-1]) + "\n")
    result = run_verify(out)
    assert exit_code(result["checks"]) == 1
    assert any(line.startswith("FAIL: VIS/train/a") for line in result["checks"])


def test_load_plan_inputs_joins_manifest_gt_and_sizes(make_inventory, tmp_path):
    root = make_inventory(
        [
            {"sensor": "VIS", "sequence": "a", "boxes": moving_boxes(10)},
            {"sensor": "VIS", "sequence": "b", "boxes": moving_boxes(10)},
        ]
    )
    (root / "listing.json").write_text(
        json.dumps([{"Path": "training/HSI-VIS/a.zip", "Size": 5000}]), encoding="utf-8"
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sensor,sequence,origin,version,remote_path_hsi,n_frames,split\n"
        "VIS,a,hot2026,training,training/HSI-VIS/a.zip,10,train\n"
        "VIS,b,hot2026,training,training/HSI-VIS/b.zip,10,val\n"
        "VIS,c,hot2026,training,,10,train\n",
        encoding="utf-8",
    )
    warnings = []

    inputs = load_plan_inputs(manifest, root, warn=warnings.append)

    assert [video.sequence for video in inputs] == ["a"]
    assert inputs[0].bytes_per_frame == 500 and inputs[0].n_frames == 10
    assert any("b" in warning and "archive size" in warning for warning in warnings)
    assert any("c" in warning and "no HSI archive" in warning for warning in warnings)


def test_build_limit_and_videos_select_subset(tmp_path):
    plan, remote, _ = _built_plan(tmp_path)

    assert [e["sequence"] for e in select_entries(plan, limit=1)] == ["a", "b"]  # 1 per split
    assert [e["sequence"] for e in select_entries(plan, videos=["B"])] == ["b"]

    out = tmp_path / "subset"
    results = run_build(plan, out, remote, videos=["a"], log=lambda message: None)
    assert results["built"] == 1 and [row["sequence"] for row in results["manifest"]] == ["a"]
    assert not (out / "VIS" / "val" / "b").exists()
    with (out / "manifest.csv").open() as file:
        assert [row["sequence"] for row in csv.DictReader(file)] == ["a"]

    extra = dict(plan["sensors"]["VIS"]["videos"][0], sequence="a2")
    plan["sensors"]["VIS"]["videos"].insert(1, extra)
    assert [e["sequence"] for e in select_entries(plan, limit=1)] == ["a", "b"]
    assert [e["sequence"] for e in select_entries(plan, limit=2)] == ["a", "a2", "b"]
