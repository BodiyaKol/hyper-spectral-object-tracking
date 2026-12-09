import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest
from PIL import Image

from hsi_tracking.data.dataset import parse_bbox_text, read_bbox_file
from hsi_tracking.data.inventory import (
    INVENTORY_COLUMNS,
    assign_origins,
    bbox_stats,
    build_sequences,
    classify_path,
    download_plan,
    inspect_archive,
    inspect_zip,
    merge_modalities,
    parse_listing,
    parse_readme,
    read_rows_csv,
    readme_origins,
    run_inspect,
    run_list,
    run_summary,
    summarize,
)
from hsi_tracking.data.remote_drive import (
    RcloneHttpRemote,
    RcloneNotInstalledError,
    RcloneRemote,
    RemoteNotFoundError,
    RemoteRangeFile,
)


class FakeRemote:
    """Stands in for RcloneRemote: serves local files under remote paths."""

    def __init__(self, files):
        self.files = {path: Path(local) for path, local in files.items()}
        self.reads = []

    def list_recursive(self):
        return [
            {"Path": path, "Size": local.stat().st_size, "ModTime": "2026-01-01T00:00:00Z"}
            for path, local in self.files.items()
        ]

    def read_range(self, path, offset, count):
        self.reads.append((path, offset, count))
        with self.files[path].open("rb") as file:
            file.seek(offset)
            return file.read(count)


def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _make_zip(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


@pytest.fixture
def archives(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    deep = (np.arange(64, dtype=np.uint16) * 5).reshape(8, 8)  # max 315, a 16-bit container
    # 8-bit frames at the archive root; GT with one invalid (w=0) line.
    plain = _make_zip(
        source / "plain.zip",
        {
            "0002.png": _png(gray),
            "0001.png": _png(gray),
            "0003.png": _png(gray),
            "groundtruth_rect.txt": "0 0 1 1\n0 0 0 1\n1,1,1,1\n",
        },
    )
    # 16-bit frames inside a nested folder; GT differs from plain.zip.
    nested = _make_zip(
        source / "nested.zip",
        {
            "automobile1/0001.png": _png(deep),
            "automobile1/0002.png": _png(deep),
            "automobile1/0003.png": _png(deep),
            "automobile1/groundtruth_rect.txt": "0 0 1 1\n0 0 1 1\n0 0 1 1\n",
            "__MACOSX/automobile1/._0001.png": b"junk",
        },
    )
    # Validation-style archive: first-frame box only.
    init = _make_zip(
        source / "init.zip",
        {"0001.png": _png(gray), "0002.png": _png(gray), "init_rect.txt": "1\t1\t2\t2\n"},
    )
    csv_file = source / "2026training.csv"
    csv_file.write_text("ID,x,y,width,height\n", encoding="utf-8")
    return {
        "training/HSI-VIS/automobile1.zip": plain,
        "training/HSI-NIR/automobile1.zip": plain,
        "training/HSI-VIS-FalseColor/automobile1.zip": plain,
        "training/update/HSI-VIS/automobile1.zip": nested,
        "training/update/HSI-NIR/automobile3.zip": init,
        "validation/HSI-RedNIR/automobile2.zip": init,
        "training/2026training.csv": csv_file,
    }


def test_parse_bbox_text_matches_read_bbox_file(tmp_path):
    text = "1\t2\t3\t4\n\n5,6,7,8,\r\n"
    path = tmp_path / "groundtruth_rect.txt"
    path.write_text(text, encoding="utf-8")

    assert parse_bbox_text(text) == read_bbox_file(path) == [(1, 2, 3, 4), (5, 6, 7, 8)]
    with pytest.raises(ValueError, match="gt.txt:1"):
        parse_bbox_text("1 2 3", source="gt.txt")


def test_parse_listing_detects_split_sensor_and_false_color(archives):
    rows = {row["remote_path"]: row for row in parse_listing(FakeRemote(archives).list_recursive())}

    vis = rows["training/HSI-VIS/automobile1.zip"]
    assert (vis["split"], vis["sensor"], vis["is_false_color"]) == ("training", "VIS", False)
    assert vis["sequence"] == "automobile1" and vis["is_zip"]
    false_color = rows["training/HSI-VIS-FalseColor/automobile1.zip"]
    assert (false_color["sensor"], false_color["is_false_color"]) == ("VIS", True)
    update = rows["training/update/HSI-NIR/automobile3.zip"]
    assert (update["split"], update["sensor_folder"], update["sensor"]) == (
        "update",
        "HSI-NIR",
        "NIR",
    )
    assert rows["validation/HSI-RedNIR/automobile2.zip"]["sensor"] == "RedNIR"
    csv_row = rows["training/2026training.csv"]
    assert not csv_row["is_zip"] and csv_row["sequence"] is None


def test_inspect_zip_reads_headers_bit_depth_and_boxes(archives):
    with archives["training/HSI-VIS/automobile1.zip"].open("rb") as file:
        plain = inspect_zip(file)
    assert plain["error"] is None
    assert (plain["n_frames"], plain["frame_ext"], plain["inner_prefix"]) == (3, ".png", "")
    assert (plain["frame_width"], plain["frame_height"]) == (8, 8)
    assert (plain["frame_mode"], plain["frame_bit_depth"]) == ("L", 8)
    assert plain["has_groundtruth"] and not plain["has_init_rect"]
    assert bbox_stats(plain["boxes"], 2, 2)["n_invalid"] == 1

    with archives["training/update/HSI-VIS/automobile1.zip"].open("rb") as file:
        nested = inspect_zip(file, sample_values=True)
    assert nested["error"] is None
    assert nested["inner_prefix"] == "automobile1/"
    assert nested["n_frames"] == 3  # __MACOSX junk is ignored
    assert nested["frame_bit_depth"] == 16
    assert nested["value_max"] == pytest.approx(315)
    assert nested["value_min"] == 0
    assert nested["effective_bits"] == 9  # 315 needs 9 bits inside the 16-bit PNG

    with archives["validation/HSI-RedNIR/automobile2.zip"].open("rb") as file:
        init = inspect_zip(file)
    assert init["has_init_rect"] and not init["has_groundtruth"]
    assert init["boxes"] == [(1, 1, 2, 2)]


def test_inspect_zip_reports_errors_instead_of_raising():
    result = inspect_zip(io.BytesIO(b"not a zip"))

    assert result["error"] and "BadZipFile" in result["error"]


def test_bbox_stats_motion_and_scale_by_gap():
    boxes = [(float(index), 0.0, 4.0, 4.0) for index in range(60)]
    boxes[5] = (float("nan"), 0.0, 4.0, 4.0)

    stats = bbox_stats(boxes, frame_w=100, frame_h=10)

    assert stats["n_gt"] == 60 and stats["n_invalid"] == 1
    assert stats["median_w"] == 4.0 and stats["aspect_median"] == 1.0
    assert stats["area_ratio_median"] == pytest.approx(16 / 1000)
    assert stats["n_out_of_frame"] == 0
    assert stats["shift_px_gap1_median"] == pytest.approx(1.0)
    assert stats["shift_px_gap10_median"] == pytest.approx(10.0)
    assert stats["shift_px_gap50_p90"] == pytest.approx(50.0)
    assert stats["shift_rel_gap10_median"] == pytest.approx(10.0 / 4.0)
    assert stats["scale_gap50_median"] == pytest.approx(1.0)


def test_remote_range_file_seek_and_read_across_blocks(tmp_path):
    data = bytes(range(256)) * 4  # 1024 bytes
    local = tmp_path / "blob.bin"
    local.write_bytes(data)
    remote = FakeRemote({"blob.bin": local})
    file = RemoteRangeFile(remote, "blob.bin", len(data), block_size=100)

    assert file.read(10) == data[:10]
    file.seek(95)
    assert file.read(10) == data[95:105]  # spans blocks 0 and 1
    assert file.tell() == 105
    file.seek(-24, io.SEEK_END)
    assert file.read(100) == data[1000:]  # short read at end of file
    assert file.read(5) == b""
    file.seek(-5, io.SEEK_CUR)
    assert file.read() == data[1019:]
    file.seek(0)
    assert file.read(3) == data[:3]
    with pytest.raises(ValueError):
        file.seek(-1)
    # Blocks are cached: block 0 was fetched only once despite three reads.
    assert sum(1 for _, offset, _ in remote.reads if offset == 0) == 1
    assert all(count <= 100 for _, _, count in remote.reads)


def test_remote_range_file_feeds_zipfile_with_partial_reads(archives):
    path = "training/update/HSI-VIS/automobile1.zip"
    remote = FakeRemote(archives)
    size = archives[path].stat().st_size

    with RemoteRangeFile(remote, path, size, block_size=128) as file:
        result = inspect_zip(file)

    assert result["error"] is None and result["n_frames"] == 3
    assert file.bytes_fetched <= size


def test_rclone_remote_reports_missing_executable():
    remote = RcloneRemote(rclone="rclone-does-not-exist-hot2026", sleep=lambda _: None)

    with pytest.raises(RcloneNotInstalledError):
        remote.list_recursive()


def test_inspect_limit_resume_and_summary(archives, tmp_path):
    remote = FakeRemote(archives)
    out_dir = tmp_path / "inventory"
    run_list(remote, out_dir)
    assert json.loads((out_dir / "listing.json").read_text())[0]["Path"]
    assert (out_dir / "listing.csv").is_file()

    first = run_inspect(remote, out_dir, limit=2, workers=2, progress=False)
    assert len(first) == 2
    # 5 HSI archives in training/update/validation; false color is excluded by default.
    second = run_inspect(remote, out_dir, workers=2, progress=False)
    assert len(second) == 3
    assert run_inspect(remote, out_dir, progress=False) == []

    rows = read_rows_csv(out_dir / "inventory.csv")
    assert len(rows) == 5
    assert {row["remote_path"] for row in rows}.isdisjoint(
        {"training/HSI-VIS-FalseColor/automobile1.zip"}
    )
    vis = next(row for row in rows if row["remote_path"] == "training/HSI-VIS/automobile1.zip")
    assert (vis["cube_width"], vis["cube_height"]) == (2, 2)  # 8x8 mosaic / VIS block 4
    assert vis["n_invalid"] == 1 and vis["frame_bit_depth"] == 8
    gt_file = out_dir / "gt" / "training" / "HSI-VIS" / "automobile1.txt"
    assert gt_file.read_text(encoding="utf-8").startswith("0 0 1 1")

    summary = run_summary(out_dir)
    assert (out_dir / "summary.json").is_file()
    groups = {(group["split"], group["sensor_folder"]): group for group in summary["groups"]}
    assert groups[("training", "HSI-VIS")]["frames"] == 3
    # The false-color archive is listed but not inspected.
    assert groups[("training", "HSI-VIS-FalseColor")]["inspected"] == 0

    update = {item["sequence"]: item for item in summary["update"]}
    assert update["automobile1"]["status"] == "replaces"
    assert update["automobile1"]["gt_changed"] is True
    assert update["automobile3"]["status"] == "new"
    assert update["automobile3"]["gt_changed"] is None

    cross = {item["sequence"]: item for item in summary["cross_sensor_scenes"]}
    assert cross["automobile1"]["sensors"] == ["NIR", "VIS"]
    assert cross["automobile1"]["same_n_frames"] is True

    scenes = {group["scene"]: group for group in summary["scene_groups"]}
    assert scenes["automobile"]["sequences"] == ["automobile1", "automobile2", "automobile3"]
    assert summary["extra_files"][0]["remote_path"] == "training/2026training.csv"


def _rgb_jpg(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(path)


def test_classify_path():
    row = classify_path("training/update/HSI-RedNIR-FalseColor/ball2.zip")
    assert row["kind"] == "zip" and row["is_zip"]
    assert (row["split"], row["sensor_folder"], row["sensor"]) == (
        "update",
        "HSI-RedNIR-FalseColor",
        "RedNIR",
    )
    assert row["is_false_color"] and row["sequence"] == "ball2"

    folder = classify_path("validation/HSI-NIR/bee1", is_dir=True)
    assert (folder["kind"], folder["split"], folder["sensor"], folder["sequence"]) == (
        "folder",
        "validation",
        "NIR",
        "bee1",
    )
    assert not folder["is_false_color"]

    other = classify_path("misc/notes.txt")
    assert (other["kind"], other["split"], other["sensor"], other["sequence"]) == (
        "file",
        "other",
        None,
        None,
    )


def test_parse_listing_finds_unpacked_video_folders():
    entries = [
        {"Path": "validation/HSI-NIR/bee1/0001.png", "Size": 10},
        {"Path": "validation/HSI-NIR/bee1/0002.png", "Size": 10},
        {"Path": "validation/HSI-NIR/bee1/init_rect.txt", "Size": 5},
        {"Path": "training/HSI-VIS/ball.zip", "Size": 100},
        {"Path": "training/readme.txt", "Size": 1},
    ]

    rows = {row["remote_path"]: row for row in parse_listing(entries)}

    assert set(rows) == {"validation/HSI-NIR/bee1", "training/HSI-VIS/ball.zip", "training/readme.txt"}
    folder = rows["validation/HSI-NIR/bee1"]
    assert (folder["kind"], folder["sequence"], folder["n_frames"]) == ("folder", "bee1", 2)
    assert folder["has_init_rect"] and not folder["has_groundtruth"]
    assert folder["archive_bytes"] == 25
    assert rows["training/readme.txt"]["kind"] == "file"


def test_remote_range_file_prefetches_tail_in_one_request(tmp_path):
    data = bytes(range(256)) * 4
    local = tmp_path / "blob.bin"
    local.write_bytes(data)
    remote = FakeRemote({"blob.bin": local})

    file = RemoteRangeFile(remote, "blob.bin", len(data), block_size=100, prefetch_tail=300)
    assert file.requests == 1 and remote.reads == [("blob.bin", 724, 300)]

    file.seek(-200, io.SEEK_END)
    assert file.read(200) == data[824:]
    assert file.requests == 1  # served from the tail
    file.seek(710)
    assert file.read(30) == data[710:740]  # block 7 up to the tail start, then the tail
    assert file.requests == 2


def test_inspect_local_root_with_zip_and_unpacked_folder(tmp_path):
    root = tmp_path / "HOT2026"
    zip_dir = root / "training" / "HSI-VIS-FalseColor"
    zip_dir.mkdir(parents=True)
    frames = tmp_path / "frames"
    _rgb_jpg(frames / "0001.jpg")
    _rgb_jpg(frames / "0002.jpg")
    _make_zip(
        zip_dir / "ball.zip",
        {
            "ball/0001.jpg": (frames / "0001.jpg").read_bytes(),
            "ball/0002.jpg": (frames / "0002.jpg").read_bytes(),
            "ball/groundtruth_rect.txt": "1 1 2 2\n2 2 2 2\n",
        },
    )
    folder = root / "validation" / "HSI-NIR-FalseColor" / "bee1"
    _rgb_jpg(folder / "0001.jpg")
    _rgb_jpg(folder / "0002.jpg")
    _rgb_jpg(folder / "0003.jpg")
    (folder / "init_rect.txt").write_text("1 1 3 3\n", encoding="utf-8")
    out_dir = tmp_path / "inventory"

    rows = run_inspect(
        None, out_dir, local_root=root, include_false_color=True, progress=False
    )

    by_path = {row["remote_path"]: row for row in rows}
    assert set(by_path) == {"training/HSI-VIS-FalseColor/ball.zip", "validation/HSI-NIR-FalseColor/bee1"}
    ball = by_path["training/HSI-VIS-FalseColor/ball.zip"]
    assert (ball["kind"], ball["source"], ball["n_frames"], ball["n_gt"]) == ("zip", "local", 2, 2)
    assert ball.get("rclone_calls") is None
    bee = by_path["validation/HSI-NIR-FalseColor/bee1"]
    assert (bee["kind"], bee["n_frames"], bee["has_init_rect"]) == ("folder", 3, True)
    assert (bee["frame_mode"], bee["frame_bit_depth"]) == ("RGB", 8)
    assert (out_dir / "gt" / "validation" / "HSI-NIR-FalseColor" / "bee1.txt").is_file()

    assert run_inspect(None, out_dir, local_root=root, include_false_color=True, progress=False) == []
    summary = run_summary(out_dir)  # works without listing.json
    assert summary["n_videos"] == 2
    assert (out_dir / "sequences.csv").is_file()


def test_per_sensor_keeps_first_videos_and_logs_rclone_calls(archives, tmp_path):
    files = {
        "training/HSI-VIS/b_second.zip": archives["training/HSI-VIS/automobile1.zip"],
        "training/HSI-VIS/a_first.zip": archives["training/HSI-VIS/automobile1.zip"],
        "training/HSI-NIR/c_only.zip": archives["training/HSI-VIS/automobile1.zip"],
    }
    remote = FakeRemote(files)
    out_dir = tmp_path / "inventory"
    run_list(remote, out_dir)

    rows = run_inspect(remote, out_dir, per_sensor=1, progress=False)

    assert sorted(row["remote_path"] for row in rows) == [
        "training/HSI-NIR/c_only.zip",
        "training/HSI-VIS/a_first.zip",
    ]
    assert all(row["rclone_calls"] >= 1 and row["bytes_read"] > 0 for row in rows)
    # The whole small zip fits in the 1 MB tail: one request per archive.
    assert all(row["rclone_calls"] == 1 for row in rows)
    # A rerun with the same N inspects nothing new.
    assert run_inspect(remote, out_dir, per_sensor=1, progress=False) == []


def test_old_inventory_header_is_upgraded_before_appending(archives, tmp_path):
    remote = FakeRemote(archives)
    out_dir = tmp_path / "inventory"
    run_list(remote, out_dir)
    old_columns = ["split", "remote_path", "n_frames", "error"]
    (out_dir / "inventory.csv").write_text(
        ",".join(old_columns) + "\ntraining,training/HSI-VIS/automobile1.zip,3,\n",
        encoding="utf-8",
    )

    run_inspect(remote, out_dir, progress=False)

    header = (out_dir / "inventory.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == INVENTORY_COLUMNS
    paths = [row["remote_path"] for row in read_rows_csv(out_dir / "inventory.csv")]
    assert paths.count("training/HSI-VIS/automobile1.zip") == 1  # skipped as already done
    assert len(paths) == 5


def test_summary_merges_hsi_and_false_color():
    base = {"kind": "zip", "is_zip": True, "split": "training", "sensor": "VIS"}
    rows = [
        {**base, "sensor_folder": "HSI-VIS", "is_false_color": False, "sequence": "ball",
         "remote_path": "training/HSI-VIS/ball.zip", "n_frames": 10},
        {**base, "sensor_folder": "HSI-VIS-FalseColor", "is_false_color": True, "sequence": "ball",
         "remote_path": "training/HSI-VIS-FalseColor/ball.zip", "n_frames": 10,
         "n_gt": 10, "median_w": 5.0, "has_groundtruth": True},
        {**base, "sensor_folder": "HSI-VIS", "is_false_color": False, "sequence": "car",
         "remote_path": "training/HSI-VIS/car.zip", "n_frames": 9, "n_gt": 9, "median_w": 7.0},
        {**base, "sensor_folder": "HSI-VIS-FalseColor", "is_false_color": True, "sequence": "car",
         "remote_path": "training/HSI-VIS-FalseColor/car.zip", "n_frames": 8, "n_gt": 8,
         "median_w": 1.0},
    ]

    merged = {entry["sequence"]: entry for entry in merge_modalities(rows)}
    assert merged["ball"]["gt_source"] == "false_color"
    assert merged["ball"]["median_w"] == 5.0 and merged["ball"]["frames_match"] is True
    assert merged["car"]["gt_source"] == "hsi"  # HSI preferred when both have GT
    assert merged["car"]["median_w"] == 7.0 and merged["car"]["frames_match"] is False

    summary = summarize(rows)
    assert summary["gt_source_counts"] == {"false_color": 1, "hsi": 1}
    assert [item["sequence"] for item in summary["frame_count_mismatches"]] == ["car"]


def test_download_plan_uses_listing_folders(archives):
    rows = parse_listing(FakeRemote(archives).list_recursive())

    plan = download_plan(rows)
    assert [item["remote_folder"] for item in plan] == ["training/HSI-VIS-FalseColor"]
    assert plan[0]["videos"] == 1

    everything = download_plan(rows, splits=["training", "update"], false_color_only=False)
    assert [item["remote_folder"] for item in everything] == [
        "training/HSI-NIR",
        "training/HSI-VIS",
        "training/HSI-VIS-FalseColor",
        "training/update/HSI-NIR",
        "training/update/HSI-VIS",
    ]


def test_rclone_copy_dry_run_builds_command():
    remote = RcloneRemote(rclone="rclone-does-not-exist-hot2026")

    command = remote.copy("training/HSI-VIS-FalseColor", "/data/x", dry_run=True)

    assert command[:4] == ["rclone-does-not-exist-hot2026", "copy", "gdrive:training/HSI-VIS-FalseColor", "/data/x"]
    assert "--drive-root-folder-id" in command and "--drive-shared-with-me" not in command
    assert command[command.index("--transfers") + 1] == "16" and "-P" in command


def _range_server(root):
    """Minimal HTTP server with Range support, standing in for `rclone serve http`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            path = root / unquote(self.path.lstrip("/"))
            if not path.is_file():
                self.send_error(404, "object not found")
                return
            data = path.read_bytes()
            start, end = self.headers["Range"].removeprefix("bytes=").split("-")
            start, end = int(start), min(int(end), len(data) - 1)
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_http_backend_reads_ranges_with_encoded_names_and_flags_missing(archives, tmp_path):
    pytest.importorskip("requests")
    root = tmp_path / "served"
    name = "training/HSI-RedNIR/ball&mirror 7.zip"
    (root / name).parent.mkdir(parents=True)
    (root / name).write_bytes(archives["training/HSI-VIS/automobile1.zip"].read_bytes())
    server = _range_server(root)
    try:
        remote = RcloneHttpRemote(base_url=f"http://127.0.0.1:{server.server_port}")
        assert remote.url(name).endswith("/training/HSI-RedNIR/ball%26mirror%207.zip")
        assert remote.read_range(name, 0, 4) == b"PK\x03\x04"

        size = (root / name).stat().st_size
        rows = parse_listing([{"Path": name, "Size": size}, {"Path": "training/HSI-RedNIR/gone.zip", "Size": 99}])
        by_path = {row["remote_path"]: row for row in rows}

        result, bbox_text = inspect_archive(remote, by_path[name])
        assert result["error"] is None and not result["broken"]
        assert result["n_frames"] == 3 and result["rclone_calls"] == 1
        assert bbox_text.startswith("0 0 1 1")

        missing, _ = inspect_archive(remote, by_path["training/HSI-RedNIR/gone.zip"])
        assert missing["broken"] is True and missing["error"] is None
        with pytest.raises(RemoteNotFoundError):
            remote.read_range("training/HSI-RedNIR/gone.zip", 0, 1)
    finally:
        server.shutdown()


class BrokenShortcutRemote(FakeRemote):
    """Like FakeRemote, but one path behaves as a dangling Drive shortcut."""

    def __init__(self, files, broken_path):
        super().__init__(files)
        self.broken_path = broken_path

    def list_recursive(self):
        return super().list_recursive() + [{"Path": self.broken_path, "Size": -1}]

    def read_range(self, path, offset, count):
        if path == self.broken_path:
            raise RemoteNotFoundError(f"{path}: shortcut target not found")
        return super().read_range(path, offset, count)


def test_dangling_shortcut_is_marked_broken_not_failed(archives, tmp_path):
    files = {"training/HSI-RedNIR/ok1.zip": archives["training/HSI-VIS/automobile1.zip"]}
    remote = BrokenShortcutRemote(files, "training/HSI-RedNIR/backpack3.zip")
    out_dir = tmp_path / "inventory"
    run_list(remote, out_dir)

    rows = {row["remote_path"]: row for row in run_inspect(remote, out_dir, progress=False)}

    broken = rows["training/HSI-RedNIR/backpack3.zip"]
    assert broken["broken"] is True and broken["error"] is None
    assert run_inspect(remote, out_dir, progress=False) == []  # not retried
    summary = run_summary(out_dir)
    assert summary["broken"] == ["training/HSI-RedNIR/backpack3.zip"]
    assert [entry["sequence"] for entry in summary["sequences"]] == ["ok1"]


def test_decode_frame_skips_false_color(archives):
    remote = FakeRemote(archives)
    rows = {row["remote_path"]: row for row in parse_listing(remote.list_recursive())}

    hsi, _ = inspect_archive(remote, rows["training/HSI-VIS/automobile1.zip"], sample_values=True)
    false_color, _ = inspect_archive(
        remote, rows["training/HSI-VIS-FalseColor/automobile1.zip"], sample_values=True
    )

    assert hsi["value_max"] == 63 and hsi["effective_bits"] == 6
    assert false_color["value_max"] is None and false_color["effective_bits"] is None


README_TEXT = (
    "The following videos come from the competition of Whispers2023.\r\n"
    "\tTraining\r\n"
    "\t\tball&amp;mirror7.zip\r\n"
    "\t\trider11.zip\r\n"
    "\tValidation\r\n"
    "\t\tbasketaball3.zip\r\n"
    "\t\tcar11.zip\r\n"
    "\t\t\r\n"
    "The others come from the competition of Whispers2024.\r\n"
    "\t\tpingpong4.zip"
)


def test_parse_readme_sections_and_html_escapes():
    origins = parse_readme(README_TEXT)

    assert origins == {
        "ball&mirror7": "whispers2023_train",
        "rider11": "whispers2023_train",
        "basketaball3": "whispers2023_val",
        "car11": "whispers2023_val",
        "pingpong4": "whispers2024",
    }
    # A bare "&" (as in the real files) is kept as is.
    assert "ball&mirror7" in parse_readme("Whispers2023\n\tTraining\n\t\tball&mirror7.zip")


def test_assign_origins_fuzzy_typo_but_not_other_numbers():
    by_sensor = readme_origins(
        {
            "training/HSI-NIR/readme.txt": "Whispers2023\n Training\n  car11.zip\n",
            "training/HSI-NIR-FalseColor/readme.txt": README_TEXT,  # wins over the HSI readme
        }
    )
    sequences = [
        {"split": "training", "sensor": "NIR", "sequence": name}
        for name in ("Ball&Mirror7", "basketball3", "rider21", "car11", "newvideo1")
    ]
    sequences += [
        {"split": "validation", "sensor": "NIR", "sequence": "car11"},
        {"split": "training", "sensor": "VIS", "sequence": "car11"},
    ]

    fuzzy = assign_origins(sequences, by_sensor)

    origins = [(entry["split"], entry["sensor"], entry["sequence"], entry["origin"]) for entry in sequences]
    assert origins == [
        ("training", "NIR", "Ball&Mirror7", "whispers2023_train"),
        ("training", "NIR", "basketball3", "whispers2023_val"),  # readme typo basketaball3
        ("training", "NIR", "rider21", "hot2026"),  # rider11 is close, but another number
        ("training", "NIR", "car11", "whispers2023_val"),  # false-color readme wins
        ("training", "NIR", "newvideo1", "hot2026"),
        ("validation", "NIR", "car11", None),
        ("training", "VIS", "car11", "unknown"),  # VIS has no readme
    ]
    assert fuzzy == [
        {
            "sensor": "NIR",
            "split": "training",
            "sequence": "basketball3",
            "readme_name": "basketaball3",
            "origin": "whispers2023_val",
        }
    ]


def test_update_supersedes_training_version():
    base = {"kind": "zip", "is_zip": True, "sensor": "RedNIR", "is_false_color": False}
    rows = [
        {**base, "split": "training", "sensor_folder": "HSI-RedNIR", "sequence": "Rubber_duck1",
         "remote_path": "training/HSI-RedNIR/Rubber_duck1.zip", "has_init_rect": True},
        {**base, "split": "update", "sensor_folder": "HSI-RedNIR", "sequence": "Rubber_duck1",
         "remote_path": "training/update/HSI-RedNIR/Rubber_duck1.zip", "n_gt": 5,
         "has_groundtruth": True},
        {**base, "split": "training", "sensor_folder": "HSI-RedNIR", "sequence": "dice1",
         "remote_path": "training/HSI-RedNIR/dice1.zip", "n_gt": 7},
    ]

    sequences, _ = build_sequences(rows)

    by_key = {(entry["split"], entry["sequence"]): entry for entry in sequences}
    old, new = by_key[("training", "Rubber_duck1")], by_key[("update", "Rubber_duck1")]
    assert (old["version"], old["effective_version"], old["is_effective"]) == ("training", "update", False)
    assert (new["version"], new["effective_version"], new["is_effective"]) == ("update", "update", True)
    assert new["gt_source"] == "hsi" and new["has_groundtruth"] is True
    assert by_key[("training", "dice1")]["effective_version"] == "training"
    summary = summarize(rows)
    assert summary["superseded"] == [{"sensor": "RedNIR", "sequence": "Rubber_duck1"}]


def test_only_missing_gt_selects_hsi_without_any_gt(archives, tmp_path):
    plain = archives["training/HSI-VIS/automobile1.zip"]
    init_only = archives["training/update/HSI-NIR/automobile3.zip"]
    files = {
        "training/HSI-NIR-FalseColor/a1.zip": plain,
        "training/HSI-NIR/a1.zip": plain,  # GT already known from false color
        "training/HSI-NIR/b1.zip": plain,  # no GT yet
        "training/HSI-RedNIR/c1.zip": init_only,  # superseded by the update version
        "training/update/HSI-RedNIR/c1.zip": plain,
    }
    remote = FakeRemote(files)
    out_dir = tmp_path / "inventory"
    run_list(remote, out_dir)
    first = run_inspect(remote, out_dir, include_false_color=True, limit=1, progress=False)
    assert [row["remote_path"] for row in first] == ["training/HSI-NIR-FalseColor/a1.zip"]

    rows = run_inspect(remote, out_dir, only_missing_gt=True, progress=False)

    assert sorted(row["remote_path"] for row in rows) == [
        "training/HSI-NIR/b1.zip",
        "training/update/HSI-RedNIR/c1.zip",
    ]
    sequences = {
        (entry["split"], entry["sequence"]): entry for entry in run_summary(out_dir)["sequences"]
    }
    assert sequences[("training", "a1")]["gt_source"] == "false_color"
    assert sequences[("update", "c1")]["gt_source"] == "hsi"
    assert sequences[("training", "c1")]["is_effective"] is False
