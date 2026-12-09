import json
import math

import numpy as np
import pytest
from PIL import Image

from hsi_tracking.data.validation_prep import RENDERED_DIR, run_prepare
from hsi_tracking.submission import (
    exit_code,
    read_sample_submission,
    run_batch,
    split_row_id,
    validate_submission,
    write_submission,
)

SAMPLE = {"nir-bee3": 3, "vis-cat1": 2, "rednir-bee1": 2}


def _write_sample(path, videos=SAMPLE):
    lines = ["ID,x,y,width,height"]
    for video, count in videos.items():
        lines += [f"{video}_{frame},0,0,0,0" for frame in range(1, count + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_rows(path, rows):
    path.write_text(
        "ID,x,y,width,height\n" + "".join(",".join(map(str, row)) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_split_row_id_and_sample_counts(tmp_path):
    sample = _write_sample(tmp_path / "sample.csv", {"rednir-ball&mirror7": 2, "vis-Rubber_duck2": 1})

    assert split_row_id("vis-Rubber_duck2_17") == ("vis-Rubber_duck2", 17)
    assert list(read_sample_submission(sample).items()) == [
        ("rednir-ball&mirror7", 2),
        ("vis-Rubber_duck2", 1),
    ]


def test_write_submission_keeps_order_truncates_and_fails_when_short(tmp_path):
    sample = _write_sample(tmp_path / "sample.csv", {"nir-a": 2, "vis-b": 1})
    out = tmp_path / "submission.csv"

    rows = write_submission(
        {"vis-b": [[1, 2, 3, 4]], "nir-a": [[1, 1, 5, 5], [2.346, 1, 5, 5], [9, 9, 9, 9]]},
        sample,
        out,
    )

    assert rows == 3
    assert out.read_text().splitlines() == [
        "ID,x,y,width,height",
        "nir-a_1,1.00,1.00,5.00,5.00",
        "nir-a_2,2.35,1.00,5.00,5.00",  # extra third box dropped
        "vis-b_1,1.00,2.00,3.00,4.00",
    ]
    with pytest.raises(ValueError, match="nir-a"):
        write_submission({"nir-a": [[1, 1, 5, 5]], "vis-b": [[1, 2, 3, 4]]}, sample, out)


def test_validate_submission_checks(tmp_path):
    sample = _write_sample(tmp_path / "sample.csv", {"nir-a": 2})
    init = {"nir-a": [10.0, 10.0, 5.0, 5.0]}
    sizes = {"nir-a": (100, 50)}
    good = _write_rows(tmp_path / "good.csv", [("nir-a_1", 10.2, 10, 5, 5), ("nir-a_2", 12, 10, 5, 5)])

    checks = validate_submission(good, sample, init, sizes)
    assert exit_code(checks) == 0 and len(checks) == 5

    swapped = _write_rows(tmp_path / "s.csv", [("nir-a_2", 10, 10, 5, 5), ("nir-a_1", 10, 10, 5, 5)])
    assert any(c.startswith("FAIL: same 2 IDs") for c in validate_submission(swapped, sample))
    bad = _write_rows(
        tmp_path / "bad.csv", [("nir-a_1", 11, 10, 5, 5), ("nir-a_2", math.nan, 900, 0, 5)]
    )
    failed = [c for c in validate_submission(bad, sample, init, sizes) if c.startswith("FAIL")]
    assert any("finite" in c for c in failed)
    assert any("init_rect" in c for c in failed)
    zero = _write_rows(tmp_path / "z.csv", [("nir-a_1", 10, 10, 5, 5), ("nir-a_2", 900, 10, 0, 5)])
    failed = [c for c in validate_submission(zero, sample, init, sizes) if c.startswith("FAIL")]
    assert any("width and height" in c for c in failed)
    assert any("within -W..2W" in c for c in failed)


class FakeDrive:
    """A local folder standing in for the HOT2026 Drive root."""

    def __init__(self, root):
        self.root = root

    def entries(self):
        return [
            {"Path": path.relative_to(self.root).as_posix(), "Size": path.stat().st_size}
            for path in sorted(self.root.rglob("*"))
            if path.is_file()
        ]

    def read_range(self, path, offset, count):
        with (self.root / path).open("rb") as file:
            file.seek(offset)
            return file.read(count)


def _png(mosaic):
    import io

    buffer = io.BytesIO()
    Image.fromarray(mosaic).save(buffer, format="PNG")
    return buffer.getvalue()


def _mosaic(size, value):
    return (np.arange(size * size, dtype=np.uint16).reshape(size, size) * 3 + value)


def _drive(tmp_path):
    import zipfile

    root = tmp_path / "drive"
    # NIR bee3: full FC (3 JPGs) and a longer HSI folder (4 frames), 10x10 mosaic -> 2x2 cube.
    fc = root / "validation" / "HSI-NIR-FalseColor" / "bee3"
    hsi = root / "validation" / "HSI-NIR" / "bee3"
    fc.mkdir(parents=True)
    hsi.mkdir(parents=True)
    for index in range(1, 4):
        Image.fromarray(np.full((2, 2, 3), index * 40, dtype=np.uint8)).save(fc / f"{index:04d}.jpg")
    for index in range(1, 5):
        (hsi / f"{index:04d}.png").write_bytes(_png(_mosaic(10, index)))
    for folder in (fc, hsi):
        (folder / "init_rect.txt").write_text("0\t0\t1\t1\n")
    # VIS cat1: HSI zip (8x8 mosaics -> 2x2 cube) and an incomplete FC folder (1 JPG).
    vis = root / "validation" / "HSI-VIS"
    vis.mkdir(parents=True)
    with zipfile.ZipFile(vis / "cat1.zip", "w") as archive:
        for index in range(1, 3):
            archive.writestr(f"cat1/{index:04d}.png", _png(_mosaic(8, index)))
        archive.writestr("cat1/init_rect.txt", "1,1,1,1\n")
    partial = root / "validation" / "HSI-VIS-FalseColor" / "cat1"
    partial.mkdir(parents=True)
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(partial / "0001.jpg")
    # RedNIR bee1: HSI folder only.
    red = root / "validation" / "HSI-RedNIR" / "bee1"
    red.mkdir(parents=True)
    for index in range(1, 3):
        (red / f"{index:04d}.png").write_bytes(_png(_mosaic(8, index)))
    (red / "init_rect.txt").write_text("0 0 2 2\n")
    return FakeDrive(root)


def test_prepare_copies_fc_renders_hsi_and_resumes(tmp_path):
    drive = _drive(tmp_path)
    sample = _write_sample(tmp_path / "sample.csv")
    out = tmp_path / "prepared"

    results = run_prepare(
        drive, drive.entries(), sample, out, render_all=True, workers=2, log=lambda m: None
    )

    assert results["errors"] == [] and exit_code(results["checks"]) == 0, results["checks"]
    sources = {row["video_id"]: row["source"] for row in results["manifest"]}
    assert sources == {"nir-bee3": "fc", "vis-cat1": "rendered", "rednir-bee1": "rendered"}
    # FC copied byte for byte (renamed), only the sample's 3 of the HSI's 4 frames.
    original = (drive.root / "validation/HSI-NIR-FalseColor/bee3/0002.jpg").read_bytes()
    assert (out / "NIR" / "bee3" / "00000002.jpg").read_bytes() == original
    assert max(p.name for p in (out / "NIR" / "bee3").glob("*.jpg")) == "00000003.jpg"
    rendered = out / "VIS" / "cat1"
    with Image.open(rendered / "00000001.jpg") as image:
        assert image.size == (2, 2) and image.mode == "RGB"
    assert (rendered / "init_rect.txt").read_text() == "1,1,1,1\n"
    assert len(list((out / RENDERED_DIR / "NIR" / "bee3").glob("*.jpg"))) == 3  # --render-all
    meta = json.loads((rendered / "prep.json").read_text())
    assert (meta["width"], meta["height"]) == (meta["cube_width"], meta["cube_height"]) == (2, 2)

    again = run_prepare(drive, drive.entries(), sample, out, log=lambda m: None)
    assert (again["prepared"], again["skipped"]) == (0, 3)


def test_static_tracker_end_to_end(tmp_path):
    drive = _drive(tmp_path)
    sample = _write_sample(tmp_path / "sample.csv")
    prepared = tmp_path / "prepared"
    run_prepare(drive, drive.entries(), sample, prepared, log=lambda m: None)

    result = run_batch(prepared, sample, tmp_path / "results", tracker="static", log=lambda m: None)

    assert exit_code(result["checks"]) == 0, result["checks"]
    lines = (tmp_path / "results" / "submission.csv").read_text().splitlines()
    assert len(lines) == 1 + sum(SAMPLE.values())
    assert lines[1] == "nir-bee3_1,0.00,0.00,1.00,1.00"
    assert lines[4] == "vis-cat1_1,1.00,1.00,1.00,1.00"
    assert (tmp_path / "results" / "predictions" / "rednir-bee1.txt").is_file()

    again = run_batch(prepared, sample, tmp_path / "results", tracker="static", log=lambda m: None)
    assert again["tracked"] == 0 and exit_code(again["checks"]) == 0  # resumed


def test_batch_reports_missing_predictions(tmp_path):
    drive = _drive(tmp_path)
    sample = _write_sample(tmp_path / "sample.csv")
    prepared = tmp_path / "prepared"
    run_prepare(drive, drive.entries(), sample, prepared, log=lambda m: None)

    result = run_batch(
        prepared, sample, tmp_path / "results", tracker="static", limit=1, log=lambda m: None
    )

    assert result["checks"] == ["FAIL: predictions for every sample video (2 missing)"]


def test_batch_allow_partial_writes_a_partial_submission(tmp_path):
    drive = _drive(tmp_path)
    sample = _write_sample(tmp_path / "sample.csv")
    prepared = tmp_path / "prepared"
    run_prepare(drive, drive.entries(), sample, prepared, videos=["vis-cat1"], log=lambda m: None)

    result = run_batch(
        prepared, sample, tmp_path / "results", tracker="static", allow_partial=True, log=lambda m: None
    )

    assert exit_code(result["checks"]) == 0, result["checks"]
    lines = (tmp_path / "results" / "submission_partial.csv").read_text().splitlines()
    assert lines[1:] == ["vis-cat1_1,1.00,1.00,1.00,1.00", "vis-cat1_2,1.00,1.00,1.00,1.00"]
