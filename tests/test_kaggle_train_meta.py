import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "train_universal"


@pytest.fixture
def kernel():
    path = KERNEL / "run.py"
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    spec = importlib.util.spec_from_file_location("kaggle_train_universal", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kernel_metadata():
    metadata = json.loads((KERNEL / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "id": "bohdankolodchak/hot2026-train-universal",
        "title": "hot2026-train-universal",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "bohdankolodchak/vis-dataset-run",
            "bohdankolodchak/nir-dataset-run",
            "bohdankolodchak/rednir-dataset-run",
        ],
    }
    assert (KERNEL / metadata["code_file"]).is_file()


def test_discover_sensor_roots_in_kernel_outputs(tmp_path, kernel):
    expected = {}
    for sensor in ("VIS", "NIR", "RedNIR"):
        name = sensor.lower()
        root = tmp_path / f"{name}-dataset-run" / f"hot2026-subset-{name}" / sensor
        for split in ("train", "val"):
            sequence = root / split / "sequence"
            sequence.mkdir(parents=True)
            (sequence / "groundtruth_rect.txt").write_text("0,0,1,1\n", encoding="utf-8")
        expected[sensor] = root
    assert kernel.discover_sensor_roots(tmp_path) == expected
    assert kernel.validation_roots(expected) == {
        sensor: root / "val" for sensor, root in expected.items()
    }


def test_discover_sensor_roots_accepts_unsplit_sensor_data(tmp_path, kernel):
    expected = {}
    for sensor in ("VIS", "NIR", "RedNIR"):
        root = tmp_path / f"hot2026-subset-{sensor.lower()}"
        sequence = root / "sequence"
        sequence.mkdir(parents=True)
        (sequence / "groundtruth_rect.txt").write_text("0,0,1,1\n", encoding="utf-8")
        expected[sensor] = root
    assert kernel.discover_sensor_roots(tmp_path) == expected
    assert kernel.validation_roots(expected) == {}


def test_discover_sensor_roots_reports_missing_sensors(tmp_path, kernel):
    (tmp_path / "other-input").mkdir()
    with pytest.raises(FileNotFoundError, match="VIS, NIR, RedNIR") as error:
        kernel.discover_sensor_roots(tmp_path)
    assert "other-input" in str(error.value)


def test_discover_sensor_roots_rejects_ambiguous_inputs(tmp_path, kernel):
    for run in ("first", "second"):
        for sensor in ("VIS", "NIR", "RedNIR"):
            root = tmp_path / run / sensor
            (root / "train").mkdir(parents=True)
            (root / "val").mkdir()
    with pytest.raises(ValueError, match="Multiple sensor roots"):
        kernel.discover_sensor_roots(tmp_path)


def test_main_runs_training_and_validation_with_resume(tmp_path, monkeypatch, kernel):
    inputs = tmp_path / "input"
    for sensor in ("VIS", "NIR", "RedNIR"):
        for split in ("train", "val"):
            sequence = inputs / sensor / split / "sequence"
            sequence.mkdir(parents=True)
            (sequence / "groundtruth_rect.txt").write_text("0,0,1,1\n", encoding="utf-8")
    resume = inputs / "previous" / "latest.pt"
    resume.parent.mkdir()
    resume.write_bytes(b"checkpoint")
    output = tmp_path / "working" / "universal_run"
    report = tmp_path / "working" / "train_universal_summary.json"
    monkeypatch.setattr(kernel, "INPUT_ROOT", inputs)
    monkeypatch.setattr(kernel, "OUTPUT_ROOT", output)
    monkeypatch.setattr(kernel, "REPORT_PATH", report)
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(kernel, "prepare_checkpoint", lambda: tmp_path / "base.pth")
    monkeypatch.setenv("TRAIN_BATCH_SIZE", "4")
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda index: "test GPU")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test", cuda=cuda))
    commands = []

    def run_command(*args):
        command = [str(arg) for arg in args]
        commands.append(command)
        if any(arg.endswith("/train_universal.py") for arg in command):
            output.mkdir(parents=True)
            (output / "best.pt").write_bytes(b"best")
            (output / "training_history.json").write_text('[{"epoch": 1}]', encoding="utf-8")
        if any(arg.endswith("/predict_universal.py") for arg in command):
            validation = output / "val_eval"
            validation.mkdir()
            (validation / "metrics.json").write_text('{"AUC": 0.5}', encoding="utf-8")

    monkeypatch.setattr(kernel, "run_command", run_command)
    kernel.main()
    train = next(cmd for cmd in commands if any(arg.endswith("/train_universal.py") for arg in cmd))
    assert train[train.index("--batch-size") + 1] == "4"
    assert train[train.index("--resume") + 1] == str(resume)
    assert any("pytest" in cmd for cmd in commands)
    prediction = next(cmd for cmd in commands if any("predict_universal.py" in arg for arg in cmd))
    for sensor in ("vis", "nir", "rednir"):
        assert f"--{sensor}-dir" in prediction
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["training_history"]["last"]["epoch"] == 1
    assert summary["validation_metrics"]["AUC"] == 0.5


def test_main_writes_summary_on_failure(tmp_path, monkeypatch, kernel):
    report = tmp_path / "working" / "train_universal_summary.json"
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "OUTPUT_ROOT", tmp_path / "working" / "universal_run")
    monkeypatch.setattr(kernel, "REPORT_PATH", report)
    monkeypatch.setattr(kernel, "run_command", lambda *args: None)
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test", cuda=cuda))
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        kernel.main()
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert "CUDA is unavailable" in summary["error"]