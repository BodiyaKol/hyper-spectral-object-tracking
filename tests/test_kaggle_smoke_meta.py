import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "smoke_vipt"


def test_kaggle_kernel_metadata():
    metadata = json.loads((KERNEL / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "id": "bohdankolodchak/hot2026-smoke-vipt",
        "title": "hot2026-smoke-vipt",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
    }
    assert (KERNEL / metadata["code_file"]).is_file()


def test_kaggle_script_is_syntax_valid_and_importable():
    path = KERNEL / "run.py"
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    spec = importlib.util.spec_from_file_location("kaggle_smoke_vipt", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.SENSORS == {"VIS": 16, "NIR": 25, "RedNIR": 15}
    assert callable(module.main)


def test_checkpoint_discovery(tmp_path):
    path = KERNEL / "run.py"
    spec = importlib.util.spec_from_file_location("kaggle_smoke_vipt", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.find_checkpoint(tmp_path) is None
    weights = tmp_path / "dataset" / module.CHECKPOINT_NAME
    weights.parent.mkdir()
    weights.touch()
    assert module.find_checkpoint(tmp_path) == weights


@pytest.mark.parametrize("override", [None, "https://example.com/checkpoint"])
def test_checkpoint_downloads_single_file(tmp_path, monkeypatch, override):
    spec = importlib.util.spec_from_file_location("kaggle_smoke_vipt", KERNEL / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(module, "DOWNLOAD_ROOT", tmp_path / "downloads")
    if override is None:
        monkeypatch.delenv("VIPT_CHECKPOINT_URL", raising=False)
    else:
        monkeypatch.setenv("VIPT_CHECKPOINT_URL", override)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        Path(kwargs["output"]).write_bytes(b"checkpoint")
        return kwargs["output"]

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))
    destination = module.prepare_checkpoint()
    assert destination.read_bytes() == b"checkpoint"
    assert calls == [
        {
            "url": override or module.DEFAULT_CHECKPOINT_URL,
            "output": str(destination),
            "fuzzy": True,
            "quiet": False,
        }
    ]


@pytest.mark.parametrize("create_empty", [False, True])
def test_checkpoint_rejects_missing_or_empty_download(tmp_path, monkeypatch, create_empty):
    spec = importlib.util.spec_from_file_location("kaggle_smoke_vipt", KERNEL / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(module, "DOWNLOAD_ROOT", tmp_path / "downloads")

    def download(**kwargs):
        if create_empty:
            Path(kwargs["output"]).touch()
        return kwargs["output"]

    monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=download))
    with pytest.raises(FileNotFoundError, match="download failed or is empty"):
        module.prepare_checkpoint()


def test_checkpoint_prefers_mounted_file(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("kaggle_smoke_vipt", KERNEL / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    weights = tmp_path / "dataset" / module.CHECKPOINT_NAME
    weights.parent.mkdir()
    weights.write_bytes(b"checkpoint")
    monkeypatch.setattr(module, "INPUT_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "gdown", None)
    assert module.prepare_checkpoint() == weights