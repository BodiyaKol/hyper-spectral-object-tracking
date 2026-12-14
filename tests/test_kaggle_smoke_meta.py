import ast
import importlib.util
import json
from pathlib import Path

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