"""Train and evaluate the universal HSI adapter in a Kaggle GPU kernel."""

import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

REPO_URL = "https://github.com/BodiyaKol/hyper-spectral-object-tracking.git"
REPO_BRANCH = "CNN-adapter+conversion+model-final"
VIPT_URL = "https://github.com/jiawen-zhu/ViPT.git"
CHECKPOINT_NAME = "ViPT_deep_rgbt.pth"
CHECKPOINT_FILE_ID = "1AP-6l7unyfDBpu0aUa-NFReM2g3L49DL"
DEFAULT_CHECKPOINT_URL = f"https://drive.google.com/uc?id={CHECKPOINT_FILE_ID}"
REPO_ROOT = Path("/tmp/repo")
INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/universal_run")
REPORT_PATH = Path("/kaggle/working/train_universal_summary.json")
SENSORS = ("VIS", "NIR", "RedNIR")


def input_contents(input_root: Path) -> list[str]:
    if not input_root.is_dir():
        return []
    return [str(path) for path in sorted(input_root.iterdir())]


def discover_sensor_roots(input_root: Path) -> dict[str, Path]:
    """Find one unambiguous training root for each sensor in mounted kernel outputs."""
    input_root = Path(input_root)
    candidates = {sensor: [] for sensor in SENSORS}
    aliases = {
        name: sensor
        for sensor in SENSORS
        for name in (sensor.lower(), f"hot2026-subset-{sensor.lower()}")
    }
    visited = set()
    for current, directories, _ in os.walk(input_root, followlinks=True):
        path = Path(current)
        resolved = path.resolve()
        if resolved in visited:
            directories.clear()
            continue
        visited.add(resolved)
        directories.sort()
        sensor = aliases.get(path.name.lower())
        if sensor is None:
            continue
        if path.name.lower().startswith("hot2026-subset-") and any(
            name.lower() == sensor.lower() for name in directories
        ):
            continue
        split_root = (path / "train").is_dir() and (path / "val").is_dir()
        if split_root or any(path.rglob("groundtruth_rect.txt")):
            candidates[sensor].append(path)
            directories.clear()

    missing = [sensor for sensor, paths in candidates.items() if not paths]
    if missing:
        raise FileNotFoundError(
            f"Missing sensor roots: {', '.join(missing)}; "
            f"{input_root} contents: {input_contents(input_root)}"
        )
    ambiguous = {sensor: paths for sensor, paths in candidates.items() if len(paths) > 1}
    if ambiguous:
        raise ValueError(f"Multiple sensor roots found; attach only one per sensor: {ambiguous}")
    return {sensor: paths[0] for sensor, paths in candidates.items()}


def find_checkpoint(root: Path, name: str) -> Path | None:
    if not root.is_dir():
        return None
    matches = sorted(path for path in root.rglob(name) if path.is_file() and path.stat().st_size)
    if name == "latest.pt" and len(matches) > 1:
        raise ValueError(f"Multiple resume checkpoints found: {matches}")
    return matches[0] if matches else None


def prepare_checkpoint() -> Path:
    checkpoint = find_checkpoint(INPUT_ROOT, CHECKPOINT_NAME)
    if checkpoint is not None:
        return checkpoint
    import gdown

    destination = Path("/tmp/vipt_models") / CHECKPOINT_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("VIPT_CHECKPOINT_URL") or DEFAULT_CHECKPOINT_URL
    downloaded = gdown.download(url=url, output=str(destination), fuzzy=True, quiet=False)
    if not downloaded or not destination.is_file() or destination.stat().st_size == 0:
        raise FileNotFoundError(f"Failed to download checkpoint: {destination}")
    return destination


def run_command(*args):
    print("Running:", " ".join(str(arg) for arg in args), flush=True)
    subprocess.run([str(arg) for arg in args], check=True)


def validation_roots(sensor_roots: dict[str, Path]) -> dict[str, Path]:
    return {
        sensor: root / "val"
        for sensor, root in sensor_roots.items()
        if (root / "val").is_dir() and any((root / "val").rglob("groundtruth_rect.txt"))
    }


def read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"error": f"Could not read {path}: {error}"}


def main():
    report = {
        "status": "failed",
        "sensor_roots": {},
        "training_history": None,
        "validation_metrics": None,
        "output_files": [],
    }
    try:
        print("Python:", platform.python_version(), flush=True)
        print(f"{INPUT_ROOT} contents:", input_contents(INPUT_ROOT), flush=True)
        try:
            run_command("nvidia-smi")
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            print(f"nvidia-smi unavailable: {error}", flush=True)
        import torch

        print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; enable a Kaggle GPU accelerator.")
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        roots = discover_sensor_roots(INPUT_ROOT)
        report["sensor_roots"] = {sensor: str(path) for sensor, path in roots.items()}
        print("Sensor roots:", report["sensor_roots"], flush=True)

        run_command("git", "clone", "--branch", REPO_BRANCH, "--single-branch", REPO_URL, REPO_ROOT)
        run_command(sys.executable, "-m", "pip", "install", "-e", REPO_ROOT, "--no-deps")
        run_command(
            sys.executable, "-m", "pip", "install", "-r",
            REPO_ROOT / "requirements-vipt-colab.txt", "gdown", "pytest",
        )
        vipt_root = REPO_ROOT / "third_party" / "ViPT"
        vipt_root.parent.mkdir(parents=True, exist_ok=True)
        run_command("git", "clone", VIPT_URL, vipt_root)
        checkpoint = prepare_checkpoint()
        report["base_checkpoint"] = str(checkpoint)
        run_command(
            sys.executable, REPO_ROOT / "scripts/cnn-adapter/patch_vipt_hsi.py",
            "--repo", vipt_root,
        )
        run_command(
            sys.executable, "-m", "pytest", REPO_ROOT / "tests/test_universal_training.py", "-v"
        )

        command = [
            sys.executable, REPO_ROOT / "scripts/cnn-adapter/train_universal.py",
            "--vis-dir", roots["VIS"], "--nir-dir", roots["NIR"],
            "--rednir-dir", roots["RedNIR"], "--base-checkpoint", checkpoint,
            "--vipt-root", vipt_root, "--epochs", os.environ.get("TRAIN_EPOCHS", "15"),
            "--batch-size", os.environ.get("TRAIN_BATCH_SIZE", "8"),
            "--lr", os.environ.get("TRAIN_LR", "1e-4"),
            "--max-hours", os.environ.get("TRAIN_MAX_HOURS", "7.5"),
            "--num-workers", "2", "--device", "cuda", "--output-dir", OUTPUT_ROOT,
        ]
        resume = find_checkpoint(INPUT_ROOT, "latest.pt")
        if resume is not None:
            command.extend(("--resume", resume))
            report["resume_checkpoint"] = str(resume)
        run_command(*command)

        best = OUTPUT_ROOT / "best.pt"
        val_roots = validation_roots(roots)
        report["validation_roots"] = {sensor: str(path) for sensor, path in val_roots.items()}
        report["missing_validation_sensors"] = [
            sensor for sensor in SENSORS if sensor not in val_roots
        ]
        if best.is_file() and val_roots:
            predict = [
                sys.executable, REPO_ROOT / "scripts/cnn-adapter/predict_universal.py",
                "--checkpoint", best, "--base-checkpoint", checkpoint,
                "--vipt-root", vipt_root, "--device", "cuda",
                "--output-dir", OUTPUT_ROOT / "val_eval",
            ]
            for sensor, path in val_roots.items():
                predict.extend((f"--{sensor.lower()}-dir", path))
            run_command(*predict)
            if not (OUTPUT_ROOT / "val_eval" / "metrics.json").is_file():
                raise FileNotFoundError("Validation completed without metrics.json")
        else:
            report["validation_skipped"] = "Missing best.pt or labeled validation sequences"
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        history = read_json(OUTPUT_ROOT / "training_history.json")
        report["training_history"] = (
            {"records": len(history), "last": history[-1] if history else None}
            if isinstance(history, list) else history
        )
        report["validation_metrics"] = read_json(OUTPUT_ROOT / "val_eval" / "metrics.json")
        if OUTPUT_ROOT.is_dir():
            report["output_files"] = [
                str(path) for path in sorted(OUTPUT_ROOT.rglob("*")) if path.is_file()
            ]
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Summary: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()