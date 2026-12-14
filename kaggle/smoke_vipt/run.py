"""Run the pretrained HSI-adapted ViPT forward path on a Kaggle GPU."""

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_URL = "https://github.com/BodiyaKol/hyper-spectral-object-tracking.git"
REPO_BRANCH = "CNN-adapter+conversion+model-final"
VIPT_URL = "https://github.com/jiawen-zhu/ViPT.git"
MODELS_URL = "https://drive.google.com/drive/folders/1RCuJjkOalP4-CNicgfdN_A9-K1H3GndI"
CHECKPOINT_NAME = "ViPT_deep_rgbt.pth"
REPO_ROOT = Path("/tmp/repo")
INPUT_ROOT = Path("/kaggle/input")
REPORT_PATH = Path("/kaggle/working/smoke_vipt_report.json")
SENSORS = {"VIS": 16, "NIR": 25, "RedNIR": 15}


def run_command(*args):
    print("Running:", " ".join(str(arg) for arg in args), flush=True)
    subprocess.run([str(arg) for arg in args], check=True)


def find_checkpoint(root):
    if not root.is_dir():
        return None
    return next((path for path in sorted(root.rglob(CHECKPOINT_NAME)) if path.is_file()), None)


def prepare_checkpoint():
    checkpoint = find_checkpoint(INPUT_ROOT)
    if checkpoint:
        return checkpoint

    import gdown

    download_root = Path("/tmp/vipt_models")
    download_root.mkdir(parents=True, exist_ok=True)
    direct_url = os.environ.get("VIPT_CHECKPOINT_URL")
    if direct_url:
        destination = download_root / CHECKPOINT_NAME
        gdown.download(url=direct_url, output=str(destination), fuzzy=True, quiet=False)
    else:
        print("No mounted checkpoint; downloading the upstream public models folder.", flush=True)
        gdown.download_folder(url=MODELS_URL, output=str(download_root), quiet=False)
    checkpoint = find_checkpoint(download_root)
    if checkpoint is None:
        raise FileNotFoundError(
            "ViPT_deep_rgbt.pth not found. Attach it as a Kaggle dataset or set "
            "VIPT_CHECKPOINT_URL to a direct Google Drive download URL."
        )
    return checkpoint


def check_outputs(outputs, grid_size, torch):
    expected_shapes = {
        "pred_boxes": (1, 1, 4),
        "score_map": (1, 1, grid_size, grid_size),
        "size_map": (1, 2, grid_size, grid_size),
        "offset_map": (1, 2, grid_size, grid_size),
    }
    shapes = {}
    for name, expected in expected_shapes.items():
        tensor = outputs[name]
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != {expected}")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} contains non-finite values")
        shapes[name] = list(tensor.shape)
    return shapes


def main():
    report = {
        "status": "running",
        "python": platform.python_version(),
        "torch": None,
        "timm": None,
        "cuda_available": False,
        "gpu_name": None,
        "checkpoint_loaded": False,
        "sensors": {},
    }
    try:
        print("Python:", report["python"], flush=True)
        try:
            subprocess.run(["nvidia-smi"], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            print(f"nvidia-smi unavailable: {error}", flush=True)

        import torch

        report["torch"] = torch.__version__
        report["cuda_version"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        print(f"PyTorch: {torch.__version__}; CUDA available: {report['cuda_available']}")
        if not report["cuda_available"]:
            raise RuntimeError("CUDA is unavailable; enable a Kaggle GPU accelerator.")
        report["gpu_name"] = torch.cuda.get_device_name(0)
        print("GPU:", report["gpu_name"], flush=True)

        run_command("git", "clone", "--branch", REPO_BRANCH, "--single-branch", REPO_URL, REPO_ROOT)
        run_command(sys.executable, "-m", "pip", "install", "-e", REPO_ROOT, "--no-deps")
        sys.path.insert(0, str(REPO_ROOT / "src"))
        run_command(
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            REPO_ROOT / "requirements-vipt-colab.txt",
            "gdown",
        )

        import timm

        report["timm"] = timm.__version__
        print("timm:", timm.__version__, flush=True)
        vipt_root = REPO_ROOT / "third_party" / "ViPT"
        vipt_root.parent.mkdir(parents=True, exist_ok=True)
        run_command("git", "clone", VIPT_URL, vipt_root)
        checkpoint = prepare_checkpoint()
        report["checkpoint_path"] = str(checkpoint)
        run_command(
            sys.executable,
            REPO_ROOT / "scripts/cnn-adapter/patch_vipt_hsi.py",
            "--repo",
            vipt_root,
        )

        from hsi_tracking.models.tracker import HSIAdaptedViPT, build_hsi_adapted_vipt

        model, config = build_hsi_adapted_vipt(
            sensor="VIS", checkpoint=checkpoint, device="cuda", vipt_root=vipt_root
        )
        if not isinstance(model, HSIAdaptedViPT):
            raise TypeError("Builder did not return HSIAdaptedViPT")
        report["checkpoint_loaded"] = True
        model.eval()
        template_size = config.DATA.TEMPLATE.SIZE
        search_size = config.DATA.SEARCH.SIZE
        grid_size = search_size // config.MODEL.BACKBONE.STRIDE

        for sensor, channels in SENSORS.items():
            model.sensor = sensor
            template = torch.rand(1, channels, template_size, template_size, device="cuda") * 255
            search = torch.rand(1, channels, search_size, search_size, device="cuda") * 255
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                outputs = model(template, search)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            shapes = check_outputs(outputs, grid_size, torch)
            report["sensors"][sensor] = {"channels": channels, "shapes": shapes, "seconds": elapsed}
            print(f"{sensor}: {shapes}, {elapsed:.3f}s", flush=True)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()