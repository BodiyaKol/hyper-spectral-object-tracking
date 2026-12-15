"""Stream HOT2026 mosaics from Drive and create a universal model submission."""

import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

REPO_URL = "https://github.com/BodiyaKol/hyper-spectral-object-tracking.git"
REPO_BRANCH = "CNN-adapter+conversion+model-final"
VIPT_URL = "https://github.com/jiawen-zhu/ViPT.git"
COMPETITION = "hyperspectral-object-tracking-challenge-2026"
CHECKPOINT_NAME = "ViPT_deep_rgbt.pth"
CHECKPOINT_FILE_ID = "1AP-6l7unyfDBpu0aUa-NFReM2g3L49DL"
DEFAULT_CHECKPOINT_URL = f"https://drive.google.com/uc?id={CHECKPOINT_FILE_ID}"
HOT2026_ROOT_FOLDER_ID = "1heJqpBgq42GpbH8y5TFF5IreE5lceqiW"
REPO_ROOT = Path("/tmp/repo")
INPUT_ROOT = Path("/kaggle/input")
WORKING_ROOT = Path("/kaggle/working")
REPORT_PATH = WORKING_ROOT / "submit_universal_summary.json"
SAMPLE_NAMES = ("sample_submission.csv", "sample_submisson.csv")
RCLONE_OPTION_NAMES = {
    "type", "scope", "client_id", "client_secret", "token", "team_drive", "root_folder_id",
}


def find_checkpoint(root: Path, name: str) -> Path | None:
    if not root.is_dir():
        return None
    matches = sorted(path for path in root.rglob(name) if path.is_file() and path.stat().st_size)
    if len(matches) > 1:
        raise ValueError(f"Multiple {name} files found; attach only one: {matches}")
    return matches[0] if matches else None


def find_sample_submission(input_root: Path, repo_root: Path) -> Path | None:
    matches = (
        sorted(path for name in SAMPLE_NAMES for path in input_root.rglob(name))
        if input_root.is_dir() else []
    )
    matches = [path for path in matches if path.is_file() and path.stat().st_size]
    if len(matches) > 1:
        raise ValueError(f"Multiple sample submission files found: {matches}")
    if matches:
        return matches[0]
    for name in SAMPLE_NAMES:
        fallback = repo_root / "data" / name
        if fallback.is_file() and fallback.stat().st_size:
            return fallback
    return None


def run_command(*args):
    print("Running:", " ".join(str(arg) for arg in args), flush=True)
    subprocess.run([str(arg) for arg in args], check=True)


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


def prepare_sample() -> Path:
    sample = find_sample_submission(INPUT_ROOT, REPO_ROOT)
    if sample is not None:
        return sample
    credentials = (
        bool(os.environ.get("KAGGLE_API_TOKEN"))
        or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or (Path.home() / ".kaggle" / "kaggle.json").is_file()
    )
    if not credentials or shutil.which("kaggle") is None:
        raise FileNotFoundError(
            "sample_submission.csv not found; attach the competition data "
            "or configure the Kaggle CLI"
        )
    download_root = Path("/tmp/hot2026_sample")
    download_root.mkdir(parents=True, exist_ok=True)
    run_command(
        "kaggle", "competitions", "download", "-c", COMPETITION,
        "-f", "sample_submisson.csv", "-p", download_root,
    )
    for name in SAMPLE_NAMES:
        sample = download_root / name
        if sample.is_file() and sample.stat().st_size:
            return sample
    for archive_path in sorted(download_root.glob("*.zip")):
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if Path(name).name in SAMPLE_NAMES]
            if len(members) == 1:
                sample = download_root / Path(members[0]).name
                sample.write_bytes(archive.read(members[0]))
                if sample.stat().st_size:
                    return sample
    raise FileNotFoundError("Competition download did not contain sample_submission.csv")


def rclone_option(config: str, name: str) -> str | None:
    field = re.search(
        rf"\b{re.escape(name)}\s*=\s*(?![A-Za-z_]\w*\s*=)([A-Za-z0-9._-]+)", config
    )
    value = field.group(1) if field else None
    return value if value not in RCLONE_OPTION_NAMES else None


def without_team_drive(config: str) -> str:
    return re.sub(r"(?m)^[ \t]*team_drive[ \t]*=[^\r\n]*(?:\r?\n|$)", "", config)


def setup_rclone() -> Path:
    if shutil.which("rclone") is None:
        installer = Path("/tmp/rclone-install.sh")
        run_command("curl", "-fsSL", "https://rclone.org/install.sh", "-o", installer)
        run_command("bash", installer)
    run_command("rclone", "version")
    destination = Path.home() / ".config" / "rclone" / "rclone.conf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    configs = sorted(INPUT_ROOT.rglob("rclone.conf")) if INPUT_ROOT.is_dir() else []
    configs = [path for path in configs if path.is_file() and path.stat().st_size]
    if len(configs) > 1:
        raise ValueError("Multiple rclone.conf files are mounted; attach only one")
    if configs:
        mounted_config = configs[0].read_text(encoding="utf-8")
        destination.write_text(without_team_drive(mounted_config), encoding="utf-8")
    else:
        client = None
        client_checked = False

        def secret_value(name):
            nonlocal client, client_checked
            value = os.environ.get(name)
            if value:
                return value
            if not client_checked:
                client_checked = True
                try:
                    from kaggle_secrets import UserSecretsClient

                    client = UserSecretsClient()
                except ImportError:
                    pass
            if client is not None:
                try:
                    return client.get_secret(name)
                except Exception:  # noqa: BLE001
                    return None
            return None

        secret = (
            os.environ.get("RCLONE_CONF")
            or os.environ.get("RCLONE_CONFIG_GDRIVE_TOKEN")
            or secret_value("RCLONE_CONF")
            or secret_value("RCLONE_CONFIG_GDRIVE_TOKEN")
        )
        if secret:
            match = re.search(r"\{.*\}", secret, re.DOTALL)
            if match is None:
                raise ValueError("Rclone secret does not contain a token JSON object")
            token = json.loads(match.group(0))
            if not token.get("refresh_token"):
                raise ValueError("Rclone token does not contain a refresh_token")

            options = secret[:match.start()] + " " + secret[match.end():]
            scope = rclone_option(options, "scope") or "drive"
            client_id = rclone_option(options, "client_id") or secret_value(
                "RCLONE_CONFIG_GDRIVE_CLIENT_ID"
            )
            client_secret = rclone_option(options, "client_secret") or secret_value(
                "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"
            )
            lines = ["[gdrive]", "type = drive", f"scope = {scope}"]
            for name, value in (
                ("client_id", client_id),
                ("client_secret", client_secret),
            ):
                if value:
                    lines.append(f"{name} = {value}")
            lines.append(f"token = {json.dumps(token, separators=(',', ':'))}")
            destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
        elif not destination.is_file():
            raise RuntimeError("Attach rclone.conf or the RCLONE_CONF Kaggle secret")
        else:
            existing_config = destination.read_text(encoding="utf-8")
            filtered = without_team_drive(existing_config)
            if filtered != existing_config:
                destination.write_text(filtered, encoding="utf-8")
    destination.chmod(0o600)
    config = destination.read_text(encoding="utf-8")
    config_type = rclone_option(config, "type") or "(not set)"
    scope = rclone_option(config, "scope") or "(not set)"
    has_client_id = bool(rclone_option(config, "client_id"))
    has_client_secret = bool(rclone_option(config, "client_secret"))
    has_team_drive = bool(rclone_option(config, "team_drive"))
    print(
        f"rclone configuration prepared:\ntype = {config_type}\nscope = {scope}\n"
        f"has_client_id={has_client_id}\nhas_client_secret={has_client_secret}\n"
        f"has_team_drive={has_team_drive}",
        flush=True,
    )
    run_command("rclone", "lsd", "gdrive:", "--drive-root-folder-id", HOT2026_ROOT_FOLDER_ID)
    return destination


def load_listing(lister, video_ids):
    from hsi_tracking.data.inventory import parse_listing
    from hsi_tracking.data.remote_drive import RemoteNotFoundError
    from hsi_tracking.data.validation_prep import SOURCE_SPLITS, find_sources
    from hsi_tracking.submission import split_video_id

    video_ids = list(video_ids)
    candidates = sorted(INPUT_ROOT.rglob("listing.json")) if INPUT_ROOT.is_dir() else []
    candidates.append(REPO_ROOT / "results" / "inventory" / "listing.json")
    for path in candidates:
        if not path.is_file():
            continue
        entries = json.loads(path.read_text(encoding="utf-8"))
        sources = find_sources(entries, video_ids)
        if all(sources[video_id].get("hsi") for video_id in video_ids):
            print(f"Using Drive listing: {path}", flush=True)
            return sources
        print(f"Incomplete listing {path}; trying a fresh Drive listing", flush=True)
    entries = []
    sources = {}
    for split in SOURCE_SPLITS:
        print(f"Listing {split}/ on Drive...", flush=True)
        try:
            entries.extend(lister.list_recursive(split))
        except RemoteNotFoundError:
            print(f"Drive folder {split}/ not found", flush=True)
        sources = find_sources(entries, video_ids)
        if all(sources[video_id].get("hsi") for video_id in video_ids):
            return sources
    missing = [video_id for video_id in video_ids if not sources[video_id].get("hsi")]
    if missing:
        rows = parse_listing(entries)
        categories = {
            (row["split"], row["sensor"], row["kind"], row["is_false_color"]) for row in rows
        }
        print(f"Drive listing entries: {len(entries)}", flush=True)
        print(f"First entry paths: {[entry.get('Path') for entry in entries[:5]]}", flush=True)
        print(f"Parsed rows: {len(rows)}", flush=True)
        print(f"Parsed categories: {sorted(categories, key=str)}", flush=True)
        sample_ids = [(video_id, split_video_id(video_id)) for video_id in video_ids[:5]]
        print(f"Sample video IDs: {sample_ids}", flush=True)
        raise FileNotFoundError(f"Missing HSI sources for {len(missing)} videos: {missing[:10]}")
    return sources


class FallbackReader:
    def __init__(self, http_remote, fallback_remote, error_type):
        self.http_remote = http_remote
        self.fallback_remote = fallback_remote
        self.error_type = error_type

    def read_range(self, path, offset, count):
        if self.http_remote is not None:
            try:
                return self.http_remote.read_range(path, offset, count)
            except self.error_type as error:
                print(f"HTTP read failed; using rclone cat: {error}", flush=True)
                self.http_remote.close()
                self.http_remote = None
        return self.fallback_remote.read_range(path, offset, count)


def validate_sample_frames(sample_path, counts):
    from hsi_tracking.submission import read_sample_ids, split_row_id

    frames = defaultdict(list)
    for row_id in read_sample_ids(sample_path):
        video_id, index = split_row_id(row_id)
        frames[video_id].append(index)
    for video_id, count in counts.items():
        if sorted(frames[video_id]) != list(range(1, count + 1)):
            raise ValueError(f"Sample frame IDs are not unique and contiguous for {video_id}")


def stream_video(remote, rows, video_id, n_frames, model, cfg):
    import numpy as np
    from PIL import Image

    from hsi_tracking.data.dataset import parse_bbox_text
    from hsi_tracking.data.validation_prep import open_source
    from hsi_tracking.data.x2cube import mosaic_to_cube
    from hsi_tracking.models.tracker import HSISequenceTracker
    from hsi_tracking.submission import split_video_id

    sensor, _ = split_video_id(video_id)
    if not rows.get("hsi"):
        raise FileNotFoundError(f"{video_id}: HSI source is missing")
    hsi = open_source(remote, rows["hsi"])
    if len(hsi.frames) < n_frames:
        raise ValueError(f"{video_id}: expected {n_frames} HSI frames, found {len(hsi.frames)}")
    fc = open_source(remote, rows["fc"]) if rows.get("fc") else None
    init_source = next((source for source in (fc, hsi) if source and source.init_member), None)
    if init_source is None:
        raise FileNotFoundError(f"{video_id}: init_rect.txt not found in HSI or false-color source")
    init_text = init_source.read(init_source.init_member).decode("utf-8-sig")
    init_box = list(parse_bbox_text(init_text, source=f"{video_id}/init_rect.txt")[0])

    def read_cube(index):
        with Image.open(io.BytesIO(hsi.read(hsi.frames[index]))) as image:
            mosaic = np.asarray(image)
            if mosaic.ndim == 3 and mosaic.shape[2] == 1:
                mosaic = mosaic[..., 0]
            return mosaic_to_cube(mosaic, sensor).astype(np.float32)

    first_cube = read_cube(0)
    height, width = first_cube.shape[:2]
    tracker = HSISequenceTracker(model, cfg, device="cuda", sensor=sensor, auto_scale=True)
    tracker.initialize(first_cube, init_box)
    boxes = [init_box]
    for index in range(1, n_frames):
        boxes.append(tracker.track(read_cube(index))["target_bbox"])
    return boxes, init_box, (width, height)


def main():
    report = {
        "status": "failed", "best_checkpoint": None, "video_count": 0,
        "row_count": 0, "validation_checks": [], "video_seconds": {},
    }
    http_remote = None
    try:
        print("Python:", platform.python_version(), flush=True)
        if INPUT_ROOT.is_dir():
            for root, dirs, files in os.walk(INPUT_ROOT):
                dirs.sort()
                print(f"{root}: {sorted(dirs + files)}", flush=True)
        try:
            run_command("nvidia-smi")
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            print(f"nvidia-smi unavailable: {error}", flush=True)
        import torch

        print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; enable a Kaggle GPU accelerator")
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        run_command("git", "clone", "--branch", REPO_BRANCH, "--single-branch", REPO_URL, REPO_ROOT)
        run_command(sys.executable, "-m", "pip", "install", "-e", REPO_ROOT, "--no-deps")
        sys.path.insert(0, str(REPO_ROOT / "src"))
        run_command(
            sys.executable, "-m", "pip", "install", "-r",
            REPO_ROOT / "requirements-vipt-colab.txt", "gdown", "requests",
        )
        vipt_root = REPO_ROOT / "third_party" / "ViPT"
        vipt_root.parent.mkdir(parents=True, exist_ok=True)
        run_command("git", "clone", VIPT_URL, vipt_root)
        base_checkpoint = prepare_checkpoint()
        run_command(
            sys.executable, REPO_ROOT / "scripts/cnn-adapter/patch_vipt_hsi.py",
            "--repo", vipt_root,
        )
        best = find_checkpoint(INPUT_ROOT, "best.pt")
        if best is None:
            raise FileNotFoundError(
                "best.pt not found; attach the universal training kernel output"
            )
        report["best_checkpoint"] = str(best)
        sample_path = prepare_sample()
        report["sample_submission"] = str(sample_path)
        setup_rclone()

        from hsi_tracking.data.remote_drive import RcloneError, RcloneHttpRemote, RcloneRemote
        from hsi_tracking.models.tracker import build_hsi_adapted_vipt
        from hsi_tracking.submission import (
            exit_code,
            read_sample_submission,
            validate_submission,
            write_boxes,
            write_submission,
        )

        counts = read_sample_submission(sample_path)
        if not counts:
            raise ValueError("sample_submission.csv has no video frames")
        validate_sample_frames(sample_path, counts)
        report["expected_videos"] = len(counts)
        lister = RcloneRemote()
        sources = load_listing(lister, counts)
        http_remote = RcloneHttpRemote()
        try:
            http_remote.start()
            remote = FallbackReader(http_remote, lister, RcloneError)
        except (RcloneError, OSError) as error:
            http_remote.close()
            http_remote = None
            print(f"HTTP remote unavailable; using rclone cat: {error}", flush=True)
            remote = lister
        model, cfg = build_hsi_adapted_vipt(
            sensor=None, checkpoint=base_checkpoint, vipt_root=vipt_root, device="cuda"
        )
        model.load_adapters(best)
        model.eval()
        predictions, init_rects, frame_sizes = {}, {}, {}
        predictions_dir = WORKING_ROOT / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        for video_id, n_frames in counts.items():
            started = time.monotonic()
            try:
                boxes, init_box, frame_size = stream_video(
                    remote, sources[video_id], video_id, n_frames, model, cfg
                )
            finally:
                report["video_seconds"][video_id] = time.monotonic() - started
            write_boxes(predictions_dir / f"{video_id}.txt", boxes)
            predictions[video_id] = boxes
            init_rects[video_id] = init_box
            frame_sizes[video_id] = frame_size
            report["video_count"] += 1
            print(f"Tracked {video_id}: {n_frames} frames", flush=True)
        submission_path = WORKING_ROOT / "submission.csv"
        report["row_count"] = write_submission(predictions, sample_path, submission_path)
        checks = validate_submission(submission_path, sample_path, init_rects, frame_sizes)
        report["validation_checks"] = checks
        for line in checks:
            print(line, flush=True)
        if exit_code(checks):
            raise ValueError("Submission validation failed")
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if http_remote is not None:
            try:
                http_remote.close()
            except Exception as error:  # noqa: BLE001
                report["remote_close_error"] = f"{type(error).__name__}: {error}"
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Summary: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()