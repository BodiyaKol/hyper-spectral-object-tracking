import ast
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "submit_universal"


@pytest.fixture
def kernel(monkeypatch):
    path = KERNEL / "run.py"
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    spec = importlib.util.spec_from_file_location("kaggle_submit_universal", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "run_command", lambda *args: None)
    return module


def test_kernel_metadata():
    metadata = json.loads((KERNEL / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "id": "bohdankolodchak/hot2026-submit-universal",
        "title": "hot2026-submit-universal",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        # Predictions of the interrupted earlier run (56 videos), reused on resume.
        "dataset_sources": ["bohdankolodchak/hot2026-submit-predictions"],
        "competition_sources": ["hyperspectral-object-tracking-challenge-2026"],
        "kernel_sources": ["bohdankolodchak/hot2026-train-universal"],
    }
    assert (KERNEL / metadata["code_file"]).is_file()


def test_checkpoint_discovery(tmp_path, kernel):
    assert kernel.find_checkpoint(tmp_path, "best.pt") is None
    checkpoint = tmp_path / "train" / "universal_run" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"adapter")
    assert kernel.find_checkpoint(tmp_path, "best.pt") == checkpoint
    other = tmp_path / "other" / "best.pt"
    other.parent.mkdir()
    other.write_bytes(b"adapter")
    with pytest.raises(ValueError, match="Multiple best.pt"):
        kernel.find_checkpoint(tmp_path, "best.pt")


def test_sample_discovery_prefers_mounted_competition(tmp_path, kernel):
    inputs = tmp_path / "input"
    repo = tmp_path / "repo"
    fallback = repo / "data" / "sample_submission.csv"
    fallback.parent.mkdir(parents=True)
    fallback.write_text("ID\n", encoding="utf-8")
    assert kernel.find_sample_submission(inputs, repo) == fallback
    mounted = inputs / "competition" / "sample_submission.csv"
    mounted.parent.mkdir(parents=True)
    mounted.write_text("ID\nvis-a_1\n", encoding="utf-8")
    assert kernel.find_sample_submission(inputs, repo) == mounted
    second = inputs / "other" / "sample_submission.csv"
    second.parent.mkdir()
    second.write_text("ID\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple sample submission files"):
        kernel.find_sample_submission(inputs, repo)


def test_sample_discovery_accepts_competition_filename(tmp_path, kernel):
    inputs = tmp_path / "input"
    repo = tmp_path / "repo"
    fallback = repo / "data" / "sample_submisson.csv"
    fallback.parent.mkdir(parents=True)
    fallback.write_text("ID\nvis-a_1\n", encoding="utf-8")
    assert kernel.find_sample_submission(inputs, repo) == fallback
    mounted = inputs / "competitions" / "hot2026" / "sample_submisson.csv"
    mounted.parent.mkdir(parents=True)
    mounted.write_text("ID\nvis-b_1\n", encoding="utf-8")
    assert kernel.find_sample_submission(inputs, repo) == mounted
    assert kernel.find_sample_submission(inputs, tmp_path / "other") == mounted


def test_sample_and_checkpoint_discovery_ignore_empty_files(tmp_path, kernel):
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "best.pt").touch()
    (inputs / "sample_submission.csv").touch()
    assert kernel.find_checkpoint(inputs, "best.pt") is None
    assert kernel.find_sample_submission(inputs, tmp_path / "repo") is None


def test_load_listing_finds_sensor_sources_across_drive_splits(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")
    entries = {
        "validation": [
            {"Path": "validation/HSI-NIR/bee2/0001.png", "Size": 100, "ModTime": None},
            {"Path": "validation/HSI-NIR/bee2/init_rect.txt", "Size": 12, "ModTime": None},
            {"Path": "validation/HSI-NIR-FalseColor/bee2/0001.jpg", "Size": 20},
            {"Path": "validation/HSI-RedNIR/rccar3/0001.png", "Size": 100},
            {"Path": "validation/HSI-VIS/walker2.zip", "Size": 1000},
        ],
        "ranking": [
            {"Path": "ranking/HSI-VIS/domino12/0001.png", "Size": 100},
            {"Path": "ranking/HSI-VIS/walker2.zip", "Size": 500},
        ],
    }
    calls = []

    def list_recursive(split):
        calls.append(split)
        return entries[split]

    sources = kernel.load_listing(
        SimpleNamespace(list_recursive=list_recursive),
        ["nir-bee2", "rednir-rccar3", "vis-walker2", "vis-domino12"],
    )
    assert calls == ["validation", "ranking"]
    assert sources["nir-bee2"]["hsi"]["remote_path"] == "validation/HSI-NIR/bee2"
    assert sources["nir-bee2"]["fc"]["remote_path"] == "validation/HSI-NIR-FalseColor/bee2"
    assert sources["rednir-rccar3"]["hsi"]["sensor"] == "RedNIR"
    assert sources["vis-walker2"]["hsi"]["remote_path"] == "validation/HSI-VIS/walker2.zip"
    assert sources["vis-domino12"]["hsi"]["remote_path"] == "ranking/HSI-VIS/domino12"


def test_load_listing_uses_real_cached_inventory_when_available(tmp_path, kernel, monkeypatch):
    listing = ROOT / "results" / "inventory" / "listing.json"
    if not listing.is_file():
        pytest.skip("Local Drive inventory listing is not available")
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPO_ROOT", ROOT)

    def unexpected_listing(split):
        raise AssertionError(f"Unexpected remote listing: {split}")

    sources = kernel.load_listing(
        SimpleNamespace(list_recursive=unexpected_listing),
        ["nir-bee2", "rednir-rccar3", "vis-walker2"],
    )
    assert sources["nir-bee2"]["hsi"]["remote_path"] == "validation/HSI-NIR/bee2"
    assert sources["rednir-rccar3"]["hsi"]["remote_path"] == "validation/HSI-RedNIR/rccar3"
    assert sources["vis-walker2"]["hsi"]["remote_path"] == "validation/HSI-VIS/walker2.zip"


def test_load_listing_stops_after_complete_validation(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")
    calls = []

    def list_recursive(split):
        calls.append(split)
        return [{"Path": "validation/HSI-NIR/bee2/0001.png", "Size": 100}]

    sources = kernel.load_listing(SimpleNamespace(list_recursive=list_recursive), ["nir-bee2"])
    assert calls == ["validation"]
    assert sources["nir-bee2"]["hsi"]["remote_path"] == "validation/HSI-NIR/bee2"


def test_load_listing_uses_ranking_when_validation_missing(tmp_path, kernel, monkeypatch):
    from hsi_tracking.data.remote_drive import RemoteNotFoundError

    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")
    calls = []

    def list_recursive(split):
        calls.append(split)
        if split == "validation":
            raise RemoteNotFoundError("validation missing")
        return [{"Path": "ranking/HSI-NIR/bee2/0001.png", "Size": 100}]

    sources = kernel.load_listing(SimpleNamespace(list_recursive=list_recursive), ["nir-bee2"])
    assert calls == ["validation", "ranking"]
    assert sources["nir-bee2"]["hsi"]["remote_path"] == "ranking/HSI-NIR/bee2"


def test_load_listing_reports_diagnostics_for_missing_sources(
    tmp_path, kernel, monkeypatch, capsys
):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")

    def list_recursive(split):
        return [{"Path": f"{split}/HSI-VIS/other.zip", "Size": 42}]

    with pytest.raises(FileNotFoundError, match="nir-bee2"):
        kernel.load_listing(SimpleNamespace(list_recursive=list_recursive), ["nir-bee2"])
    output = capsys.readouterr().out
    assert "Drive listing entries: 2" in output
    assert "validation/HSI-VIS/other.zip" in output
    assert "Parsed rows: 2" in output
    assert "('validation', 'VIS', 'zip', False)" in output
    assert "('nir-bee2', ('NIR', 'bee2'))" in output


def test_http_read_falls_back_to_rclone_cat(kernel):
    calls = []

    class HttpRemote:
        def read_range(self, path, offset, count):
            calls.append("http")
            raise RuntimeError("HTTP unavailable")

        def close(self):
            calls.append("close")

    class CatRemote:
        def read_range(self, path, offset, count):
            calls.append((path, offset, count))
            return b"data"

    reader = kernel.FallbackReader(HttpRemote(), CatRemote(), RuntimeError)
    assert reader.read_range("video", 0, 4) == b"data"
    assert reader.read_range("video", 4, 4) == b"data"
    assert calls == ["http", "close", ("video", 0, 4), ("video", 4, 4)]


def test_setup_rclone_uses_mounted_config(tmp_path, kernel, monkeypatch):
    inputs = tmp_path / "input"
    source = inputs / "config" / "rclone.conf"
    source.parent.mkdir(parents=True)
    source.write_text("[gdrive]\ntype = drive\nteam_drive = 0A123456789\n", encoding="utf-8")
    monkeypatch.setattr(kernel, "INPUT_ROOT", inputs)
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RCLONE_CONF", '{"refresh_token":"ignored-token"}')
    destination = kernel.setup_rclone()
    assert destination.read_text(encoding="utf-8") == "[gdrive]\ntype = drive\n"
    assert destination.stat().st_mode & 0o777 == 0o600


def test_setup_rclone_installs_and_checks_drive_access(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RCLONE_CONF", '{"refresh_token":"test-token"}')
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    commands = []
    monkeypatch.setattr(kernel, "run_command", lambda *args: commands.append(args))
    kernel.setup_rclone()
    assert commands == [
        ("curl", "-fsSL", "https://rclone.org/install.sh", "-o", Path("/tmp/rclone-install.sh")),
        ("bash", Path("/tmp/rclone-install.sh")),
        ("rclone", "version"),
        (
            "rclone", "lsd", "gdrive:", "--drive-root-folder-id",
            "1heJqpBgq42GpbH8y5TFF5IreE5lceqiW",
        ),
    ]


def test_setup_rclone_refreshes_existing_config_from_secret(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RCLONE_CONF", '{"refresh_token":"new-token"}')
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    destination = tmp_path / "home" / ".config" / "rclone" / "rclone.conf"
    destination.parent.mkdir(parents=True)
    destination.write_text("[gdrive]\ntoken = old-token\n", encoding="utf-8")
    assert 'token = {"refresh_token":"new-token"}\n' in kernel.setup_rclone().read_text()


def test_setup_rclone_propagates_drive_access_failure(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RCLONE_CONF", '{"refresh_token":"test-token"}')
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)

    def run_command(*args):
        if args[:2] == ("rclone", "lsd"):
            raise RuntimeError("Drive access failed")

    monkeypatch.setattr(kernel, "run_command", run_command)
    with pytest.raises(RuntimeError, match="Drive access failed"):
        kernel.setup_rclone()


@pytest.mark.parametrize("separator", ["\n", " "])
@pytest.mark.parametrize("source", ["env", "kaggle"])
def test_setup_rclone_preserves_custom_oauth_config(
    tmp_path, kernel, monkeypatch, capsys, separator, source
):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    token = {"access_token": "access-value", "refresh_token": "refresh-value"}
    secret = separator.join(
        [
            "[gdrive]", "type = drive", "scope = drive", "client_id = custom-id",
            "client_secret = custom-secret", "team_drive = shared-drive",
            f"token = {json.dumps(token)}",
        ]
    )
    monkeypatch.delenv("RCLONE_CONF", raising=False)
    monkeypatch.delenv("RCLONE_CONFIG_GDRIVE_TOKEN", raising=False)
    if source == "env":
        monkeypatch.setenv("RCLONE_CONF", secret)
    else:
        client = SimpleNamespace(get_secret=lambda name: secret if name == "RCLONE_CONF" else None)
        monkeypatch.setitem(
            sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=lambda: client)
        )
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert "scope = drive\n" in config
    assert "client_id = custom-id\n" in config
    assert "client_secret = custom-secret\n" in config
    assert "team_drive =" not in config
    assert f"token = {json.dumps(token, separators=(',', ':'))}\n" in config
    output = capsys.readouterr().out
    assert "type = drive\nscope = drive\nhas_client_id=True" in output
    assert "has_client_secret=True\nhas_team_drive=False" in output
    assert "custom-id" not in output and "custom-secret" not in output
    assert "refresh-value" not in output


@pytest.mark.parametrize(
    "next_key", ["type", "scope", "client_id", "client_secret", "token", "root_folder_id"]
)
@pytest.mark.parametrize("equals", [" = ", "="])
def test_rclone_option_does_not_consume_next_key(kernel, next_key, equals):
    config = f"[gdrive] team_drive = {next_key}{equals}value"
    assert kernel.rclone_option(config, "team_drive") is None


@pytest.mark.parametrize("name", ["client_id", "client_secret"])
@pytest.mark.parametrize("value", ["scope", "team_drive", "root_folder_id"])
def test_rclone_option_rejects_key_names_as_credentials(kernel, name, value):
    assert kernel.rclone_option(f"[gdrive] {name} = {value}", name) is None


@pytest.mark.parametrize("separator", [" ", "\n"])
def test_setup_rclone_omits_empty_team_drive_before_client_id(
    tmp_path, kernel, monkeypatch, capsys, separator
):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    secret = separator.join(
        [
            "[gdrive]", "type = drive", "scope = drive.readonly", "team_drive =",
            "client_id = my-id", "client_secret = my-sec", 'token = {"refresh_token":"tok"}',
        ]
    )
    monkeypatch.setenv("RCLONE_CONF", secret)
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert "team_drive =" not in config
    assert "client_id = my-id\n" in config
    assert "client_secret = my-sec\n" in config
    output = capsys.readouterr().out
    assert "has_client_id=True" in output
    assert "my-sec" not in output and '"refresh_token"' not in output


def test_setup_rclone_parses_token_before_empty_team_drive(tmp_path, kernel, monkeypatch, capsys):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv(
        "RCLONE_CONF",
        '[gdrive] type = drive scope = drive token = {"refresh_token":"tok"} '
        'team_drive =  client_id = my-id client_secret = my-sec',
    )
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert config == (
        '[gdrive]\ntype = drive\nscope = drive\nclient_id = my-id\n'
        'client_secret = my-sec\ntoken = {"refresh_token":"tok"}\n'
    )
    output = capsys.readouterr().out
    assert "type = drive\nscope = drive" in output
    assert "has_client_id=True\nhas_client_secret=True\nhas_team_drive=False" in output
    assert "my-id" not in output and "my-sec" not in output and "tok" not in output


@pytest.mark.parametrize("value", ["client_id", "scope", "short", "not/valid-id", "0A123456789"])
def test_setup_rclone_omits_team_drive(tmp_path, kernel, monkeypatch, value):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv(
        "RCLONE_CONF", f'[gdrive] team_drive = {value} token = {{"refresh_token":"tok"}}'
    )
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert "team_drive =" not in config


@pytest.mark.parametrize("source", ["env", "kaggle"])
def test_setup_rclone_accepts_bare_token_and_oauth_fallbacks(
    tmp_path, kernel, monkeypatch, capsys, source
):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    values = {
        "RCLONE_CONF": '{"refresh_token": "refresh-value"}',
        "RCLONE_CONFIG_GDRIVE_CLIENT_ID": "fallback-id",
        "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET": "fallback-secret",
    }
    for name in (*values, "RCLONE_CONFIG_GDRIVE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    if source == "env":
        for name, value in values.items():
            monkeypatch.setenv(name, value)
    else:
        client = SimpleNamespace(get_secret=values.get)
        monkeypatch.setitem(
            sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=lambda: client)
        )
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert "scope = drive\n" in config
    assert "client_id = fallback-id\n" in config
    assert "client_secret = fallback-secret\n" in config
    assert 'token = {"refresh_token":"refresh-value"}\n' in config
    output = capsys.readouterr().out
    assert "has_client_id=True\nhas_client_secret=True\nhas_team_drive=False" in output
    assert "fallback-id" not in output and "fallback-secret" not in output
    assert "refresh-value" not in output


def test_setup_rclone_accepts_bare_token_without_custom_oauth(
    tmp_path, kernel, monkeypatch, capsys
):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RCLONE_CONF", '{"refresh_token": "refresh-value"}')
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert "scope = drive\n" in config
    assert "client_id =" not in config and "client_secret =" not in config
    assert 'token = {"refresh_token":"refresh-value"}\n' in config
    output = capsys.readouterr().out
    assert "has_client_id=False\nhas_client_secret=False\nhas_team_drive=False" in output


def test_setup_rclone_prefers_env_token_over_kaggle_config(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel.shutil, "which", lambda program: "/usr/bin/rclone")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RCLONE_CONF", raising=False)
    monkeypatch.setenv("RCLONE_CONFIG_GDRIVE_TOKEN", '{"refresh_token":"env-token"}')
    for name in ("RCLONE_CONFIG_GDRIVE_CLIENT_ID", "RCLONE_CONFIG_GDRIVE_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    client = SimpleNamespace(
        get_secret=lambda name: (
            '{"refresh_token":"kaggle-token"}' if name == "RCLONE_CONF" else None
        )
    )
    monkeypatch.setitem(
        sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=lambda: client)
    )
    config = kernel.setup_rclone().read_text(encoding="utf-8")
    assert 'token = {"refresh_token":"env-token"}\n' in config
    assert "kaggle-token" not in config


def test_summary_written_when_cuda_is_unavailable(tmp_path, kernel, monkeypatch):
    report = tmp_path / "working" / "submit_universal_summary.json"
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "REPORT_PATH", report)
    monkeypatch.setattr(kernel, "run_command", lambda *args: None)
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test", cuda=cuda))
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        kernel.main()
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert "CUDA is unavailable" in summary["error"]


def test_stream_video_decodes_each_mosaic_and_uses_false_color_init(kernel, monkeypatch):
    from hsi_tracking.data import validation_prep

    image = io.BytesIO()
    Image.fromarray(np.full((8, 12), 100, dtype=np.uint16)).save(image, format="PNG")

    class Source:
        def __init__(self, frames, init_member):
            self.frames = frames
            self.init_member = init_member
            self.reads = []

        def read(self, member):
            self.reads.append(member)
            return b"1,1,1,1\n" if member == "init_rect.txt" else image.getvalue()

    hsi = Source(["0001.png", "0002.png"], None)
    false_color = Source([], "init_rect.txt")
    seen = []

    class Tracker:
        def __init__(self, model, cfg, device, sensor, auto_scale):
            assert (device, sensor, auto_scale) == ("cuda", "VIS", True)

        def initialize(self, cube, initial_bbox):
            seen.append((cube.shape, cube.dtype, list(initial_bbox)))

        def track(self, cube):
            seen.append((cube.shape, cube.dtype, None))
            return {"target_bbox": [1, 1, 1, 1]}

    monkeypatch.setattr(validation_prep, "open_source", lambda remote, row: row)
    monkeypatch.setitem(
        sys.modules, "hsi_tracking.models.tracker", SimpleNamespace(HSISequenceTracker=Tracker)
    )
    boxes, initial_box, size = kernel.stream_video(
        None, {"hsi": hsi, "fc": false_color}, "vis-car", 2, None, None
    )
    assert boxes == [[1, 1, 1, 1], [1, 1, 1, 1]]
    assert initial_box == [1, 1, 1, 1]
    assert size == (3, 2)
    assert hsi.reads == ["0001.png", "0002.png"]
    assert false_color.reads == ["init_rect.txt"]
    assert [entry[0] for entry in seen] == [(2, 3, 16), (2, 3, 16)]
    assert all(entry[1] == np.float32 for entry in seen)

def _write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def test_read_prediction_file_validates_rows(tmp_path, kernel):
    good = _write_predictions(tmp_path / "a.txt", ["1.00,2.00,3.00,4.00", "5 6 7 8"])
    assert kernel.read_prediction_file(good, 2) == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert kernel.read_prediction_file(good, 3) is None  # truncated
    bad = _write_predictions(tmp_path / "b.txt", ["1,2,3,4", "1,2,nan,4"])
    assert kernel.read_prediction_file(bad, 2) is None
    short = _write_predictions(tmp_path / "c.txt", ["1,2,3,4", "1,2,3"])
    assert kernel.read_prediction_file(short, 2) is None
    assert kernel.read_prediction_file(tmp_path / "missing.txt", 2) is None


def test_reuse_copies_valid_input_predictions_and_skips_truncated(tmp_path, kernel, monkeypatch):
    inputs, working = tmp_path / "input", tmp_path / "working"
    monkeypatch.setattr(kernel, "INPUT_ROOT", inputs)
    monkeypatch.setattr(kernel, "WORKING_ROOT", working)
    rows = ["10.00,20.00,5.00,5.00"] * 3
    found = _write_predictions(inputs / "previous-run" / "predictions" / "vis-cat1.txt", rows)
    _write_predictions(inputs / "previous-run" / "predictions" / "vis-dog.txt", rows[:2])

    boxes = kernel.reuse_predictions("vis-cat1", 3)

    assert boxes == [[10, 20, 5, 5]] * 3
    copied = working / "predictions" / "vis-cat1.txt"
    assert copied.read_text() == found.read_text()
    assert kernel.reuse_predictions("vis-dog", 3) is None  # truncated: track again
    assert not (working / "predictions" / "vis-dog.txt").exists()
    assert kernel.reuse_predictions("vis-head", 3) is None  # never tracked


def test_main_loop_reuses_predictions_instead_of_streaming(tmp_path, kernel, monkeypatch):
    """The per-video loop must not call stream_video for a reusable video."""
    import inspect

    source = inspect.getsource(kernel.main)
    reuse_at = source.index("reuse_predictions(video_id, n_frames)")
    assert reuse_at < source.index("stream_video(")
    assert "continue" in source[reuse_at : source.index("stream_video(")]


class _Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def test_download_archive_single_transfer(tmp_path, kernel, monkeypatch):
    calls = []

    def fake_rclone(*args):
        calls.append(args)
        Path(args[2]).write_bytes(b"zip")
        return _Result()

    monkeypatch.setattr(kernel, "rclone", fake_rclone)
    destination = tmp_path / "cache" / "current.zip"

    kernel.download_archive("validation/HSI-VIS/walker1.zip", destination)

    assert destination.read_bytes() == b"zip"
    assert calls == [
        (
            "copyto",
            "gdrive:validation/HSI-VIS/walker1.zip",
            destination,
            f"--drive-root-folder-id={kernel.HOT2026_ROOT_FOLDER_ID}",
        )
    ]


def test_download_quota_exceeded_uses_server_side_copy_and_deletes_it(
    tmp_path, kernel, monkeypatch
):
    calls = []
    quota = "googleapi: Error 403: The download quota for this file has been exceeded., downloadQuotaExceeded"

    def fake_rclone(*args):
        calls.append(args)
        if args[0] == "copyto" and args[1] == "gdrive:validation/HSI-VIS/headset.zip":
            return _Result(1, stderr=quota)
        if args[0] == "copyto" and str(args[1]).startswith(f"gdrive:{kernel.TMP_REMOTE_DIR}/"):
            Path(args[2]).write_bytes(b"zip")
        return _Result()

    monkeypatch.setattr(kernel, "rclone", fake_rclone)
    destination = tmp_path / "current.zip"

    kernel.download_archive("validation/HSI-VIS/headset.zip", destination)

    assert destination.read_bytes() == b"zip"
    server_copy, fetch, delete = calls[1], calls[2], calls[3]
    temporary = server_copy[2]
    assert temporary.startswith(f"gdrive:{kernel.TMP_REMOTE_DIR}/") and temporary.endswith(".zip")
    assert server_copy[0] == "copyto"
    assert server_copy[1] == (
        f"gdrive,root_folder_id={kernel.HOT2026_ROOT_FOLDER_ID}:validation/HSI-VIS/headset.zip"
    )
    assert "--drive-server-side-across-configs" in server_copy
    assert fetch == ("copyto", temporary, destination)  # own Drive: no root override
    assert delete == ("deletefile", temporary)


def test_temporary_copy_is_deleted_even_when_download_fails(tmp_path, kernel, monkeypatch):
    calls = []

    def fake_rclone(*args):
        calls.append(args)
        if args[0] == "copyto" and args[1].startswith("gdrive:validation/"):
            return _Result(1, stderr="downloadQuotaExceeded")
        if args[0] == "copyto" and str(args[1]).startswith(f"gdrive:{kernel.TMP_REMOTE_DIR}/"):
            return _Result(1, stderr="network error")
        return _Result()

    monkeypatch.setattr(kernel, "rclone", fake_rclone)

    with pytest.raises(RuntimeError, match="temporary copy"):
        kernel.download_archive("validation/HSI-VIS/headset.zip", tmp_path / "current.zip")
    assert calls[-1][0] == "deletefile"


def test_other_download_errors_do_not_use_the_fallback(tmp_path, kernel, monkeypatch):
    calls = []
    monkeypatch.setattr(
        kernel, "rclone", lambda *args: calls.append(args) or _Result(1, stderr="not found")
    )

    with pytest.raises(RuntimeError, match="copyto failed"):
        kernel.download_archive("validation/HSI-VIS/x.zip", tmp_path / "current.zip")
    assert len(calls) == 1


def test_cached_archive_reader_reads_local_file_and_falls_back(tmp_path, kernel):
    local = tmp_path / "current.zip"
    local.write_bytes(b"0123456789")
    remote = SimpleNamespace(read_range=lambda path, offset, count: b"remote")
    reader = kernel.CachedArchiveReader(remote, {"validation/HSI-VIS/a.zip": local})

    assert reader.read_range("validation/HSI-VIS/a.zip", 2, 3) == b"234"
    assert reader.read_range("validation/HSI-NIR-FalseColor/a/0001.jpg", 0, 4) == b"remote"


def test_reuse_finds_predictions_at_dataset_root(tmp_path, kernel, monkeypatch):
    inputs = tmp_path / "input"
    monkeypatch.setattr(kernel, "INPUT_ROOT", inputs)
    monkeypatch.setattr(kernel, "WORKING_ROOT", tmp_path / "working")
    _write_predictions(
        inputs / "datasets" / "bohdankolodchak" / "hot2026-submit-predictions" / "nir-bee2.txt",
        ["1,2,3,4"] * 2,
    )
    _write_predictions(inputs / "other" / "nir-bee3.txt", ["1,2,3,4"] * 2)  # not a predictions dir

    assert kernel.reuse_predictions("nir-bee2", 2) == [[1, 2, 3, 4]] * 2
    assert kernel.reuse_predictions("nir-bee3", 2) is None
