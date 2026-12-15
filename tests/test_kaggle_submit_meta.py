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


class _Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


QUOTA = "googleapi: Error 403: The download quota for this file has been exceeded., downloadQuotaExceeded"


def test_download_archive_tries_own_copy_then_shared_file_with_timeouts(
    tmp_path, kernel, monkeypatch
):
    calls = []

    def fake_rclone(*args, timeout=None):
        calls.append((args, timeout))
        if args[1].startswith("gdrive:validation/"):
            Path(args[2]).write_bytes(b"zip")
            return _Result()
        return _Result(3, stderr="directory not found")

    monkeypatch.setattr(kernel, "rclone", fake_rclone)
    destination = tmp_path / "cache" / "current.zip"

    kernel.download_archive("validation/HSI-VIS/walker1.zip", destination)

    assert destination.read_bytes() == b"zip"
    (own, own_timeout), (shared, shared_timeout) = calls
    assert own[:3] == ("copyto", f"gdrive:{kernel.TMP_REMOTE_DIR}/walker1.zip", destination)
    assert "--drive-root-folder-id" not in " ".join(map(str, own))  # user's own Drive
    assert shared[:3] == ("copyto", "gdrive:validation/HSI-VIS/walker1.zip", destination)
    assert f"--drive-root-folder-id={kernel.HOT2026_ROOT_FOLDER_ID}" in shared
    for args in (own, shared):
        flags = " ".join(map(str, args))
        assert "--contimeout 15s --timeout 45s --retries 2 --low-level-retries 2" in flags
    assert own_timeout == shared_timeout == kernel.DOWNLOAD_TIMEOUT == 180


def test_download_archive_fails_fast_on_quota(tmp_path, kernel, monkeypatch):
    calls = []
    monkeypatch.setattr(
        kernel, "rclone", lambda *args, timeout=None: calls.append(args) or _Result(1, stderr=QUOTA)
    )

    with pytest.raises(kernel.ArchiveDownloadError, match="downloadQuotaExceeded"):
        kernel.download_archive("validation/HSI-VIS/headset.zip", tmp_path / "current.zip")
    assert len(calls) == 2  # own copy + shared file, no server-side copy
    assert not any("server-side" in " ".join(map(str, args)) for args in calls)


def _zip_sources(*video_ids):
    return {
        video_id: {
            "hsi": {
                "kind": "zip",
                "remote_path": f"validation/HSI-VIS/{video_id.split('-', 1)[1]}.zip",
            }
        }
        for video_id in video_ids
    }


def _sample(path, counts):
    lines = ["ID,x,y,width,height"]
    for video_id, count in counts.items():
        lines += [f"{video_id}_{frame},0,0,0,0" for frame in range(1, count + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_failed_video_is_skipped_and_submission_stays_valid(tmp_path, kernel, monkeypatch):
    counts = {"vis-headset": 3, "vis-herbs1": 2}
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "WORKING_ROOT", tmp_path / "working")
    monkeypatch.setattr(kernel, "CACHE_DIR", tmp_path / "cache")
    repo = tmp_path / "repo"
    monkeypatch.setattr(kernel, "REPO_ROOT", repo)
    init = repo / "results" / "inventory" / "gt" / "validation" / "HSI-VIS" / "headset.txt"
    init.parent.mkdir(parents=True)
    init.write_text("50\t60\t10\t20\n", encoding="utf-8")

    def fake_rclone(*args, timeout=None):
        if "headset" in args[1]:
            return _Result(1, stderr=QUOTA)
        Path(args[2]).write_bytes(b"zip")
        return _Result()

    streamed = []

    def fake_stream(remote, rows, video_id, n_frames, model, cfg):
        streamed.append(video_id)
        return [[5.0, 5.0, 4.0, 4.0]] * n_frames, [5.0, 5.0, 4.0, 4.0], (100, 50)

    monkeypatch.setattr(kernel, "rclone", fake_rclone)
    monkeypatch.setattr(kernel, "stream_video", fake_stream)
    report = {"video_count": 0}
    predictions_dir = tmp_path / "working" / "predictions"

    predictions, init_rects, sizes = kernel.track_videos(
        counts, _zip_sources(*counts), None, None, None, report, predictions_dir
    )

    assert streamed == ["vis-herbs1"]
    assert report["skipped_videos"] == ["vis-headset"]
    assert not (predictions_dir / "vis-headset.txt").exists()  # no fake predictions
    assert (predictions_dir / "vis-herbs1.txt").is_file()
    assert not list((tmp_path / "cache").glob("*.zip"))  # archive cleaned up

    sample = _sample(tmp_path / "sample.csv", counts)
    out = tmp_path / "working" / "submission.csv"
    checks = kernel.build_submission(counts, predictions, init_rects, sizes, sample, report, out)

    assert all(line.startswith("PASS") for line in checks), checks
    rows = out.read_text().splitlines()
    assert rows[1:4] == [f"vis-headset_{frame},50.00,60.00,10.00,20.00" for frame in (1, 2, 3)]
    assert rows[4] == "vis-herbs1_1,5.00,5.00,4.00,4.00"
    assert report["fallback_videos"] == {"vis-headset": "init_rect"}
    assert report["row_count"] == 5


def test_download_timeout_skips_the_video(tmp_path, kernel, monkeypatch):
    import subprocess

    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "WORKING_ROOT", tmp_path / "working")
    monkeypatch.setattr(kernel, "CACHE_DIR", tmp_path / "cache")

    def hanging(*args, timeout=None):
        raise subprocess.TimeoutExpired(cmd="rclone", timeout=timeout)

    monkeypatch.setattr(kernel, "rclone", hanging)
    monkeypatch.setattr(kernel, "stream_video", lambda *args: pytest.fail("must not stream"))
    report = {}

    predictions, _, _ = kernel.track_videos(
        {"vis-walker1": 2}, _zip_sources("vis-walker1"), None, None, None, report,
        tmp_path / "working" / "predictions",
    )

    assert predictions == {} and report["skipped_videos"] == ["vis-walker1"]


def test_track_videos_reuses_predictions_without_streaming(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "INPUT_ROOT", tmp_path / "input")
    monkeypatch.setattr(kernel, "WORKING_ROOT", tmp_path / "working")
    _write_predictions(tmp_path / "input" / "prev" / "predictions" / "vis-cat1.txt", ["1,2,3,4"] * 2)
    monkeypatch.setattr(kernel, "stream_video", lambda *args: pytest.fail("must not stream"))
    monkeypatch.setattr(kernel, "rclone", lambda *args, timeout=None: pytest.fail("no download"))
    report = {}

    predictions, _, _ = kernel.track_videos(
        {"vis-cat1": 2}, _zip_sources("vis-cat1"), None, None, None, report,
        tmp_path / "working" / "predictions",
    )

    assert predictions == {"vis-cat1": [[1, 2, 3, 4]] * 2}
    assert report["reused_videos"] == ["vis-cat1"]


def test_sample_fallback_repeats_a_lone_first_box(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path / "repo")  # no init_rect files
    sample = tmp_path / "sample.csv"
    sample.write_text(
        "ID,x,y,width,height\n"
        "nir-a_1,1,2,3,4\nnir-a_2,0,0,0,0\nnir-a_3,0,0,0,0\n"
        "nir-b_1,1,1,1,1\nnir-b_2,2,2,2,2\n",
        encoding="utf-8",
    )

    boxes, init, source = kernel.fallback_boxes("nir-a", 3, sample)
    assert boxes == [[1, 2, 3, 4]] * 3 and init == [1, 2, 3, 4] and source == "sample"
    boxes, _, _ = kernel.fallback_boxes("nir-b", 2, sample)
    assert boxes == [[1, 1, 1, 1], [2, 2, 2, 2]]  # used as-is


def test_repo_init_rect_prefers_the_hsi_folder(tmp_path, kernel, monkeypatch):
    monkeypatch.setattr(kernel, "REPO_ROOT", tmp_path)
    gt = tmp_path / "results" / "inventory" / "gt" / "validation"
    for folder, text in (("HSI-NIR-FalseColor", "9 9 9 9"), ("HSI-NIR", "1,2,3,4")):
        (gt / folder).mkdir(parents=True)
        (gt / folder / "bee2.txt").write_text(text + "\n", encoding="utf-8")

    assert kernel.repo_init_rect("nir-bee2") == [1, 2, 3, 4]
    assert kernel.repo_init_rect("nir-unknown") is None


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
