import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from hsi_tracking import training
from hsi_tracking.data.x2cube import get_sensor_spec
from hsi_tracking.models import tracker as tracker_module
from hsi_tracking.models.tracker import HSIAdaptedViPT


class StubViPT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.patch_size = 4
        self.backbone.embed_dim = 8
        self.backbone.blocks = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, template, search, external_prompts):
        value = template.mean(dim=(1, 2, 3)) + external_prompts[0].mean(dim=(1, 2))
        boxes = torch.sigmoid(value[:, None].expand(-1, 4)).unsqueeze(1)
        scores = torch.sigmoid(value[:, None, None, None].expand(-1, 1, 2, 2))
        return {"pred_boxes": boxes, "score_map": scores}


@pytest.fixture
def stub_vipt_modules(monkeypatch):
    for name in ("lib", "lib.train", "lib.train.data", "lib.utils"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    processing = types.ModuleType("lib.train.data.processing_utils")

    def sample_target(cube, box, factor, output_sz):
        return np.resize(cube, (output_sz, output_sz, cube.shape[-1])), 1.0, None

    def transform_image_to_crop(box, crop_box, factor, size, normalize=True):
        return torch.tensor([0.25, 0.25, 0.3, 0.3])

    processing.sample_target = sample_target
    processing.transform_image_to_crop = transform_image_to_crop
    monkeypatch.setitem(sys.modules, processing.__name__, processing)
    heatmap = types.ModuleType("lib.utils.heapmap_utils")
    heatmap.generate_heatmap = lambda boxes, size, stride: torch.ones(
        1, boxes.shape[1], size // stride, size // stride
    )
    monkeypatch.setitem(sys.modules, heatmap.__name__, heatmap)
    focal = types.ModuleType("lib.utils.focal_loss")

    class FocalLoss(torch.nn.Module):
        def forward(self, prediction, target):
            return (prediction - target).square().mean()

    focal.FocalLoss = FocalLoss
    monkeypatch.setitem(sys.modules, focal.__name__, focal)


def make_sequence(root, name, sensor, indices=(0, 2, 8)):
    path = root / name
    path.mkdir(parents=True)
    block = get_sensor_spec(sensor).block_size
    for index in range(len(indices)):
        mosaic = np.full((6 * block, 8 * block), 100, dtype=np.uint16)
        mosaic[0, 0] = 65535
        Image.fromarray(mosaic).save(path / f"{index + 1:04d}.png")
    (path / "groundtruth_rect.txt").write_text("-1,1,3,3\n" * len(indices), encoding="utf-8")
    (path / "frame_index.txt").write_text("\n".join(map(str, indices)), encoding="utf-8")
    (path / "meta.json").write_text(json.dumps({"frame_width": 8, "frame_height": 6}))
    return path


def make_config():
    crop = SimpleNamespace(SIZE=8, FACTOR=2.0)
    return SimpleNamespace(
        DATA=SimpleNamespace(TEMPLATE=crop, SEARCH=crop),
        MODEL=SimpleNamespace(BACKBONE=SimpleNamespace(STRIDE=4)),
    )


def test_sensor_sampler_balances_homogeneous_batches():
    dataset = SimpleNamespace(
        pairs=[(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1)],
        sequence_sensors=["VIS", "NIR", "RedNIR"],
    )
    sampler = training.SensorGroupedBatchSampler(dataset, batch_size=2, seed=7)
    batches = list(sampler)
    assert batches == list(sampler)
    counts = {sensor: 0 for sensor in dataset.sequence_sensors}
    for batch in batches:
        sensors = {dataset.sequence_sensors[dataset.pairs[index][0]] for index in batch}
        assert len(sensors) == 1
        counts[sensors.pop()] += len(batch)
    assert counts == {"VIS": 3, "NIR": 3, "RedNIR": 3}


def test_pairs_use_original_indices_clipped_boxes_jitter_and_scale(
    tmp_path, monkeypatch, stub_vipt_modules
):
    vis = make_sequence(tmp_path, "vis_seq", "VIS")
    nir = make_sequence(tmp_path, "nir_seq", "NIR")
    jitters = []

    def jitter(box, center, scale):
        jitters.append((center, scale))
        return box

    monkeypatch.setattr(training, "jitter_box", jitter)
    dataset = training.HSIFramePairDataset(
        sequence_items=[(vis, "VIS"), (nir, "NIR")],
        template_size=8, search_size=8, template_factor=2, search_factor=2,
        max_frame_gap={"VIS": 4, "NIR": 10},
        jitter_by_sensor={"VIS": (3, 0.25), "NIR": (3, 0.3)},
        per_video_scale=True, return_meta=True,
    )
    assert dataset._search_candidates(0, 0) == [1]
    assert dataset._search_candidates(1, 0) == [1, 2]
    assert dataset.sequences[0].boxes[0] == (0.0, 1.0, 2.0, 3.0)
    assert dataset.sequence_scales == [100.0, 100.0]
    assert training.estimate_sequence_input_scale(np.full((2, 2), 65535)) == 1.0
    for sensor in ("VIS", "NIR"):
        index = next(i for i, (seq, _) in enumerate(dataset.pairs)
                     if dataset.sequence_sensors[seq] == sensor)
        sample = dataset[index]
        assert sample[3:] == (sensor, 100.0)
    assert jitters == [(3, 0.25), (3, 0.3)]


@pytest.mark.parametrize("sensor,channels", [("VIS", 16), ("NIR", 25), ("RedNIR", 15)])
def test_universal_forward_with_per_sample_scales(sensor, channels):
    model = HSIAdaptedViPT(StubViPT())
    cube = torch.stack((torch.full((channels, 8, 8), 100.0),
                        torch.full((channels, 8, 8), 200.0)))
    output = model(cube, cube, sensor=sensor, input_scale=torch.tensor([100.0, 200.0]))
    assert output["pred_boxes"].shape == (2, 1, 4)
    assert torch.allclose(output["pred_boxes"][0], output["pred_boxes"][1])
    with pytest.raises(ValueError, match="sensor"):
        model(cube, cube)


def test_universal_and_single_sensor_checkpoints(tmp_path):
    universal_path = tmp_path / "universal.pt"
    vis_path = tmp_path / "vis.pt"
    HSIAdaptedViPT(StubViPT()).save_adapters(universal_path)
    HSIAdaptedViPT(StubViPT(), sensor="VIS").save_adapters(vis_path)
    HSIAdaptedViPT(StubViPT(), sensor="NIR").load_adapters(universal_path)
    HSIAdaptedViPT(StubViPT()).load_adapters(vis_path)
    with pytest.raises(ValueError, match="does not match"):
        HSIAdaptedViPT(StubViPT(), sensor="NIR").load_adapters(vis_path)


def test_train_and_predict_universal_cpu(tmp_path, monkeypatch, stub_vipt_modules):
    vis = make_sequence(tmp_path, "car", "VIS")
    nir = make_sequence(tmp_path, "ball", "NIR")
    config = make_config()

    def build(**kwargs):
        return HSIAdaptedViPT(StubViPT()), config

    class StubTracker:
        def __init__(self, model, cfg, device, sensor, auto_scale):
            self.box = None

        def initialize(self, cube, box):
            self.box = list(box)

        def track(self, cube):
            return {"target_bbox": self.box}

    monkeypatch.setattr(training, "build_hsi_adapted_vipt", build)
    monkeypatch.setattr(tracker_module, "build_hsi_adapted_vipt", build)
    monkeypatch.setattr(tracker_module, "HSISequenceTracker", StubTracker)
    output = tmp_path / "trained"
    history = training.train_universal(
        [(vis, "VIS"), (nir, "NIR")], "unused.pth", output,
        epochs=2, max_steps=2, device="cpu",
    )
    assert history[-1]["global_step"] == 2
    assert (output / "latest.pt").is_file()
    assert (output / "best.pt").is_file()
    resumed = training.train_universal(
        [(vis, "VIS"), (nir, "NIR")], "unused.pth", output,
        epochs=2, max_steps=3, device="cpu", resume=output / "latest.pt",
    )
    assert resumed[-1]["global_step"] == 3
    script = Path(__file__).resolve().parents[1] / "scripts/cnn-adapter/predict_universal.py"
    spec = importlib.util.spec_from_file_location("predict_universal_test", script)
    assert spec is not None and spec.loader is not None
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    sample = tmp_path / "sample.csv"
    sample.write_text(
        "ID,x,y,width,height\nvis-car_1,0,0,0,0\nvis-car_2,0,0,0,0\n"
        "rednir-missing_1,0,0,0,0\n", encoding="utf-8"
    )
    result = tmp_path / "predictions"
    predict.main([
        "--checkpoint", str(output / "best.pt"), "--base-checkpoint", "unused.pth",
        "--vis-dir", str(vis), "--sample-submission", str(sample), "--allow-partial",
        "--device", "cpu", "--output-dir", str(result),
    ])
    assert (result / "metrics.json").is_file()
    assert (result / "submission_partial.csv").is_file()
    assert json.loads((result / "metrics.json").read_text())["overall"]["frames"] == 3