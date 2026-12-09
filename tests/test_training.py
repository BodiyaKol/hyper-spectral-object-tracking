import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from hsi_tracking.data.dataset import load_hsi_sequence
from hsi_tracking.training import (
    _giou_loss,
    estimate_input_scale,
    jitter_box,
    resolve_input_scale,
)


def test_jitter_box_without_jitter_returns_same_box():
    assert jitter_box([10, 20, 30, 40], 0.0, 0.0) == pytest.approx([10, 20, 30, 40])


def test_jitter_box_shift_stays_within_vipt_bounds():
    torch.manual_seed(0)
    box = [100.0, 100.0, 20.0, 20.0]
    for _ in range(200):
        x, y, width, height = jitter_box(box, center_jitter=3.0, scale_jitter=0.0)
        assert (width, height) == pytest.approx((20.0, 20.0))
        # Max offset is center_jitter / 2 * sqrt(w * h) = 30 px per axis.
        assert abs(x + width / 2 - 110.0) <= 30.0 + 1e-4
        assert abs(y + height / 2 - 110.0) <= 30.0 + 1e-4


def test_giou_loss_is_zero_for_identical_boxes():
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.3]])

    loss, iou = _giou_loss(boxes, boxes)

    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert float(iou) == pytest.approx(1.0)


def _write_sequence(directory, values):
    directory.mkdir()
    for index, value in enumerate(values, start=1):
        mosaic = np.full((8, 8), value, dtype=np.uint16)
        Image.fromarray(mosaic).save(directory / f"{index:04d}.png")
    (directory / "groundtruth_rect.txt").write_text(
        "\n".join("0 0 1 1" for _ in values), encoding="utf-8"
    )


def test_estimate_input_scale_follows_raw_value_range(tmp_path):
    _write_sequence(tmp_path / "seq", [300, 300, 300])
    sequence = load_hsi_sequence(tmp_path / "seq", "VIS")

    assert estimate_input_scale([sequence]) == pytest.approx(300.0)
    assert resolve_input_scale("auto", [sequence]) == pytest.approx(300.0)
    assert resolve_input_scale("255", [sequence]) == pytest.approx(255.0)
    with pytest.raises(ValueError):
        resolve_input_scale(0, [sequence])
