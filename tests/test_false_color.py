import numpy as np
import pytest

from hsi_tracking.false_color import band_groups, channel_means, channel_scale, render_false_color


def _cube(height=4, width=5, bands=16, offset=0):
    # Band b has value 100 * b (+ offset): high bands are brighter than low ones.
    values = np.arange(bands, dtype=np.uint16) * 100 + offset
    cube = np.broadcast_to(values, (height, width, bands)).copy()
    cube[..., :] += np.arange(width, dtype=np.uint16)[None, :, None]  # some spatial variation
    return cube


def test_band_groups_split_into_thirds():
    low, middle, high = band_groups(16)
    assert (low.tolist(), middle.tolist(), high.tolist()) == (
        list(range(6)),
        list(range(6, 11)),
        list(range(11, 16)),
    )


def test_render_shape_dtype_and_channel_order():
    image, (lo, hi) = render_false_color(_cube(), "VIS")

    assert image.shape == (4, 5, 3) and image.dtype == np.uint8
    assert lo.shape == hi.shape == (3,)
    means = channel_means(_cube())
    assert means[0, 0, 0] > means[0, 0, 1] > means[0, 0, 2]  # R = high bands, B = low bands


def test_saturated_pixels_are_ignored_for_the_scale():
    saturated = _cube()
    saturated[0, 0, :] = 65535

    image, scale = render_false_color(saturated, "VIS")

    assert np.allclose(channel_scale(channel_means(saturated))[1], scale[1])
    assert scale[1].max() < 65535 * 0.5  # p99 not pulled up by 65535
    assert (image[0, 0] == 255).all()  # fully saturated pixel renders white


def test_first_frame_scale_is_reused_for_later_frames():
    first, scale = render_false_color(_cube(), "VIS")
    brighter, scale_again = render_false_color(_cube(offset=200), "VIS", scale)

    assert all(np.array_equal(a, b) for a, b in zip(scale, scale_again, strict=True))
    assert brighter.mean() > first.mean()  # not re-normalized per frame


def test_wrong_band_count_is_rejected():
    with pytest.raises(ValueError, match="RedNIR cube must be"):
        render_false_color(_cube(bands=16), "RedNIR")
