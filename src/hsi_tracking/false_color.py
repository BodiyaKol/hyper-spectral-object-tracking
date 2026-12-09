"""False-color rendering of HSI cubes for RGB trackers (SAMURAI).

The bands are split into three equal index ranges; their means become the
color channels (R = high bands, G = middle, B = low; for VIS this is the
spectral order, for NIR/RedNIR simply by index). Each channel is stretched
between its p1 and p99 on the video's FIRST frame (saturated 65535 values
ignored), clipped and gamma-corrected, so a whole video uses one mapping and
brightness does not flicker between frames.
"""

from __future__ import annotations

import warnings

import numpy as np

from hsi_tracking.data.x2cube import get_sensor_spec

SATURATED = 65535
GAMMA = 0.8


def band_groups(n_bands: int) -> list[np.ndarray]:
	"""Band indices of the low, middle and high thirds."""
	if n_bands < 3:
		raise ValueError(f"Need at least 3 bands, got {n_bands}")
	return np.array_split(np.arange(n_bands), 3)


def channel_means(cube: np.ndarray) -> np.ndarray:
	"""H x W x 3 float array (R = high, G = middle, B = low band means), NaN where all saturated."""
	cube = np.asarray(cube)
	values = cube.astype(np.float32)
	values[cube == SATURATED] = np.nan
	low, middle, high = band_groups(cube.shape[-1])
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay NaN
		return np.stack(
			[np.nanmean(values[..., group], axis=-1) for group in (high, middle, low)], axis=-1
		)


def channel_scale(channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Per-channel (p1, p99) of the finite values; the high end is kept above the low end."""
	lo, hi = np.zeros(3, np.float32), np.ones(3, np.float32)
	for channel in range(3):
		values = channels[..., channel]
		values = values[np.isfinite(values)]
		if values.size:
			lo[channel], hi[channel] = np.percentile(values, [1, 99])
		if hi[channel] <= lo[channel]:
			hi[channel] = lo[channel] + 1.0
	return lo, hi


def render_false_color(
	cube: np.ndarray, sensor: str, scale: tuple | None = None, gamma: float = GAMMA
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
	"""Render an H x W x C HSI cube as an H x W x 3 uint8 RGB image.

	``scale`` is the (lo, hi) pair returned for the video's first frame; leave
	it None for the first frame. Returns the image and the scale used. Pixels
	saturated in every band of a channel render at full brightness.
	"""
	spec = get_sensor_spec(sensor)
	if cube.ndim != 3 or cube.shape[-1] != spec.expected_bands:
		raise ValueError(
			f"{spec.name} cube must be H x W x {spec.expected_bands}, got {tuple(cube.shape)}"
		)
	channels = channel_means(cube)
	lo, hi = channel_scale(channels) if scale is None else (np.asarray(scale[0]), np.asarray(scale[1]))
	norm = (channels - lo) / (hi - lo)
	norm = np.where(np.isfinite(norm), norm, 1.0)
	image = np.clip(norm, 0.0, 1.0) ** gamma
	return (image * 255.0 + 0.5).astype(np.uint8), (lo, hi)
