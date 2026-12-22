# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for :py:meth:`WarpMap.from_numpy`, the inverse of ``to_numpy``."""

from __future__ import annotations

import numpy as np
import pytest

from sfmtool.flow import ImagePyramid, WarpMap


def test_from_numpy_roundtrips_through_to_numpy():
    """Coordinates put in via from_numpy come back unchanged from to_numpy."""
    h, w = 5, 7
    rng = np.random.default_rng(0)
    map_x = rng.uniform(0, w, size=(h, w)).astype(np.float32)
    map_y = rng.uniform(0, h, size=(h, w)).astype(np.float32)

    wm = WarpMap.from_numpy(map_x, map_y)
    assert (wm.width, wm.height) == (w, h)

    out_x, out_y = wm.to_numpy()
    np.testing.assert_array_equal(out_x, map_x)
    np.testing.assert_array_equal(out_y, map_y)


def test_from_numpy_identity_map_remaps_image_to_itself():
    """An identity coordinate map resamples an image to itself.

    Pixel centers sit at half-integer coordinates (pixel ``(c, r)`` is sampled
    at source ``(c + 0.5, r + 0.5)``), matching the keypoint-position convention.
    """
    h, w = 4, 6
    image = np.arange(h * w, dtype=np.uint8).reshape(h, w)
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))

    wm = WarpMap.from_numpy(
        (cols + 0.5).astype(np.float32), (rows + 0.5).astype(np.float32)
    )
    out = np.asarray(wm.remap_bilinear(image))

    np.testing.assert_array_equal(out, image)


def test_from_numpy_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        WarpMap.from_numpy(np.zeros((3, 4), np.float32), np.zeros((4, 3), np.float32))


def test_image_pyramid_remap_aniso_matches_one_shot():
    """ImagePyramid.remap_aniso reuses a prebuilt pyramid but must match the
    one-shot WarpMap.remap_aniso pixel for pixel."""
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(40, 48), dtype=np.uint8)

    # A 2x-downscaling (compressive) map so the anisotropic path engages.
    h, w = 20, 24
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (cols * 2 + 0.5).astype(np.float32)
    map_y = (rows * 2 + 0.5).astype(np.float32)

    one_shot = np.asarray(WarpMap.from_numpy(map_x, map_y).remap_aniso(image))

    pyr = ImagePyramid(image)
    reused = np.asarray(pyr.remap_aniso(WarpMap.from_numpy(map_x, map_y)))

    assert pyr.num_levels >= 2
    np.testing.assert_array_equal(reused, one_shot)


def test_remap_aniso_averages_through_its_gamma():
    """A black and white checkerboard shrunk to half its size is half the light:
    sRGB's 188 by default, and what each power stores half the light as."""
    rows, cols = np.indices((64, 64))
    image = np.where((rows + cols) % 2 == 0, 0, 255).astype(np.uint8)
    rows, cols = np.indices((32, 32))
    warp = WarpMap.from_numpy(
        (cols * 2 + 1).astype(np.float32), (rows * 2 + 1).astype(np.float32)
    )

    def middle(**kwargs):
        return np.unique(np.asarray(warp.remap_aniso(image, **kwargs))[8:-8, 8:-8])

    assert middle() == middle(gamma="sRGB") == 188
    assert middle(gamma=1) == 128
    assert middle(gamma=2) == middle(gamma=2.0) == 180


@pytest.mark.parametrize(
    "gamma", ["srgb", "2.2", 0.45, 3.01, float("nan"), True, None, b"sRGB"]
)
def test_remap_aniso_refuses_an_invalid_gamma(gamma):
    """Only what a workspace's `mipmap_options` may hold is a gamma."""
    image = np.zeros((8, 8), dtype=np.uint8)
    warp = WarpMap.from_numpy(np.ones((2, 2), np.float32), np.ones((2, 2), np.float32))
    with pytest.raises(ValueError, match="gamma is "):
        warp.remap_aniso(image, gamma=gamma)


def test_remap_aniso_refuses_an_anisotropy_cap_of_zero():
    """A cap of 0 samples is a ValueError from both remap_aniso methods."""
    image = np.zeros((16, 16), dtype=np.uint8)
    cols, rows = np.meshgrid(np.arange(8), np.arange(8))
    map_x = (cols * 2 + 0.5).astype(np.float32)
    map_y = (rows * 2 + 0.5).astype(np.float32)
    with pytest.raises(ValueError, match="max_anisotropy"):
        WarpMap.from_numpy(map_x, map_y).remap_aniso(image, max_anisotropy=0)
    with pytest.raises(ValueError, match="max_anisotropy"):
        ImagePyramid(image).remap_aniso(
            WarpMap.from_numpy(map_x, map_y), max_anisotropy=0
        )
