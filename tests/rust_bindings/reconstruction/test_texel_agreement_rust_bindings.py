# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `SfmrReconstruction.read_texel_agreement` on the demo scene,
whose patch frames lie exactly in the surfaces its photographs show: a
measured surface stored tilted away from the truth reads a worse agreement
than the true, flat one, and the diagnostic offset search finds the tilt."""

import numpy as np
import pytest

from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction

# The tilt stored on the measured points, in half-extents per unit of `s`.
_TILT = 0.3


def _code(h):
    """The height code nearest ``h`` half-extents: ``h(c) = c (32 + |c|) / 20193``."""
    codes = np.arange(-127, 128)
    return int(codes[np.argmin(np.abs(codes * (32 + np.abs(codes)) / 20193 - h))])


def _measured(recon, measured, tilt):
    """``recon`` with the points in ``measured`` measured at the height
    ``tilt * s`` (zero at the centre, as the format asks) and every other
    point unmeasured, every texel seen by every observation."""
    n = recon.point_count
    r = np.asarray(recon.patch_bitmaps).shape[1]
    s = (2 * np.arange(r) + 1) / r - 1.0
    field = np.array([[_code(tilt * x) for x in s]] * r, dtype=np.int8)
    heights = np.zeros((n, r, r), np.int8)
    status = np.zeros(n, np.uint8)
    for p in measured:
        heights[p] = field
        status[p] = 1
    rows = np.packbits(np.ones((n, r * r), bool), axis=1, bitorder="little")
    return recon.clone_with_changes(
        patch_height_codes_y_x=heights,
        patch_visibility_y_x_bits=rows[np.asarray(recon.track_point_indexes)],
        patch_surface_status=status,
    )


@pytest.fixture(scope="module")
def scene(demo_workspace_once):
    """The demo reconstruction, its four most observed points, and its
    photographs."""
    recon = SfmrReconstruction.load(str(demo_workspace_once))
    counts = np.bincount(
        np.asarray(recon.track_point_indexes), minlength=recon.point_count
    )
    measured = sorted(int(p) for p in np.argsort(-counts, kind="stable")[:4])
    return recon, measured, ImagePyramidSet.read(recon)


def _s(recon):
    r = recon.patch_surface_resolution
    return np.broadcast_to((2 * np.arange(r) + 1) / r - 1.0, (r, r))


def test_a_tilted_surface_agrees_worse_than_the_true_one(scene):
    recon, measured, images = scene
    flat = _measured(recon, measured, 0.0).read_texel_agreement(images, points=measured)
    tilted = _measured(recon, measured, _TILT)
    got = tilted.read_texel_agreement(images, points=measured + [measured[0]])
    assert list(got["points"]) == measured
    assert got["search_offsets"] is None and got["search_residuals"] is None
    edge = np.abs(_s(tilted)) > 0.6
    for i, p in enumerate(measured):
        read = np.isfinite(got["residuals"][i])
        assert read.mean() > 0.8, p
        assert np.all(got["view_counts"][i][read] >= 2)
        assert np.all(got["degrees_of_freedom"][i][read] >= 1)
        # Where the stored tilt is largest the views are misplaced against
        # one another.
        both = edge & read & np.isfinite(flat["residuals"][i])
        assert np.median(got["residuals"][i][both]) > 2 * np.median(
            flat["residuals"][i][both]
        ), p
        k = int(np.bincount(np.asarray(recon.track_point_indexes))[p])
        assert got["view_residuals"][i].shape == (k,) + read.shape


def test_the_diagnostic_search_finds_the_stored_tilt(scene):
    recon, measured, images = scene
    tilted = _measured(recon, measured, _TILT)
    got = tilted.read_texel_agreement(images, points=measured, search_half_extents=0.5)
    want = -_TILT * _s(tilted)
    errors = []
    for i, p in enumerate(measured):
        offsets = got["search_offsets"][i]
        read = np.isfinite(offsets)
        errors.append(np.abs(offsets[read] - want[read]))
        assert np.all(np.abs(offsets[read]) <= 0.5 + 1e-6)
        # The search's residual is the least over its offsets, 0 among them.
        both = read & np.isfinite(got["residuals"][i])
        assert np.all(
            got["search_residuals"][i][both] <= got["residuals"][i][both] + 1e-6
        )
    # One point's patch reaches past its face of the cube, where no one
    # height fits every view; over the four the grid offsets find the tilt.
    assert np.median(np.concatenate(errors)) < 0.03


def test_the_result_is_read_only_arrays_and_names_what_was_not_read(scene):
    recon, measured, images = scene
    tilted = _measured(recon, measured, _TILT)
    unmeasured = next(p for p in range(recon.point_count) if p not in measured)
    got = tilted.read_texel_agreement(
        images, points=[measured[0], unmeasured], search_half_extents=0.2
    )
    assert set(got) == {
        "points",
        "residuals",
        "degrees_of_freedom",
        "view_counts",
        "view_residuals",
        "search_offsets",
        "search_residuals",
        "unmeasured",
        "at_infinity",
    }
    r = tilted.patch_surface_resolution
    assert got["residuals"].shape == (1, r, r) and got["residuals"].dtype == np.float32
    assert got["view_counts"].dtype == np.uint32
    assert got["degrees_of_freedom"].dtype == np.uint32
    assert list(got["unmeasured"]) == [unmeasured]
    assert got["at_infinity"].dtype == np.int64 and len(got["at_infinity"]) == 0
    for name in ("points", "residuals", "search_offsets", "view_counts", "unmeasured"):
        assert not got[name].flags.writeable, name
    assert not got["view_residuals"][0].flags.writeable


def test_bad_input_is_refused(scene):
    recon, measured, images = scene
    tilted = _measured(recon, measured, _TILT)
    with pytest.raises(IndexError, match="past the"):
        tilted.read_texel_agreement(images, points=[recon.point_count])
    with pytest.raises(ValueError, match="search_half_extents"):
        tilted.read_texel_agreement(images, points=[0], search_half_extents=0.0)
    with pytest.raises(ValueError, match="step_half_extents"):
        tilted.read_texel_agreement(
            images, points=[0], search_half_extents=1.0, step_half_extents=2.0
        )
    with pytest.raises(ValueError, match="unknown sampler"):
        tilted.read_texel_agreement(images, points=[0], sampler="nearest")
    with pytest.raises(ValueError, match="no patch surface"):
        recon.read_texel_agreement(images, points=[0])
