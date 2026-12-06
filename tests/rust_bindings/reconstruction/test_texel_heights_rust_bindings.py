# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `SfmrReconstruction.read_texel_heights` on the demo scene, whose
patch frames lie exactly in the surfaces its photographs show: a measured
surface stored tilted away from the truth reads back the offsets that undo
the tilt."""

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


def _tilted(recon, measured):
    """``recon`` with the points in ``measured`` measured at the height
    ``_TILT * s`` (zero at the centre, as the format asks) and every other
    point unmeasured, every texel seen by every observation."""
    n = recon.point_count
    r = np.asarray(recon.patch_bitmaps).shape[1]
    s = (2 * np.arange(r) + 1) / r - 1.0
    field = np.array([[_code(_TILT * x) for x in s]] * r, dtype=np.int8)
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
    """The demo reconstruction with its four most observed points measured
    tilted, and its photographs."""
    recon = SfmrReconstruction.load(str(demo_workspace_once))
    counts = np.bincount(
        np.asarray(recon.track_point_indexes), minlength=recon.point_count
    )
    measured = sorted(int(p) for p in np.argsort(-counts, kind="stable")[:4])
    return _tilted(recon, measured), measured, ImagePyramidSet.read(recon)


def test_the_offsets_undo_the_stored_tilt(scene):
    recon, measured, images = scene
    got = recon.read_texel_heights(images, points=measured + [measured[0]])
    assert list(got["points"]) == measured
    r = recon.patch_surface_resolution
    s = (2 * np.arange(r) + 1) / r - 1.0
    want = np.broadcast_to(-_TILT * s, (r, r))
    errors = []
    for i, p in enumerate(measured):
        offsets = got["offsets"][i]
        read = np.isfinite(offsets)
        assert read.mean() > 0.8, p
        error = np.abs(offsets[read] - want[read])
        errors.append(error)
        # The stored tilt is up to 0.3 half-extents; the reading takes most
        # of it out on every point, also one whose patch reaches past its
        # face of the cube, where no one height fits every view.
        assert np.mean(error < 0.05) > 0.5, (p, np.mean(error < 0.05))
        assert np.all(got["view_counts"][i][read] >= 2)
        # The residual at the best offset is no more than at the stored
        # height, and well under it where the tilt is largest.
        assert np.all(
            got["residuals"][i][read] <= got["base_residuals"][i][read] + 1e-6
        )
        edge = read & (np.abs(want) > 0.2)
        assert np.median(got["residuals"][i][edge]) < 0.5 * np.median(
            got["base_residuals"][i][edge]
        )
        k = int(np.bincount(np.asarray(recon.track_point_indexes))[p])
        assert got["view_residuals"][i].shape == (k, r, r)
    assert np.median(np.concatenate(errors)) < 0.02


def test_the_result_is_read_only_arrays_and_names_what_was_not_read(scene):
    recon, measured, images = scene
    unmeasured = next(p for p in range(recon.point_count) if p not in measured)
    got = recon.read_texel_heights(
        images, points=[measured[0], unmeasured], search_half_extents=0.2
    )
    assert set(got) == {
        "points",
        "offsets",
        "residuals",
        "base_residuals",
        "curvatures",
        "sigmas",
        "view_counts",
        "view_residuals",
        "unmeasured",
        "at_infinity",
    }
    r = recon.patch_surface_resolution
    assert got["offsets"].shape == (1, r, r) and got["offsets"].dtype == np.float32
    assert got["view_counts"].dtype == np.uint16
    assert list(got["unmeasured"]) == [unmeasured]
    assert got["at_infinity"].dtype == np.int64 and len(got["at_infinity"]) == 0
    for name in ("points", "offsets", "sigmas", "view_counts", "unmeasured"):
        assert not got[name].flags.writeable, name
    assert not got["view_residuals"][0].flags.writeable
    # Within a search of 0.2 every offset lies in it.
    read = np.isfinite(got["offsets"][0])
    assert np.all(np.abs(got["offsets"][0][read]) <= 0.2 + 1e-6)


def test_bad_input_is_refused(scene, demo_workspace_once):
    recon, _, images = scene
    with pytest.raises(IndexError, match="past the"):
        recon.read_texel_heights(images, points=[recon.point_count])
    with pytest.raises(ValueError, match="search_half_extents"):
        recon.read_texel_heights(images, points=[0], search_half_extents=0.0)
    with pytest.raises(ValueError, match="step_half_extents"):
        recon.read_texel_heights(images, points=[0], step_half_extents=2.0)
    with pytest.raises(ValueError, match="unknown sampler"):
        recon.read_texel_heights(images, points=[0], sampler="nearest")
    plain = SfmrReconstruction.load(str(demo_workspace_once))
    with pytest.raises(ValueError, match="no patch surface"):
        plain.read_texel_heights(images, points=[0])
