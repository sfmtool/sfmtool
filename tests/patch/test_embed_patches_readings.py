# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``embed_patches`` and the keypoint xforms store each observation's readings
on its own render: the self-similarity ellipse, the render's angle, tilt and
zoom, and its float32 scores against the stored bitmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import RefineKeypointsTransform

from ..conftest import SEOUL_BULL_POINT_STEP, every_nth_point
from .conftest import load_images


@pytest.fixture(scope="module")
def scene(seoul_bull_workspace_once: Path):
    """Every eighth point of the seoul_bull reconstruction
    (``SEOUL_BULL_POINT_STEP``) and its images. Each observation's readings are
    taken on its own render, so the subset runs the same code as every point.
    Read them; do not modify them or their workspace."""
    recon = every_nth_point(
        SfmrReconstruction.load(seoul_bull_workspace_once), SEOUL_BULL_POINT_STEP
    )
    return recon, load_images(recon)


@pytest.fixture(scope="module")
def embedded(scene):
    """The subset as an ``embedded_patches`` reconstruction with no bitmaps."""
    recon, _ = scene
    return recon.to_embedded_patches(normal="mean_viewing", extent_value=5.0)


@pytest.fixture(scope="module")
def refined(embedded):
    """``RefineKeypointsTransform`` with bitmaps on :func:`embedded`, for the
    tests that read it. Each read of ``observation_readings`` builds a new
    dict, so a test may edit the dict it read."""
    return RefineKeypointsTransform(resolution=12, max_gn_steps=3).apply(embedded)


def _check_ranges(readings: dict, recon: SfmrReconstruction) -> None:
    m = len(np.asarray(recon.track_point_indexes))
    axes = readings["zncc_self_similarity_ellipse_axes"]
    assert axes.shape == (m, 2) and axes.dtype == np.float32
    measured = ~np.isnan(axes[:, 0])
    assert measured.mean() > 0.9
    r = readings["options"]["max_radius"]
    assert ((axes[measured, 0] >= 0) & (axes[measured, 0] <= r)).all()
    assert (axes[measured, 1] <= axes[measured, 0]).all()
    for key in (
        "zncc_self_similarity_ellipse_major_angle",
        "zncc_self_similarity_tilt_angle",
    ):
        a = readings[key][measured]
        a = a[~np.isnan(a)]
        assert ((a >= 0) & (a < np.pi)).all(), key
    cos = readings["zncc_self_similarity_cos_view_angle"][measured]
    assert ((cos >= -1) & (cos <= 1)).all()
    assert np.median(cos) > 0.5
    zoom = readings["zncc_self_similarity_zoom"][measured]
    assert ((zoom[:, 0] > 0) & (zoom[:, 0] <= zoom[:, 1])).all()
    for key in ("plain_bitmap_zncc", "blur_matched_bitmap_zncc"):
        assert readings[key].dtype == np.float32


def test_embed_patches_stores_each_observations_readings(scene):
    from sfmtool._embed_patches import embed_patches

    recon, images = scene
    out = embed_patches(recon, images, patch_size=10.0, resolution=12, rounds=1)
    readings = out.observation_readings
    assert readings is not None
    _check_ranges(readings, out)
    assert readings["options"]["anisotropic_threshold"] == 1.5

    # Each point's reference observation scores 1 against its own render.
    refs = np.asarray(out.reference_observations)
    offsets = np.concatenate(
        [[0], np.cumsum(np.asarray(out.observation_counts))]
    ).astype(np.int64)
    referenced = np.flatnonzero(refs >= 0)
    assert referenced.size > 0
    rows = offsets[referenced] + refs[referenced]
    measured = ~np.isnan(readings["zncc_self_similarity_ellipse_axes"][rows, 0])
    assert measured.any()
    np.testing.assert_array_equal(readings["plain_bitmap_zncc"][rows][measured], 1.0)
    np.testing.assert_array_equal(
        readings["blur_matched_bitmap_zncc"][rows][measured], 1.0
    )
    # The other scores are the bitmap scorer's against the stored bitmaps.
    others = np.ones(len(readings["plain_bitmap_zncc"]), dtype=bool)
    others[rows] = False
    plain = readings["plain_bitmap_zncc"][others]
    assert np.isfinite(plain).mean() > 0.9
    assert np.nanmedian(plain) > 0.5

    # Reading the stored file again gives the stored rows: the scores are the
    # stored bitmaps' at the stored keypoints, nothing from before compaction.
    again = out.patches.read_observations(out, images, resolution=12)
    for key, value in readings.items():
        if key != "options":
            np.testing.assert_array_equal(
                np.asarray(again[key]), np.asarray(value), key
            )


def test_refine_keypoints_reads_every_observation_again(embedded, refined):
    recon, with_bitmaps = embedded, refined
    _check_ranges(with_bitmaps.observation_readings, with_bitmaps)
    assert np.isfinite(with_bitmaps.observation_readings["plain_bitmap_zncc"]).any()

    # Without bitmaps there is nothing to score against.
    without = RefineKeypointsTransform(
        resolution=12, max_gn_steps=3, bitmaps=False
    ).apply(recon)
    readings = without.observation_readings
    _check_ranges(readings, without)
    assert np.isnan(readings["plain_bitmap_zncc"]).all()


def test_read_observations_counts_its_patches_on_its_progress(scene, embedded):
    from sfmtool.progress import Progress

    _, images = scene
    cloud = embedded.patches
    progress = Progress()
    cloud.read_observations(embedded, images, resolution=12, progress=progress)
    count = progress.collected().count()
    assert (count.done, count.total, count.unit) == (
        len(cloud),
        len(cloud),
        "patches",
    )


def test_passed_readings_at_another_resolution_than_the_bitmaps_are_refused(
    refined,
):
    readings = refined.observation_readings
    readings["options"]["resolution"] = 24
    with pytest.raises(ValueError, match="resolution 24"):
        refined.clone_with_changes(observation_readings=readings)
    # Numpy scalars in the options are taken as the numbers they hold.
    readings["options"]["resolution"] = np.uint32(12)
    readings["options"]["noise"] = np.float64(2.0)
    out = refined.clone_with_changes(observation_readings=readings)
    assert out.observation_readings["options"]["resolution"] == 12
