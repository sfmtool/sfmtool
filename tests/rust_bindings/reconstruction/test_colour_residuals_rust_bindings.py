# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`SfmrReconstruction.colour_residuals`, on the demo scene's photographs, its
colour model calibrated once for the module. What a residual is worth is tested
in Rust (`crates/sfmtool-core/src/reconstruction/inconsistent_colour/
colour_residual/tests.rs`); these tests check that the binding reaches it, with
its points, its progress and its errors. See
`specs/core/reconstruction/colour-residual.md` and
`specs/python-bindings.md` § "Colour residuals".
"""

import numpy as np
import pytest

from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import DemoScene

DTYPES = {
    "observation_indexes": np.uint32,
    "point_indexes": np.uint32,
    "image_indexes": np.uint32,
    "level_stops": np.float32,
    "chroma_stops": np.float32,
    "stops_rgb": np.float32,
    "level_uncertainty_stops": np.float32,
    "chroma_uncertainty_stops": np.float32,
    "read_texels": np.uint32,
    "view_counts": np.uint32,
    "no_residual_reasons": np.uint8,
}
STOPS = [name for name, dtype in DTYPES.items() if dtype == np.float32]


@pytest.fixture(scope="module")
def scene():
    return DemoScene.render()


@pytest.fixture(scope="module")
def images(scene):
    return list(scene.photographs)


@pytest.fixture(scope="module")
def recon(scene):
    return scene.reconstruction()


@pytest.fixture(scope="module")
def calibrated(recon, images):
    return recon.calibrate_colour_model(images)[0]


def test_every_observation_has_its_row_in_read_only_columns(calibrated, images):
    events = []
    read = calibrated.colour_residuals(
        images, progress=Progress(on_event=events.append)
    )
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert "read colour residuals" in entered
    n = calibrated.observation_count
    assert set(read) == {*DTYPES, "no_residual_reason_names"}
    for name, dtype in DTYPES.items():
        shape = (n, 3) if name == "stops_rgb" else (n,)
        assert (read[name].dtype, read[name].shape) == (dtype, shape), name
        assert not read[name].flags.writeable, name
    np.testing.assert_array_equal(read["observation_indexes"], np.arange(n))
    np.testing.assert_array_equal(read["point_indexes"], calibrated.track_point_indexes)
    np.testing.assert_array_equal(read["image_indexes"], calibrated.track_image_indexes)

    has = read["no_residual_reasons"] == 255
    assert has.any()
    rgb = read["stops_rgb"][has]
    level = rgb.mean(axis=1)
    np.testing.assert_allclose(read["level_stops"][has], level, atol=1e-6)
    np.testing.assert_allclose(
        read["chroma_stops"][has],
        np.sqrt(((rgb - level[:, None]) ** 2).mean(axis=1)),
        atol=1e-6,
    )
    assert (read["level_uncertainty_stops"][has] > 0).all()
    assert (read["read_texels"][has] > 0).all()
    assert (read["view_counts"][has] >= 2).all()


def test_the_points_asked_for_come_in_their_order(calibrated, images):
    every = calibrated.colour_residuals(images)
    read = calibrated.colour_residuals(images, points=[7, 2])
    rows = np.concatenate(
        [np.flatnonzero(calibrated.track_point_indexes == p) for p in (7, 2)]
    )
    np.testing.assert_array_equal(read["observation_indexes"], rows)
    for name in DTYPES:
        np.testing.assert_array_equal(read[name], every[name][rows], err_msg=name)
    assert len(calibrated.colour_residuals(images, points=[])["level_stops"]) == 0


def test_a_view_with_no_residual_has_a_reason_and_no_figures(calibrated, images):
    # A photograph clipped at every pixel is read at no texel.
    white = [np.full_like(images[0], 255), *images[1:]]
    read = calibrated.colour_residuals(white)
    first = read["image_indexes"] == 0
    names = read["no_residual_reason_names"]
    assert names == [
        "image_not_calibrated",
        "no_photograph",
        "no_patch",
        "too_few_calibrated_views",
        "no_texel_read",
    ]
    assert first.any()
    assert (read["no_residual_reasons"][first] == names.index("no_texel_read")).all()
    for name in STOPS:
        assert np.isnan(read[name][first]).all(), name
    assert (read["read_texels"][first] == 0).all()
    assert (read["view_counts"][first] == 0).all()


def test_what_cannot_be_read_raises(recon, calibrated, images):
    # Refused before the images are looked at.
    with pytest.raises(ValueError, match="calibrate the colour model first"):
        recon.colour_residuals(object())
    count = calibrated.point_count
    with pytest.raises(ValueError, match=f"point {count} was asked for"):
        calibrated.colour_residuals(object(), points=[count])
    with pytest.raises(OverflowError):
        calibrated.colour_residuals(images, points=[-1])
    with pytest.raises(ValueError, match="5 views, got 4"):
        calibrated.colour_residuals(images[:4])
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        calibrated.colour_residuals(images, progress=progress)
