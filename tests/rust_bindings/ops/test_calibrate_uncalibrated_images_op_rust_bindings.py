# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops.calibrate_uncalibrated_images``: it gives what
``SfmrReconstruction.calibrate_uncalibrated_images`` gives on the value with its
pending edits merged, and refuses what it cannot run on. What a calibration fits
is tested in Rust.
"""

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.progress import Progress
from sfmtool.reconstruction import DemoScene, EditedReconstruction

SETTINGS = {"min_texels": 30, "trim_share": 0.75}


@pytest.fixture(scope="module")
def scene():
    return DemoScene.render()


@pytest.fixture(scope="module")
def images(scene):
    """The scene's photographs, the first of them darker."""
    first, *others = scene.photographs
    return [(first * 0.8).astype(np.uint8), *others]


@pytest.fixture(scope="module")
def recon(scene, images):
    """The scene with a calibrated model, but for its first image: every
    observation of that image was left out."""
    plain = scene.reconstruction()
    left_out = np.asarray(plain.track_image_indexes) == 0
    out, _ = plain.calibrate_colour_model(images, left_out_views=left_out)
    calibrated = out.colour_model["image_status"] == 1
    assert list(calibrated) == [False, True, True, True, True], "test setup"
    return out


def test_the_op_gives_what_the_method_gives(recon, images):
    edited = EditedReconstruction(recon)
    edited.delete_point(3)
    merged = edited.materialize()[0]
    want, report = merged.calibrate_uncalibrated_images(images, **SETTINGS)
    done = ops.calibrate_uncalibrated_images(edited, **SETTINGS, images=images)
    assert done.changed
    assert done.reconstruction.deleted_count == 0
    out = done.reconstruction.materialize()[0]
    np.testing.assert_array_equal(out.positions_xyzw, want.positions_xyzw)
    for column in ("image_exposure_offsets", "image_channel_offsets_rgb"):
        np.testing.assert_array_equal(
            out.colour_model[column], want.colour_model[column]
        )
    assert (out.colour_model["image_status"] == 1).all()

    values = done.values
    assert values["options"]["min_texels"] == 30
    assert values["common_texel_count"] == report["common_texel_count"]
    outcomes = [entry["value"] for entry in values["image_outcomes"]]
    assert outcomes == report["image_outcomes"]
    assert outcomes[:2] == ["newly_calibrated", "already_calibrated"]
    label = "Calibrated 1 image of demo that was not calibrated"
    assert done.label("demo") == label
    assert done.outcome.endswith(" stops, 4 images calibrated already")

    # No image is left, which the op refuses and the method takes.
    with pytest.raises(ops.OpRefusedError, match="5 images is calibrated already"):
        ops.calibrate_uncalibrated_images(done.reconstruction, images=images)
    _, again = want.calibrate_uncalibrated_images(images)
    assert again["already_calibrated"] == 5


def test_a_run_that_calibrates_no_image_changes_nothing(recon, images):
    """Every texel of the photograph is clipped, so no view can be compared."""
    white = [np.full_like(images[0], 255), *images[1:]]
    done = ops.calibrate_uncalibrated_images(EditedReconstruction(recon), images=white)
    assert not done.changed
    assert done.label("demo") == (
        "Calibrated no image of demo; the colour model is unchanged"
    )
    reason = done.values["not_calibrated_reasons"][0]
    assert reason == {"index": 0, "value": {"kind": "no_comparable_view"}}


def test_what_the_op_refuses(scene, recon):
    """Before a photograph is read, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    edited = EditedReconstruction(recon)
    for settings, says in [
        ({"min_observations": 1}, "`min_observations`: 1 is outside the range"),
        ({"trim_share": 0.0}, "trim_share"),
        ({"max_rounds": 20}, "`max_rounds`: unknown key"),
    ]:
        with pytest.raises(ops.OpRefusedError) as raised:
            ops.calibrate_uncalibrated_images(edited, **settings, progress=progress)
        assert says in str(raised.value)
    plain = EditedReconstruction(scene.reconstruction())
    with pytest.raises(ops.OpRefusedError, match="has no calibrated image"):
        ops.calibrate_uncalibrated_images(plain, progress=progress)
    with pytest.raises(InterruptedError):
        ops.calibrate_uncalibrated_images(edited, progress=progress)
