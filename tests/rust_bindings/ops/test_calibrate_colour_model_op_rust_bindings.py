# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfmtool.ops.calibrate_colour_model``: it gives what
``SfmrReconstruction.calibrate_colour_model`` gives on the value with its pending
edits merged, and refuses what it cannot run on. What a calibration fits is
tested in Rust.
"""

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.progress import Progress
from sfmtool.reconstruction import DemoScene, EditedReconstruction

# The fit ends after one round, which is short of the tolerance.
SETTINGS = {"max_rounds": 1, "tolerance_stops": 0.0}


@pytest.fixture(scope="module")
def scene():
    return DemoScene.render()


@pytest.fixture(scope="module")
def recon(scene):
    return scene.reconstruction()


@pytest.fixture(scope="module")
def images(scene):
    """The scene's photographs, the first of them darker."""
    first, *others = scene.photographs
    return [(first * 0.8).astype(np.uint8), *others]


def test_the_op_gives_what_the_method_gives(recon, images):
    edited = EditedReconstruction(recon)
    edited.delete_point(3)
    want, report = edited.materialize()[0].calibrate_colour_model(images, **SETTINGS)
    done = ops.calibrate_colour_model(edited, **SETTINGS, images=images)
    assert done.changed
    assert done.reconstruction.deleted_count == 0
    out = done.reconstruction.materialize()[0]
    np.testing.assert_array_equal(out.positions_xyzw, want.positions_xyzw)
    for column in ("image_exposure_offsets", "image_channel_offsets_rgb"):
        np.testing.assert_array_equal(
            out.colour_model[column], want.colour_model[column]
        )
    assert out.colour_model["image_exposure_offsets"][0] != 0

    values = done.values
    assert values["rounds"] == report["rounds"] == 1
    assert values["converged"] is report["converged"] is False
    np.testing.assert_allclose(
        values["held_out_leftover_stops_rgb"],
        report["held_out_leftover_stops_rgb"],
        rtol=1e-6,
    )
    assert done.outcome.startswith("5 of 5 images, ")
    assert done.label("demo").startswith(
        "Calibrated the colour model of demo: 5 of 5 images, held-out leftover R "
    )


def test_the_values_per_element_and_a_second_run(recon, images):
    done = ops.calibrate_colour_model(EditedReconstruction(recon), images=images)
    for name, count in [
        ("image_record_standard_errors", 5),
        ("camera_vignetting_reasons", 1),
    ]:
        assert [entry["index"] for entry in done.values[name]] == list(range(count))

    # The same photographs give the same model again.
    again = ops.calibrate_colour_model(done.reconstruction, images=images)
    assert not again.changed
    assert again.outcome.endswith("; the colour model is unchanged")
    assert again.label("demo") == (
        done.label("demo") + "; the colour model is unchanged"
    )


def test_what_the_op_refuses(recon):
    """Before a photograph is read, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    edited = EditedReconstruction(recon)
    for settings, says in [
        ({"min_observations": 1}, "`min_observations`: 1 is outside the range"),
        ({"trim_share": 0.0}, "trim_share"),
        ({"left_out_views": []}, "`left_out_views`: unknown key"),
    ]:
        with pytest.raises(ops.OpRefusedError) as raised:
            ops.calibrate_colour_model(edited, **settings, progress=progress)
        assert says in str(raised.value)
    with pytest.raises(InterruptedError):
        ops.calibrate_colour_model(edited, progress=progress)
