# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ops of ``sfmtool.ops`` that have no settings: Convert to Patch
Surfaces, Drop Patch Surfaces and Drop Colour Model. Each gives what the method
of ``SfmrReconstruction`` that does the same gives on the value with its pending
edits merged, refuses a reconstruction that has nothing for it to do, and can be
cancelled.

The input is a few points of the ground truth, one of them at infinity, which is
read in place and never written.
"""

import shutil

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.fileio import read_image_rgb, write_image_rgb
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR

GROUND_TRUTH = "seoul_bull_sculpture_ground_truth_v02.sfmr"

# Point 264 is the ground truth's one point at infinity.
POINTS = [0, 1, 197, 264]

# The points of the fixtures whose patch surface is measured.
MEASURED = [1, 3]

CONVERT = "convert_to_patch_surfaces"
DROP_SURFACES = "drop_patch_surfaces"
DROP_COLOUR = "drop_colour_model"


def _few(path):
    recon = SfmrReconstruction.load(str(path))
    mask = np.zeros(recon.point_count, dtype=bool)
    mask[POINTS] = True
    few = recon.filter_points_by_mask(mask)
    assert few.positions_xyzw[-1, 3] == 0.0
    return few


def _surfaced(recon):
    """``recon`` with patch surfaces, those of ``MEASURED`` measured."""
    converted = recon.to_patch_surfaces()
    status = converted.patch_surface_status.copy()
    status[MEASURED] = 1
    return converted.clone_with_changes(
        patch_height_codes_y_x=converted.patch_height_codes_y_x,
        patch_visibility_y_x_bits=converted.patch_visibility_y_x_bits,
        patch_surface_status=status,
    )


def _coloured(recon):
    """``recon`` with a colour model whose one fitted part is a response."""
    model = {
        key: np.array(value) if isinstance(value, np.ndarray) else value
        for key, value in recon.colour_model.items()
    }
    model["camera_response_q2"][0] = -2.0
    model["camera_response_covered_levels"][0] = 230.0
    model["camera_response_status"][0] = 1
    return recon.clone_with_changes(colour_model=model)


@pytest.fixture(scope="module")
def few():
    return _few(SEOUL_BULL_DIR / GROUND_TRUTH).clone_with_changes(colour_model=None)


@pytest.fixture(scope="module")
def images(few):
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in few.image_names]


@pytest.fixture(scope="module")
def taken(few):
    """A reconstruction that each op takes."""
    return {
        CONVERT: few,
        DROP_SURFACES: _surfaced(few),
        DROP_COLOUR: _coloured(few),
    }


def _by_the_method(op_id, recon, images):
    """The method's reconstruction and what the op's values say of it."""
    count = recon.point_count
    if op_id == CONVERT:
        out = recon.to_patch_surfaces()
        return out, {"points": count, "resolution": out.patch_surface_resolution}
    if op_id == DROP_SURFACES:
        out, how = recon.drop_patch_surfaces(images)
        assert how == "rendered_again"
        measured = int(recon.patch_surface_status.sum())
        return out, {
            "points": count,
            "measured": measured,
            "bitmaps_and_readings": how,
        }
    out, dropped = recon.drop_colour_model()
    counts = {"images": recon.image_count, "cameras": recon.camera_count}
    return out, {**counts, **dropped}


def _assert_same(got, want):
    for column in ("positions_xyzw", "normals", "colors", "patch_surface_status"):
        np.testing.assert_array_equal(getattr(got, column), getattr(want, column))
    readings = [recon.observation_readings for recon in (got, want)]
    assert (readings[0] is None) == (readings[1] is None)
    if readings[0] is not None:
        assert readings[0].keys() == readings[1].keys()
        for key, value in readings[0].items():
            np.testing.assert_array_equal(value, readings[1][key])
    assert got.colour_model_is_identity == want.colour_model_is_identity


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("op_id", [CONVERT, DROP_SURFACES, DROP_COLOUR])
def test_an_op_gives_what_the_method_gives(op_id, pending, taken, images):
    edited = EditedReconstruction(taken[op_id])
    if pending:
        edited.delete_point(0)
    merged = edited.materialize()[0]
    done = ops.run(op_id, edited, images=images)
    assert done.changed
    want, values = _by_the_method(op_id, merged, images)
    assert done.values == values
    assert done.reconstruction.deleted_count == 0
    out = done.reconstruction.materialize()[0]
    _assert_same(out, want)
    # The point at infinity is there still, where the map says.
    last = done.map.forward(len(POINTS) - 1)
    assert last == merged.point_count - 1
    assert out.positions_xyzw[last, 3] == 0.0

    # The function named by the id does the same.
    called = getattr(ops, op_id)(edited, images=images)
    assert called.values == done.values
    assert called.outcome == done.outcome
    _assert_same(called.reconstruction.materialize()[0], want)


def test_the_words_of_each_run(taken, images):
    said = {
        op_id: (run.label("bull"), run.outcome)
        for op_id, recon in taken.items()
        for run in [ops.run(op_id, EditedReconstruction(recon), images=images)]
    }
    assert said == {
        CONVERT: (
            "Converted bull to patch surfaces",
            "4 points unmeasured, 24x24 texels",
        ),
        DROP_SURFACES: (
            "Dropped the patch surfaces of bull",
            "4 points, 2 measured surfaces discarded; those points' bitmaps and "
            "readings were rendered again on the flat square",
        ),
        DROP_COLOUR: (
            "Dropped the colour model of bull",
            "0 of 17 images were calibrated, 0 of 1 camera had a vignetting curve "
            "and 1 had a calibrated response",
        ),
    }


@pytest.mark.parametrize(
    "op_id, holds, says",
    [
        (CONVERT, DROP_SURFACES, "the reconstruction already holds patch surfaces"),
        (DROP_SURFACES, CONVERT, "the reconstruction holds no patch surfaces"),
        (DROP_COLOUR, CONVERT, "the reconstruction holds the identity colour model"),
    ],
)
def test_an_op_with_nothing_to_do_refuses(op_id, holds, says, taken):
    """``holds`` is the op whose input this one refuses."""
    with pytest.raises(ops.OpRefusedError) as raised:
        ops.run(op_id, EditedReconstruction(taken[holds]))
    assert str(raised.value).startswith(says)


def test_a_conversion_without_patch_frames_is_refused(few):
    edited = EditedReconstruction(few.clone_with_changes(patches=None))
    with pytest.raises(ops.OpRefusedError, match="has no patch frames"):
        ops.convert_to_patch_surfaces(edited)


@pytest.mark.parametrize("op_id", [CONVERT, DROP_SURFACES, DROP_COLOUR])
def test_a_cancelled_run_is_an_interrupted_error(op_id, taken, images):
    progress = Progress()
    progress.cancel()
    edited = EditedReconstruction(taken[op_id])
    with pytest.raises(InterruptedError):
        ops.run(op_id, edited, images=images, progress=progress)


def test_a_drop_without_the_photographs_clears(tmp_path):
    """In a workspace that holds no photograph the run goes on without them, and
    so it does where one is not its camera's size."""
    for name in (".sfm-workspace.json", GROUND_TRUTH):
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    recon = _surfaced(_few(tmp_path / GROUND_TRUTH))
    want, how = recon.drop_patch_surfaces(None)
    assert how == "cleared"
    for photographs in (False, True):
        if photographs:
            for name in recon.image_names:
                shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
            small = np.zeros((8, 6, 3), np.uint8)
            write_image_rgb(tmp_path / recon.image_names[0], small)
        done = ops.drop_patch_surfaces(EditedReconstruction(recon))
        assert done.values["bitmaps_and_readings"] == "cleared"
        assert "with no photographs to render from" in done.outcome
        _assert_same(done.reconstruction.materialize()[0], want)
