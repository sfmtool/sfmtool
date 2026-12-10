# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfmtool.analysis.align_by_points``: the dict it returns, the inverse fit
the other way, an alignment through one shared image, and its refusals."""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.analysis import align_by_points, pair_images
from sfmtool.geometry import RotQuaternion, Se3Transform
from sfmtool.progress import Progress
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH, cancel_as_called

BULL_V02 = Path(SEOUL_BULL_GROUND_TRUTH).with_name(
    "seoul_bull_sculpture_ground_truth_v02.sfmr"
)

MOVE = Se3Transform(
    rotation=RotQuaternion.from_axis_angle([0.3, -0.7, 0.6], 0.9),
    translation=[4.0, -2.5, 1.25],
    scale=2.0,
)


def _pairs(source, target):
    pairing = pair_images(
        source.image_names,
        source.find_image_file_hashes(),
        target.image_names,
        target.find_image_file_hashes(),
    )
    return [(int(s), int(t)) for s, t in pairing["pairs"]]


def _centres(recon):
    return np.array(
        [
            RotQuaternion.from_wxyz_array(q).camera_center(t)
            for q, t in zip(recon.quaternions_wxyz, recon.translations)
        ]
    )


def test_the_fit_and_its_account():
    a = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    b = MOVE @ a
    fit = align_by_points(b, [(a, _pairs(b, a))])

    assert fit["transform"].scale == pytest.approx(0.5, abs=1e-9)
    assert fit["inliers"] == fit["correspondences"] > 0
    assert fit["inlier_share"] == 1.0
    assert fit["warnings"] == []
    # The target is twice the source's size: 2 mm there is 1 mm in metres.
    assert fit["rms"] < 4e-3
    assert 0.0 < fit["normalised_rms"] < 0.5
    (target,) = fit["targets"]
    assert target["pairs_used"] == 17
    assert target["none_reason"] is None
    kept = target["source_tracks"]["kept"] + target["target_tracks"]["kept"]
    assert kept == fit["correspondences"]
    assert target["residual_ratio"] == pytest.approx(1.0, abs=0.2)
    assert target["triangulated_share"] == 1.0


def test_the_fit_the_other_way_is_the_inverse():
    a = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    b = MOVE @ SfmrReconstruction.load(BULL_V02)
    ab = align_by_points(a, [(b, _pairs(a, b))])["transform"]
    ba = align_by_points(b, [(a, _pairs(b, a))])["transform"]

    centres = _centres(a)
    there_and_back = ba.apply_to_points(ab.apply_to_points(centres))
    np.testing.assert_allclose(there_and_back, centres, atol=1e-9)


def test_two_halves_sharing_one_image_align_on_its_patches():
    bull = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    a = bull.subset_by_image_indices(np.arange(0, 9, dtype=np.uint32), True)
    b = MOVE @ bull.subset_by_image_indices(np.arange(8, 17, dtype=np.uint32), True)
    pairs = _pairs(b, a)
    assert len(pairs) == 1

    fit = align_by_points(b, [(a, pairs)])

    (target,) = fit["targets"]
    assert target["source_tracks"]["one_image_resolved"] > 0
    assert target["target_tracks"]["one_image_resolved"] > 0
    assert fit["transform"].scale == pytest.approx(0.5, abs=1e-9)


def test_a_pair_past_the_end_is_refused():
    a = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    with pytest.raises(ValueError, match="past the end"):
        align_by_points(a, [(a, [(0, 0), (0, 99)])])


def test_a_cancelled_progress_stops_the_fit():
    """A ``Progress`` cancelled before the call raises ``InterruptedError``
    and starts no phase."""
    a = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    seen = []
    progress = Progress(on_event=seen.append)
    progress.cancel()
    with pytest.raises(InterruptedError):
        align_by_points(a, [(a, _pairs(a, a))], progress=progress)
    assert seen == []
    assert progress.collected().phases() == []


def test_a_cancel_once_the_call_has_begun_stops_the_fit():
    """A cancel made after the binding has accepted the ``Progress`` reaches
    the fit, which answers ``Cancelled``, raised as ``InterruptedError``
    rather than the ``ValueError`` of a failed fit. A SIGINT pending as the
    call is entered runs a handler that cancels the ``Progress``; the
    binding runs the handlers once after its own check of the cancel and
    before it starts the fit on a thread of its own, so the fit starts with
    the cancel set however fast it is."""
    a = SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)
    pairs = _pairs(a, a)
    progress = Progress()
    ended = cancel_as_called(
        "align_by_points",
        progress,
        lambda: align_by_points(a, [(a, pairs)], progress=progress),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
