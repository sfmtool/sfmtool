# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the binding of the consensus of several image subset
adjustments, ``sfmtool.geometry.bundle_adjust_image_subset_consensus``
(``specs/core/geometry/image-subset-consensus.md``), on the seoul bull ground
truth ``_v02`` with its per-image adjustments.
"""

import numpy as np
import pytest

from sfmtool.geometry import Se3Transform, bundle_adjust_image_subset_consensus
from sfmtool.progress import Progress
from tests.conftest import cancel_as_called

from .test_bundle_adjust_in_passes_rust_bindings import _seoul_bull_v02
from .test_image_subset_adjustment_rust_bindings import (
    _perturbed,
    _relative_rotation_errors_deg,
)


@pytest.fixture(scope="module")
def seoul_bull():
    return _seoul_bull_v02()


def test_the_consensus_places_the_images_and_reports_each_run(seoul_bull):
    positional, keywords = seoul_bull
    start = _perturbed(positional, 1)
    n_img, n_pt, n_obs = len(positional[2]), len(positional[4]), len(positional[6])
    out = bundle_adjust_image_subset_consensus(
        *start, subset_size=16, seeds=[3, 4, 5], **keywords
    )
    assert out["end"] == "placed"
    assert [r["seed"] for r in out["runs"]] == [3, 4, 5]
    for r in out["runs"]:
        assert r["end"] == "placed" and len(r["subset"]) == 16
        assert isinstance(r["to_consensus"], Se3Transform)
        assert r["quaternions_wxyz"].shape == (n_img, 4)
        assert r["placement_sigma_px"] > r["sigma_px"]
    assert out["reference_run"] in (0, 1, 2)
    assert out["sigma_px"] > 0
    assert list(out["image_runs"]) == [3] * n_img
    assert out["flags"] == [None] * n_img
    assert np.all(np.isfinite(out["spread_px"]))
    assert len(out["triangulated"]) + len(out["kept"]) == n_pt
    assert len(out["residual_norms"]) == n_obs
    assert out["inliers"] > 0.9 * n_obs
    # Measured: the median image 0.04° from the ground truth and the worst
    # 0.11°, from a start whose median image is 0.18° off.
    errors = _relative_rotation_errors_deg(out["quaternions_wxyz"], positional[2])
    assert np.median(errors) < 0.08 and errors.max() < 0.2, errors
    # The arguments are unchanged.
    assert np.median(_relative_rotation_errors_deg(start[2], positional[2])) > 0.15


def test_flags_name_why_and_no_bound_flags_no_spread(seoul_bull):
    positional, keywords = seoul_bull
    start = _perturbed(positional, 2)
    out = bundle_adjust_image_subset_consensus(
        *start, subset_size=6, flag_spread_sigmas=float("inf"), **keywords
    )
    assert set(out["flags"]) <= {None, "unplaced", "too_few_runs"}
    runs = out["image_runs"]
    for f, n in zip(out["flags"], runs):
        assert (f == "unplaced") == (n == 0)
        assert (f is None) == (n >= 2)
    assert np.all(np.isnan(out["spread_px"][runs < 2]))


def test_refusals_are_value_errors(seoul_bull):
    positional, keywords = seoul_bull
    with pytest.raises(ValueError, match="at least 2 runs"):
        bundle_adjust_image_subset_consensus(
            *positional, subset_size=6, seeds=[0], **keywords
        )
    with pytest.raises(ValueError, match="twice"):
        bundle_adjust_image_subset_consensus(
            *positional, subset_size=6, seeds=[0, 0], **keywords
        )
    with pytest.raises(ValueError, match="flag_spread_sigmas"):
        bundle_adjust_image_subset_consensus(
            *positional, subset_size=6, flag_spread_sigmas=-1.0, **keywords
        )
    with pytest.raises(ValueError, match="at least 2"):
        bundle_adjust_image_subset_consensus(*positional, subset_size=1, **keywords)


def test_a_cancel_raises_interrupted_error(seoul_bull):
    positional, keywords = seoul_bull
    progress = Progress()
    ended = cancel_as_called(
        "bundle_adjust_image_subset_consensus",
        progress,
        lambda: bundle_adjust_image_subset_consensus(
            *positional, subset_size=6, progress=progress, **keywords
        ),
    )
    assert ended == ["c_exception"]
