# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the binding of the pose-only refinement of many images against
fixed points, ``sfmtool.geometry.refine_image_poses``
(``specs/core/geometry/image-pose-refinement.md``), on the seoul bull ground
truth ``_v02`` with its per-image adjustments.
"""

import numpy as np
import pytest

from sfmtool.geometry import (
    Inclusion,
    bundle_adjust_solve,
    median_noise,
    refine_image_poses,
)
from sfmtool.progress import Progress
from tests.conftest import cancel_as_called

from .test_bundle_adjust_in_passes_rust_bindings import (
    _matrix,
    _seoul_bull_v02,
    _turned,
)


def _rotation_errors_deg(quats, reference):
    errors = []
    for q, r in zip(quats, reference):
        cos = (np.trace(_matrix(q) @ _matrix(r).T) - 1) / 2
        errors.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(errors)


@pytest.fixture(scope="module")
def seoul_bull():
    """The ground truth's arrays and the capture's σ at its poses."""
    positional, keywords = _seoul_bull_v02()
    n_obs = len(positional[6])
    held = np.ones(len(positional[4]), dtype=bool)
    norms = bundle_adjust_solve(
        *positional,
        np.ones(n_obs, dtype=bool),
        1.0,
        8.0,
        held=held,
        max_iters=0,
        **keywords,
    )["residual_norms"]
    inclusion = Inclusion.everything(n_obs, len(positional[4]), len(positional[2]))
    sigma = median_noise(norms, positional[6], positional[7], inclusion, 1e-6).sigma_px
    return positional, keywords, sigma


def _perturbed(positional, seed):
    quats = positional[2].copy()
    trans = positional[3].copy()
    rng = np.random.default_rng(seed)
    for i in range(len(quats)):
        centre = -_matrix(quats[i]).T @ trans[i]
        quats[i] = _turned(quats[i], rng.normal(size=3), 0.2)
        trans[i] = -_matrix(quats[i]) @ (centre + 0.02 * rng.normal(size=3))
    return (*positional[:2], quats, trans, *positional[4:])


def test_perturbed_poses_come_back_and_the_report_says_so(seoul_bull):
    positional, keywords, sigma = seoul_bull
    start = _perturbed(positional, 1)
    images = np.arange(len(positional[2]), dtype=np.uint32)
    before = _rotation_errors_deg(start[2], positional[2])
    assert before.min() > 0.19
    out = refine_image_poses(*start, images, sigma, **keywords)
    after = _rotation_errors_deg(out["quaternions_wxyz"], positional[2])
    assert after.max() < 0.05, after
    refined = out["refined"]
    assert [r["image"] for r in refined] == list(range(len(images)))
    for r in refined:
        assert r["end"] == "fitting"
        assert r["cost"] < r["start_cost"]
        assert r["used"] + r["set_aside"] == r["observations"]
        assert r["iterations"] > 0
    # The arguments are unchanged, and an image not named keeps its pose.
    assert _rotation_errors_deg(start[2], positional[2]).min() > 0.19
    one = refine_image_poses(*start, np.array([4], dtype=np.uint32), sigma, **keywords)
    np.testing.assert_array_equal(
        one["quaternions_wxyz"][4], out["quaternions_wxyz"][4]
    )
    np.testing.assert_array_equal(one["quaternions_wxyz"][5], start[2][5])
    assert len(one["refined"]) == 1


def test_an_image_with_too_few_observations_is_reported(seoul_bull):
    positional, keywords, sigma = seoul_bull
    start = _perturbed(positional, 2)
    out = refine_image_poses(
        *start,
        np.array([0, 1], dtype=np.uint32),
        sigma,
        min_observations=10**6,
        **keywords,
    )
    assert [r["end"] for r in out["refined"]] == ["unconstrained"] * 2
    np.testing.assert_array_equal(out["quaternions_wxyz"], start[2])


def test_refusals_are_value_errors(seoul_bull):
    positional, keywords, sigma = seoul_bull
    images = np.array([0, 0], dtype=np.uint32)
    with pytest.raises(ValueError, match="twice"):
        refine_image_poses(*positional, images, sigma, **keywords)
    with pytest.raises(ValueError, match="sigma_px"):
        refine_image_poses(*positional, images[:1], 0.0, **keywords)
    with pytest.raises(ValueError, match="readmit_sigmas"):
        refine_image_poses(
            *positional, images[:1], sigma, readmit_sigmas=9.0, **keywords
        )
    with pytest.raises(ValueError, match="past the"):
        refine_image_poses(
            *positional, np.array([10**6], dtype=np.uint32), sigma, **keywords
        )


def test_a_cancel_raises_interrupted_error(seoul_bull):
    positional, keywords, sigma = seoul_bull
    images = np.arange(len(positional[2]), dtype=np.uint32)
    progress = Progress()
    ended = cancel_as_called(
        "refine_image_poses",
        progress,
        lambda: refine_image_poses(
            *positional, images, sigma, progress=progress, **keywords
        ),
    )
    assert ended == ["c_exception"]
