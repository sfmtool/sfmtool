# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bindings of the adjustment of an image subset,
``sfmtool.geometry.bundle_adjust_image_subset``, and of the spread choice of
one, ``choose_spread_image_subset``
(``specs/core/geometry/image-subset-adjustment.md``), on the seoul bull ground
truth ``_v02`` with its per-image adjustments.
"""

import numpy as np
import pytest

from sfmtool.geometry import bundle_adjust_image_subset, choose_spread_image_subset
from sfmtool.progress import Progress
from tests.conftest import cancel_as_called

from .test_bundle_adjust_in_passes_rust_bindings import (
    _matrix,
    _seoul_bull_v02,
    _turned,
)


@pytest.fixture(scope="module")
def seoul_bull():
    return _seoul_bull_v02()


def _perturbed(positional, seed):
    quats = positional[2].copy()
    trans = positional[3].copy()
    rng = np.random.default_rng(seed)
    for i in range(len(quats)):
        centre = -_matrix(quats[i]).T @ trans[i]
        quats[i] = _turned(quats[i], rng.normal(size=3), 0.2)
        trans[i] = -_matrix(quats[i]) @ (centre + 0.02 * rng.normal(size=3))
    return (*positional[:2], quats, trans, *positional[4:])


def _relative_rotation_errors_deg(quats, reference):
    """Each image's rotation error after the one rotation that best maps the
    run's frame onto the reference's, which the subset's gauge leaves free:
    the angle of ``R_i^T R_ref,i`` about its mean."""
    rel = [_matrix(q).T @ _matrix(r) for q, r in zip(quats, reference)]
    u, _, vt = np.linalg.svd(sum(rel))
    mean = u @ vt
    errors = []
    for m in rel:
        cos = (np.trace(m @ mean.T) - 1) / 2
        errors.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(errors)


def test_a_run_places_the_images_and_reports_each_step(seoul_bull):
    positional, keywords = seoul_bull
    start = _perturbed(positional, 1)
    n_img, n_pt, n_obs = len(positional[2]), len(positional[4]), len(positional[6])
    out = bundle_adjust_image_subset(*start, subset_size=16, seed=3, **keywords)
    assert out["end"] == "placed"
    subset = out["subset"]
    assert out["weakly_linked"] is None
    assert len(subset) == 16 and list(subset) == sorted(subset)
    assert out["subset_classes"] == ["fitting"] * 16
    refined = out["refined"]
    assert [r["image"] for r in refined] == [i for i in range(n_img) if i not in subset]
    assert all(r["end"] == "fitting" for r in refined)
    for key in ("carried", "refined_from_carried"):
        assert out[key].dtype == np.int64 and len(out[key]) == 0
    assert out["passes"]["end"] == "settled"
    assert 0 < out["sigma_px"] < out["placement_sigma_px"]
    counts = [len(out[k]) for k in ("adjusted", "triangulated", "kept")]
    assert sum(counts) == n_pt and counts[0] > 0 and counts[1] > 0
    assert len(out["residual_norms"]) == n_obs
    assert out["inliers"] > 0.9 * n_obs
    # Measured: the median image 0.045° from the ground truth and the worst
    # 0.10°, from a start whose median image is 0.18° off.
    errors = _relative_rotation_errors_deg(out["quaternions_wxyz"], positional[2])
    assert np.median(errors) < 0.08 and errors.max() < 0.2, errors
    # The arguments are unchanged.
    assert np.median(_relative_rotation_errors_deg(start[2], positional[2])) > 0.15

    # The same subset named explicitly is the same run.
    again = bundle_adjust_image_subset(
        *start, subset=np.asarray(subset, dtype=np.uint32), **keywords
    )
    np.testing.assert_array_equal(again["quaternions_wxyz"], out["quaternions_wxyz"])
    np.testing.assert_array_equal(again["points"], out["points"])


def _spread(positional, keywords, size, **more):
    return choose_spread_image_subset(
        *positional[2:5],
        *positional[6:8],
        size=size,
        point_at_infinity=keywords["point_at_infinity"],
        **more,
    )


def test_a_spread_subset_is_the_one_adjusted(seoul_bull):
    positional, keywords = seoul_bull
    n_img = len(positional[2])
    every = _spread(positional, keywords, n_img)
    assert sorted(every["units"]) == list(range(n_img))
    assert every["units"].dtype == every["weakly_linked"].dtype == np.int64

    chosen = _spread(positional, keywords, 8)
    assert list(chosen["units"]) == list(every["units"][:8])
    assert list(chosen["images"]) == sorted(chosen["units"])
    out = bundle_adjust_image_subset(*positional, spread_subset_size=8, **keywords)
    assert out["end"] == "placed"
    assert list(out["subset"]) == list(chosen["images"])
    assert list(out["weakly_linked"]) == list(chosen["weakly_linked"]) == []

    # With no observation in its first image, that image is linked to none and
    # is taken last, and the run's report says so.
    kept = positional[6] != 0
    blind = (*positional[:5], *(a[kept] for a in positional[5:8]))
    weak = _spread(blind, keywords, n_img)["weakly_linked"]
    assert list(weak)[-1] == 0
    out = bundle_adjust_image_subset(*blind, spread_subset_size=n_img, **keywords)
    assert list(out["weakly_linked"]) == list(weak)

    # Frames are chosen whole, under the indexes given.
    frames = np.arange(n_img, dtype=np.uint32) // 2 + 10
    rig = _spread(positional, keywords, 3, image_frame=frames)
    assert len(rig["units"]) == 3
    assert list(rig["images"]) == list(np.flatnonzero(np.isin(frames, rig["units"])))


def test_the_spread_choice_refuses_bad_input_and_heeds_a_cancel(seoul_bull):
    positional, keywords = seoul_bull
    n_img = len(positional[2])
    with pytest.raises(ValueError, match="image_frame"):
        _spread(positional, keywords, 3, image_frame=np.zeros(n_img - 1, np.uint32))
    short = (*positional[:6], positional[6][:-1], *positional[7:])
    with pytest.raises(ValueError, match="obs_img"):
        _spread(short, keywords, 3)
    past = positional[6].copy()
    past[0] = n_img
    with pytest.raises(ValueError, match=f"image {n_img}"):
        _spread((*positional[:6], past, *positional[7:]), keywords, 3)
    progress = Progress()
    ended = cancel_as_called(
        "choose_spread_image_subset",
        progress,
        lambda: _spread(positional, keywords, 3, progress=progress),
    )
    assert ended == ["c_exception"]


def test_settings_reach_the_steps(seoul_bull):
    positional, keywords = seoul_bull
    start = _perturbed(positional, 2)
    out = bundle_adjust_image_subset(
        *start,
        subset_size=6,
        passes={"max_passes": 1},
        refinement={"min_observations": 10**6},
        **keywords,
    )
    assert len(out["passes"]["passes"]) == 1
    assert [r["end"] for r in out["refined"]] == ["unconstrained"] * 11
    outside = [i for i in range(len(positional[2])) if i not in out["subset"]]
    assert list(out["carried"]) == outside
    # An image with too few observations is not refined from there either.
    assert len(out["refined_from_carried"]) == 0


def test_an_image_that_cannot_be_refined_is_carried_with_the_subset(seoul_bull):
    """The start is the ground truth in another frame, so the subset's
    adjustment hardly moves it, but for image 5, which is turned by 20°. Its
    keypoints are mirrored, so no pose fits them."""
    positional, keywords = seoul_bull
    uv = positional[5].copy()
    of_5 = positional[6] == 5
    uv[of_5] = uv[of_5].max(axis=0) + uv[of_5].min(axis=0) - uv[of_5]
    uv[of_5, 0] = np.roll(uv[of_5, 0], 7)
    start = (*positional[:5], uv, *positional[6:])
    subset = np.array([i for i in range(17) if i not in (5, 9)], np.uint32)
    out = bundle_adjust_image_subset(*start, subset=subset, **keywords)
    assert [(r["image"], r["end"]) for r in out["refined"]] == [
        (5, "stuck"),
        (9, "fitting"),
    ]
    assert list(out["carried"]) == [5]
    assert len(out["refined_from_carried"]) == 0
    errors = _relative_rotation_errors_deg(out["quaternions_wxyz"], positional[2])
    assert errors[5] < 0.1, errors


def test_refusals_are_value_errors(seoul_bull):
    positional, keywords = seoul_bull
    with pytest.raises(ValueError, match="exactly one"):
        bundle_adjust_image_subset(*positional, **keywords)
    with pytest.raises(ValueError, match="exactly one"):
        bundle_adjust_image_subset(
            *positional, subset_size=4, spread_subset_size=4, **keywords
        )
    with pytest.raises(ValueError, match="twice"):
        bundle_adjust_image_subset(
            *positional, subset=np.array([1, 1], dtype=np.uint32), **keywords
        )
    with pytest.raises(ValueError, match="at least 2"):
        bundle_adjust_image_subset(*positional, subset_size=1, **keywords)
    with pytest.raises(ValueError, match="readmit_sigmas"):
        bundle_adjust_image_subset(
            *positional, subset_size=4, refinement={"readmit_sigmas": 9.0}, **keywords
        )
    with pytest.raises(ValueError, match="no key"):
        bundle_adjust_image_subset(
            *positional, subset_size=4, refinement={"sigma": 1.0}, **keywords
        )


def test_a_cancel_raises_interrupted_error(seoul_bull):
    positional, keywords = seoul_bull
    progress = Progress()
    ended = cancel_as_called(
        "bundle_adjust_image_subset",
        progress,
        lambda: bundle_adjust_image_subset(
            *positional, subset_size=6, progress=progress, **keywords
        ),
    )
    assert ended == ["c_exception"]
