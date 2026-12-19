# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the bindings of a bundle adjustment's decision steps: the shared
state ``sfmtool.geometry.Inclusion``, ``median_noise`` and its
``MedianNoise``, ``classify_images``, ``decide_mismatches`` and ``decide_tracks``
(``specs/core/geometry/bundle-adjustment.md`` § "Deciding inclusion between
solves").

The steps read residual norms and nothing else of a scene, so the inputs are
residuals made up for each case.
"""

import numpy as np
import pytest

from sfmtool import geometry
from sfmtool.geometry import (
    IMAGE_CLASS_NAMES,
    OBSERVATION_INCLUSION_NAMES,
    POINT_INCLUSION_NAMES,
    Inclusion,
    MedianNoise,
)

INCLUDED, MISMATCH, EXCLUDED = 0, 1, 2
INCONSISTENT = 1
FITTING, STUCK, UNCONSTRAINED = 0, 1, 2
MEDIAN_NORM_PER_SIGMA = np.sqrt(2 * np.log(2))


def _observations():
    """Twelve points seen by images 0, 1 and 2, and points 0 to 3 by image 3
    too: 40 observations, image 3 with fewer than ``min_observations``."""
    obs_image, obs_point = [], []
    for p in range(12):
        for i in range(3):
            obs_image.append(i)
            obs_point.append(p)
        if p < 4:
            obs_image.append(3)
            obs_point.append(p)
    return np.array(obs_image, dtype=np.uint32), np.array(obs_point, dtype=np.uint32)


def _start(residual=0.2):
    obs_image, obs_point = _observations()
    residuals = np.full(len(obs_image), residual)
    return obs_image, obs_point, residuals, Inclusion.everything(len(obs_image), 12, 4)


def _classified():
    """Image 2's residuals all 50 px, the rest 0.2: image 2 classed stuck and
    image 3 unconstrained."""
    obs_image, obs_point, residuals, inclusion = _start()
    residuals[obs_image == 2] = 50.0
    noise = geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.01)
    out = geometry.classify_images(residuals, obs_image, obs_point, noise, inclusion)
    return obs_image, obs_point, residuals, out["inclusion"]


def test_an_inclusion_holds_the_codes_it_is_built_from():
    observations = np.array([0, 1, 2, 0], dtype=np.uint8)
    points = np.array([2, 1, 0], dtype=np.uint8)
    images = np.array([1, 2, 0], dtype=np.uint8)
    inclusion = Inclusion(observations, points, images)
    assert np.array_equal(inclusion.observations, observations)
    assert np.array_equal(inclusion.points, points)
    assert np.array_equal(inclusion.images, images)
    assert inclusion.observations.dtype == np.uint8
    assert inclusion == Inclusion(observations, points, images)
    assert inclusion != Inclusion(observations, points, np.zeros(3, np.uint8))
    # A read is a copy: writing it changes nothing held.
    inclusion.observations[0] = 2
    assert inclusion.observations[0] == 0
    with pytest.raises(AttributeError):
        inclusion.observations = observations
    assert OBSERVATION_INCLUSION_NAMES == ("included", "mismatch", "excluded")
    assert POINT_INCLUSION_NAMES == ("included", "inconsistent", "excluded")
    assert IMAGE_CLASS_NAMES == ("fitting", "stuck", "unconstrained")


def test_everything_and_the_included_observations():
    everything = Inclusion.everything(5, 3, 2)
    assert np.array_equal(everything.observations, np.zeros(5, np.uint8))
    assert np.array_equal(everything.points, np.zeros(3, np.uint8))
    assert np.array_equal(everything.images, np.zeros(2, np.uint8))
    inclusion = Inclusion(
        np.array([0, 1, 2, 0, 0], np.uint8),
        np.array([0, 0, 1], np.uint8),
        np.zeros(2, np.uint8),
    )
    obs_point = np.array([0, 0, 1, 2, 1], dtype=np.uint32)
    assert inclusion.included_observations(obs_point).tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]


def test_an_inclusion_refuses_what_it_cannot_hold():
    with pytest.raises(ValueError, match=r"points\[1\] is 3"):
        Inclusion(
            np.zeros(2, np.uint8), np.array([0, 3], np.uint8), np.zeros(1, np.uint8)
        )
    inclusion = Inclusion.everything(2, 1, 1)
    with pytest.raises(ValueError, match="obs_pt has 3 entries"):
        inclusion.included_observations(np.zeros(3, dtype=np.uint32))
    with pytest.raises(ValueError, match="names point 4"):
        inclusion.included_observations(np.array([0, 4], dtype=np.uint32))


def test_median_noise_reads_the_median_norm():
    obs_image, obs_point, residuals, inclusion = _start()
    residuals[obs_image == 2] = 50.0
    noise = geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.01)
    assert isinstance(noise, MedianNoise)
    sigma = 0.2 / MEDIAN_NORM_PER_SIGMA
    assert noise.sigma_px == pytest.approx(sigma)
    assert noise.observations == 40
    # Images 0, 1 and 2 read their own median, floored at the capture's;
    # image 3, with 4 observations, reads the capture's.
    assert noise.image_sigma_px == pytest.approx(
        [sigma, sigma, 50.0 / MEDIAN_NORM_PER_SIGMA, sigma]
    )
    assert noise.image_observations.tolist() == [12, 12, 12, 4]
    fewer = geometry.median_noise(
        residuals, obs_image, obs_point, inclusion, 0.01, min_image_observations=13
    )
    assert fewer.image_sigma_px[2] == pytest.approx(sigma)
    # The keypoint resolution floors it.
    assert geometry.median_noise(
        residuals, obs_image, obs_point, inclusion, 1.0
    ).sigma_px == pytest.approx(1.0)


def test_median_noise_with_nothing_to_measure_is_none():
    obs_image, obs_point, residuals, _ = _start()
    excluded = Inclusion(
        np.full(len(obs_image), EXCLUDED, np.uint8),
        np.zeros(12, np.uint8),
        np.zeros(4, np.uint8),
    )
    noise = geometry.median_noise(residuals, obs_image, obs_point, excluded, 0.01)
    assert noise.sigma_px is None
    assert noise.observations == 0
    assert np.all(np.isnan(noise.image_sigma_px))


def test_classify_images_writes_the_classes_to_a_new_inclusion():
    obs_image, obs_point, residuals, start = _start()
    residuals[obs_image == 2] = 50.0
    noise = geometry.median_noise(residuals, obs_image, obs_point, start, 0.01)
    out = geometry.classify_images(residuals, obs_image, obs_point, noise, start)
    assert out["inclusion"].images.tolist() == [FITTING, FITTING, STUCK, UNCONSTRAINED]
    assert out["changed"].tolist() == [2, 3]
    assert out["observations_of_finite_points"].tolist() == [12, 12, 12, 4]
    assert out["inlier_fraction"].tolist() == [1.0, 1.0, 0.0, 1.0]
    # The argument is unchanged.
    assert start.images.tolist() == [FITTING] * 4
    # The points at infinity do not count toward min_observations.
    at_infinity = np.zeros(12, dtype=bool)
    at_infinity[:7] = True
    out = geometry.classify_images(
        residuals, obs_image, obs_point, noise, start, point_at_infinity=at_infinity
    )
    assert out["observations_of_finite_points"].tolist() == [5, 5, 5, 0]
    assert out["inclusion"].images.tolist() == [UNCONSTRAINED] * 4
    # The settings reach the step: with a share bar of 0 nothing is stuck.
    out = geometry.classify_images(
        residuals, obs_image, obs_point, noise, start, stuck_fraction=0.0
    )
    assert out["inclusion"].images[2] == FITTING


def test_mismatches_are_set_aside_and_re_admitted_and_excluded_ones_stay_out():
    obs_image, obs_point, residuals, inclusion = _classified()
    image_0 = np.flatnonzero(obs_image == 0)
    far, kept_out, guarded = image_0[1], image_0[2], image_0[3]
    codes = inclusion.observations
    codes[kept_out] = EXCLUDED
    inclusion = Inclusion(codes, inclusion.points, inclusion.images)
    residuals[[far, kept_out, guarded]] = 5.0
    protected = np.zeros(len(obs_image), dtype=bool)
    protected[guarded] = True
    noise = geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.01)

    out = geometry.decide_mismatches(
        residuals, obs_image, obs_point, noise, inclusion, protected=protected
    )
    assert out["set_aside"].tolist() == [far]
    assert out["readmitted"].tolist() == []
    after = out["inclusion"].observations
    assert after[far] == MISMATCH
    assert after[kept_out] == EXCLUDED
    assert after[guarded] == INCLUDED
    # The stuck image's observations, all far off, stay included.
    assert np.all(after[obs_image == 2] == INCLUDED)

    residuals[[far, kept_out]] = 0.2
    again = geometry.decide_mismatches(
        residuals, obs_image, obs_point, noise, out["inclusion"]
    )
    assert again["readmitted"].tolist() == [far]
    assert again["inclusion"].observations[kept_out] == EXCLUDED
    # Off: nothing is set aside.
    residuals[far] = 5.0
    off = geometry.decide_mismatches(
        residuals, obs_image, obs_point, noise, inclusion, set_aside_sigmas=np.inf
    )
    assert off["set_aside"].tolist() == []


def test_tracks_are_set_aside_and_re_admitted_and_excluded_points_stay_out():
    obs_image, obs_point, residuals, inclusion = _classified()
    points = inclusion.points
    points[9] = EXCLUDED
    inclusion = Inclusion(inclusion.observations, points, inclusion.images)
    # Point 7's observations in the fitting images 0 and 1 are far off; the
    # stuck image's counts as consistent, one of the two min_track needs.
    residuals[(obs_point == 7) & (obs_image < 2)] = 5.0
    residuals[obs_point == 9] = 5.0
    noise = geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.01)
    out = geometry.decide_tracks(residuals, obs_image, obs_point, noise, inclusion)
    assert out["set_aside"].tolist() == [7]
    assert out["inclusion"].points[7] == INCONSISTENT
    assert out["inclusion"].points[9] == EXCLUDED
    # With min_track 1 the stuck image's observation is enough.
    one = geometry.decide_tracks(
        residuals, obs_image, obs_point, noise, inclusion, min_track=1
    )
    assert one["set_aside"].tolist() == []
    # A constrained point, held or ranged, is never set aside, and comes back
    # where it was set aside.
    constrained = np.zeros(len(inclusion.points), dtype=bool)
    constrained[7] = True
    kept = geometry.decide_tracks(
        residuals, obs_image, obs_point, noise, inclusion, constrained=constrained
    )
    assert kept["set_aside"].tolist() == []
    back = geometry.decide_tracks(
        residuals,
        obs_image,
        obs_point,
        noise,
        out["inclusion"],
        constrained=constrained,
    )
    assert back["readmitted"].tolist() == [7]
    with pytest.raises(ValueError, match="constrained"):
        geometry.decide_tracks(
            residuals,
            obs_image,
            obs_point,
            noise,
            inclusion,
            constrained=constrained[:3],
        )

    residuals[obs_point == 7] = 0.2
    residuals[obs_point == 9] = 0.2
    again = geometry.decide_tracks(
        residuals, obs_image, obs_point, noise, out["inclusion"]
    )
    assert again["readmitted"].tolist() == [7]
    assert again["inclusion"].points[9] == EXCLUDED


def test_the_steps_refuse_bad_input():
    obs_image, obs_point, residuals, inclusion = _classified()
    noise = geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.01)
    bad = residuals.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match=r"residual_norms\[3\] is NaN"):
        geometry.median_noise(bad, obs_image, obs_point, inclusion, 0.01)
    with pytest.raises(ValueError, match="residual_norms has 39 entries"):
        geometry.decide_mismatches(
            residuals[:-1], obs_image, obs_point, noise, inclusion
        )
    with pytest.raises(ValueError, match="keypoint_resolution_px"):
        geometry.median_noise(residuals, obs_image, obs_point, inclusion, 0.0)
    with pytest.raises(ValueError, match="readmit_sigmas"):
        geometry.decide_mismatches(
            residuals, obs_image, obs_point, noise, inclusion, readmit_sigmas=6.0
        )
    with pytest.raises(ValueError, match="stuck_fraction"):
        geometry.classify_images(
            residuals, obs_image, obs_point, noise, inclusion, stuck_fraction=2.0
        )
    with pytest.raises(ValueError, match="readmit_sigmas"):
        geometry.decide_tracks(
            residuals, obs_image, obs_point, noise, inclusion, inlier_sigmas=3.0
        )
    with pytest.raises(ValueError, match="point_at_infinity has 11 entries"):
        geometry.classify_images(
            residuals,
            obs_image,
            obs_point,
            noise,
            inclusion,
            point_at_infinity=np.zeros(11, dtype=bool),
        )
    five_images = Inclusion(
        inclusion.observations, inclusion.points, np.zeros(5, np.uint8)
    )
    with pytest.raises(ValueError, match="noise.image_sigma_px has 4 entries"):
        geometry.decide_tracks(residuals, obs_image, obs_point, noise, five_images)
    with pytest.raises(ValueError, match="names image 3, past the 3 images"):
        geometry.median_noise(
            residuals,
            obs_image,
            obs_point,
            Inclusion(inclusion.observations, inclusion.points, np.zeros(3, np.uint8)),
            0.01,
        )
