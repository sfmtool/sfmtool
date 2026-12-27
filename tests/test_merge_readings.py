# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``sfm merge`` carries each observation's readings to the merged observation
that keeps its keypoint, without the scores, whose bitmaps the merge does not
keep. The rule for which input's row is taken is tested in the Rust core."""

import numpy as np

from sfmtool.merge.reconstructions import merge_reconstructions
from sfmtool.reconstruction import SfmrReconstruction

OPTIONS = {
    "resolution": 24,
    "sampler": "per_view",
    "score_window": "gaussian_disk",
    "score_window_sigma": 0.6,
    "max_radius": 3,
    "flat_floor": 0.5,
    "noise": 2.0,
    "relative_tolerance": 0.05,
    "anisotropic_threshold": 1.5,
}


def _readings(tag):
    m = len(tag)
    return {
        "zncc_self_similarity_ellipse_axes": np.stack([tag, tag / 2], axis=1),
        "zncc_self_similarity_ellipse_axes_is_at_least": np.zeros((m, 2), np.uint8),
        "zncc_self_similarity_ellipse_major_angle": np.full(m, 0.5, np.float32),
        "zncc_self_similarity_cos_view_angle": np.full(m, 0.75, np.float32),
        "zncc_self_similarity_tilt_angle": np.full(m, 1.0, np.float32),
        "zncc_self_similarity_zoom": np.tile(np.float32([0.25, 0.5]), (m, 1)),
        "plain_bitmap_zncc": np.full(m, 0.9, np.float32),
        "blur_matched_bitmap_zncc": np.full(m, 0.9, np.float32),
        "options": dict(OPTIONS),
    }


def test_a_merge_carries_the_readings_of_each_kept_keypoint(seoul_bull_sfmr_only):
    whole = SfmrReconstruction.load(seoul_bull_sfmr_only)
    a = whole.subset_by_image_indices(np.arange(0, 10, dtype=np.uint32))
    b = whole.subset_by_image_indices(np.arange(5, 17, dtype=np.uint32))
    # Only the second input was read, one distinct value per observation, and
    # its keypoints in image 6 of the whole were moved.
    tags = np.arange(1, b.observation_count + 1, dtype=np.float32) / 4096
    xy = np.array(b.keypoints_xy)
    xy[np.asarray(b.track_image_indexes) == 1, 0] += 0.25
    b = b.clone_with_changes(observation_readings=_readings(tags), keypoints_xy=xy)

    merged = merge_reconstructions([a, b])

    def keys(recon):
        names = recon.image_names
        return [
            (names[i], int(f))
            for i, f in zip(recon.track_image_indexes, recon.track_feature_indexes)
        ]

    moved = b.image_names[1]
    of_a = set(keys(a))
    tag_of = {
        key: float(tag)
        for key, tag in zip(keys(b), tags)
        if not (key in of_a and key[0] == moved)
    }
    assert len(tag_of) < b.observation_count
    readings = merged.observation_readings
    axis = readings["zncc_self_similarity_ellipse_axes"][:, 0]
    expected = [tag_of.get(key, np.nan) for key in keys(merged)]
    np.testing.assert_array_equal(axis, np.float32(expected))
    assert np.isnan(readings["plain_bitmap_zncc"]).all()
    assert np.isnan(readings["blur_matched_bitmap_zncc"]).all()
    assert readings["options"] == OPTIONS
