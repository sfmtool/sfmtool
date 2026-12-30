# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.analysis`."""

import sfmtool._sfmtool.analysis as analysis

_EXPECTED_FUNCTIONS = (
    "compute_narrow_track_mask",
    "estimate_alignment",
    "align_by_points",
    "find_point_correspondences",
    "find_point_correspondences_by_coordinate",
    "pair_images",
    "merge_distance_annotations",
    "merge_edge_annotations",
    "merge_points_and_tracks",
    "triangulate_batch",
    "bearing_score_batch",
    "fit_point_and_bearing_batch",
    "observed_rays",
    "epipolar_curves",
    "compute_camera_directions",
    "build_covisibility_pairs",
    "build_frustum_intersection_pairs",
    "build_observation_adjacency",
    "estimate_adjacency_surfel_normals",
    "cell_plane_normals",
    "cluster_census",
    "keypoint_pairs_within_reach",
    "covered_by_finer",
    "track_table",
    "match_frame_pair",
    "pick_images",
)

_EXPECTED_CLASSES = (
    "ObservationCoverage",
    "FrameFeatures",
    "CaptureImage",
    "CaptureFrame",
    "CaptureSequence",
)


def test_all_analysis_bindings_registered():
    """Every expected function is present on `_sfmtool.analysis`."""
    missing = [name for name in _EXPECTED_FUNCTIONS if not hasattr(analysis, name)]
    assert not missing, f"missing analysis bindings: {missing}"
    for name in _EXPECTED_FUNCTIONS:
        assert callable(getattr(analysis, name)), f"{name} is not callable"


def test_all_analysis_classes_registered():
    """Every expected class is present on `_sfmtool.analysis`."""
    missing = [name for name in _EXPECTED_CLASSES if not hasattr(analysis, name)]
    assert not missing, f"missing analysis classes: {missing}"
    for name in _EXPECTED_CLASSES:
        assert isinstance(getattr(analysis, name), type), f"{name} is not a class"


def test_analysis_submodule_public_name():
    """The submodule reports its public `__name__` so binding objects'
    `__module__` reads `sfmtool.analysis`."""
    assert analysis.__name__ == "sfmtool.analysis"
    for name in _EXPECTED_FUNCTIONS + _EXPECTED_CLASSES:
        assert getattr(analysis, name).__module__ == "sfmtool.analysis"
