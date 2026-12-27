# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.geometry`."""

import sfmtool._sfmtool.geometry as geometry

_EXPECTED_CLASSES = (
    "AffineFactorization",
    "CameraIntrinsics",
    "Inclusion",
    "MedianNoise",
    "MetricHypothesis",
    "RigidTransform",
    "RotQuaternion",
    "Se3Transform",
)


def test_all_geometry_bindings_registered():
    """Every expected class is present on `_sfmtool.geometry`."""
    missing = [name for name in _EXPECTED_CLASSES if not hasattr(geometry, name)]
    assert not missing, f"missing geometry bindings: {missing}"
    for name in _EXPECTED_CLASSES:
        assert isinstance(getattr(geometry, name), type), f"{name} is not a class"


_EXPECTED_FUNCTIONS = (
    "camera_model_parameter_names",
    "estimate_absolute_pose",
    "resect_pose",
    "p3p_solve",
    "reprojection_residuals",
    "inlier_fraction",
    "refine_absolute_pose",
    "resect_translation",
    "grow_reconstruction",
    "count_observations_of_finite_points",
    "gather_image_correspondences",
    "pose_inlier_fraction",
    "triangulate_unplaced_points",
    "resect_images_most_correspondences_first",
    "bundle_adjust_point_subset",
    "bundle_adjust_point_subset_at_focals",
    "resect_images_batch",
    "verify_poses",
    "repair_poses",
    "estimate_essential_rays",
    "fit_ray_rotation",
    "covisible_image_pairs",
    "rotation_edge_candidates_by_displacement",
    "rotation_edge_candidates_by_shared_clusters",
    "homography_rotation_edges",
    "ray_rotation_edges",
    "average_rotations",
    "fit_rotation_only",
    "bundle_adjust_solve",
    "median_noise",
    "classify_images",
    "decide_mismatches",
    "decide_tracks",
    "resect_stuck_images",
    "bundle_adjust_in_passes",
    "refine_image_poses",
    "bundle_adjust_image_subset",
    "bundle_adjust_image_subset_consensus",
    "choose_spread_image_subset",
)


def test_geometry_functions_registered():
    """Every expected free function is present and callable."""
    missing = [name for name in _EXPECTED_FUNCTIONS if not hasattr(geometry, name)]
    assert not missing, f"missing geometry functions: {missing}"
    for name in _EXPECTED_FUNCTIONS:
        assert callable(getattr(geometry, name)), f"{name} is not callable"


_EXPECTED_NAME_TUPLES = {
    "OBSERVATION_INCLUSION_NAMES": ("included", "mismatch", "excluded"),
    "POINT_INCLUSION_NAMES": ("included", "inconsistent", "excluded"),
    "IMAGE_CLASS_NAMES": ("fitting", "stuck", "unconstrained"),
}


def test_geometry_name_tuples_registered():
    """The code names of an `Inclusion`'s arrays are present, in code order."""
    for name, names in _EXPECTED_NAME_TUPLES.items():
        assert getattr(geometry, name, None) == names, name
        assert name in geometry.__all__, name


def test_geometry_submodule_public_name():
    """The submodule reports its public `__name__` so binding objects'
    `__module__` reads `sfmtool.geometry`."""
    assert geometry.__name__ == "sfmtool.geometry"
    for name in _EXPECTED_CLASSES:
        assert getattr(geometry, name).__module__ == "sfmtool.geometry"
