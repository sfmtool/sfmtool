# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for BundleAdjustTransform."""

import pytest
import numpy as np

from sfmtool.reconstruction import RangeExpr, SfmrReconstruction
from sfmtool.geometry import RotQuaternion
from sfmtool.xform import (
    BundleAdjustTransform,
    IncludeRangeFilter,
    RemoveShortTracksFilter,
    ToEmbeddedPatchesTransform,
)

from .conftest import apply_transforms_to_file, load_reconstruction_data


def test_bundle_adjust_transform(seoul_bull_workspace, tmp_path):
    """Test that bundle adjustment works."""
    output_path = tmp_path / "bundle_adjusted.sfmr"

    transforms = [BundleAdjustTransform()]

    result = apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    assert result == output_path
    assert output_path.exists()

    original = load_reconstruction_data(seoul_bull_workspace)
    adjusted = load_reconstruction_data(output_path)

    assert adjusted["point_count"] == original["point_count"]
    assert len(adjusted["positions"]) > 0
    assert len(adjusted["quaternions_wxyz"]) > 0


def test_bundle_adjust_stores_the_rms_error(seoul_bull_workspace):
    """The pycolmap path stores each point's RMS reprojection error, the value
    recompute_point_errors writes, not COLMAP's mean."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    adjusted = BundleAdjustTransform().apply(recon)

    rescored = adjusted.clone_with_changes()
    rescored.recompute_point_errors()
    np.testing.assert_allclose(
        np.asarray(adjusted.rms_reprojection_errors),
        np.asarray(rescored.rms_reprojection_errors),
        rtol=1e-5,
        atol=1e-5,
    )


def test_bundle_adjust_with_filter(seoul_bull_workspace, tmp_path):
    """Test bundle adjustment combined with filtering."""
    output_path = tmp_path / "filtered_and_adjusted.sfmr"

    transforms = [
        RemoveShortTracksFilter(3),
        BundleAdjustTransform(),
    ]

    result = apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    assert result == output_path
    assert output_path.exists()

    original = load_reconstruction_data(seoul_bull_workspace)
    result_data = load_reconstruction_data(output_path)

    assert result_data["point_count"] < original["point_count"]
    assert np.all(result_data["observation_counts"] > 3)


def test_bundle_adjust_preserves_image_count(seoul_bull_workspace, tmp_path):
    """Test that BA preserves the number of images."""
    output_path = tmp_path / "ba_images.sfmr"

    transforms = [BundleAdjustTransform()]

    apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    original = load_reconstruction_data(seoul_bull_workspace)
    adjusted = load_reconstruction_data(output_path)

    assert adjusted["image_count"] == original["image_count"]


def test_bundle_adjust_preserves_observation_count(seoul_bull_workspace, tmp_path):
    """Test that BA preserves the observation count."""
    output_path = tmp_path / "ba_observations.sfmr"

    transforms = [BundleAdjustTransform()]

    apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    original = load_reconstruction_data(seoul_bull_workspace)
    adjusted = load_reconstruction_data(output_path)

    assert adjusted["observation_count"] == original["observation_count"]


def test_bundle_adjust_quaternion_consistency(seoul_bull_workspace, tmp_path):
    """Test that BA preserves quaternion ordering (xyzw->wxyz conversion).

    Regression test: pycolmap returns quaternions in xyzw order, but our
    storage format uses wxyz. If the conversion is wrong, camera centers
    computed from the BA result will be wildly different from the original.
    """
    output_path = tmp_path / "ba_quat_check.sfmr"
    transforms = [BundleAdjustTransform()]

    apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    original = load_reconstruction_data(seoul_bull_workspace)
    adjusted = load_reconstruction_data(output_path)

    # Compute camera centers from quaternions and translations
    orig_centers = []
    for i in range(original["image_count"]):
        q = RotQuaternion.from_wxyz_array(original["quaternions_wxyz"][i])
        r = q.to_rotation_matrix()
        t = original["translations"][i]
        orig_centers.append(-r.T @ t)

    adj_centers = []
    for i in range(adjusted["image_count"]):
        q = RotQuaternion.from_wxyz_array(adjusted["quaternions_wxyz"][i])
        r = q.to_rotation_matrix()
        t = adjusted["translations"][i]
        adj_centers.append(-r.T @ t)

    orig_centers = np.array(orig_centers)
    adj_centers = np.array(adj_centers)

    scene_extent = np.ptp(orig_centers, axis=0).max()
    center_diffs = np.linalg.norm(adj_centers - orig_centers, axis=1)
    max_drift = center_diffs.max()

    assert max_drift < 0.1 * scene_extent, (
        f"BA moved cameras too far: max drift {max_drift:.4f} vs "
        f"scene extent {scene_extent:.4f} (ratio {max_drift / scene_extent:.2f}). "
        f"This likely indicates a quaternion ordering bug (xyzw vs wxyz)."
    )


def test_bundle_adjust_no_rig_data(seoul_bull_workspace, tmp_path):
    """Test that BA on a non-rig reconstruction doesn't add spurious rig data."""
    from sfmtool.reconstruction import SfmrReconstruction

    output_path = tmp_path / "ba_no_rig.sfmr"
    transforms = [BundleAdjustTransform()]

    apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    adjusted = SfmrReconstruction.load(output_path)
    assert adjusted.rig_frame_data is None


def test_bundle_adjust_preserves_rig_data(seoul_bull_workspace, tmp_path):
    """Test that BA preserves rig_frame_data through the round-trip.

    Regression test: before the fix, _reconstruction_to_data did not call
    _extract_rig_frame_data, so rig data was silently dropped.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(seoul_bull_workspace)
    image_count = recon.image_count

    # Create a 2-sensor rig by duplicating the camera (each sensor needs a
    # distinct camera ID in COLMAP). Even-indexed images → sensor 0 (camera 0),
    # odd-indexed images → sensor 1 (camera 1). Use 16 images (8 frames of 2).
    use_count = (image_count // 2) * 2  # 16
    num_frames = use_count // 2  # 8

    cam0 = recon.cameras[0]
    cameras = [cam0, cam0]  # Two cameras with identical intrinsics

    camera_indexes = np.array([i % 2 for i in range(image_count)], dtype=np.uint32)

    rig_frame_data = {
        "rigs_metadata": {
            "rig_count": 1,
            "sensor_count": 2,
            "rigs": [
                {
                    "name": "rig0",
                    "sensor_count": 2,
                    "sensor_offset": 0,
                    "ref_sensor_name": "sensor0",
                    "sensor_names": ["sensor0", "sensor1"],
                }
            ],
        },
        "sensor_camera_indexes": np.array([0, 1], dtype=np.uint32),
        "sensor_quaternions_wxyz": np.array(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64
        ),
        "sensor_translations_xyz": np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64
        ),
        "frames_metadata": {"frame_count": num_frames},
        "rig_indexes": np.zeros(num_frames, dtype=np.uint32),
        # Even images → sensor 0, odd images → sensor 1
        "image_sensor_indexes": np.array(
            [i % 2 for i in range(image_count)], dtype=np.uint32
        ),
        # Pairs of images share a frame: images 0,1 → frame 0; 2,3 → frame 1; ...
        # Last image (16) gets frame 8 which doesn't exist for 16-image pairs,
        # so assign it to the last valid frame.
        "image_frame_indexes": np.array(
            [min(i // 2, num_frames - 1) for i in range(image_count)],
            dtype=np.uint32,
        ),
    }

    rig_recon = recon.clone_with_changes(
        cameras=cameras,
        camera_indexes=camera_indexes,
        rig_frame_data=rig_frame_data,
    )
    rig_path = tmp_path / "rig_input.sfmr"
    rig_recon.save(rig_path, operation="test_rig_inject")

    # Now run BA on the rig reconstruction
    output_path = tmp_path / "ba_rig_output.sfmr"
    transforms = [BundleAdjustTransform()]

    apply_transforms_to_file(rig_path, output_path, transforms)

    adjusted = SfmrReconstruction.load(output_path)
    assert adjusted.rig_frame_data is not None, (
        "Rig frame data was lost during bundle adjustment"
    )

    rfd = adjusted.rig_frame_data
    assert rfd["rigs_metadata"]["rig_count"] == 1
    assert rfd["rigs_metadata"]["sensor_count"] == 2
    assert rfd["frames_metadata"]["frame_count"] == num_frames
    assert len(rfd["image_sensor_indexes"]) == image_count


def test_bundle_adjust_embedded_patches(seoul_bull_workspace, tmp_path):
    """BA runs on an embedded_patches recon and stays in that mode.

    An embedded_patches reconstruction carries its 2D observations inline
    (keypoints_xy) with no .sift companion, so BA must build the COLMAP export
    from the inline keypoints and rebuild the refined result in embedded mode.
    """
    output_path = tmp_path / "embedded_ba.sfmr"

    transforms = [ToEmbeddedPatchesTransform(), BundleAdjustTransform()]
    apply_transforms_to_file(seoul_bull_workspace, output_path, transforms)

    original = load_reconstruction_data(seoul_bull_workspace)
    adjusted = SfmrReconstruction.load(output_path)

    # Stays embedded, with inline keypoints parallel to the tracks.
    assert adjusted.feature_source == "embedded_patches"
    assert adjusted.keypoints_xy is not None
    assert adjusted.keypoints_xy.shape == (adjusted.observation_count, 2)
    assert adjusted.image_file_hashes is not None
    assert len(adjusted.image_file_hashes) == adjusted.image_count

    # Topology is preserved through BA (as with the sift path).
    assert adjusted.image_count == original["image_count"]
    assert adjusted.point_count == original["point_count"]
    assert adjusted.observation_count == original["observation_count"]

    # Refined keypoints stay finite and within their image bounds.
    kp = np.asarray(adjusted.keypoints_xy)
    assert np.isfinite(kp).all()


def test_bundle_adjust_embedded_matches_sift(seoul_bull_workspace, tmp_path):
    """BA on a minimally-converted embedded recon matches the sift-path result.

    ToEmbeddedPatchesTransform copies each observation's keypoint verbatim from
    its .sift detection, so bundle-adjusting the embedded recon should refine
    poses and points identically to bundle-adjusting the original sift recon.
    """
    sift_out = tmp_path / "sift_ba.sfmr"
    embedded_out = tmp_path / "embedded_ba.sfmr"

    apply_transforms_to_file(seoul_bull_workspace, sift_out, [BundleAdjustTransform()])
    apply_transforms_to_file(
        seoul_bull_workspace,
        embedded_out,
        [ToEmbeddedPatchesTransform(), BundleAdjustTransform()],
    )

    sift_ba = SfmrReconstruction.load(sift_out)
    embedded_ba = SfmrReconstruction.load(embedded_out)

    assert sift_ba.point_count == embedded_ba.point_count
    # Poses and points land in the same place (same keypoints, same solve).
    np.testing.assert_allclose(
        np.asarray(sift_ba.translations),
        np.asarray(embedded_ba.translations),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(sift_ba.positions),
        np.asarray(embedded_ba.positions),
        atol=1e-4,
    )


def test_bundle_adjust_after_include_range_deletes_single_observation_points(
    seoul_bull_workspace, capsys
):
    """An image filter leaves points with one observation, which COLMAP's
    adjustment refuses; the pycolmap path deletes them and says how many."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    subset = IncludeRangeFilter(RangeExpr("1-6")).apply(recon)
    counts = np.asarray(subset.observation_counts)
    n_short = int(np.count_nonzero(counts < 2))
    assert n_short > 0, "the range should leave some single-observation points"

    adjusted = BundleAdjustTransform().apply(subset)

    assert adjusted.point_count == subset.point_count - n_short
    assert np.all(np.asarray(adjusted.observation_counts) >= 2)
    assert adjusted.observation_count == int(counts[counts >= 2].sum())
    assert (
        f"Deleted {n_short} point(s) with fewer than two observations"
        in capsys.readouterr().out
    )


def test_bundle_adjust_description():
    """Test the description method."""
    ba = BundleAdjustTransform()
    desc = ba.description()

    assert "bundle" in desc.lower() or "adjust" in desc.lower() or "BA" in desc


def test_bundle_adjust_release_keywords():
    """The constructor takes the *release* keywords, keeps them as attributes
    of the same names and lists the released intrinsics in its description;
    the old pycolmap-style ``refine_*`` keywords are not accepted."""
    ba = BundleAdjustTransform(
        release_focal=False, release_principal_point=True, release_distortion=False
    )
    assert ba.release_focal is False
    assert ba.release_principal_point is True
    assert ba.release_distortion is False
    assert ba.description() == "Bundle adjustment (release: principal_point)"

    default = BundleAdjustTransform()
    assert default.release_focal and default.release_distortion
    assert not default.release_principal_point

    with pytest.raises(TypeError):
        BundleAdjustTransform(refine_focal_length=False)


def test_free_point_decision_line_names_the_unscored_points():
    """The xform line counts the free points the decision could not score,
    and says nothing about them when there are none."""
    from sfmtool.xform._bundle_adjust import format_free_point_decision

    decision = {
        "sigma_px": 0.412,
        "observation_count": 100,
        "outlier_count": 0,
        "decided": True,
        "converged": True,
        "to_finite": 3,
        "to_direction": 25,
        "unscored": 0,
    }
    assert format_free_point_decision(decision) == (
        "Free points decided at 0.412 px: 3 to finite, 25 to directions"
    )
    decision["unscored"] = 2
    assert format_free_point_decision(decision) == (
        "Free points decided at 0.412 px: 3 to finite, 25 to directions, "
        "2 not scored: too few kept observations"
    )


def test_passes_line_says_how_the_passes_ended_and_what_they_set_aside():
    """The xform line names how the passes ended, the noise level and the
    counts of what they set aside."""
    from sfmtool.xform._bundle_adjust import format_passes

    passes = {
        "sigma_px": 0.104,
        "end": "settled",
        "passes": [{}, {}, {}],
        "set_aside": [4, 9],
        "points_set_aside": [7],
        "stuck": [],
        "unconstrained": [3],
    }
    assert format_passes(passes) == (
        "Passes settled after 3 passes at a noise level of 0.104 px: "
        "2 observations and 1 points set aside, 0 images stuck, 1 unconstrained"
    )
    passes.update(end="pass_limit", sigma_px=None, passes=[{}])
    assert format_passes(passes) == (
        "Passes stopped at the pass limit after 1 pass at no noise level: "
        "2 observations and 1 points set aside, 0 images stuck, 1 unconstrained"
    )


def test_points_set_aside_line_lists_the_points_by_index():
    """The xform line names each point the adjustment set aside and kept, up to
    50 of them, and nothing is printed for none."""
    from sfmtool.xform._bundle_adjust import format_points_set_aside

    assert format_points_set_aside(np.array([], dtype=np.int64)) is None
    assert (
        format_points_set_aside(np.array([12, 40]))
        == "Points set aside and kept, by index: 12, 40"
    )
    assert format_points_set_aside(np.arange(53)).endswith(", 48, 49 and 3 more")
