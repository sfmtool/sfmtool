// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the core geometric value types: camera intrinsics, rotation
//! quaternions, rigid transforms, and SE3 transforms — plus the
//! coordinate-convention conversion functions and the affine factorization.

use pyo3::prelude::*;

pub mod absolute_pose;
pub mod affine_factorization;
pub mod baseline_direction;
pub mod bundle_adjust;
pub mod bundle_adjust_in_passes;
pub mod bundle_adjust_inclusion;
pub mod camera_intrinsics;
pub mod convention;
pub mod epipolar_estimation;
pub mod estimate_intrinsics;
pub mod focal_vote;
pub mod homography_estimation;
pub mod image_pose_refinement;
pub mod image_subset_adjustment;
pub mod image_subset_consensus;
pub mod most_correspondences_first;
pub mod point_subset_adjustment;
pub mod point_subset_adjustment_at_focals;
pub mod pose_refine;
pub mod pose_verification;
pub mod reconstruction_growth;
pub mod relative_pose;
pub mod reprojection;
pub mod resect_images;
pub mod resect_pose;
pub mod resect_translation;
pub mod rigid_transform;
pub mod rot_quaternion;
pub mod rotation_init;
pub mod rotation_only;
pub mod se3_transform;
pub mod translation_averaging;

pub use camera_intrinsics::PyCameraIntrinsics;
pub use rigid_transform::PyRigidTransform;
pub use rot_quaternion::PyRotQuaternion;
pub use se3_transform::PySe3Transform;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    camera_intrinsics::register(m)?;
    m.add_class::<PyRigidTransform>()?;
    m.add_class::<PyRotQuaternion>()?;
    m.add_class::<PySe3Transform>()?;
    convention::register(m)?;
    affine_factorization::register(m)?;
    absolute_pose::register(m)?;
    epipolar_estimation::register(m)?;
    homography_estimation::register(m)?;
    focal_vote::register(m)?;
    estimate_intrinsics::register(m)?;
    reprojection::register(m)?;
    pose_refine::register(m)?;
    resect_pose::register(m)?;
    resect_translation::register(m)?;
    rotation_init::register(m)?;
    rotation_only::register(m)?;
    bundle_adjust_inclusion::register(m)?;
    bundle_adjust_in_passes::register(m)?;
    image_pose_refinement::register(m)?;
    image_subset_adjustment::register(m)?;
    image_subset_consensus::register(m)?;
    baseline_direction::register(m)?;
    reconstruction_growth::register(m)?;
    most_correspondences_first::register(m)?;
    point_subset_adjustment::register(m)?;
    point_subset_adjustment_at_focals::register(m)?;
    pose_verification::register(m)?;
    relative_pose::register(m)?;
    resect_images::register(m)?;
    translation_averaging::register(m)?;
    Ok(())
}
