// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What [`resect_images_batch`] refuses. Its results on valid input are
//! tested in `reconstruction_growth/tests.rs`, beside the growth they are
//! compared with.

use super::*;
use crate::camera::{CameraModel, RollingShutter, RollingShutterScanlines};

fn test_cam() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 700.0,
            principal_point_x: 400.0,
            principal_point_y: 400.0,
        },
        width: 800,
        height: 800,
        rolling_shutter: None,
    }
}

/// Two clusters seen by two images, one of them registered. Every field is
/// valid, and each test changes one.
struct Input {
    cluster: Vec<u32>,
    image: Vec<u32>,
    pos: Vec<[f64; 2]>,
    camera: CameraIntrinsics,
    points: Vec<[f64; 3]>,
    image_list: Vec<u32>,
    quats: Vec<[f64; 4]>,
    trans: Vec<[f64; 3]>,
    posed: Vec<u32>,
    options: ResectOptions,
}

impl Input {
    fn valid() -> Self {
        Self {
            cluster: vec![0, 0, 1, 1],
            image: vec![0, 1, 0, 1],
            pos: vec![
                [390.0, 400.0],
                [410.0, 400.0],
                [400.0, 380.0],
                [400.0, 420.0],
            ],
            camera: test_cam(),
            points: vec![[0.0, 0.0, -5.0], [0.1, 0.2, -6.0]],
            image_list: vec![0, 1],
            quats: vec![[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]],
            trans: vec![[0.0; 3], [0.5, 0.0, 0.0]],
            posed: vec![0, 1],
            options: ResectOptions::default(),
        }
    }

    fn run(&self) -> Result<BatchResection, BatchResectionError> {
        resect_images_batch(
            &self.cluster,
            &self.image,
            &self.pos,
            &self.camera,
            &self.points,
            &self.image_list,
            &self.quats,
            &self.trans,
            &self.posed,
            &self.options,
        )
    }

    /// The error of the input `change` makes of the valid one.
    fn refused(change: impl FnOnce(&mut Self)) -> BatchResectionError {
        let mut input = Self::valid();
        change(&mut input);
        input.run().unwrap_err()
    }
}

#[test]
fn valid_input_is_resected() {
    // Two observations an image is below `min_obs`, so both are skipped: the
    // call checks its input and returns a row per requested image.
    let out = Input::valid().run().unwrap();
    assert_eq!(out.accepted, [false, false]);
    assert_eq!(out.quaternions_wxyz, [[1.0, 0.0, 0.0, 0.0]; 2]);
    assert_eq!(out.translations, [[0.0; 3]; 2]);
    assert_eq!(out.inlier_fractions, [0.0, 0.0]);

    // An unnormalised quaternion, a gate at either end of its range, a
    // repeated requested image and no registered poses are all valid.
    let mut input = Input::valid();
    input.options.accept_gate = 0.0;
    input.image_list = vec![1, 1, 7];
    assert_eq!(input.run().unwrap().accepted.len(), 3);
    input.options.accept_gate = 1.0;
    input.quats.clear();
    input.trans.clear();
    input.posed.clear();
    assert_eq!(input.run().unwrap().accepted.len(), 3);
}

#[test]
fn arrays_of_different_lengths_are_refused() {
    let length = |array, len, reference, expected| BatchResectionError::Length {
        array,
        len,
        reference,
        expected,
    };
    assert_eq!(
        Input::refused(|i| i.image.truncate(3)),
        length("image_indexes", 3, "cluster_indexes", 4)
    );
    assert_eq!(
        Input::refused(|i| i.pos.push([0.0; 2])),
        length("positions_xy", 5, "cluster_indexes", 4)
    );
    assert_eq!(
        Input::refused(|i| i.quats.truncate(1)),
        length("posed_quaternions_wxyz", 1, "posed_indexes", 2)
    );
    assert_eq!(
        Input::refused(|i| i.trans.clear()),
        length("posed_translations", 0, "posed_indexes", 2)
    );
}

#[test]
fn cluster_indexes_out_of_order_or_range_are_refused() {
    assert_eq!(
        Input::refused(|i| i.cluster = vec![0, 1, 0, 1]),
        BatchResectionError::ClusterIndexesDecrease { index: 2 }
    );
    assert_eq!(
        Input::refused(|i| i.points.truncate(1)),
        BatchResectionError::ClusterIndex {
            index: 2,
            cluster: 1,
            point_count: 1
        }
    );
    assert_eq!(
        Input::refused(|i| i.points.clear()),
        BatchResectionError::ClusterIndex {
            index: 0,
            cluster: 0,
            point_count: 0
        }
    );
}

#[test]
fn image_indexes_too_large_are_refused() {
    let limit = MAX_RESECTION_IMAGES as u32;
    assert_eq!(
        Input::refused(|i| i.image[3] = u32::MAX),
        BatchResectionError::ImageIndexTooLarge {
            array: "image_indexes",
            index: 3,
            image: u32::MAX
        }
    );
    assert_eq!(
        Input::refused(|i| i.image_list[1] = limit),
        BatchResectionError::ImageIndexTooLarge {
            array: "image_list",
            index: 1,
            image: limit
        }
    );
    assert_eq!(
        Input::refused(|i| i.posed[0] = limit + 1),
        BatchResectionError::ImageIndexTooLarge {
            array: "posed_indexes",
            index: 0,
            image: limit + 1
        }
    );
    assert_eq!(
        Input::refused(|i| i.image_list[1] = limit).to_string(),
        "image_list[1] is 8388608, and an image index must be below 8388608"
    );
}

#[test]
fn an_image_index_with_no_observation_or_pose_is_accepted() {
    // Index 1000 is far past the two images the observations name. The call
    // sizes its per-image arrays for it, gives it a skipped row, and leaves
    // the rows of the other images as they are without it.
    let base = Input::valid().run().unwrap();
    let mut input = Input::valid();
    input.image_list = vec![0, 1, 1000];
    let out = input.run().unwrap();
    assert_eq!(out.quaternions_wxyz[..2], base.quaternions_wxyz[..]);
    assert_eq!(out.translations[..2], base.translations[..]);
    assert_eq!(out.inlier_fractions[..2], base.inlier_fractions[..]);
    assert_eq!(out.accepted, [false, false, false]);
    assert_eq!(out.quaternions_wxyz[2], [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn per_image_arrays_stay_under_one_gib_at_the_bound() {
    use nalgebra::Matrix3;
    use std::mem::size_of;
    // The arrays each function holds with an entry per image, as
    // `MAX_RESECTION_IMAGES` documents them.
    let resect = size_of::<Vec<usize>>()
        + size_of::<bool>()
        + size_of::<UnitQuaternion<f64>>()
        + size_of::<Vector3<f64>>();
    let verify = size_of::<bool>() + size_of::<Matrix3<f64>>() + size_of::<Vec<(u32, usize)>>();
    let repair = size_of::<bool>()
        + size_of::<UnitQuaternion<f64>>()
        + size_of::<Vector3<f64>>()
        + size_of::<usize>()
        + size_of::<Vec<usize>>();
    assert_eq!([resect, verify, repair], [81, 97, 89]);
    assert!(verify * MAX_RESECTION_IMAGES <= 1 << 30);
    assert_eq!(verify * MAX_RESECTION_IMAGES / (1 << 20), 776);
    assert_eq!(resect * MAX_RESECTION_IMAGES / (1 << 20), 648);
}

#[test]
fn per_image_allocation_is_checked() {
    assert_eq!(per_image(7u8, 3), Ok(vec![7, 7, 7]));
    // More bytes than an allocation can have, refused without being asked
    // of the allocator.
    assert_eq!(
        per_image(0u64, usize::MAX / 4),
        Err(BatchResectionError::OutOfMemory {
            image_count: usize::MAX / 4
        })
    );
    assert_eq!(
        BatchResectionError::OutOfMemory { image_count: 12 }.to_string(),
        "could not allocate the per-image arrays of 12 images"
    );
}

#[test]
fn registered_poses_that_repeat_or_are_not_poses_are_refused() {
    assert_eq!(
        Input::refused(|i| i.posed = vec![1, 1]),
        BatchResectionError::PosedIndexRepeats { index: 1, image: 1 }
    );
    let changes: [fn(&mut Input); 5] = [
        |i| i.quats[1] = [0.0; 4],
        |i| i.quats[1][2] = f64::NAN,
        |i| i.quats[1][0] = f64::INFINITY,
        |i| i.trans[1][2] = f64::NAN,
        |i| i.trans[1][0] = f64::NEG_INFINITY,
    ];
    for change in changes {
        assert_eq!(
            Input::refused(change),
            BatchResectionError::InvalidPose { index: 1 }
        );
    }
}

#[test]
fn a_camera_whose_rolling_shutter_cannot_be_applied_is_refused() {
    let error = Input::refused(|i| {
        i.camera.rolling_shutter = Some(RollingShutter {
            scanlines: RollingShutterScanlines::Rows,
            rates: [1e-3, 0.0, 0.0],
        })
    });
    assert!(matches!(error, BatchResectionError::Camera(_)), "{error}");
}

#[test]
fn an_accept_gate_that_is_not_a_fraction_is_refused() {
    for value in [-0.01, 1.01, f64::INFINITY] {
        assert_eq!(
            Input::refused(|i| i.options.accept_gate = value),
            BatchResectionError::FractionOption {
                option: "accept_gate",
                value
            }
        );
    }
    assert!(matches!(
        Input::refused(|i| i.options.accept_gate = f64::NAN),
        BatchResectionError::FractionOption {
            option: "accept_gate",
            value
        } if value.is_nan()
    ));
}
