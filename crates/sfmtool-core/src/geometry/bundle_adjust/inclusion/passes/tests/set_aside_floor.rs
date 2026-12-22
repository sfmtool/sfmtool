// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The set-aside floor on the passes' synthetic scene: observations off by
//! less than the floor stay in the solve where the bound in noise levels
//! alone sets them aside, and those off by more are set aside either way;
//! each image's floor is read in its own camera's size; and the decisions are
//! the same at every resolution of the capture.

use super::*;

/// The larger dimension of [`simple_pinhole`], over 60: a floor of 10.7 px.
const FRACTION: f64 = 1.0 / 60.0;
const NEAR_PX: f64 = 6.0;
const FAR_PX: f64 = 20.0;

/// Every 61st observation from the eighth on displaced, alternately by
/// `NEAR_PX` and `FAR_PX`: the two lists, one observation of a point each.
fn displace(s: &mut Scene) -> (Vec<usize>, Vec<usize>) {
    let (mut near, mut far) = (Vec::new(), Vec::new());
    for j in 0..24 {
        let o = 7 + 61 * j;
        let (list, px) = if j % 2 == 0 {
            (&mut near, NEAR_PX)
        } else {
            (&mut far, FAR_PX)
        };
        let a = 0.7 * j as f64;
        s.uv[o][0] += px * a.cos();
        s.uv[o][1] += px * a.sin();
        list.push(o);
    }
    (near, far)
}

/// The scene's camera at `k` times its size.
fn scaled_camera(k: u32) -> CameraIntrinsics {
    let scale = f64::from(k);
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0 * scale,
            principal_point_x: 320.0 * scale,
            principal_point_y: 240.0 * scale,
        },
        width: 640 * k,
        height: 480 * k,
        rolling_shutter: None,
    }
}

/// `s` with the pixels of each image `i` scaled to the camera
/// `scale_of_image[i]` times the scene's.
fn passes_at_scales(s: &Scene, scale_of_image: &[u32], fraction: f64) -> Vec<usize> {
    let mut s = s.clone();
    let mut scales = scale_of_image.to_vec();
    scales.sort_unstable();
    scales.dedup();
    let cameras: Vec<CameraIntrinsics> = scales.iter().map(|&k| scaled_camera(k)).collect();
    let image_camera: Vec<u32> = scale_of_image
        .iter()
        .map(|k| scales.iter().position(|s| s == k).unwrap() as u32)
        .collect();
    for (uv, &i) in s.uv.iter_mut().zip(&s.obs_img) {
        let k = f64::from(scale_of_image[i as usize]);
        *uv = [uv[0] * k, uv[1] * k];
    }
    let inclusion = s.everything();
    let out = bundle_adjust_in_passes(
        &BaCameras {
            cameras: &cameras,
            image_camera: Cow::Owned(image_camera),
            ..BaCameras::shared(&cameras[0], N_IMG)
        },
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        inclusion,
        &AdjustmentPassesOptions {
            set_aside_floor_fraction: fraction,
            ..AdjustmentPassesOptions::default()
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(out
        .inclusion
        .points
        .iter()
        .all(|&p| p == PointInclusion::Included));
    (0..s.uv.len())
        .filter(|&o| out.inclusion.observations[o] != ObservationInclusion::Included)
        .collect()
}

#[test]
fn an_observation_under_the_floor_is_not_set_aside_and_one_over_it_is() {
    let mut s = Scene::new();
    let (near, far) = displace(&mut s);
    let mut both: Vec<usize> = near.iter().chain(&far).copied().collect();
    both.sort_unstable();
    assert_eq!(passes_at_scales(&s, &[1; N_IMG], 0.0), both);
    assert_eq!(passes_at_scales(&s, &[1; N_IMG], FRACTION), far);
}

/// With every other image four times the size, an image's floor is read in
/// its own camera. The far displacement is under the floor in no image and
/// the near one in every image, though near in a large image is 24 px and far
/// in a small one 20 px, which no bound in pixels over the capture separates
/// that way round.
#[test]
fn each_image_reads_the_floor_in_its_own_size() {
    let mut s = Scene::new();
    let (near, far) = displace(&mut s);
    let scales: Vec<u32> = (0..N_IMG).map(|i| if i % 2 == 0 { 1 } else { 4 }).collect();
    let large = |list: &[usize]| {
        list.iter()
            .filter(|&&o| scales[s.obs_img[o] as usize] == 4)
            .count()
    };
    assert!(large(&near) > 0 && large(&far) < far.len());
    assert_eq!(passes_at_scales(&s, &scales, FRACTION), far);
}

/// The same capture at 1, 4 and 32 times the size, its noise and
/// displacements scaled with it, sets the same observations aside. A floor
/// that is one count of pixels at every size, the last line's, does not.
#[test]
fn the_decisions_do_not_depend_on_the_resolution() {
    let mut s = Scene::new();
    let (_, far) = displace(&mut s);
    for k in [1, 4, 32] {
        assert_eq!(passes_at_scales(&s, &[k; N_IMG], FRACTION), far, "at {k}");
    }
    assert_ne!(
        passes_at_scales(&s, &[4; N_IMG], FRACTION / 4.0),
        far,
        "10.7 px at 4 times the size"
    );
}
