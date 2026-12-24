// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The resection of stuck images on a small synthetic scene whose poses are
//! known: a displaced image is brought back and kept, a pose that already
//! fits is not replaced, a pose that would leave the image stuck is not kept,
//! the observations read and not read, the floor, the image's own
//! intrinsics, thread counts, cancellation and refusals.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::camera::{CameraModel, IntrinsicAdjustment, RollingShutterScanlines};
use crate::geometry::BaInputError;
use crate::progress::Event;
use crate::CameraIntrinsics;

mod set_aside_poses;

/// Deterministic pseudo-random in [-1, 1] from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// The per-axis noise on every pixel, uniform in `±NOISE_PX`, and the σ the
/// tests hand the step: the keep test's bound, 5σ, is 1.5 px, past every
/// noisy pixel.
const NOISE_PX: f64 = 0.2;
const SIGMA_PX: f64 = 0.3;

fn simple_pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// Four images that each observe 100 finite points and 10 points at
/// infinity, with the true poses they were projected from.
#[derive(Clone)]
struct Scene {
    cameras: Vec<CameraIntrinsics>,
    adjustments: Option<Vec<IntrinsicAdjustment>>,
    scanlines: Option<Vec<Option<RollingShutterScanlines>>>,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    at_infinity: Vec<bool>,
    uv: Vec<[f64; 2]>,
    obs_img: Vec<u32>,
    obs_pt: Vec<u32>,
}

const N_IMG: usize = 4;
const N_FINITE: usize = 100;
const N_DIRECTIONS: usize = 10;

impl Scene {
    fn new() -> Self {
        Self::through(simple_pinhole(), None, None)
    }

    /// The scene seen through `camera`, each image with its entry of
    /// `adjustments` read on `scanlines`.
    fn through(
        camera: CameraIntrinsics,
        adjustments: Option<Vec<IntrinsicAdjustment>>,
        scanlines: Option<RollingShutterScanlines>,
    ) -> Self {
        let quats: Vec<UnitQuaternion<f64>> = (0..N_IMG)
            .map(|i| {
                UnitQuaternion::from_scaled_axis(Vector3::new(
                    0.05 * jitter(i, 1),
                    0.05 * jitter(i, 2),
                    0.05 * jitter(i, 3),
                ))
            })
            .collect();
        let trans: Vec<Vector3<f64>> = (0..N_IMG)
            .map(|i| Vector3::new(0.5 * jitter(i, 4), 0.5 * jitter(i, 5), 0.3 * jitter(i, 6)))
            .collect();
        let mut points = Vec::new();
        let mut at_infinity = Vec::new();
        for k in 0..N_FINITE {
            points.push([
                2.0 * jitter(k, 7),
                1.5 * jitter(k, 8),
                -5.0 + 2.0 * jitter(k, 9),
            ]);
            at_infinity.push(false);
        }
        for k in 0..N_DIRECTIONS {
            let d = Vector3::new(0.3 * jitter(k, 10), 0.2 * jitter(k, 11), -1.0).normalize();
            points.push([d.x, d.y, d.z]);
            at_infinity.push(true);
        }
        let mut scene = Scene {
            cameras: vec![camera],
            adjustments,
            scanlines: scanlines.map(|s| vec![Some(s)]),
            quats,
            trans,
            points,
            at_infinity,
            uv: Vec::new(),
            obs_img: Vec::new(),
            obs_pt: Vec::new(),
        };
        for i in 0..N_IMG {
            for p in 0..scene.points.len() {
                let [u, v] = scene.project(i, p, &scene.quats[i], &scene.trans[i]);
                let o = scene.uv.len();
                scene
                    .uv
                    .push([u + NOISE_PX * jitter(o, 12), v + NOISE_PX * jitter(o, 13)]);
                scene.obs_img.push(i as u32);
                scene.obs_pt.push(p as u32);
            }
        }
        scene
    }

    /// Point `p` projected through image `i`'s intrinsics at the pose `(r, t)`.
    fn project(&self, i: usize, p: usize, r: &UnitQuaternion<f64>, t: &Vector3<f64>) -> [f64; 2] {
        let x = Vector3::from(self.points[p]);
        let c = if self.at_infinity[p] {
            r * x
        } else {
            r * x + t
        };
        let camera = match &self.adjustments {
            Some(a) => {
                self.cameras[0].with_adjustment(&a[i], self.scanlines.as_ref().and_then(|s| s[0]))
            }
            None => self.cameras[0].clone(),
        };
        let (u, v) = camera.ray_to_pixel([c.x, c.y, c.z]).unwrap();
        [u, v]
    }

    fn ba_cameras(&self) -> BaCameras<'_> {
        BaCameras {
            cameras: &self.cameras,
            image_camera: vec![0; N_IMG].into(),
            releases: None,
            image_adjustments: self.adjustments.as_deref().map(Into::into),
            rolling_shutter_scanlines: self.scanlines.as_deref(),
            bspline_trend: None,
        }
    }

    /// Moves image `i` by 20° and about 1.4 scene units from its true pose.
    fn displace(&self, i: usize, quats: &mut [UnitQuaternion<f64>], trans: &mut [Vector3<f64>]) {
        let turn = UnitQuaternion::from_scaled_axis(
            Vector3::new(0.6, -0.5, 0.62).normalize() * 20f64.to_radians(),
        );
        quats[i] = turn * self.quats[i];
        trans[i] = self.trans[i] + Vector3::new(1.0, -0.6, 0.8);
    }

    /// The observation rows of image `i`.
    fn rows(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.uv.len()).filter(move |&o| self.obs_img[o] as usize == i)
    }

    fn inclusion(&self, stuck: &[usize]) -> Inclusion {
        let mut inclusion = Inclusion::everything(self.uv.len(), self.points.len(), N_IMG);
        for &i in stuck {
            inclusion.images[i] = ImageClass::Stuck;
        }
        inclusion
    }
}

fn noise() -> MedianNoise {
    MedianNoise {
        sigma_px: Some(SIGMA_PX),
        image_sigma_px: vec![Some(SIGMA_PX); N_IMG],
        image_observations: vec![0; N_IMG],
        observations: 0,
    }
}

/// The step on `scene` from the poses `quats` and `trans`.
fn resect(
    scene: &Scene,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    inclusion: &Inclusion,
    options: &StuckResectionOptions,
    progress: &Progress<'_>,
) -> Vec<StuckResection> {
    resect_stuck_images(
        &scene.ba_cameras(),
        quats,
        trans,
        &scene.points,
        Some(&scene.at_infinity),
        &scene.uv,
        &scene.obs_img,
        &scene.obs_pt,
        inclusion,
        &noise(),
        options,
        progress,
    )
    .unwrap()
}

/// The rotation between two poses, in degrees, and the distance between their
/// translations.
fn pose_error(
    q: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    q_true: &UnitQuaternion<f64>,
    t_true: &Vector3<f64>,
) -> (f64, f64) {
    (q.angle_to(q_true).to_degrees(), (t - t_true).norm())
}

#[test]
fn a_displaced_image_is_resected_back_and_kept() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(1, &mut quats, &mut trans);
    let (start_q, start_t) = (quats.clone(), trans.clone());
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &scene.inclusion(&[1]),
        &StuckResectionOptions::default(),
        &Progress::none(),
    );

    assert_eq!(report.len(), 1);
    let r = &report[0];
    assert_eq!((r.image, r.end), (1, StuckResectionEnd::Kept));
    assert!(r.attempted() && r.kept());
    // The RANSAC reads the finite points; the keep test also the directions.
    assert_eq!(r.correspondences, N_FINITE);
    assert_eq!(r.observations, N_FINITE + N_DIRECTIONS);
    assert_eq!(r.inliers_before, Some(0));
    assert_eq!(r.inliers_after, Some(N_FINITE + N_DIRECTIONS));
    assert_eq!((r.share_before(), r.share_after()), (0.0, 1.0));
    let (deg, dist) = pose_error(&quats[1], &trans[1], &scene.quats[1], &scene.trans[1]);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
    // No other image moves.
    for i in [0, 2, 3] {
        assert_eq!((quats[i], trans[i]), (start_q[i], start_t[i]));
    }
}

#[test]
fn a_pose_that_already_fits_is_not_replaced() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    // Classed stuck by hand at the pose its pixels were projected from: every
    // observation is within the test there, so no new pose can fit more.
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &scene.inclusion(&[2]),
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::NotBetter);
    assert!(r.attempted() && !r.kept());
    assert_eq!(r.inliers_before, Some(N_FINITE + N_DIRECTIONS));
    assert_eq!(r.inliers_after, Some(N_FINITE + N_DIRECTIONS));
    assert_eq!((quats, trans), (scene.quats.clone(), scene.trans.clone()));
}

/// A pose that fits more of the image's observations than the old one, but
/// under `keep_fraction` of them, is not kept: the image would still be stuck
/// at it. Half of the displaced image's observations of finite points are
/// scattered, as where the camera model cannot place them, so the pose the
/// RANSAC finds, the true one, fits the other 50 and the 10 directions, a
/// share of 60 in 110. At a `keep_fraction` of 0.5 the same pose is kept.
#[test]
fn a_pose_that_would_leave_the_image_stuck_is_not_kept() {
    let mut scene = Scene::new();
    for o in scene.rows(1).collect::<Vec<_>>() {
        let p = scene.obs_pt[o] as usize;
        if p < N_FINITE && p.is_multiple_of(2) {
            scene.uv[o] = [320.0 + 300.0 * jitter(o, 30), 240.0 + 220.0 * jitter(o, 31)];
        }
    }
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(1, &mut quats, &mut trans);
    let start = (quats.clone(), trans.clone());
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &scene.inclusion(&[1]),
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::StillStuck);
    assert!(r.attempted() && !r.kept());
    assert_eq!(r.observations, N_FINITE + N_DIRECTIONS);
    assert_eq!(r.inliers_before, Some(0));
    assert_eq!(r.inliers_after, Some(N_FINITE / 2 + N_DIRECTIONS));
    assert!(r.share_after() < StuckResectionOptions::default().keep_fraction);
    assert_eq!((quats.clone(), trans.clone()), start);

    let options = StuckResectionOptions {
        keep_fraction: 0.5,
        ..StuckResectionOptions::default()
    };
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &scene.inclusion(&[1]),
        &options,
        &Progress::none(),
    );
    assert_eq!(report[0].end, StuckResectionEnd::Kept);
    let (deg, dist) = pose_error(&quats[1], &trans[1], &scene.quats[1], &scene.trans[1]);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
}

#[test]
fn an_image_whose_observations_are_all_set_aside_is_resected_from_them() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(3, &mut quats, &mut trans);
    let mut inclusion = scene.inclusion(&[3]);
    for o in scene.rows(3) {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &inclusion,
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::Kept);
    assert_eq!(r.correspondences, N_FINITE);
    let (deg, dist) = pose_error(&quats[3], &trans[3], &scene.quats[3], &scene.trans[3]);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
}

#[test]
fn excluded_and_inconsistent_observations_are_never_read() {
    let mut scene = Scene::new();
    // A decoy pose that 60% of image 2's observations of finite points are
    // made to fit: read, they would outvote the 40% that fit the truth.
    let decoy_q = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, 0.2, -0.1)) * scene.quats[2];
    let decoy_t = scene.trans[2] + Vector3::new(-0.4, 0.3, 0.2);
    let mut inclusion = scene.inclusion(&[2]);
    let mut read = 0;
    for o in scene.rows(2).collect::<Vec<_>>() {
        let p = scene.obs_pt[o] as usize;
        let decoy = p < N_FINITE && p % 5 < 3;
        if decoy {
            scene.uv[o] = scene.project(2, p, &decoy_q, &decoy_t);
            match p % 5 {
                0 => inclusion.observations[o] = ObservationInclusion::Excluded,
                1 => inclusion.points[p] = PointInclusion::Excluded,
                _ => inclusion.points[p] = PointInclusion::Inconsistent,
            }
        } else {
            read += 1;
        }
    }
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(2, &mut quats, &mut trans);
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &inclusion,
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::Kept);
    assert_eq!(r.observations, read);
    assert_eq!(r.correspondences, read - N_DIRECTIONS);
    assert_eq!(r.inliers_after, Some(read));
    let (deg, dist) = pose_error(&quats[2], &trans[2], &scene.quats[2], &scene.trans[2]);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
}

#[test]
fn an_image_under_the_floor_is_reported_not_attempted() {
    let mut scene = Scene::new();
    let mut inclusion = scene.inclusion(&[0, 1]);
    // Image 0 keeps 10 observations of finite points and its directions.
    for o in scene.rows(0).collect::<Vec<_>>() {
        let p = scene.obs_pt[o] as usize;
        if (10..N_FINITE).contains(&p) {
            inclusion.observations[o] = ObservationInclusion::Excluded;
        }
    }
    // Image 1's pixels are scattered at random: no consensus of 12.
    for o in scene.rows(1).collect::<Vec<_>>() {
        scene.uv[o] = [320.0 + 300.0 * jitter(o, 20), 240.0 + 220.0 * jitter(o, 21)];
    }
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(0, &mut quats, &mut trans);
    let start = (quats.clone(), trans.clone());
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &inclusion,
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    assert_eq!(report.len(), 2);
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::TooFewCorrespondences);
    assert!(!r.attempted());
    assert_eq!(r.correspondences, 10);
    assert_eq!(r.observations, 10 + N_DIRECTIONS);
    assert_eq!((r.inliers_before, r.inliers_after), (Some(0), None));
    assert_eq!(report[1].end, StuckResectionEnd::NoConsensus);
    assert!(report[1].attempted());
    assert_eq!(report[1].inliers_after, None);
    assert_eq!((quats.clone(), trans.clone()), start);

    // At a floor of 8, image 0 is attempted and placed from its ten.
    let options = StuckResectionOptions {
        resect: ResectPoseOptions {
            min_consensus: 8,
            ..ResectPoseOptions::default()
        },
        ..StuckResectionOptions::default()
    };
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &inclusion,
        &options,
        &Progress::none(),
    );
    assert_eq!(report[0].end, StuckResectionEnd::Kept);
    let (deg, dist) = pose_error(&quats[0], &trans[0], &scene.quats[0], &scene.trans[0]);
    assert!(deg < 0.5 && dist < 0.05, "{deg}° {dist}");
}

#[test]
fn each_image_is_read_through_its_own_intrinsics() {
    let camera = CameraIntrinsics {
        model: CameraModel::SfmtoolPinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            bspline_rho_max: 0.85,
            bspline: Vec::new(),
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    let mut adjustments = vec![IntrinsicAdjustment::default(); N_IMG];
    adjustments[1] = IntrinsicAdjustment {
        focal: 0.08,
        principal_point: [0.04, -0.03],
        radial_bspline: [0.0, 0.0],
        rolling_shutter: [0.02, -0.03, 0.02],
    };
    let scene = Scene::through(
        camera,
        Some(adjustments),
        Some(RollingShutterScanlines::Rows),
    );
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(1, &mut quats, &mut trans);
    let report = resect(
        &scene,
        &mut quats,
        &mut trans,
        &scene.inclusion(&[1]),
        &StuckResectionOptions::default(),
        &Progress::none(),
    );
    let r = &report[0];
    assert_eq!(r.end, StuckResectionEnd::Kept);
    assert_eq!(r.inliers_after, Some(N_FINITE + N_DIRECTIONS));
    let (deg, dist) = pose_error(&quats[1], &trans[1], &scene.quats[1], &scene.trans[1]);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    for i in 0..N_IMG {
        scene.displace(i, &mut quats, &mut trans);
    }
    let inclusion = scene.inclusion(&[0, 1, 2, 3]);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (mut q, mut t) = (quats.clone(), trans.clone());
        let report = pool.install(|| {
            resect(
                &scene,
                &mut q,
                &mut t,
                &inclusion,
                &StuckResectionOptions::default(),
                &Progress::none(),
            )
        });
        (report, q, t)
    };
    let one = run(1);
    assert!(one.0.iter().all(|r| r.kept()));
    assert_eq!(one, run(4));
}

#[test]
fn a_cancel_leaves_the_images_not_begun_where_they_were() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(0, &mut quats, &mut trans);
    scene.displace(3, &mut quats, &mut trans);
    let start = (quats.clone(), trans.clone());
    let inclusion = scene.inclusion(&[0, 3]);

    // Cancelled before the call: nothing is attempted or moved.
    let flag = AtomicBool::new(true);
    let (mut q, mut t) = start.clone();
    let report = resect(
        &scene,
        &mut q,
        &mut t,
        &inclusion,
        &StuckResectionOptions::default(),
        &Progress::none().cancelled_by(&flag),
    );
    assert!(report
        .iter()
        .all(|r| r.end == StuckResectionEnd::Cancelled && r.inliers_before.is_none()));
    assert_eq!((q, t), start);

    // Cancelled once the first image is done, on one thread: the first is
    // written, the second is not begun.
    let flag = AtomicBool::new(false);
    let sink = |e: Event<'_>| {
        if matches!(e, Event::Count { .. }) {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (mut q, mut t) = start.clone();
    let report = pool.install(|| {
        resect(
            &scene,
            &mut q,
            &mut t,
            &inclusion,
            &StuckResectionOptions::default(),
            &Progress::to(&sink).cancelled_by(&flag),
        )
    });
    assert_eq!(
        report.iter().map(|r| r.end).collect::<Vec<_>>(),
        [StuckResectionEnd::Kept, StuckResectionEnd::Cancelled]
    );
    assert_ne!(q[0], start.0[0]);
    assert_eq!((q[3], t[3]), (start.0[3], start.1[3]));
}

#[test]
fn with_no_capture_sigma_nothing_is_attempted() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(1, &mut quats, &mut trans);
    let start = (quats.clone(), trans.clone());
    let noise = MedianNoise {
        sigma_px: None,
        image_sigma_px: vec![None; N_IMG],
        image_observations: vec![0; N_IMG],
        observations: 0,
    };
    let report = resect_stuck_images(
        &scene.ba_cameras(),
        &mut quats,
        &mut trans,
        &scene.points,
        Some(&scene.at_infinity),
        &scene.uv,
        &scene.obs_img,
        &scene.obs_pt,
        &scene.inclusion(&[1]),
        &noise,
        &StuckResectionOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(report[0].end, StuckResectionEnd::NoCaptureSigma);
    assert!(!report[0].attempted());
    assert_eq!((quats, trans), start);
}

#[test]
fn bad_input_is_refused_and_nothing_moves() {
    let scene = Scene::new();
    let (mut quats, mut trans) = (scene.quats.clone(), scene.trans.clone());
    scene.displace(1, &mut quats, &mut trans);
    let start = (quats.clone(), trans.clone());
    let inclusion = scene.inclusion(&[1]);
    let short_points = &scene.points[1..];
    let short_mask = &scene.at_infinity[1..];
    let short_uv = &scene.uv[1..];
    let mut bad_img = scene.obs_img.clone();
    bad_img[5] = N_IMG as u32;
    let mut bad_pt = scene.obs_pt.clone();
    bad_pt[5] = scene.points.len() as u32;
    let bad_camera = vec![0u32, 0, 1, 0];
    let mut bad_noise = noise();
    bad_noise.sigma_px = Some(0.0);
    let mut short_inclusion = inclusion.clone();
    short_inclusion.observations.pop();

    #[derive(Clone, Copy)]
    struct Case<'s> {
        points: &'s [[f64; 3]],
        mask: &'s [bool],
        uv: &'s [[f64; 2]],
        obs_img: &'s [u32],
        obs_pt: &'s [u32],
        image_camera: &'s [u32],
        inclusion: &'s Inclusion,
        noise: &'s MedianNoise,
        inlier_sigmas: f64,
        keep_fraction: f64,
        n_img: usize,
    }
    let good_noise = noise();
    let good = Case {
        points: &scene.points,
        mask: &scene.at_infinity,
        uv: &scene.uv,
        obs_img: &scene.obs_img,
        obs_pt: &scene.obs_pt,
        image_camera: &[0; N_IMG],
        inclusion: &inclusion,
        noise: &good_noise,
        inlier_sigmas: 5.0,
        keep_fraction: 0.6,
        n_img: N_IMG,
    };
    let run = |c: Case<'_>| {
        let (mut q, mut t) = (start.0[..c.n_img].to_vec(), start.1[..c.n_img].to_vec());
        let cameras = BaCameras {
            image_camera: c.image_camera.into(),
            ..scene.ba_cameras()
        };
        let out = resect_stuck_images(
            &cameras,
            &mut q,
            &mut t,
            c.points,
            Some(c.mask),
            c.uv,
            c.obs_img,
            c.obs_pt,
            c.inclusion,
            c.noise,
            &StuckResectionOptions {
                inlier_sigmas: c.inlier_sigmas,
                keep_fraction: c.keep_fraction,
                ..StuckResectionOptions::default()
            },
            &Progress::none(),
        );
        assert_eq!((&q[..], &t[..]), (&start.0[..c.n_img], &start.1[..c.n_img]));
        out.unwrap_err()
    };
    let length = |e: InclusionInputError| match e {
        InclusionInputError::Length { array, .. } => array,
        other => panic!("{other:?}"),
    };
    assert_eq!(length(run(Case { n_img: 3, ..good })), "quats");
    assert_eq!(
        length(run(Case {
            points: short_points,
            ..good
        })),
        "points"
    );
    assert_eq!(
        length(run(Case {
            mask: short_mask,
            ..good
        })),
        "point_at_infinity"
    );
    assert_eq!(
        length(run(Case {
            uv: short_uv,
            ..good
        })),
        "uv"
    );
    assert_eq!(
        length(run(Case {
            inclusion: &short_inclusion,
            ..good
        })),
        "inclusion.observations"
    );
    assert!(matches!(
        run(Case {
            obs_img: &bad_img,
            ..good
        }),
        InclusionInputError::ImageIndex { observation: 5, .. }
    ));
    assert!(matches!(
        run(Case {
            obs_pt: &bad_pt,
            ..good
        }),
        InclusionInputError::PointIndex { observation: 5, .. }
    ));
    assert!(matches!(
        run(Case {
            noise: &bad_noise,
            ..good
        }),
        InclusionInputError::NoiseLevel { image: None, .. }
    ));
    assert!(matches!(
        run(Case {
            inlier_sigmas: 0.0,
            ..good
        }),
        InclusionInputError::Setting {
            setting: "inlier_sigmas",
            ..
        }
    ));
    for keep_fraction in [-0.1, 1.5, f64::NAN] {
        assert!(matches!(
            run(Case {
                keep_fraction,
                ..good
            }),
            InclusionInputError::Setting {
                setting: "keep_fraction",
                ..
            }
        ));
    }
    assert!(matches!(
        run(Case {
            image_camera: &bad_camera,
            ..good
        }),
        InclusionInputError::Cameras(BaInputError::CameraIndexOutOfRange { image: 2, .. })
    ));
    assert_eq!(
        InclusionInputError::Cameras(BaInputError::NoCamera).to_string(),
        format!("the cameras: {}", BaInputError::NoCamera)
    );
}
