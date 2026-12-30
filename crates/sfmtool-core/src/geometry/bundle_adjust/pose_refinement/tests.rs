// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pose-only refinement on the four test-data ground truths, whose points
//! are held: perturbed poses come back, each image through its own
//! intrinsics and rolling shutter, with points at infinity, past mismatched
//! observations; an image with too few observations or too far a start is
//! reported rather than failing the batch; thread counts, cancellation and
//! refusals.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

use super::*;
use crate::camera::{IntrinsicAdjustment, RollingShutterScanlines};
use crate::geometry::bundle_adjust::{
    median_noise, residual_norms_at, Inclusion, MedianNoiseOptions,
};
use crate::progress::Event;
use crate::reconstruction::SfmrReconstruction;

/// Deterministic pseudo-random in [-1, 1] from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt.wrapping_mul(0x2545f4914f6cdd1d);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// A ground truth's arrays as the bundle adjuster takes them, every image
/// posed, with the capture's σ at the ground truth and the extent of its
/// camera centres.
#[derive(Clone)]
struct Scene {
    cameras: Vec<CameraIntrinsics>,
    image_camera: Vec<u32>,
    adjustments: Vec<IntrinsicAdjustment>,
    scanlines: Vec<Option<RollingShutterScanlines>>,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    at_infinity: Vec<bool>,
    uv: Vec<[f64; 2]>,
    obs_img: Vec<u32>,
    obs_pt: Vec<u32>,
    sigma_px: f64,
    extent: f64,
}

impl Scene {
    fn load(path: &str) -> Scene {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-data/images")
            .join(path);
        let recon =
            SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads");
        let images = &recon.image_set.images;
        assert!(images.iter().all(|i| i.is_posed()), "every image is posed");
        let keypoints = recon.point_set.keypoints_xy().expect("inline keypoints");
        let mut scene = Scene {
            cameras: recon.image_set.cameras.clone(),
            image_camera: images.iter().map(|i| i.camera_index).collect(),
            adjustments: images.iter().map(|i| i.intrinsic_adjustment).collect(),
            scanlines: recon.image_set.rolling_shutter_scanlines(),
            quats: images.iter().map(|i| i.quaternion_wxyz).collect(),
            trans: images.iter().map(|i| i.translation_xyz).collect(),
            points: recon
                .point_set
                .points
                .iter()
                .map(|p| [p.position.x, p.position.y, p.position.z])
                .collect(),
            at_infinity: recon
                .point_set
                .points
                .iter()
                .map(|p| p.is_at_infinity())
                .collect(),
            uv: (0..recon.point_set.tracks.len())
                .map(|r| [f64::from(keypoints[[r, 0]]), f64::from(keypoints[[r, 1]])])
                .collect(),
            obs_img: recon
                .point_set
                .tracks
                .iter()
                .map(|t| t.image_index)
                .collect(),
            obs_pt: recon
                .point_set
                .tracks
                .iter()
                .map(|t| t.point_index)
                .collect(),
            sigma_px: f64::NAN,
            extent: f64::NAN,
        };
        let centres: Vec<Vector3<f64>> = (0..scene.quats.len()).map(|i| scene.centre(i)).collect();
        let span = |a: usize| {
            let (lo, hi) = centres
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), c| {
                    (lo.min(c[a]), hi.max(c[a]))
                });
            hi - lo
        };
        scene.extent = Vector3::new(span(0), span(1), span(2)).norm();
        scene.sigma_px = scene.sigma_at(&scene.quats, &scene.trans);
        scene
    }

    fn cameras(&self) -> BaCameras<'_> {
        BaCameras {
            cameras: &self.cameras,
            image_camera: self.image_camera.as_slice().into(),
            releases: None,
            image_adjustments: Some(self.adjustments.as_slice().into()),
            rolling_shutter_scanlines: Some(&self.scanlines),
            bspline_trend: None,
        }
    }

    fn centre(&self, i: usize) -> Vector3<f64> {
        -(self.quats[i].inverse() * self.trans[i])
    }

    /// The capture's σ at the poses, as the passes measure it.
    fn sigma_at(&self, quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]) -> f64 {
        let norms = residual_norms_at(
            &self.cameras(),
            quats,
            trans,
            &self.points,
            &self.uv,
            &self.obs_img,
            &self.obs_pt,
            Some(&self.at_infinity),
            None,
        )
        .unwrap();
        let inclusion = Inclusion::everything(self.uv.len(), self.points.len(), quats.len());
        median_noise(
            &norms,
            &self.obs_img,
            &self.obs_pt,
            &inclusion,
            1e-6,
            &MedianNoiseOptions::default(),
        )
        .unwrap()
        .sigma_px
        .unwrap()
    }

    /// Every pose moved by a rotation of about `rot_deg` and a centre offset
    /// of about `centre_share` of the extent, from `seed`.
    fn perturbed(
        &self,
        seed: u64,
        rot_deg: f64,
        centre_share: f64,
    ) -> (Vec<UnitQuaternion<f64>>, Vec<Vector3<f64>>) {
        let mut quats = self.quats.clone();
        let mut trans = self.trans.clone();
        for i in 0..quats.len() {
            let axis = Vector3::new(jitter(i, seed), jitter(i, seed + 1), jitter(i, seed + 2));
            let offset = Vector3::new(
                jitter(i, seed + 3),
                jitter(i, seed + 4),
                jitter(i, seed + 5),
            );
            let dq = UnitQuaternion::from_scaled_axis(axis.normalize() * rot_deg.to_radians());
            let c = self.centre(i) + offset.normalize() * centre_share * self.extent;
            quats[i] = dq * quats[i];
            trans[i] = -(quats[i] * c);
        }
        (quats, trans)
    }

    /// Per image, the rotation error in degrees and the centre error as a
    /// share of the extent, of `(quats, trans)` against the ground truth.
    fn errors(&self, quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]) -> Vec<(f64, f64)> {
        (0..quats.len())
            .map(|i| {
                let c = -(quats[i].inverse() * trans[i]);
                (
                    quats[i].angle_to(&self.quats[i]).to_degrees(),
                    (c - self.centre(i)).norm() / self.extent,
                )
            })
            .collect()
    }

    fn all_images(&self) -> Vec<u32> {
        (0..self.quats.len() as u32).collect()
    }

    fn refine(
        &self,
        quats: &mut [UnitQuaternion<f64>],
        trans: &mut [Vector3<f64>],
        images: &[u32],
        options: &ImagePoseRefinementOptions,
    ) -> Vec<ImagePoseRefinement> {
        refine_image_poses(
            &self.cameras(),
            quats,
            trans,
            &self.points,
            Some(&self.at_infinity),
            &self.uv,
            &self.obs_img,
            &self.obs_pt,
            images,
            self.sigma_px,
            options,
            &Progress::none(),
        )
        .unwrap()
    }
}

const SEOUL_BULL: &str = "seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr";
const DINO: &str = "dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr";
const SEATTLE: &str = "seattle_backyard/seattle_backyard_ground_truth_v01.sfmr";
const KERRY: &str = "kerry_park/kerry_park_ground_truth_v02.sfmr";

/// Each ground truth is read once per test binary.
fn scene(path: &'static str) -> &'static Scene {
    static SCENES: OnceLock<std::sync::Mutex<Vec<(&'static str, &'static Scene)>>> =
        OnceLock::new();
    let scenes = SCENES.get_or_init(Default::default);
    let mut scenes = scenes.lock().unwrap();
    if let Some((_, s)) = scenes.iter().find(|(p, _)| *p == path) {
        return s;
    }
    let s: &'static Scene = Box::leak(Box::new(Scene::load(path)));
    scenes.push((path, s));
    s
}

/// `v` with the entries `keep` marks.
fn retain_by<T>(v: &mut Vec<T>, keep: &[bool]) {
    let mut it = keep.iter();
    v.retain(|_| *it.next().unwrap());
}

/// The worst rotation and centre errors.
fn worst(errors: &[(f64, f64)]) -> (f64, f64) {
    errors
        .iter()
        .fold((0.0f64, 0.0f64), |(r, c), &(er, ec)| (r.max(er), c.max(ec)))
}

#[test]
fn perturbed_poses_of_every_ground_truth_come_back_against_its_held_points() {
    for path in [SEOUL_BULL, DINO, SEATTLE, KERRY] {
        let s = scene(path);
        // The refinement's own minimum: from the ground truth's poses.
        let (mut q_min, mut t_min) = (s.quats.clone(), s.trans.clone());
        s.refine(&mut q_min, &mut t_min, &s.all_images(), &Default::default());
        let (min_rot, min_ctr) = worst(&s.errors(&q_min, &t_min));
        for seed in [10, 11] {
            let (mut quats, mut trans) = s.perturbed(seed, 0.2, 0.005);
            let (start_rot, start_ctr) = worst(&s.errors(&quats, &trans));
            let report = s.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
            for r in &report {
                assert!(r.fits(), "{path}: image {} ended {:?}", r.image, r.end);
                assert!(r.cost < r.start_cost, "{path}: image {}", r.image);
                assert!(
                    r.inliers_after >= r.inliers_before,
                    "{path}: image {}",
                    r.image
                );
                assert!(r.iterations > 0 && r.evaluations > r.iterations);
            }
            let (rot, ctr) = worst(&s.errors(&quats, &trans));
            let to_min: Vec<(f64, f64)> = (0..quats.len())
                .map(|i| {
                    let c = -(quats[i].inverse() * trans[i]);
                    let cm = -(q_min[i].inverse() * t_min[i]);
                    (
                        quats[i].angle_to(&q_min[i]).to_degrees(),
                        (c - cm).norm() / s.extent,
                    )
                })
                .collect();
            let (d_rot, d_ctr) = worst(&to_min);
            // Every start comes back to the one minimum.
            assert!(
                d_rot < 1e-5 && d_ctr < 1e-7,
                "{path}: {d_rot}° and {d_ctr} from the refinement's own minimum"
            );
            // That minimum is within 0.03° and 0.03% of the extent of the
            // ground truth, against starts of 0.2° and 0.5%, but on Kerry
            // Park, where one image's own minimum is 0.21° from the ground
            // truth's rotation (see the measurements file), so the bound
            // there is 0.25°.
            let rot_bound = if path == KERRY { 0.25 } else { 0.03 };
            assert!(
                start_rot > 0.19 && start_ctr > 0.0049,
                "{path}: the start is perturbed"
            );
            assert!(
                rot < rot_bound && ctr < 0.0003,
                "{path}: worst {rot}° and {ctr} of the extent, the minimum's {min_rot}° {min_ctr}"
            );
        }
    }
}

#[test]
fn each_image_is_read_through_its_own_intrinsics_and_rolling_shutter() {
    // The seoul bull's v02 ground truth has per-image focal, principal point,
    // radial and rolling-shutter adjustments; read without them, the same
    // refinement places its images worse.
    let s = scene(SEOUL_BULL);
    assert!(s.adjustments.iter().any(|a| a.rolling_shutter != [0.0; 3]));
    let (q0, t0) = s.perturbed(20, 0.2, 0.005);
    let (mut quats, mut trans) = (q0.clone(), t0.clone());
    s.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
    let (rot, ctr) = worst(&s.errors(&quats, &trans));

    let mut bare = s.clone();
    bare.adjustments = vec![IntrinsicAdjustment::default(); s.quats.len()];
    let (mut quats, mut trans) = (q0, t0);
    bare.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
    let (bare_rot, bare_ctr) = worst(&s.errors(&quats, &trans));
    assert!(
        bare_rot > 4.0 * rot && bare_ctr > 4.0 * ctr,
        "with the adjustments {rot}° {ctr}, without {bare_rot}° {bare_ctr}"
    );
}

#[test]
fn points_at_infinity_constrain_the_rotation_and_not_the_translation() {
    // Kerry park's fisheye rig, with 30 directions added per image, each
    // projected through its image's pose and intrinsics.
    let mut s = scene(KERRY).clone();
    let n_img = s.quats.len();
    let n_dirs = 30;
    for i in 0..n_img {
        let camera = s.cameras().image_intrinsics(i).into_owned();
        let mut added = 0;
        let mut k = 0;
        while added < n_dirs {
            k += 1;
            let d_cam = Vector3::new(jitter(k, 100 + i as u64), jitter(k, 200 + i as u64), -1.0)
                .normalize();
            let Some((u, v)) = camera.ray_to_pixel([d_cam.x, d_cam.y, d_cam.z]) else {
                continue;
            };
            if !(0.0..camera.width as f64).contains(&u) || !(0.0..camera.height as f64).contains(&v)
            {
                continue;
            }
            let d = s.quats[i].inverse() * d_cam;
            s.obs_img.push(i as u32);
            s.obs_pt.push(s.points.len() as u32);
            s.points.push([d.x, d.y, d.z]);
            s.at_infinity.push(true);
            s.uv.push([u, v]);
            added += 1;
        }
    }
    let base = scene(KERRY);
    let (q0, t0) = s.perturbed(30, 0.2, 0.005);
    let (mut quats, mut trans) = (q0.clone(), t0.clone());
    let without = base.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
    let (mut quats, mut trans) = (q0, t0);
    let report = s.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
    for (r, w) in report.iter().zip(&without) {
        assert!(r.fits(), "image {} ended {:?}", r.image, r.end);
        assert_eq!(r.observations - r.observations_of_finite_points, n_dirs);
        // A direction read as a position, or moved by the translation, misses
        // its pixel by far more than the set-aside bound and is set aside.
        assert!(
            r.set_aside < w.set_aside + n_dirs / 3,
            "image {}: {} set aside, {} without the directions",
            r.image,
            r.set_aside,
            w.set_aside
        );
    }
    let (rot, ctr) = worst(&s.errors(&quats, &trans));
    assert!(rot < 0.05 && ctr < 0.0003, "worst {rot}° and {ctr}");

    // Directions alone place the rotation: with every finite observation of
    // image 0 but `min_observations` dropped, its rotation still comes back.
    let mut few = s.clone();
    let mut finite_left = 6;
    let keep: Vec<bool> = (0..few.obs_img.len())
        .map(|o| {
            if few.obs_img[o] != 0 || few.at_infinity[few.obs_pt[o] as usize] {
                return true;
            }
            if finite_left > 0 {
                finite_left -= 1;
                true
            } else {
                false
            }
        })
        .collect();
    retain_by(&mut few.obs_img, &keep);
    retain_by(&mut few.obs_pt, &keep);
    retain_by(&mut few.uv, &keep);
    let (mut quats, mut trans) = s.perturbed(31, 0.2, 0.005);
    let report = few.refine(&mut quats, &mut trans, &[0], &Default::default());
    assert_eq!(report[0].observations_of_finite_points, 6);
    assert!(report[0].converged(), "{:?}", report[0].end);
    let (rot, _) = s.errors(&quats, &trans)[0];
    assert!(
        rot < 0.02,
        "the rotation from 6 points and {n_dirs} directions is {rot}° off"
    );
}

#[test]
fn mismatched_observations_are_set_aside_at_a_bound_in_sigma() {
    // A third of each dino image's observations moved to another pixel of the
    // image; the loss at a scale in σ and the set-aside test place the images
    // as if they were not there, where a least-squares fit does not.
    let mut s = scene(DINO).clone();
    let mut moved = vec![0usize; s.quats.len()];
    for o in 0..s.uv.len() {
        if jitter(o, 40) < -1.0 / 3.0 {
            let cam = &s.cameras[s.image_camera[s.obs_img[o] as usize] as usize];
            s.uv[o] = [
                (0.5 + 0.5 * jitter(o, 41)) * cam.width as f64,
                (0.5 + 0.5 * jitter(o, 42)) * cam.height as f64,
            ];
            moved[s.obs_img[o] as usize] += 1;
        }
    }
    let (q0, t0) = s.perturbed(40, 0.2, 0.005);
    let (mut quats, mut trans) = (q0.clone(), t0.clone());
    let report = s.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());
    for r in &report {
        assert!(r.fits(), "image {} ended {:?}", r.image, r.end);
        assert!(
            r.set_aside >= moved[r.image] * 9 / 10,
            "image {}: {} set aside of {} moved",
            r.image,
            r.set_aside,
            moved[r.image]
        );
    }
    let (rot, ctr) = worst(&s.errors(&quats, &trans));
    assert!(rot < 0.05 && ctr < 0.0003, "worst {rot}° and {ctr}");

    let least_squares = ImagePoseRefinementOptions {
        loss_scale_sigmas: vec![1e9],
        max_set_aside_rounds: 0,
        ..Default::default()
    };
    let (mut quats, mut trans) = (q0, t0);
    s.refine(&mut quats, &mut trans, &s.all_images(), &least_squares);
    let (ls_rot, ls_ctr) = worst(&s.errors(&quats, &trans));
    assert!(
        ls_rot > 10.0 * rot && ls_ctr > 10.0 * ctr,
        "least squares {ls_rot}° {ls_ctr}"
    );
}

#[test]
fn an_image_with_too_few_observations_or_too_far_a_start_is_reported_not_failed() {
    let mut s = scene(SEATTLE).clone();
    // Image 0 keeps 5 observations, under the default 6.
    let mut left = 5;
    let keep: Vec<bool> = s
        .obs_img
        .iter()
        .map(|&i| {
            if i != 0 {
                return true;
            }
            left -= 1;
            left >= 0
        })
        .collect();
    retain_by(&mut s.obs_img, &keep);
    retain_by(&mut s.obs_pt, &keep);
    retain_by(&mut s.uv, &keep);
    let (mut quats, mut trans) = s.perturbed(50, 0.2, 0.005);
    // Image 1 starts turned half a turn away from its place.
    let half_turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, std::f64::consts::PI, 0.0));
    let c1 = -(quats[1].inverse() * trans[1]);
    quats[1] = half_turn * quats[1];
    trans[1] = -(quats[1] * c1);
    let start = (quats.clone(), trans.clone());
    let report = s.refine(&mut quats, &mut trans, &s.all_images(), &Default::default());

    assert_eq!(report[0].end, ImagePoseRefinementEnd::Unconstrained);
    assert_eq!(report[0].observations_of_finite_points, 5);
    assert_eq!((quats[0], trans[0]), (start.0[0], start.1[0]));
    assert_eq!(
        report[1].end,
        ImagePoseRefinementEnd::Stuck,
        "the half-turned image"
    );
    assert!(report[1].inliers_after < report[1].observations / 2);
    assert!(report[2..].iter().all(|r| r.fits()));

    // Every point is behind the half-turned image, so none of its
    // observations has a residual, and none is within even an unbounded
    // inlier test.
    let unbounded = ImagePoseRefinementOptions {
        inlier_sigmas: f64::INFINITY,
        ..Default::default()
    };
    let (mut quats, mut trans) = start;
    let report = s.refine(&mut quats, &mut trans, &[1], &unbounded);
    assert_eq!(report[0].set_aside, report[0].observations);
    assert_eq!((report[0].inliers_before, report[0].inliers_after), (0, 0));
}

#[test]
fn a_cancel_leaves_the_images_not_finished_where_they_were() {
    let s = scene(DINO);
    let (q0, t0) = s.perturbed(60, 0.2, 0.005);
    let call =
        |quats: &mut [UnitQuaternion<f64>], trans: &mut [Vector3<f64>], progress: &Progress<'_>| {
            refine_image_poses(
                &s.cameras(),
                quats,
                trans,
                &s.points,
                Some(&s.at_infinity),
                &s.uv,
                &s.obs_img,
                &s.obs_pt,
                &s.all_images(),
                s.sigma_px,
                &Default::default(),
                progress,
            )
            .unwrap()
        };

    // Cancelled before the call: nothing is refined or moved.
    let flag = AtomicBool::new(true);
    let (mut quats, mut trans) = (q0.clone(), t0.clone());
    let report = call(
        &mut quats,
        &mut trans,
        &Progress::none().cancelled_by(&flag),
    );
    assert!(report
        .iter()
        .all(|r| r.end == ImagePoseRefinementEnd::Cancelled));
    assert_eq!((&quats, &trans), (&q0, &t0));

    // Cancelled once the first image is done, on one thread: the first is
    // written, every other is not begun, and each is counted.
    let flag = AtomicBool::new(false);
    let counts = AtomicUsize::new(0);
    let sink = |e: Event<'_>| {
        if matches!(e, Event::Count { .. }) {
            counts.fetch_add(1, Ordering::Relaxed);
            flag.store(true, Ordering::Relaxed);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (mut quats, mut trans) = (q0.clone(), t0.clone());
    let report = pool.install(|| {
        call(
            &mut quats,
            &mut trans,
            &Progress::to(&sink).cancelled_by(&flag),
        )
    });
    assert_eq!(counts.load(Ordering::Relaxed), report.len());
    assert!(report[0].fits(), "{:?}", report[0].end);
    assert_ne!(quats[0], q0[0]);
    for r in &report[1..] {
        assert_eq!(
            r.end,
            ImagePoseRefinementEnd::Cancelled,
            "image {}",
            r.image
        );
        assert_eq!((quats[r.image], trans[r.image]), (q0[r.image], t0[r.image]));
    }
}

#[test]
fn the_result_does_not_depend_on_the_thread_count_or_the_image_order() {
    let s = scene(SEOUL_BULL);
    let (q0, t0) = s.perturbed(70, 0.2, 0.005);
    let run = |threads: usize, images: Vec<u32>| {
        let (mut quats, mut trans) = (q0.clone(), t0.clone());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut report =
            pool.install(|| s.refine(&mut quats, &mut trans, &images, &Default::default()));
        report.sort_by_key(|r| r.image);
        (quats, trans, report)
    };
    let one = run(1, s.all_images());
    let reversed: Vec<u32> = s.all_images().into_iter().rev().collect();
    assert_eq!(one, run(4, reversed));
    // A subset of the images refines those alone, as in the whole batch.
    let (quats, trans, report) = run(4, vec![3, 7]);
    assert_eq!(report, vec![one.2[3].clone(), one.2[7].clone()]);
    for i in 0..s.quats.len() {
        let expected = if i == 3 || i == 7 {
            (one.0[i], one.1[i])
        } else {
            (q0[i], t0[i])
        };
        assert_eq!((quats[i], trans[i]), expected, "image {i}");
    }
}

#[test]
fn refusals() {
    let s = scene(SEOUL_BULL);
    let call = |images: &[u32],
                sigma: f64,
                options: &ImagePoseRefinementOptions,
                obs_pt: &[u32],
                quats: &mut [UnitQuaternion<f64>]| {
        let mut trans = s.trans.clone();
        refine_image_poses(
            &s.cameras(),
            quats,
            &mut trans,
            &s.points,
            Some(&s.at_infinity),
            &s.uv,
            &s.obs_img,
            obs_pt,
            images,
            sigma,
            options,
            &Progress::none(),
        )
        .unwrap_err()
    };
    let ok = ImagePoseRefinementOptions::default();
    let n = s.quats.len() as u32;
    let mut q = s.quats.clone();
    assert_eq!(
        call(&[n], 1.0, &ok, &s.obs_pt, &mut q),
        ImagePoseRefinementError::ImageOutOfRange {
            entry: 0,
            image: n,
            num_images: n as usize
        }
    );
    assert_eq!(
        call(&[2, 2], 1.0, &ok, &s.obs_pt, &mut q),
        ImagePoseRefinementError::ImageRepeated { image: 2 }
    );
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            call(&[0], sigma, &ok, &s.obs_pt, &mut q),
            ImagePoseRefinementError::Sigma { .. }
        ));
    }
    assert!(matches!(
        call(&[0], 1e200, &ok, &s.obs_pt, &mut q),
        ImagePoseRefinementError::Sigma { .. }
    ));
    let short = &s.obs_pt[1..];
    assert!(matches!(
        call(&[0], 1.0, &ok, short, &mut q),
        ImagePoseRefinementError::Input(BaInputError::Length {
            array: "obs_pt",
            ..
        })
    ));
    let mut far = s.obs_pt.clone();
    far[0] = s.points.len() as u32;
    assert!(matches!(
        call(&[0], 1.0, &ok, &far, &mut q),
        ImagePoseRefinementError::Input(BaInputError::ObservationPointOutOfRange { .. })
    ));
    let mut nan = s.quats.clone();
    nan[1] = UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(f64::NAN, 0.0, 0.0, 0.0));
    assert_eq!(
        call(&[1], 1.0, &ok, &s.obs_pt, &mut nan),
        ImagePoseRefinementError::StartPose { image: 1 }
    );
    for (name, options) in [
        (
            "loss_scale_sigmas",
            ImagePoseRefinementOptions {
                loss_scale_sigmas: vec![],
                ..ok.clone()
            },
        ),
        (
            "loss_scale_sigmas",
            ImagePoseRefinementOptions {
                loss_scale_sigmas: vec![8.0, 0.0],
                ..ok.clone()
            },
        ),
        (
            "set_aside_sigmas",
            ImagePoseRefinementOptions {
                set_aside_sigmas: f64::NAN,
                ..ok.clone()
            },
        ),
        (
            "readmit_sigmas",
            ImagePoseRefinementOptions {
                readmit_sigmas: 6.0,
                ..ok.clone()
            },
        ),
        (
            "inlier_sigmas",
            ImagePoseRefinementOptions {
                inlier_sigmas: 0.0,
                ..ok.clone()
            },
        ),
        (
            "stuck_fraction",
            ImagePoseRefinementOptions {
                stuck_fraction: 1.5,
                ..ok.clone()
            },
        ),
        (
            "max_iters",
            ImagePoseRefinementOptions {
                max_iters: 0,
                ..ok.clone()
            },
        ),
        (
            "min_observations",
            ImagePoseRefinementOptions {
                min_observations: 2,
                ..ok.clone()
            },
        ),
    ] {
        match call(&[0], 1.0, &options, &s.obs_pt, &mut q) {
            ImagePoseRefinementError::Setting { setting, .. } => assert_eq!(setting, name),
            other => panic!("{name}: {other:?}"),
        }
    }
    // Nothing was written.
    assert_eq!(q, s.quats);
}

/// The scene restated in units of `1 / unit`: every length times `unit`, a
/// power of two, so that restating it changes no rounding.
#[test]
fn a_refinement_gives_the_same_poses_in_every_scene_unit() {
    let truth = scene(SEOUL_BULL);
    let (q0, t0) = truth.perturbed(5, 1.0, 0.02);
    let images = [0u32, 8, 16];
    let refine_at = |unit: f64| {
        let mut s = truth.clone();
        for (x, &dir) in s.points.iter_mut().zip(&s.at_infinity) {
            if !dir {
                *x = x.map(|c| c * unit);
            }
        }
        let mut quats = q0.clone();
        let mut trans: Vec<Vector3<f64>> = t0.iter().map(|t| t * unit).collect();
        let report = s.refine(&mut quats, &mut trans, &images, &Default::default());
        let trans: Vec<Vector3<f64>> = trans.iter().map(|t| t / unit).collect();
        let work: Vec<_> = report
            .iter()
            .map(|r| (r.end, r.iterations, r.evaluations, r.used, r.cost))
            .collect();
        (quats, trans, work)
    };
    let one = refine_at(1.0);
    for (k, &i) in images.iter().enumerate() {
        assert_eq!(one.2[k].0, ImagePoseRefinementEnd::Fitting, "image {i}");
        assert_ne!(one.1[i as usize], t0[i as usize], "image {i} did not move");
    }
    // At the largest unit every translation entry of the normal equations is
    // under `1e-12`.
    for power in [1, 10, -10, -20, 40] {
        assert_eq!(refine_at(2f64.powi(power)), one, "at a unit of 2^{power}");
    }
}

/// Moved 10⁶ units, every image comes back to the camera it is refined to in
/// place, to `1e-5` rad and `1e-5` units: the loss leaves a noisy minimum flat,
/// and a solve stops within that of it.
#[test]
fn a_refinement_gives_the_same_cameras_far_from_the_scene_origin() {
    let s = scene(SEOUL_BULL);
    let (q0, t0) = s.perturbed(5, 2.0, 0.02);
    // Whole, so that taking it off again leaves a coordinate as adding it
    // rounded it.
    let offset = Vector3::new(480_000.0, -600_000.0, 640_000.0);
    let refine_at = |offset: Vector3<f64>, from: &Scene| {
        let mut moved = from.clone();
        for (x, _) in moved
            .points
            .iter_mut()
            .zip(&s.at_infinity)
            .filter(|(_, &inf)| !inf)
        {
            *x = (Vector3::from(*x) + offset).into();
        }
        let mut quats = q0.clone();
        let mut trans: Vec<Vector3<f64>> =
            q0.iter().zip(&t0).map(|(q, t)| t - q * offset).collect();
        let options = ImagePoseRefinementOptions::default();
        let report = moved.refine(&mut quats, &mut trans, &s.all_images(), &options);
        let centres: Vec<Vector3<f64>> = quats
            .iter()
            .zip(&trans)
            .map(|(q, t)| -(q.inverse() * t) - offset)
            .collect();
        (moved, quats, centres, report)
    };
    let (moved, far_quats, far_centres, far) = refine_at(offset, s);
    let mut near_scene = moved;
    for (x, _) in near_scene
        .points
        .iter_mut()
        .zip(&s.at_infinity)
        .filter(|(_, &inf)| !inf)
    {
        *x = (Vector3::from(*x) - offset).into();
    }
    let (_, near_quats, near_centres, near) = refine_at(Vector3::zeros(), &near_scene);
    for i in 0..q0.len() {
        assert_eq!(near[i].end, ImagePoseRefinementEnd::Fitting, "image {i}");
        assert_eq!(far[i].end, near[i].end, "image {i}");
        assert_eq!(far[i].inliers_after, near[i].inliers_after, "image {i}");
        let turn = far_quats[i].angle_to(&near_quats[i]);
        let shift = (far_centres[i] - near_centres[i]).norm();
        assert!(
            turn < 1e-5 && shift < 1e-5,
            "image {i}: {turn:e} rad and {shift:e} units apart"
        );
    }
}
