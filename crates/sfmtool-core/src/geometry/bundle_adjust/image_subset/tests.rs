// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment of an image subset on the four test-data ground truths:
//! perturbed poses come back from one run, a rig's frames are chosen
//! together, an explicit subset is the one adjusted, the result is a function
//! of the seed alone, images that cannot be refined are carried by the subset, a
//! subset that cannot be adjusted and images with too few observations are
//! reported, cancellation and the phases, and refusals.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use nalgebra::{Matrix3, SVD};

use super::*;
use crate::camera::{IntrinsicAdjustment, RollingShutterScanlines};
use crate::progress::Event;
use crate::reconstruction::SfmrReconstruction;
use crate::CameraIntrinsics;

/// Deterministic pseudo-random in [-1, 1] from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt.wrapping_mul(0x2545f4914f6cdd1d);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// A ground truth's arrays as the bundle adjuster takes them, every image
/// posed, with its rig frames where it has them and the extent of its camera
/// centres.
#[derive(Clone)]
pub(crate) struct Scene {
    pub(crate) cameras: Vec<CameraIntrinsics>,
    pub(crate) image_camera: Vec<u32>,
    pub(crate) adjustments: Vec<IntrinsicAdjustment>,
    pub(crate) scanlines: Vec<Option<RollingShutterScanlines>>,
    pub(crate) quats: Vec<UnitQuaternion<f64>>,
    pub(crate) trans: Vec<Vector3<f64>>,
    pub(crate) points: Vec<[f64; 3]>,
    pub(crate) at_infinity: Vec<bool>,
    pub(crate) uv: Vec<[f64; 2]>,
    pub(crate) obs_img: Vec<u32>,
    pub(crate) obs_pt: Vec<u32>,
    pub(crate) frames: Option<Vec<u32>>,
    pub(crate) extent: f64,
}

/// The pose and point state one call writes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    pub(crate) quats: Vec<UnitQuaternion<f64>>,
    pub(crate) trans: Vec<Vector3<f64>>,
    pub(crate) points: Vec<[f64; 3]>,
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
        let tracks = &recon.point_set.tracks;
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
            uv: (0..tracks.len())
                .map(|r| [f64::from(keypoints[[r, 0]]), f64::from(keypoints[[r, 1]])])
                .collect(),
            obs_img: tracks.iter().map(|t| t.image_index).collect(),
            obs_pt: tracks.iter().map(|t| t.point_index).collect(),
            frames: recon
                .image_set
                .rig_frame_data
                .as_ref()
                .map(|r| r.image_frame_indexes.to_vec()),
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
        scene
    }

    pub(crate) fn cameras(&self) -> BaCameras<'_> {
        BaCameras {
            cameras: &self.cameras,
            image_camera: self.image_camera.as_slice().into(),
            releases: None,
            image_adjustments: Some(self.adjustments.as_slice().into()),
            rolling_shutter_scanlines: Some(&self.scanlines),
            bspline_trend: None,
        }
    }

    pub(crate) fn centre(&self, i: usize) -> Vector3<f64> {
        -(self.quats[i].inverse() * self.trans[i])
    }

    pub(crate) fn n_img(&self) -> usize {
        self.quats.len()
    }

    /// The ground truth with every pose moved by a rotation of about
    /// `rot_deg` and a centre offset of about `centre_share` of the extent,
    /// from `seed`; the points as they are.
    pub(crate) fn perturbed(&self, seed: u64, rot_deg: f64, centre_share: f64) -> State {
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
        State {
            quats,
            trans,
            points: self.points.clone(),
        }
    }

    /// One run from `state`, written in place.
    fn run(
        &self,
        state: &mut State,
        subset: &ImageSubset,
        options: &ImageSubsetAdjustmentOptions,
        progress: &Progress<'_>,
    ) -> Result<ImageSubsetAdjustment, ImageSubsetAdjustmentError> {
        bundle_adjust_image_subset(
            &self.cameras(),
            &mut state.quats,
            &mut state.trans,
            &mut state.points,
            &self.uv,
            &self.obs_img,
            &self.obs_pt,
            Some(&self.at_infinity),
            self.frames.as_deref(),
            subset,
            options,
            progress,
        )
    }

    /// Per image, the rotation error in degrees and the centre error as a
    /// share of the extent against the ground truth, in the frame that best
    /// maps the state's poses of the images `by` onto the ground truth's: the
    /// rotation that is the chordal mean of their rotation differences, then
    /// the scale and offset that best map their centres. The subset's
    /// adjustment fixes no gauge, and an image the run did not place would
    /// pull a frame fitted to every image.
    pub(crate) fn errors(&self, state: &State, by: &[usize]) -> Vec<(f64, f64)> {
        let n = state.quats.len();
        let rot = |q: &UnitQuaternion<f64>| q.to_rotation_matrix().into_inner();
        let sum: Matrix3<f64> = by
            .iter()
            .map(|&i| rot(&state.quats[i]).transpose() * rot(&self.quats[i]))
            .sum();
        let svd = SVD::new(sum, true, true);
        let (u, v_t) = (svd.u.unwrap(), svd.v_t.unwrap());
        let mut d = Matrix3::identity();
        if (u * v_t).determinant() < 0.0 {
            d[(2, 2)] = -1.0;
        }
        let g = u * d * v_t;
        let ours: Vec<Vector3<f64>> = (0..n)
            .map(|i| g.transpose() * -(state.quats[i].inverse() * state.trans[i]))
            .collect();
        let theirs: Vec<Vector3<f64>> = (0..n).map(|i| self.centre(i)).collect();
        let m = by.len() as f64;
        let mx = by.iter().map(|&i| ours[i]).sum::<Vector3<f64>>() / m;
        let my = by.iter().map(|&i| theirs[i]).sum::<Vector3<f64>>() / m;
        let (num, den) = by.iter().fold((0.0, 0.0), |(num, den), &i| {
            let x = ours[i] - mx;
            (num + x.dot(&(theirs[i] - my)), den + x.norm_squared())
        });
        let k = if den > 0.0 { num / den } else { 1.0 };
        (0..n)
            .map(|i| {
                let q = UnitQuaternion::from_matrix(&(rot(&state.quats[i]) * g));
                let c = my + k * (ours[i] - mx);
                (
                    q.angle_to(&self.quats[i]).to_degrees(),
                    (c - theirs[i]).norm() / self.extent,
                )
            })
            .collect()
    }
}

/// The median and the largest of each column of `errors`.
pub(crate) fn summary(errors: &[(f64, f64)]) -> [f64; 4] {
    let mut rot: Vec<f64> = errors.iter().map(|e| e.0).collect();
    let mut ctr: Vec<f64> = errors.iter().map(|e| e.1).collect();
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let (rot_max, ctr_max) = (max(&rot), max(&ctr));
    [
        crate::numeric::median_in_place(&mut rot),
        rot_max,
        crate::numeric::median_in_place(&mut ctr),
        ctr_max,
    ]
}

pub(crate) const SEOUL_BULL: &str =
    "seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr";
pub(crate) const DINO: &str = "dino_dog_toy/dino_dog_toy_ground_truth_v01.sfmr";
pub(crate) const SEATTLE: &str = "seattle_backyard/seattle_backyard_ground_truth_v01.sfmr";
pub(crate) const KERRY: &str = "kerry_park/kerry_park_ground_truth_v02.sfmr";

/// Each ground truth is read once per test binary.
pub(crate) fn scene(path: &'static str) -> &'static Scene {
    static SCENES: OnceLock<Mutex<Vec<(&'static str, &'static Scene)>>> = OnceLock::new();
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
pub(crate) fn retain_by<T>(v: &mut Vec<T>, keep: &[bool]) {
    let mut it = keep.iter();
    v.retain(|_| *it.next().unwrap());
}

/// The images the run left fitting: the subset's the passes class fitting
/// and the others whose refinement ended fitting.
fn fitting(out: &ImageSubsetAdjustment) -> Vec<usize> {
    let mut fit: Vec<usize> = out
        .subset
        .iter()
        .zip(&out.subset_classes)
        .filter(|(_, c)| **c == ImageClass::Fitting)
        .map(|(&i, _)| i)
        .collect();
    fit.extend(out.refined.iter().filter(|r| r.fits()).map(|r| r.image));
    fit.sort_unstable();
    fit
}

/// `errors` of the images `of`.
fn errors_of(errors: &[(f64, f64)], of: &[usize]) -> Vec<(f64, f64)> {
    of.iter().map(|&i| errors[i]).collect()
}

/// Every point is adjusted, triangulated or kept, and the report's arrays
/// are as long as what they describe.
fn assert_report_shape(s: &Scene, out: &ImageSubsetAdjustment) {
    assert_eq!(
        out.adjusted() + out.triangulated() + out.kept(),
        s.points.len()
    );
    assert_eq!(out.points.len(), s.points.len());
    assert_eq!(out.point_at_infinity.len(), s.points.len());
    assert_eq!(out.residual_norms.len(), s.uv.len());
    assert_eq!(out.subset_classes.len(), out.subset.len());
    let mut images: Vec<usize> = out.subset.clone();
    images.extend(out.refined.iter().map(|r| r.image));
    images.sort_unstable();
    assert_eq!(images, (0..s.n_img()).collect::<Vec<_>>());
}

#[test]
fn one_run_brings_perturbed_poses_back_on_each_ground_truth() {
    // Every pose turned by 0.2° and moved by 0.5% of the extent; one run from
    // a random subset of 10 images. The bounds are one and a half to two and
    // a half times what was measured, against a start whose median image is
    // 0.18° to 0.2° and 0.5% off.
    // (path, start seed, subset seed, fitting images, median rotation, worst
    // rotation and median centre of the fitting images)
    let cases = [
        // Measured: 15 fitting, 0.097°, 0.155°, 0.18%. The seoul bull's subset
        // of 10 is itself 0.08° off: its points, seen by few images of a
        // narrow view, leave the rotations loosely held.
        (SEOUL_BULL, 10, 0, 13, 0.15, 0.25, 0.003),
        // Measured: 80 fitting, 0.012°, 0.054°, 0.0046%.
        (DINO, 12, 2, 75, 0.025, 0.1, 0.0001),
        // Measured: 26 fitting, 0.028°, 0.062°, 0.033%.
        (SEATTLE, 11, 1, 24, 0.05, 0.12, 0.0006),
    ];
    for (path, start_seed, seed, min_fitting, rot_med, rot_max, ctr_med) in cases {
        let s = scene(path);
        let mut state = s.perturbed(start_seed, 0.2, 0.005);
        let all: Vec<usize> = (0..s.n_img()).collect();
        let [start_rot, _, start_ctr, _] = summary(&s.errors(&state, &all));
        assert!(start_rot > 0.18 && start_ctr > 0.0045, "{path}: start");
        let out = s
            .run(
                &mut state,
                &ImageSubset::Random { size: 10, seed },
                &Default::default(),
                &Progress::none(),
            )
            .unwrap();
        assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed, "{path}");
        assert_eq!(out.subset.len(), 10);
        assert_report_shape(s, &out);
        assert!(out.adjusted() > 0 && out.triangulated() > 0, "{path}");
        assert!(
            out.inliers as f64 > 0.7 * s.uv.len() as f64,
            "{path}: {} of {} inliers",
            out.inliers,
            s.uv.len()
        );
        let fit = fitting(&out);
        assert!(fit.len() >= min_fitting, "{path}: {} fitting", fit.len());
        let errors = s.errors(&state, &fit);
        let [rot, worst, ctr, _] = summary(&errors_of(&errors, &fit));
        assert!(
            rot < rot_med && worst < rot_max && ctr < ctr_med,
            "{path}: {rot}°, worst {worst}°, {ctr} of the extent"
        );
    }
}

/// Of each image outside the subset, how many of its observations of adjusted
/// points have a residual within `inlier_sigmas · sigma_px` at the end, and how
/// many it has.
fn counts_within(s: &Scene, out: &ImageSubsetAdjustment, sigma_px: f64) -> Vec<(usize, usize)> {
    let bound = ImagePoseRefinementOptions::default().inlier_sigmas * sigma_px;
    let mut read = vec![0usize; s.n_img()];
    let mut within = vec![0usize; s.n_img()];
    for o in 0..s.uv.len() {
        if out.points[s.obs_pt[o] as usize] == ImageSubsetPoint::Adjusted {
            read[s.obs_img[o] as usize] += 1;
            within[s.obs_img[o] as usize] += usize::from(out.residual_norms[o] <= bound);
        }
    }
    out.refined
        .iter()
        .map(|r| (within[r.image], read[r.image]))
        .collect()
}

/// [`counts_within`] as shares.
fn shares_within(s: &Scene, out: &ImageSubsetAdjustment, sigma_px: f64) -> Vec<f64> {
    counts_within(s, out, sigma_px)
        .iter()
        .map(|&(within, read)| within as f64 / read.max(1) as f64)
        .collect()
}

/// Asserts that each refined image whose returned pose is the one its entry in
/// `refined` describes agrees there with as many observations as the entry
/// says: all but those whose pose is the carried one itself. Returns how many
/// of them did not end fitting and are not in `carried`, which have the pose of
/// the first refinement.
fn assert_poses_are_those_reported(s: &Scene, out: &ImageSubsetAdjustment) -> usize {
    let within = counts_within(s, out, out.placement_sigma_px.unwrap());
    let mut kept_first = 0;
    for (r, (within, _)) in out.refined.iter().zip(within) {
        let carried = out.carried.contains(&r.image);
        if r.end == ImagePoseRefinementEnd::Unconstrained
            || carried && !out.refined_from_carried.contains(&r.image)
        {
            continue;
        }
        assert_eq!(within, r.inliers_after, "image {}: {:?}", r.image, r.end);
        kept_first += usize::from(!r.fits() && !carried);
    }
    kept_first
}

#[test]
fn correctly_placed_images_a_short_track_subset_would_refuse_are_fitting() {
    // The dino from its own poses, a random subset of 10. A fifth of the
    // subset's observations are of points two of its images see, so its σ,
    // 0.050 px, is about half the capture's 0.091 px, and at that σ under half
    // of the observations of 24 of the other 75 images are within the inlier
    // bound though the refinement leaves them near their places. Measured: 69
    // of the 75 fitting, 18 of them by the placement noise level, 0.071 px,
    // the worst of the 18 0.06° off.
    let s = scene(DINO);
    let mut state = s.perturbed(0, 0.0, 0.0);
    let out = s
        .run(
            &mut state,
            &ImageSubset::Random { size: 10, seed: 1 },
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
    let (sigma, placement) = (out.sigma_px.unwrap(), out.placement_sigma_px.unwrap());
    // Raised toward the capture's, and not past it.
    assert!(
        placement > 1.3 * sigma && placement < 0.091,
        "{sigma} px, for placement {placement} px"
    );
    let errors = s.errors(&state, &fitting(&out));
    let at_sigma = shares_within(s, &out, sigma);
    let at_placement = shares_within(s, &out, placement);
    let (mut admitted, mut worst) = (0, 0.0f64);
    for ((r, &narrow), &wide) in out.refined.iter().zip(&at_sigma).zip(&at_placement) {
        if !r.converged() {
            continue;
        }
        // The placement test reads the placement noise level.
        if !r.fits() {
            // An image that is carried has other residuals at the end than
            // the test read, so its entry is read.
            assert!(2 * r.inliers_after < r.observations_of_finite_points);
            continue;
        }
        assert!(wide >= 0.5, "image {}: {wide}", r.image);
        if narrow < 0.5 {
            admitted += 1;
            worst = worst.max(errors[r.image].0);
        }
    }
    let fits = out.refined_ending(ImagePoseRefinementEnd::Fitting);
    assert!(
        admitted >= 12 && fits >= 63,
        "{admitted} of {fits} fitting images are stuck at the subset's σ"
    );
    assert!(worst < 0.1, "an admitted image is {worst}° off");
    // An image that does not fit and is not carried has the first refinement's
    // pose. Measured: two.
    assert!(assert_poses_are_those_reported(s, &out) >= 1);
}

#[test]
fn the_placement_noise_level_recovers_the_noise_short_tracks_absorb() {
    // Seattle with directions added, its pixels replaced by its own
    // projections with noise of a known size, from its true state. Measured: 270
    // positions and 257 directions adjusted, σ 0.255 px and the placement
    // noise level 0.448 px, under 0.5 px by what the images' poses take up.
    let noise = 0.5;
    let (mut s, first_dir) = with_directions(scene(SEATTLE));
    let gaussian = |i: usize| {
        let unit = |salt| (jitter(i, salt) + 1.0) / 2.0;
        let r = (-2.0 * (1.0 - 0.9999 * unit(900)).ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * unit(901)).sin_cos();
        [noise * r * cos, noise * r * sin]
    };
    for o in 0..s.uv.len() {
        let (i, p) = (s.obs_img[o] as usize, s.obs_pt[o] as usize);
        let rotated = s.quats[i] * Vector3::from(s.points[p]);
        let c = if s.at_infinity[p] {
            rotated
        } else {
            rotated + s.trans[i]
        };
        let camera = s.cameras().image_intrinsics(i).into_owned();
        let (u, v) = camera.ray_to_pixel([c.x, c.y, c.z]).expect("projects");
        let [du, dv] = gaussian(o);
        s.uv[o] = [u + du, v + dv];
    }
    // Each point keeps two observations in the subset's images, so that every
    // point the adjustment reads has the shortest track.
    let subset: Vec<u32> = (0..26).step_by(2).chain((1..26).step_by(4)).collect();
    let mut views = vec![0usize; s.points.len()];
    let keep: Vec<bool> = (0..s.uv.len())
        .map(|o| {
            let p = s.obs_pt[o] as usize;
            if !subset.contains(&s.obs_img[o]) {
                return true;
            }
            views[p] += 1;
            views[p] <= 2
        })
        .collect();
    retain_by(&mut s.obs_img, &keep);
    retain_by(&mut s.obs_pt, &keep);
    retain_by(&mut s.uv, &keep);
    let mut state = s.perturbed(0, 0.0, 0.0);
    let mut options = ImageSubsetAdjustmentOptions::default();
    options.free_points.cross = false;
    let out = s
        .run(
            &mut state,
            &ImageSubset::Images(subset),
            &options,
            &Progress::none(),
        )
        .unwrap();
    let directions = (first_dir..s.points.len())
        .filter(|&p| out.points[p] == ImageSubsetPoint::Adjusted)
        .count();
    let positions = out.adjusted() - directions;
    let (sigma, placement) = (out.sigma_px.unwrap(), out.placement_sigma_px.unwrap());
    assert!(positions > 100 && directions > 50);
    assert!(sigma < 0.7 * noise, "{sigma} px");
    assert!((placement / noise - 1.0).abs() < 0.15, "{placement} px");
}

#[test]
fn a_track_that_fits_its_point_exactly_says_nothing_of_the_noise() {
    // A position seen once and a direction seen once leave no freedom.
    for k in 0..2 {
        assert_eq!(norm_per_sigma(k, false), None, "position seen {k}");
        assert_eq!(norm_per_sigma(k, true), None, "direction seen {k}");
    }
    // A position two images see: 0.6745/√2, against 1.1774 for a residual
    // whose point took up none of the noise, which a long track's nears.
    let two = norm_per_sigma(2, false).unwrap();
    assert!((two - 0.476_936).abs() < 1e-6, "{two}");
    let mut last = two;
    for k in 3..200 {
        let next = norm_per_sigma(k, false).unwrap();
        let direction = norm_per_sigma(k, true).unwrap();
        assert!(last < next && next < direction && direction < MEDIAN_NORM_PER_SIGMA);
        last = next;
    }
    assert!((last / MEDIAN_NORM_PER_SIGMA - 1.0).abs() < 0.004, "{last}");
}

#[test]
fn a_rigs_frames_are_chosen_together_and_its_images_come_back() {
    // Kerry park's 24 frames of two fisheyes, perturbed as above; a random
    // subset of 6 frames is 12 images. Measured: all 48 fitting, the median
    // 0.055° and 0.07% off, the worst 0.42°.
    let s = scene(KERRY);
    let frames = s.frames.as_deref().unwrap();
    let mut state = s.perturbed(12, 0.2, 0.005);
    let out = s
        .run(
            &mut state,
            &ImageSubset::Random { size: 6, seed: 2 },
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
    assert_report_shape(s, &out);
    let mut chosen: Vec<u32> = out.subset.iter().map(|&i| frames[i]).collect();
    chosen.sort_unstable();
    chosen.dedup();
    assert_eq!(chosen.len(), 6);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(
            out.subset.contains(&i),
            chosen.contains(frame),
            "image {i} of frame {frame}"
        );
    }
    let fit = fitting(&out);
    assert!(fit.len() >= 45, "{} fitting", fit.len());
    let errors = s.errors(&state, &fit);
    let [rot, worst, ctr, _] = summary(&errors_of(&errors, &fit));
    assert!(
        rot < 0.1 && worst < 0.8 && ctr < 0.002,
        "{rot}°, worst {worst}°, {ctr} of the extent"
    );

    // Without the frames, a subset of 6 is 6 images.
    assert_eq!(random_subset(s.n_img(), None, 6, 2).len(), 6);
    // A size past the units takes every image.
    let every = random_subset(s.n_img(), Some(frames), 99, 2);
    assert_eq!(every, (0..s.n_img()).collect::<Vec<_>>());
}

/// `base` with 20 directions added per image, each seen by that image and
/// the next, projected through their poses; and the index of the first.
pub(crate) fn with_directions(base: &Scene) -> (Scene, usize) {
    let mut s = base.clone();
    let first_dir = s.points.len();
    for i in 0..s.n_img() {
        let camera = s.cameras().image_intrinsics(i).into_owned();
        let (mut added, mut k) = (0, 0);
        while added < 20 {
            k += 1;
            let d_cam = Vector3::new(jitter(k, 300 + i as u64), jitter(k, 400 + i as u64), -1.0)
                .normalize();
            let Some((u, v)) = camera.ray_to_pixel([d_cam.x, d_cam.y, d_cam.z]) else {
                continue;
            };
            if !(0.0..camera.width as f64).contains(&u) || !(0.0..camera.height as f64).contains(&v)
            {
                continue;
            }
            // Each direction is seen by this image and the next.
            let d = s.quats[i].inverse() * d_cam;
            let j = (i + 1) % s.n_img();
            let camera_j = s.cameras().image_intrinsics(j).into_owned();
            let d_j = s.quats[j] * d;
            let Some((uj, vj)) = camera_j.ray_to_pixel([d_j.x, d_j.y, d_j.z]) else {
                continue;
            };
            let p = s.points.len() as u32;
            s.points.push([d.x, d.y, d.z]);
            s.at_infinity.push(true);
            for (img, px) in [(i, [u, v]), (j, [uj, vj])] {
                s.obs_img.push(img as u32);
                s.obs_pt.push(p);
                s.uv.push(px);
            }
            added += 1;
        }
    }
    (s, first_dir)
}

#[test]
fn points_at_infinity_are_read_as_directions() {
    // Seattle with 20 directions added per image, each projected through its
    // image's pose: the run keeps each a direction and places it within the
    // capture's noise, where a direction read as a position would not fit.
    let (s, first_dir) = with_directions(scene(SEATTLE));
    let start = s.perturbed(11, 0.2, 0.005);
    let subset = ImageSubset::Random { size: 10, seed: 1 };
    // With crossing, a direction whose two rays meet ahead of both images,
    // as they can at poses that are off, may become a far position: 90 of
    // 520 did.
    let mut state = start.clone();
    let out = s
        .run(&mut state, &subset, &Default::default(), &Progress::none())
        .unwrap();
    let crossed = (first_dir..s.points.len())
        .filter(|&p| !out.point_at_infinity[p])
        .count();
    assert!(
        crossed > 0 && crossed * 4 < s.points.len() - first_dir,
        "{crossed} crossed"
    );
    // Without it, each stays a direction, of unit norm, fitted within the
    // capture's noise.
    let mut options = ImageSubsetAdjustmentOptions::default();
    options.free_points.cross = false;
    let mut state = start.clone();
    let out = s
        .run(&mut state, &subset, &options, &Progress::none())
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
    let sigma = out.sigma_px.unwrap();
    let mut placed = 0;
    for p in first_dir..s.points.len() {
        assert!(out.point_at_infinity[p], "direction {p} became a position");
        if out.points[p] == ImageSubsetPoint::Kept {
            continue;
        }
        placed += 1;
        let n =
            (state.points[p][0].powi(2) + state.points[p][1].powi(2) + state.points[p][2].powi(2))
                .sqrt();
        assert!((n - 1.0).abs() < 1e-9, "direction {p} has norm {n}");
    }
    assert!(placed > s.n_img() * 10, "{placed} directions placed");
    // The directions' observations fit as well as the rest.
    let mut dir_norms: Vec<f64> = (0..s.uv.len())
        .filter(|&o| {
            s.obs_pt[o] as usize >= first_dir
                && out.points[s.obs_pt[o] as usize] != ImageSubsetPoint::Kept
        })
        .map(|o| out.residual_norms[o])
        .collect();
    let median = crate::numeric::median_in_place(&mut dir_norms);
    assert!(
        median < 5.0 * sigma,
        "median direction residual {median} px at σ {sigma}"
    );
}

#[test]
fn an_explicit_subset_is_the_one_adjusted_and_repeats_a_random_one() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &ImageSubset::Images(vec![9, 1, 5, 3]),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(out.subset, vec![1, 3, 5, 9]);
    assert_report_shape(s, &out);
    let in_subset = |i: u32| [1, 3, 5, 9].contains(&i);
    assert!(out
        .subset_observations
        .iter()
        .all(|&o| in_subset(s.obs_img[o])));
    // An observation of a subset image is given to the adjustment where its
    // point is seen by two subset images, and not otherwise.
    let mut subset_views = vec![Vec::new(); s.points.len()];
    for o in 0..s.uv.len() {
        if in_subset(s.obs_img[o]) {
            subset_views[s.obs_pt[o] as usize].push(s.obs_img[o]);
        }
    }
    let expected: Vec<usize> = (0..s.uv.len())
        .filter(|&o| {
            in_subset(s.obs_img[o]) && {
                let mut v = subset_views[s.obs_pt[o] as usize].clone();
                v.sort_unstable();
                v.dedup();
                v.len() >= 2
            }
        })
        .collect();
    assert_eq!(out.subset_observations, expected);
    // An adjusted point is one the adjustment was given.
    for (p, &end) in out.points.iter().enumerate() {
        if end == ImageSubsetPoint::Adjusted {
            assert!(out
                .subset_observations
                .iter()
                .any(|&o| s.obs_pt[o] as usize == p));
        }
    }

    // A random subset, named, is the same run.
    let mut random = start.clone();
    let a = s
        .run(
            &mut random,
            &ImageSubset::Random { size: 10, seed: 1 },
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    let mut named = start.clone();
    let b = s
        .run(
            &mut named,
            &ImageSubset::Images(a.subset.iter().map(|&i| i as u32).collect()),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(random, named);
    assert_eq!(a.residual_norms, b.residual_norms);
}

#[test]
fn a_spread_subset_is_chosen_from_the_start_and_adjusted_as_a_given_one() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let choice = choose_spread_image_subset(
        &start.quats,
        &start.trans,
        &start.points,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        None,
        10,
        &Progress::none(),
    )
    .unwrap();
    let phases = Mutex::new(Vec::new());
    let sink = |e: Event<'_>| {
        if let Event::Enter { phase, depth: 0 } = e {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    let spread = ImageSubset::Spread { size: 10 };
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &spread,
            &Default::default(),
            &Progress::to(&sink),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
    assert_report_shape(s, &out);
    assert_eq!(out.subset, choice.images);
    assert_eq!(out.weakly_linked, Some(choice.weakly_linked));
    // Some images did not come to fit, so there is a phase for them.
    assert!(!out.carried.is_empty());
    assert_eq!(phases.lock().unwrap()[0], "choose the image subset");
    assert_eq!(phases.lock().unwrap().len(), 5);

    // The same images, named, are the same run, and no spread choice.
    let mut named = start.clone();
    let given = ImageSubset::Images(choice.images.iter().map(|&i| i as u32).collect());
    let again = s
        .run(&mut named, &given, &Default::default(), &Progress::none())
        .unwrap();
    assert_eq!(state, named);
    assert_eq!(again.weakly_linked, None);

    // A cancel during the choice ends the run with nothing chosen or moved.
    let flag = AtomicBool::new(false);
    let sink = |e: Event<'_>| {
        if let Event::Enter { .. } = e {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &spread,
            &Default::default(),
            &Progress::to(&sink).cancelled_by(&flag),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Cancelled);
    assert!(out.subset.is_empty() && out.weakly_linked.is_none() && out.passes.is_none());
    assert_eq!(state, start);
}

#[test]
fn a_spread_subset_of_three_images_shares_enough_points_to_be_adjusted() {
    // The seoul bull's ends see few points in common, and three images chosen
    // for what each sees alone share three.
    let s = scene(SEOUL_BULL);
    for seed in 0..12 {
        let mut state = s.perturbed(seed, 0.2, 0.005);
        let out = s
            .run(
                &mut state,
                &ImageSubset::Spread { size: 3 },
                &Default::default(),
                &Progress::none(),
            )
            .unwrap();
        assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed, "start {seed}");
        assert_eq!(out.subset.len(), 3);
        let shared: std::collections::BTreeSet<u32> =
            (out.subset_observations.iter().map(|&o| s.obs_pt[o])).collect();
        assert!(shared.len() >= 48, "start {seed}: {} points", shared.len());
    }
}

#[test]
fn a_run_is_the_same_on_any_thread_count_and_another_seed_is_another_run() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let on = |threads: usize, seed: u64| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut state = start.clone();
        let out = pool.install(|| {
            s.run(
                &mut state,
                &ImageSubset::Random { size: 6, seed },
                &Default::default(),
                &Progress::none(),
            )
            .unwrap()
        });
        (state, out)
    };
    let (one, a) = on(1, 1);
    let (four, b) = on(4, 1);
    assert_eq!(one, four);
    assert_eq!(a.subset, b.subset);
    assert_eq!(a.points, b.points);
    assert_eq!(a.residual_norms, b.residual_norms);
    assert_eq!(a.sigma_px, b.sigma_px);
    assert_eq!(a.placement_sigma_px, b.placement_sigma_px);
    let ends = |o: &ImageSubsetAdjustment| o.refined.iter().map(|r| r.end).collect::<Vec<_>>();
    assert_eq!(ends(&a), ends(&b));
    let (other, c) = on(4, 2);
    assert_ne!(a.subset, c.subset);
    assert_ne!(one, other);
}

#[test]
fn an_image_that_cannot_be_refined_is_carried_by_the_subsets_fitting_images() {
    // Seattle's images are in the order of a walk. Image 2 has no observation,
    // so the subset's adjustment classes it unconstrained; image 20 has
    // three; and three in four of image 3's keypoints are given in the reverse
    // order, so it ends stuck.
    let mut s = scene(SEATTLE).clone();
    let mut left_20 = 3;
    let keep: Vec<bool> = s
        .obs_img
        .iter()
        .map(|&i| {
            left_20 -= i32::from(i == 20);
            i != 2 && (i != 20 || left_20 >= 0)
        })
        .collect();
    retain_by(&mut s.obs_img, &keep);
    retain_by(&mut s.obs_pt, &keep);
    retain_by(&mut s.uv, &keep);
    let of_3: Vec<usize> = (0..s.uv.len()).filter(|&o| s.obs_img[o] == 3).collect();
    let wrong = &of_3[..3 * of_3.len() / 4];
    for (&a, &b) in wrong.iter().zip(wrong.iter().rev()).take(wrong.len() / 2) {
        s.uv.swap(a, b);
    }
    let start = s.perturbed(11, 0.2, 0.005);
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &ImageSubset::Images(vec![2, 4, 8, 10, 14, 15, 21, 23, 24, 25]),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    let end = |i: usize| out.refined.iter().find(|r| r.image == i).unwrap().end;
    assert_eq!(end(3), ImagePoseRefinementEnd::Stuck);
    assert_eq!(end(20), ImagePoseRefinementEnd::Unconstrained);
    let not_fitting: Vec<usize> = out
        .refined
        .iter()
        .filter(|r| !r.fits())
        .map(|r| r.image)
        .collect();
    assert_eq!(out.carried, not_fitting);

    // Their poses are the ones the subset's fitting images carry them to.
    let placed = fitting(&out);
    let anchors: Vec<usize> = out
        .subset
        .iter()
        .copied()
        .filter(|i| placed.contains(i))
        .collect();
    assert!(!anchors.contains(&2) && anchors.len() >= 7);
    let carried_by = |anchors: &[usize]| {
        let mut to = state.clone();
        assert!(carry::carry_poses(
            &Poses {
                quats: &start.quats,
                trans: &start.trans,
            },
            &mut to.quats,
            &mut to.trans,
            &out.carried,
            anchors,
            &placed,
            &image_units(s.n_img(), None),
        ));
        to
    };
    assert_eq!(state, carried_by(&anchors));
    // Image 2 is near image 3, and would have carried it elsewhere.
    let with_2: Vec<usize> = [&[2], &anchors[..]].concat();
    assert_ne!(state.trans[3], carried_by(&with_2).trans[3]);

    // They are about as far off as the start was, where the pose image 3's
    // refinement reached is not.
    let errors = s.errors(&state, &placed);
    for i in [3, 20] {
        let (rot, ctr) = errors[i];
        assert!(rot < 0.5 && ctr < 0.015, "image {i}: {rot}°, {ctr}");
    }
}

#[test]
fn an_image_refined_again_from_its_carried_pose_can_come_to_fit() {
    // The dino from a start whose images are 2° and 2% of the extent off, one
    // by one, and a subset of three. Measured: 62 images fitting, 11 of them
    // only from their carried poses, none of the 62 over 0.11° off; and of the
    // 23 others in `carried`, all but one with the carried pose itself, none
    // over 3° off.
    let s = scene(DINO);
    let mut state = s.perturbed(1, 2.0, 0.02);
    let out = s
        .run(
            &mut state,
            &ImageSubset::Spread { size: 3 },
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_report_shape(s, &out);
    let fit = fitting(&out);
    let errors = s.errors(&state, &fit);
    let report = |i: usize| out.refined.iter().find(|r| r.image == i).unwrap();
    let again: Vec<usize> = out
        .refined_from_carried
        .iter()
        .copied()
        .filter(|&i| report(i).fits())
        .collect();
    assert!(again.len() >= 7, "{again:?} came to fit");
    for &i in &out.refined_from_carried {
        assert!(out.carried.contains(&i), "image {i}");
        // The entry is the second refinement's, which starts at the carried
        // pose and is taken for agreeing with more observations.
        assert!(report(i).inliers_after > report(i).inliers_before);
    }
    let worst = |of: &[usize]| summary(&errors_of(&errors, of))[1];
    assert!(worst(&again) < 0.25, "{}° off", worst(&again));
    assert!(out.carried.len() > again.len() + 10);
    assert!(worst(&out.carried) < 6.0, "{}° off", worst(&out.carried));
}

#[test]
fn a_subset_that_cannot_be_adjusted_and_images_with_too_few_observations_are_reported() {
    // As in an early solve: seattle with image 2 left no observation and image
    // 20 three, both posed.
    let mut s = scene(SEATTLE).clone();
    let mut left_20 = 3;
    let keep: Vec<bool> = (0..s.uv.len())
        .map(|o| match s.obs_img[o] {
            2 => false,
            20 if left_20 > 0 => {
                left_20 -= 1;
                true
            }
            20 => false,
            _ => true,
        })
        .collect();
    retain_by(&mut s.obs_img, &keep);
    retain_by(&mut s.obs_pt, &keep);
    retain_by(&mut s.uv, &keep);
    let start = s.perturbed(11, 0.2, 0.005);
    // A random run's subset of 10, with image 20 swapped for image 2.
    let images = vec![2, 4, 8, 10, 14, 15, 21, 23, 24, 25];
    let mut whole = start.clone();
    let before = scene(SEATTLE)
        .run(
            &mut whole,
            &ImageSubset::Images(images.clone()),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();

    // Image 2 in the subset is not fitted by its adjustment and keeps its
    // pose; image 20 outside it is unconstrained and is carried; the run
    // places the rest.
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &ImageSubset::Images(images),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Placed);
    assert_eq!(out.subset[0], 2);
    assert_eq!(out.subset_classes[0], ImageClass::Unconstrained);
    let r20 = out.refined.iter().find(|r| r.image == 20).unwrap();
    assert_eq!(r20.end, ImagePoseRefinementEnd::Unconstrained);
    assert!(out.carried.contains(&20) && !out.carried.contains(&2));
    assert_eq!(
        (state.quats[2], state.trans[2]),
        (start.quats[2], start.trans[2])
    );
    // The other images are placed about as well as with images 2 and 20
    // whole.
    let (with, without) = (fitting(&out).len(), fitting(&before).len());
    assert!(
        with + 3 >= without && with >= 15,
        "{with} fitting, {without} with images 2 and 20 whole"
    );

    // Two images that share no point: nothing to adjust, so the run ends
    // degenerate with every array as it was.
    let shared = |a: u32, b: u32| {
        let seen = |i: u32| -> Vec<u32> {
            (0..s.uv.len())
                .filter(|&o| s.obs_img[o] == i)
                .map(|o| s.obs_pt[o])
                .collect()
        };
        let sa = seen(a);
        seen(b).iter().any(|p| sa.contains(p))
    };
    let (a, b) = (0..s.n_img() as u32)
        .flat_map(|a| (a + 1..s.n_img() as u32).map(move |b| (a, b)))
        .find(|&(a, b)| a != 2 && b != 2 && !shared(a, b))
        .expect("two images that share no point");
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &ImageSubset::Images(vec![a, b]),
            &Default::default(),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Degenerate);
    assert!(out.subset_observations.is_empty());
    assert!(out.sigma_px.is_none() && out.placement_sigma_px.is_none());
    assert!(out.refined.is_empty() && out.carried.is_empty());
    assert_eq!(out.kept(), s.points.len());
    assert_eq!(state, start);

    // Fewer than two images is refused, chosen or given.
    for subset in [
        ImageSubset::Images(vec![3]),
        ImageSubset::Random { size: 1, seed: 0 },
        ImageSubset::Spread { size: 1 },
    ] {
        let mut state = start.clone();
        let e = s.run(&mut state, &subset, &Default::default(), &Progress::none());
        assert!(matches!(
            e,
            Err(ImageSubsetAdjustmentError::SubsetTooSmall { images: 1 })
        ));
        assert_eq!(state, start);
    }
}

#[test]
fn a_cancel_ends_the_run_where_it_was_and_each_step_is_a_phase() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let subset = ImageSubset::Random { size: 6, seed: 1 };

    // Cancelled before the call: nothing is adjusted or moved.
    let flag = AtomicBool::new(true);
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &subset,
            &Default::default(),
            &Progress::none().cancelled_by(&flag),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Cancelled);
    assert!(out.passes.is_none() && out.refined.is_empty());
    assert_eq!(state, start);

    // Cancelled as the other images' placement opens: the subset is adjusted,
    // no other image is moved, and no point is triangulated.
    let flag = AtomicBool::new(false);
    let phases = Mutex::new(Vec::new());
    let sink = |e: Event<'_>| {
        if let Event::Enter { phase, depth: 0 } = e {
            phases.lock().unwrap().push(phase.to_string());
            if phase == "place the other images" {
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let mut state = start.clone();
    let out = s
        .run(
            &mut state,
            &subset,
            &Default::default(),
            &Progress::to(&sink).cancelled_by(&flag),
        )
        .unwrap();
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Cancelled);
    assert!(out.passes.is_some() && out.adjusted() > 0);
    assert_eq!(out.triangulated(), 0);
    for i in 0..s.n_img() {
        let moved = (state.quats[i], state.trans[i]) != (start.quats[i], start.trans[i]);
        assert_eq!(moved, out.subset.contains(&i), "image {i}");
    }
    assert!(out
        .refined
        .iter()
        .all(|r| r.end == ImagePoseRefinementEnd::Cancelled));
    assert_eq!(
        *phases.lock().unwrap(),
        ["adjust the image subset", "place the other images"]
    );

    // Uncancelled, each step is a phase, in order.
    phases.lock().unwrap().clear();
    let flag = AtomicBool::new(false);
    let sink = |e: Event<'_>| {
        if let Event::Enter { phase, depth: 0 } = e {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    let mut state = start.clone();
    s.run(
        &mut state,
        &subset,
        &Default::default(),
        &Progress::to(&sink).cancelled_by(&flag),
    )
    .unwrap();
    assert_eq!(
        *phases.lock().unwrap(),
        [
            "adjust the image subset",
            "place the other images",
            "refine the carried images",
            "triangulate the other points"
        ]
    );
}

#[test]
fn a_cancel_leaves_no_carried_pose_that_the_report_does_not_name() {
    // The dino from a start whose images are 2° and 2% of the extent off, one
    // by one, and a random subset of 10. Measured: the whole run carries 11
    // images.
    let s = scene(DINO);
    let start = s.perturbed(1, 2.0, 0.02);
    let run = |cancel_at: &str| {
        let flag = AtomicBool::new(false);
        let sink = |e: Event<'_>| {
            if let Event::Enter { phase, depth: 0 } = e {
                if phase == cancel_at {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        let mut state = start.clone();
        let out = s
            .run(
                &mut state,
                &ImageSubset::Random { size: 10, seed: 1 },
                &Default::default(),
                &Progress::to(&sink).cancelled_by(&flag),
            )
            .unwrap();
        (state, out)
    };
    let (whole_state, whole) = run("no phase");
    assert_eq!(whole.end, ImageSubsetAdjustmentEnd::Placed);
    assert!(whole.carried.len() >= 5, "{:?}", whole.carried);
    assert_poses_are_those_reported(s, &whole);

    // Before the poses are chosen: every image has the first refinement's.
    let (state, out) = run("refine the carried images");
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Cancelled);
    assert!(out.carried.is_empty() && out.refined_from_carried.is_empty());
    assert_eq!(out.triangulated(), 0);
    assert_poses_are_those_reported(s, &out);
    for &i in &whole.carried {
        assert_ne!(
            (state.quats[i], state.trans[i]),
            (whole_state.quats[i], whole_state.trans[i]),
            "image {i} has the pose the whole run carries it to"
        );
    }

    // After it: the chosen poses, and the lists that name them.
    let (state, out) = run("triangulate the other points");
    assert_eq!(out.end, ImageSubsetAdjustmentEnd::Cancelled);
    assert_eq!(out.carried, whole.carried);
    assert_eq!(out.refined_from_carried, whole.refined_from_carried);
    assert_eq!(state.quats, whole_state.quats);
    assert_eq!(state.trans, whole_state.trans);
}

#[test]
fn bad_input_is_refused_and_nothing_is_written() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let subset = ImageSubset::Random { size: 6, seed: 1 };
    let refused =
        |s: &Scene, state: &State, subset: &ImageSubset, options: &ImageSubsetAdjustmentOptions| {
            let mut after = state.clone();
            let e = s
                .run(&mut after, subset, options, &Progress::none())
                .unwrap_err();
            // Compared as text, so that a NaN in the state compares equal.
            assert_eq!(format!("{after:?}"), format!("{state:?}"), "{e}");
            e
        };
    let defaults = ImageSubsetAdjustmentOptions::default();

    let mut bad = s.clone();
    bad.obs_img[0] = s.n_img() as u32;
    assert!(matches!(
        refused(&bad, &start, &subset, &defaults),
        ImageSubsetAdjustmentError::Input(_)
    ));

    let mut bad = s.clone();
    bad.frames = Some(vec![0; s.n_img() - 1]);
    assert!(matches!(
        refused(&bad, &start, &subset, &defaults),
        ImageSubsetAdjustmentError::ImageFrameLength { len, num_images } if len + 1 == num_images
    ));

    let mut nan = start.clone();
    nan.trans[4].x = f64::NAN;
    assert!(matches!(
        refused(s, &nan, &subset, &defaults),
        ImageSubsetAdjustmentError::StartPose { image: 4 }
    ));

    let n = s.n_img() as u32;
    assert!(matches!(
        refused(s, &start, &ImageSubset::Images(vec![0, n]), &defaults),
        ImageSubsetAdjustmentError::SubsetImageOutOfRange { entry: 1, image, .. } if image == n
    ));
    assert!(matches!(
        refused(s, &start, &ImageSubset::Images(vec![0, 3, 0]), &defaults),
        ImageSubsetAdjustmentError::SubsetImageRepeated { image: 0 }
    ));

    let mut options = defaults.clone();
    options.passes.max_passes = 0;
    assert!(matches!(
        refused(s, &start, &subset, &options),
        ImageSubsetAdjustmentError::Passes(_)
    ));
    let mut options = defaults.clone();
    options.refinement.inlier_sigmas = -1.0;
    assert!(matches!(
        refused(s, &start, &subset, &options),
        ImageSubsetAdjustmentError::Refinement(_)
    ));
}
