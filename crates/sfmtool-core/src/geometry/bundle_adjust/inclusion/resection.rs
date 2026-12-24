// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Resecting the stuck images of a bundle adjustment from scratch: for each
//! image [`classify_images`](super::classify_images) classed stuck, a RANSAC
//! pose against the current points, kept only where it fits more of the
//! image's observations than the pose it had, and enough of them that the
//! image would no longer be stuck. The design is
//! `specs/core/geometry/bundle-adjustment.md` § "The resection of stuck
//! images".

use std::sync::atomic::{AtomicUsize, Ordering};

use nalgebra::{UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::super::camera_centre;
use super::{
    check_bound, check_indexes, check_len, check_mask, check_noise, flag, BaCameras, ImageClass,
    ImageClassOptions, Inclusion, InclusionInputError, MedianNoise, ObservationInclusion,
    PointInclusion,
};
use crate::geometry::pose_residual::pose_residual_norm;
use crate::geometry::reconstruction_growth::{gather_rows, per_image_seed};
use crate::geometry::resect_pose::{resect_pose, ResectPoseOptions};
use crate::numeric::median_in_place;
use crate::progress::Progress;
use crate::CameraIntrinsics;

/// The fewest correspondences the absolute-pose estimator returns a pose
/// from, whatever the consensus floor asked for
/// ([`ResectPoseOptions::min_consensus`]).
const ESTIMATOR_MIN_INLIERS: usize = 6;

/// A world-to-camera pose: a rotation and a translation.
type Pose = (UnitQuaternion<f64>, Vector3<f64>);

/// The settings of [`resect_stuck_images`].
#[derive(Clone, Debug)]
pub struct StuckResectionOptions {
    /// The resection's own settings. `min_consensus` is the consensus floor,
    /// 12 by default as in growth (`P3P_MIN_CONSENSUS_GROW`), provisional:
    /// no stuck image the measurements met had fewer correspondences. An
    /// image with fewer correspondences than the floor, or than the
    /// estimator's own 6, is not attempted. `seed` is the base seed: each
    /// image's RANSAC is seeded from `(seed, image index)`, as the batch resection seeds it.
    pub resect: ResectPoseOptions,
    /// The keep test, in units of the capture's σ: a new pose is kept only
    /// where more of the image's observations are within
    /// `inlier_sigmas · σ` at it than at the pose the image had. 5 by
    /// default, the image classes' inlier test. Positive; `+∞` counts every
    /// valid residual as within.
    pub inlier_sigmas: f64,
    /// The share of the image's observations a new pose must have within
    /// `inlier_sigmas · σ` to be kept, so that a pose which would leave the
    /// image stuck is not. 0.6 by default, the image classes'
    /// `leave_stuck_fraction`, measured: it keeps no pose on a capture whose
    /// camera model fails over part of each image and still keeps every
    /// displaced image's. In `[0, 1]`; 0 keeps any pose that fits more.
    pub keep_fraction: f64,
}

impl Default for StuckResectionOptions {
    fn default() -> Self {
        Self {
            resect: ResectPoseOptions::default(),
            inlier_sigmas: 5.0,
            keep_fraction: 0.6,
        }
    }
}

impl StuckResectionOptions {
    /// The refusals of [`resect_stuck_images`]'s settings: an `inlier_sigmas`
    /// that is not positive and a `keep_fraction` outside `[0, 1]`.
    pub(super) fn check(&self) -> Result<(), InclusionInputError> {
        check_bound("inlier_sigmas", self.inlier_sigmas)?;
        if !(0.0..=1.0).contains(&self.keep_fraction) {
            return Err(InclusionInputError::Setting {
                setting: "keep_fraction",
                value: self.keep_fraction,
                requirement: "in [0, 1]",
            });
        }
        Ok(())
    }
}

/// How the resection of one stuck image ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StuckResectionEnd {
    /// The RANSAC pose has more observations within the keep test than the
    /// pose the image had, at least `keep_fraction` of them, and replaced it.
    Kept,
    /// The RANSAC found a pose, but it has no more observations within the
    /// keep test than the pose the image had, which it keeps.
    NotBetter,
    /// The RANSAC found a pose with more observations within the keep test
    /// than the pose the image had, but under `keep_fraction` of them: the
    /// image would still be stuck at it, so it keeps its pose.
    StillStuck,
    /// The RANSAC was run and found no consensus of the floor's size.
    NoConsensus,
    /// Not attempted: the image has fewer correspondences than the floor,
    /// `max(min_consensus, 6)`.
    TooFewCorrespondences,
    /// Not attempted: there is no capture σ (`MedianNoise::sigma_px` is
    /// `None`) to judge a pose at.
    NoCaptureSigma,
    /// Not attempted: the call was cancelled before the image's turn.
    Cancelled,
}

/// What [`resect_stuck_images`] did with one stuck image.
#[derive(Clone, Debug, PartialEq)]
pub struct StuckResection {
    /// The image's index.
    pub image: usize,
    /// How its resection ended.
    pub end: StuckResectionEnd,
    /// The correspondences the RANSAC reads: the image's observations of
    /// finite points that the call reads, with a finite point row and pixel.
    pub correspondences: usize,
    /// The observations the keep test counts over: every observation of the
    /// image the call reads, of finite points and of points at infinity.
    pub observations: usize,
    /// Of `observations`, those within `inlier_sigmas · σ` at the pose the
    /// image had. `None` where nothing was judged (`NoCaptureSigma`,
    /// `Cancelled`).
    pub inliers_before: Option<usize>,
    /// Of `observations`, those within `inlier_sigmas · σ` at the RANSAC's
    /// pose. `None` where there is no such pose.
    pub inliers_after: Option<usize>,
}

impl StuckResection {
    /// Whether the RANSAC was run for the image.
    pub fn attempted(&self) -> bool {
        matches!(
            self.end,
            StuckResectionEnd::Kept
                | StuckResectionEnd::NotBetter
                | StuckResectionEnd::StillStuck
                | StuckResectionEnd::NoConsensus
        )
    }

    /// Whether the new pose replaced the image's.
    pub fn kept(&self) -> bool {
        self.end == StuckResectionEnd::Kept
    }

    /// `inliers_before` as a share of `observations`; `NaN` where it is
    /// `None` or there is no observation.
    pub fn share_before(&self) -> f64 {
        self.share(self.inliers_before)
    }

    /// `inliers_after` as a share of `observations`; `NaN` where it is
    /// `None` or there is no observation.
    pub fn share_after(&self) -> f64 {
        self.share(self.inliers_after)
    }

    fn share(&self, inliers: Option<usize>) -> f64 {
        match inliers {
            Some(n) if self.observations > 0 => n as f64 / self.observations as f64,
            _ => f64::NAN,
        }
    }
}

/// Resects each image `inclusion.images` classes stuck from scratch, and
/// keeps the new pose where it fits more of the image's observations, and
/// enough of them that the image would no longer be stuck.
///
/// **What it reads.** Of a stuck image's observations, it reads every one the
/// caller has not excluded whose point is included: an observation set aside
/// as a [`ObservationInclusion::Mismatch`] is read, since an image whose
/// observations are all set aside is stuck by its data and has nothing else to
/// be resected from, and the RANSAC leaves out what is not consistent with its
/// pose. An observation or a point the caller excluded is never read, nor a
/// point set aside as [`PointInclusion::Inconsistent`]: fewer than
/// `min_track` of its observations agreed with its position, so the position
/// is not one to place a camera by. The RANSAC ([`resect_pose`], with no
/// initial pose, so that it starts from nothing rather than from the pose that
/// is stuck) reads the observations of finite points whose point row and pixel
/// are finite, the correspondences; an observation of a point at infinity
/// constrains only the rotation, which the P3P estimator cannot take, so it is
/// not a correspondence, but it is counted by the keep test.
///
/// **The intrinsics.** Each image is read through its camera,
/// `cameras.cameras[cameras.image_camera[i]]`, with its entry of
/// `cameras.image_adjustments` applied (focal, principal point, radial
/// correction and rolling-shutter rates on its camera's entry of
/// `cameras.rolling_shutter_scanlines`), as the solve reads it. The RANSAC's
/// bearings come from that camera's `pixel_to_ray` and the refinement and the
/// keep test from its `ray_to_pixel`, so a rolling shutter is applied in
/// both; the rates are held, not estimated.
///
/// **The keep test.** The new pose replaces the image's only where strictly
/// more of the image's observations read are within
/// `options.inlier_sigmas · σ`, at the capture's σ `noise.sigma_px`, at the
/// new pose than at the old, and where at least `options.keep_fraction` of
/// them are within it at the new pose; a pose that fits more but under that
/// share is reported [`StuckResectionEnd::StillStuck`]. A pose at which the
/// image would still be stuck is one fitted to observations the camera
/// cannot place as well as one fitted to the right ones, and keeping it moves
/// a sound image as readily as it frees a displaced one. Both counts are
/// made by the same rule, the
/// residual of each observation at that pose through the image's intrinsics,
/// with a point behind the camera or outside the lens's domain outside the
/// test; neither reads the solve's residual norms, which exist only at the
/// old pose. The capture's σ is read rather than the image's own, which a
/// misplaced image raises with its residuals and which would flatter the old
/// pose. The resection's own inlier fraction, within a fixed 3 px, is not
/// read.
///
/// **The floor.** An image with fewer correspondences than
/// `max(options.resect.min_consensus, 6)` is not attempted and is reported
/// [`StuckResectionEnd::TooFewCorrespondences`]: the RANSAC could not return a
/// consensus of the floor's size from it. The image classes'
/// `min_observations`, 6 by default, is under the default floor of 12, so a
/// stuck image with 6 to 11 correspondences is reported this way rather than
/// passed over. With no capture σ nothing is attempted, and every stuck image
/// is reported [`StuckResectionEnd::NoCaptureSigma`].
///
/// **The record.** `inclusion` is read, not written: an image whose pose is
/// kept stays stuck until the next [`classify_images`](super::classify_images)
/// after a solve, which classes it at the residuals of the pose it then has,
/// with the stuck margin. Classing it fitting here would let the mismatch test
/// that follows judge its observations at residuals the last solve measured
/// at the old pose, and set them all aside. Its set-aside observations are
/// re-admitted by the mismatch test once the residuals of a solve fit them.
///
/// **Order and threads.** The images run in parallel, each independent of the
/// others: its RANSAC is seeded from `(options.resect.seed, image)`, so the
/// result does not depend on the thread count or the order. The report has one
/// entry per stuck image, in image order. Only `quats` and `trans` of the kept
/// images change.
///
/// `progress` carries one phase, "Resect stuck images", with a count of the
/// images done. A cancel is read before each image: an image whose resection
/// had begun finishes and is written as above, and every image not begun
/// keeps its pose and is reported [`StuckResectionEnd::Cancelled`].
///
/// # Errors
///
/// [`InclusionInputError`], before anything is computed, for an array not as
/// long as what it is parallel to (`quats`, `trans` and
/// `noise.image_sigma_px` to `inclusion.images`, `points` and
/// `point_at_infinity` to `inclusion.points`, `uv`, `obs_pt` and
/// `inclusion.observations` to `obs_img`), an index out of range, a noise
/// level that is not positive and finite, an `inlier_sigmas` that is not
/// positive, a `keep_fraction` outside `[0, 1]`, and
/// [`InclusionInputError::Cameras`] for cameras the solve would refuse.
/// Nothing is written on an error.
#[allow(clippy::too_many_arguments)]
pub fn resect_stuck_images(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    noise: &MedianNoise,
    options: &StuckResectionOptions,
    progress: &Progress<'_>,
) -> Result<Vec<StuckResection>, InclusionInputError> {
    resect_stuck_images_except(
        cameras,
        quats,
        trans,
        points,
        point_at_infinity,
        uv,
        obs_img,
        obs_pt,
        inclusion,
        noise,
        options,
        None,
        progress,
    )
}

/// [`resect_stuck_images`], passing over each stuck image `skip` flags: it
/// is neither resected nor reported. `skip` is as long as `inclusion.images`;
/// the passes give it the images a kept pose did not free.
#[allow(clippy::too_many_arguments)]
pub(super) fn resect_stuck_images_except(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    noise: &MedianNoise,
    options: &StuckResectionOptions,
    skip: Option<&[bool]>,
    progress: &Progress<'_>,
) -> Result<Vec<StuckResection>, InclusionInputError> {
    let (n_img, n_pt) = (inclusion.images.len(), inclusion.points.len());
    check_len("quats", quats.len(), "inclusion.images", n_img)?;
    check_len("trans", trans.len(), "inclusion.images", n_img)?;
    check_len("points", points.len(), "inclusion.points", n_pt)?;
    check_mask(
        "point_at_infinity",
        point_at_infinity,
        "inclusion.points",
        n_pt,
    )?;
    check_len("uv", uv.len(), "obs_img", obs_img.len())?;
    check_indexes(obs_img, obs_pt, inclusion)?;
    check_noise(noise, n_img)?;
    options.check()?;
    cameras
        .check(n_img, false)
        .map_err(InclusionInputError::Cameras)?;

    // Each stuck image's observations that the call reads, in observation
    // order: not excluded by the caller, of an included point.
    let mut slot = vec![usize::MAX; n_img];
    let mut stuck: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, class) in inclusion.images.iter().enumerate() {
        if *class == ImageClass::Stuck && !flag(skip, i) {
            slot[i] = stuck.len();
            stuck.push((i, Vec::new()));
        }
    }
    if stuck.is_empty() {
        return Ok(Vec::new());
    }
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        let s = slot[i as usize];
        if s != usize::MAX
            && inclusion.observations[o] != ObservationInclusion::Excluded
            && inclusion.points[p as usize] == PointInclusion::Included
        {
            stuck[s].1.push(o);
        }
    }

    let Some(sigma) = noise.sigma_px else {
        return Ok(stuck
            .iter()
            .map(|(image, rows)| StuckResection {
                image: *image,
                end: StuckResectionEnd::NoCaptureSigma,
                correspondences: 0,
                observations: rows.len(),
                inliers_before: None,
                inliers_after: None,
            })
            .collect());
    };
    let bound = options.inlier_sigmas * sigma;
    let floor = options.resect.min_consensus.max(ESTIMATOR_MIN_INLIERS);

    let phase = progress.phase("Resect stuck images");
    let total = stuck.len() as u64;
    let done = AtomicUsize::new(0);
    let quats_in: &[UnitQuaternion<f64>] = quats;
    let trans_in: &[Vector3<f64>] = trans;
    let results: Vec<(StuckResection, Option<Pose>)> = stuck
        .par_iter()
        .map(|(image, rows)| {
            let image = *image;
            let out = if phase.is_cancelled() {
                (
                    StuckResection {
                        image,
                        end: StuckResectionEnd::Cancelled,
                        correspondences: 0,
                        observations: rows.len(),
                        inliers_before: None,
                        inliers_after: None,
                    },
                    None,
                )
            } else {
                resect_one_stuck(
                    cameras,
                    image,
                    rows,
                    (&quats_in[image], &trans_in[image]),
                    points,
                    point_at_infinity,
                    uv,
                    obs_pt,
                    bound,
                    floor,
                    options.keep_fraction,
                    &options.resect,
                )
            };
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            phase.count(d as u64, Some(total), "image");
            out
        })
        .collect();
    drop(phase);

    let mut report = Vec::with_capacity(results.len());
    for (entry, pose) in results {
        if let Some((r, t)) = pose {
            quats[entry.image] = r;
            trans[entry.image] = t;
        }
        report.push(entry);
    }
    Ok(report)
}

/// One stuck image's resection and keep test, over its observation `rows`,
/// from its current pose `(r, t)`: kept where it has more of `rows` within
/// `bound` than the old pose and at least `keep_fraction` of them. The pose
/// is returned only where it is kept.
#[allow(clippy::too_many_arguments)]
fn resect_one_stuck(
    cameras: &BaCameras<'_>,
    image: usize,
    rows: &[usize],
    (r, t): (&UnitQuaternion<f64>, &Vector3<f64>),
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_pt: &[u32],
    bound: f64,
    floor: usize,
    keep_fraction: f64,
    resect: &ResectPoseOptions,
) -> (StuckResection, Option<Pose>) {
    let camera = cameras.image_intrinsics(image);
    let rows_of = RowsOf {
        camera: &camera,
        points,
        point_at_infinity,
        uv,
        obs_pt,
    };
    let before = rows_of.within(rows, (r, t), bound);
    let (correspondences, pose) = rows_of.ransac_pose(image, rows, floor, resect);
    let mut entry = StuckResection {
        image,
        end: StuckResectionEnd::TooFewCorrespondences,
        correspondences,
        observations: rows.len(),
        inliers_before: Some(before),
        inliers_after: None,
    };
    let Some(pose) = pose else {
        if correspondences >= floor {
            entry.end = StuckResectionEnd::NoConsensus;
        }
        return (entry, None);
    };
    let after = rows_of.within(rows, (&pose.0, &pose.1), bound);
    entry.inliers_after = Some(after);
    if after <= before {
        entry.end = StuckResectionEnd::NotBetter;
        (entry, None)
    } else if (after as f64) < keep_fraction * rows.len() as f64 {
        entry.end = StuckResectionEnd::StillStuck;
        (entry, None)
    } else {
        entry.end = StuckResectionEnd::Kept;
        (entry, Some(pose))
    }
}

/// One image's intrinsics with the point and observation arrays its rows
/// index: what the resection of a stuck image and the fit of a set-aside pose
/// both read an image's observations through.
struct RowsOf<'a> {
    camera: &'a CameraIntrinsics,
    points: &'a [[f64; 3]],
    point_at_infinity: Option<&'a [bool]>,
    uv: &'a [[f64; 2]],
    obs_pt: &'a [u32],
}

impl RowsOf<'_> {
    /// The observations of `rows` whose residual at the pose `(r, t)`, through
    /// the image's intrinsics, is at most `bound` px; a point behind the camera
    /// or outside the lens's domain is not within.
    fn within(
        &self,
        rows: &[usize],
        (r, t): (&UnitQuaternion<f64>, &Vector3<f64>),
        bound: f64,
    ) -> usize {
        rows.iter()
            .filter(|&&o| {
                let p = self.obs_pt[o] as usize;
                pose_residual_norm(
                    self.camera,
                    r,
                    t,
                    &self.points[p],
                    flag(self.point_at_infinity, p),
                    &self.uv[o],
                )
                .is_some_and(|rn| rn <= bound)
            })
            .count()
    }

    /// The RANSAC pose ([`resect_pose`], with no initial pose) from the
    /// correspondences among `rows`, the observations of finite points whose
    /// point row and pixel are finite, seeded from `(resect.seed, image)`: the
    /// count of correspondences, and the pose, `None` where there are fewer
    /// than `floor` correspondences or the RANSAC found no consensus.
    fn ransac_pose(
        &self,
        image: usize,
        rows: &[usize],
        floor: usize,
        resect: &ResectPoseOptions,
    ) -> (usize, Option<Pose>) {
        let finite = |o: usize| {
            let p = self.obs_pt[o] as usize;
            self.points[p].iter().all(|c| c.is_finite()) && self.uv[o].iter().all(|c| c.is_finite())
        };
        let correspondences = gather_rows(
            rows.iter().copied().filter(|&o| finite(o)),
            self.obs_pt,
            self.uv,
            self.points,
            |p| flag(self.point_at_infinity, p),
        );
        let count = correspondences.uv.len();
        if count < floor {
            return (count, None);
        }
        let options = ResectPoseOptions {
            // The image is in `obs_img`, a `u32`, since it has correspondences.
            seed: per_image_seed(resect.seed, image as u32),
            ..resect.clone()
        };
        // Every row is finite and `uv` and `points` are parallel, so none of
        // the refusals of `resect_pose` can arise.
        let pose = resect_pose(
            self.camera,
            &correspondences.uv,
            &correspondences.points,
            &[],
            &options,
        )
        .ok()
        .flatten()
        .map(|pose| (pose.rotation, pose.translation));
        (count, pose)
    }
}

/// What [`bundle_adjust_in_passes`](super::bundle_adjust_in_passes) found
/// when it fitted a pose to one image's set-aside observations
/// ([`AdjustmentPasses::set_aside_poses`](super::AdjustmentPasses::set_aside_poses)):
/// how many of them there are, how many agree on one pose, that pose, and how
/// far it is from the image's.
#[derive(Clone, Debug, PartialEq)]
pub struct SetAsidePoseReport {
    /// The image's index.
    pub image: usize,
    /// The image's observations set aside as mismatches whose point is
    /// included, of finite points and of points at infinity.
    pub set_aside: usize,
    /// Of `set_aside`, the observations of finite points with a finite point
    /// row and pixel: what the RANSAC reads.
    pub correspondences: usize,
    /// The image's included observations whose point is included.
    pub included: usize,
    /// The RANSAC pose from the `correspondences`, world to camera. `None`
    /// where there are fewer than the floor,
    /// `max(resection.resect.min_consensus, 6)`, or the RANSAC found no
    /// consensus of the floor's size.
    pub pose: Option<(UnitQuaternion<f64>, Vector3<f64>)>,
    /// Of `set_aside`, those within `classes.inlier_sigmas · σ` at `pose`;
    /// `None` where there is no pose.
    pub agreeing: Option<usize>,
    /// Of `included`, those within the same bound at `pose`; `None` where
    /// there is no pose.
    pub included_agreeing: Option<usize>,
    /// The angle of the rotation from the image's pose to `pose`, degrees;
    /// `None` where there is no pose.
    pub rotation_deg: Option<f64>,
    /// The distance from the image's camera centre to `pose`'s, over the
    /// median distance from the image's centre to the finite points of its
    /// set-aside and included observations; `None` where there is no pose or
    /// no such point.
    pub centre_shift_depths: Option<f64>,
    /// Whether the set-aside observations agree on another pose: `pose` has
    /// at least the floor's count of `agreeing`, at least
    /// `classes.stuck_fraction` of `set_aside` agree with it, and under
    /// `classes.stuck_fraction` of `included` do, so that each set of
    /// observations would class the image stuck at the pose the other fits.
    pub other_pose: bool,
}

/// For each image `inclusion` classes fitting that has an observation set
/// aside as a [`ObservationInclusion::Mismatch`] of an included point, the
/// pose its set-aside observations agree on: a RANSAC pose from them alone,
/// as [`resect_stuck_images`] finds one for a stuck image, and how many of
/// the set-aside and of the included observations are within
/// `classes.inlier_sigmas · sigma_px` at it. Reads the state, moves nothing.
/// One entry per such image, in image order; the images run in parallel,
/// each seeded from `(resect.seed, image)`, so the result does not depend on
/// the thread count.
///
/// The arrays are those the passes checked. `progress` carries one phase,
/// "set-aside poses", with a count of the images, opened only where there is
/// an image to list; a cancel is read before each image, and an image not
/// begun is left out.
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_set_aside_poses(
    cameras: &BaCameras<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    sigma_px: f64,
    classes: &ImageClassOptions,
    resect: &ResectPoseOptions,
    progress: &Progress<'_>,
) -> Vec<SetAsidePoseReport> {
    let n_img = inclusion.images.len();
    // Per image, its set-aside and its included observations of included
    // points, in observation order.
    let mut rows: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); n_img];
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        let i = i as usize;
        if inclusion.images[i] != ImageClass::Fitting
            || inclusion.points[p as usize] != PointInclusion::Included
        {
            continue;
        }
        match inclusion.observations[o] {
            ObservationInclusion::Mismatch => rows[i].0.push(o),
            ObservationInclusion::Included => rows[i].1.push(o),
            ObservationInclusion::Excluded => {}
        }
    }
    let images: Vec<usize> = (0..n_img).filter(|&i| !rows[i].0.is_empty()).collect();
    if images.is_empty() {
        return Vec::new();
    }
    let bound = classes.inlier_sigmas * sigma_px;
    let floor = resect.min_consensus.max(ESTIMATOR_MIN_INLIERS);
    let phase = progress.phase("set-aside poses");
    let total = images.len() as u64;
    let done = AtomicUsize::new(0);
    let reports: Vec<Option<SetAsidePoseReport>> = images
        .par_iter()
        .map(|&image| {
            if phase.is_cancelled() {
                return None;
            }
            let (set_aside, included) = &rows[image];
            let camera = cameras.image_intrinsics(image);
            let rows_of = RowsOf {
                camera: &camera,
                points,
                point_at_infinity,
                uv,
                obs_pt,
            };
            let (correspondences, pose) = rows_of.ransac_pose(image, set_aside, floor, resect);
            let mut report = SetAsidePoseReport {
                image,
                set_aside: set_aside.len(),
                correspondences,
                included: included.len(),
                pose,
                agreeing: None,
                included_agreeing: None,
                rotation_deg: None,
                centre_shift_depths: None,
                other_pose: false,
            };
            if let Some((r, t)) = &pose {
                let agreeing = rows_of.within(set_aside, (r, t), bound);
                let included_agreeing = rows_of.within(included, (r, t), bound);
                let (r0, t0) = (&quats[image], &trans[image]);
                let centre = camera_centre(r0, t0);
                let mut depths: Vec<f64> = set_aside
                    .iter()
                    .chain(included)
                    .map(|&o| obs_pt[o] as usize)
                    .filter(|&p| !flag(point_at_infinity, p))
                    .map(|p| (Vector3::from(points[p]) - centre).norm())
                    .filter(|d| d.is_finite())
                    .collect();
                let depth = (!depths.is_empty()).then(|| median_in_place(&mut depths));
                let shift = (camera_centre(r, t) - centre).norm();
                report.rotation_deg = Some((r * r0.inverse()).angle().to_degrees());
                report.centre_shift_depths = depth.filter(|&d| d > 0.0).map(|d| shift / d);
                report.other_pose = agreeing >= floor
                    && agreeing as f64 >= classes.stuck_fraction * set_aside.len() as f64
                    && (included_agreeing as f64) < classes.stuck_fraction * included.len() as f64;
                report.agreeing = Some(agreeing);
                report.included_agreeing = Some(included_agreeing);
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            phase.count(d as u64, Some(total), "image");
            Some(report)
        })
        .collect();
    reports.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests;
