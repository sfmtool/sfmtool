// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reconstruction growth ([`grow_reconstruction`]) and the steps it is built
//! from ([`count_observations_of_finite_points`],
//! [`gather_image_correspondences`], [`pose_inlier_fraction`],
//! [`triangulate_unplaced_points`], [`bundle_adjust_point_subset`], and
//! [`bundle_adjust_point_subset_at_focals`], which runs the last of them from
//! the same poses at several focal lengths), and the registration between two
//! adjustments built from them
//! ([`resect_images_most_correspondences_first`]), which a
//! caller writing its own growth loop calls directly. See
//! `specs/core/geometry/reconstruction-growth.md` for how they fit together,
//! `specs/core/geometry/grow-reconstruction.md` for [`grow_reconstruction`],
//! `specs/core/geometry/growth-steps.md` for the steps and
//! `specs/core/geometry/point-subset-adjustment.md` for the adjustment step
//! and `specs/core/geometry/most-correspondences-first-resection.md` for the
//! registration;
//! the standalone batch resection primitive lives in
//! [`super::batch_resection`].
//!
//! [`grow_reconstruction`] registers the un-posed images of a cluster-track
//! set against a seeded reconstruction: repeatedly pose the un-posed image
//! with the most observations of valid points (RANSAC P3P polished by trimmed
//! pose-only refinement, with covisible-neighbour inits as the fallback),
//! triangulate clusters as they gain posed views, and interleave bounded
//! bundle adjustments in passes — until no further image clears its acceptance
//! gate. Per-adjustment cost is bounded by construction: the frontier window
//! (`ba_window`) refines only the most-recently-posed cameras, periodic
//! anchor adjustments (`anchor_every`) refine a covisibility-spread subset of
//! all posed cameras to pull back drift, and `ba_cluster_cap` restricts the
//! adjustments to the best clusters by span. After every adjustment, points
//! for clusters outside the adjustment's observation set are re-triangulated
//! from the full observation set at the updated poses (the adjustment wipes
//! what it was not given; without the refill the next-best-view count stalls
//! at the adjustment-set boundary). A finishing adjustment releases the focal
//! on a covisibility-spread subset, followed by a re-triangulation at the
//! released focal.
//!
//! Images whose resection falls below `accept_gate ×` the median
//! accepted-so-far inlier fraction are deferred rather than rejected; one
//! adjustment + refill re-arms them, and if growth still stalls the strongest
//! deferred candidate is force-accepted without building points from it,
//! verified through one adjustment, and kept only if its inliers rose into
//! the accepted band (its P3P consensus clusters promoted whole into the
//! adjustment set, its non-consensus observations quarantined). A rejected
//! force-accept restores the prior poses, structure, and adjustment set.
//! Every growth adjustment's guard spares the nearest half of each image's
//! observations, so that an image posed far off can be moved.
//!
//! Everything runs in the canonical camera frame (the camera looks along
//! `−Z`); observations are full-pixel positions and poses are world-to-camera
//! `x_cam = R·X + t`. Degenerate inputs (no seed poses, no triangulable
//! clusters, every image below `min_obs`) return the input state with empty
//! growth, not an error.

use std::collections::BTreeSet;

use nalgebra::{Point3, Quaternion, UnitQuaternion, Vector3};

use crate::features::cluster_match::covisibility::ClusterCovisibility;
use crate::geometry::absolute_pose::{estimate_absolute_pose, AbsolutePoseOptions};
use crate::geometry::bundle_adjust::{
    focal_is_releasable, AdjustmentPassesOptions, CameraRelease, FreePointPolicy,
};
use crate::geometry::pose_refine::refine_absolute_pose;
use crate::geometry::pose_residual::pose_residual_norm;
use crate::geometry::resect_pose::{PoseResection, ResectPoseOptions};
use crate::numeric::{median, quantile_in_place, splitmix64};
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::point_subset::{PointOrder, PointSubsetOptions};
use crate::CameraIntrinsics;

mod most_correspondences_first;
mod point_subset_adjustment;
mod point_subset_adjustment_at_focals;
mod steps;

pub use most_correspondences_first::{
    resect_images_most_correspondences_first, MostCorrespondencesFirstOptions,
    MostCorrespondencesFirstResection,
};

pub use point_subset_adjustment::{
    bundle_adjust_point_subset, PointSubsetAdjustment, PointSubsetAdjustmentError,
    PointSubsetAdjustmentOptions, PointSubsetPasses,
};

pub use point_subset_adjustment_at_focals::{
    bundle_adjust_point_subset_at_focals, PointSubsetAdjustmentAtFocal,
    PointSubsetAdjustmentAtFocalsError, MAX_ADJUSTED_POINTS, MAX_ADJUSTED_POINTS_ACROSS_CAMERAS,
};

use most_correspondences_first::{init_poses, resect_checked_most_correspondences_first};
#[cfg(test)]
use steps::usable_for_resection;
use steps::{count_finite_point_observations, fill_unplaced_points};
pub use steps::{
    count_observations_of_finite_points, gather_image_correspondences, pose_inlier_fraction,
    triangulate_unplaced_points, GrowthStepError, ImageCorrespondences, MAX_COUNTED_IMAGES,
};
pub(crate) use steps::{gather_rows, inlier_fraction_within};

// ── Tuning (see the spec) ────────────────────────────────────────────────────

/// The passes each growth adjustment runs at most; the finishing adjustment
/// runs the passes' default.
const GROW_MAX_PASSES: usize = 3;
/// The share of each posed image's own observations, its nearest at the poses
/// the growth adjustment starts from, that the adjustment's guard spares
/// ([`nearest_observations`]).
const GROW_SPARED_FRACTION: f64 = 0.5;
/// The set-aside floor of each growth adjustment
/// ([`AdjustmentPassesOptions::set_aside_floor_fraction`]): 8 px on an image
/// 480 px across.
const GROW_SET_ASIDE_FLOOR_FRACTION: f64 = 1.0 / 60.0;
/// Pixel inlier bound for the P3P RANSAC, converted to an angular threshold
/// via the camera's mean focal length.
const P3P_MAX_ERROR_PX: f64 = 4.0;
/// A growth P3P consensus below this falls through to the neighbour-init
/// fallback; the default `min_consensus` of [`ResectPoseOptions`].
pub(crate) const P3P_MIN_CONSENSUS_GROW: usize = 12;
/// Trim rounds for the pose-only refinement polish.
const REFINE_TRIM_ROUNDS: usize = 5;
/// Fraction of observations retained per trim round.
const REFINE_KEEP_FRACTION: f64 = 0.6;
/// Final-inlier pixel threshold: scores resections and the growth gates.
const INLIER_PX: f64 = 3.0;
/// The neighbour-init fallback stops at the first init clearing this
/// all-observation inlier fraction.
const FALLBACK_EARLY_INLIER: f64 = 0.4;
/// Covisible-neighbour inits tried by the growth fallback, and the default
/// `max_init_poses` of [`MostCorrespondencesFirstOptions`].
const GROW_FALLBACK_INITS: usize = 3;
/// A force-accepted image with a P3P consensus is kept when at least this
/// fraction of its consensus observations survive the verification
/// adjustment (the registration claim is those observations, not the junk).
const CONSENSUS_SURVIVAL: f64 = 0.5;
/// Camera cap for the periodic anchor adjustments' covisibility-spread
/// subset.
const ANCHOR_CAP: usize = 150;
/// Camera cap for the finishing (focal-release) adjustment's
/// covisibility-spread subset.
const FINISH_CAP: usize = 120;

/// Options for [`grow_reconstruction`].
#[derive(Clone, Debug)]
pub struct GrowOptions {
    /// Number of most-recently-posed cameras each growth adjustment refines
    /// (registration order, force-rejected images removed). 0 refines every
    /// posed camera.
    pub ba_window: usize,
    /// Every `anchor_every`-th growth adjustment refines a
    /// covisibility-spread subset of all posed cameras (capped
    /// `ANCHOR_CAP`) instead of the frontier. 0 never anchors.
    pub anchor_every: usize,
    /// Restrict the adjustments to the best-`cap` clusters by span
    /// (resection, triangulation, and the next-best-view count always see
    /// every cluster). 0 admits all.
    pub ba_cluster_cap: usize,
    /// An image needs at least this many observations of valid points to be
    /// a growth candidate; at least 1.
    pub min_obs: usize,
    /// Defer an image whose inlier fraction falls below `accept_gate ×` the
    /// median accepted-so-far fraction; finite and not negative.
    pub accept_gate: f64,
    /// Seed for the P3P RANSAC; same inputs + seed give identical output.
    pub seed: u64,
    /// Whether the adjustments' free points cross between a position and a
    /// direction. The default, [`FreePointPolicy::CROSS`], lets each adjustment
    /// store a point whose rays give no depth as a direction (and one it
    /// stored so as a position again, when later rays give it one);
    /// [`FreePointPolicy::NO_CROSS`] keeps every triangulated point a position.
    pub free_points: FreePointPolicy,
}

impl Default for GrowOptions {
    fn default() -> Self {
        Self {
            ba_window: 0,
            anchor_every: 0,
            ba_cluster_cap: 0,
            min_obs: 8,
            accept_gate: 0.35,
            seed: 0,
            free_points: FreePointPolicy::default(),
        }
    }
}

/// Result of [`grow_reconstruction`]. Arrays cover every image / cluster the
/// inputs reference; un-posed images carry the identity pose (see `posed`).
#[derive(Clone, Debug)]
pub struct ReconstructionGrowth {
    /// World-to-camera rotations (WXYZ), one per image.
    pub quaternions_wxyz: Vec<[f64; 4]>,
    /// World-to-camera translations, one per image.
    pub translations: Vec<[f64; 3]>,
    /// Which images are posed (seed and accepted growth).
    pub posed: Vec<bool>,
    /// World points indexed by cluster id (`NaN` where never triangulated): a
    /// position, or a unit world-frame direction where `point_at_infinity`
    /// says so.
    pub points: Vec<[f64; 3]>,
    /// Per cluster, whether its `points` row is a direction: a point an
    /// adjustment's storage decision found no depth in. All `false` under
    /// [`FreePointPolicy::NO_CROSS`].
    pub point_at_infinity: Vec<bool>,
    /// The shared focal after the finishing release (the input focal when
    /// growth was empty or the model is not SIMPLE_PINHOLE).
    pub focal: f64,
    /// Per-observation residual norm at the final state; `+∞` where invalid
    /// (un-posed image, absent point, or failed projection).
    pub residual_norms: Vec<f64>,
}

// ── Small helpers ────────────────────────────────────────────────────────────

/// Per-image RANSAC seed: a pure function of `(seed, image index)`, so the
/// batch resection is order-free and parallel-deterministic.
pub(crate) fn per_image_seed(seed: u64, image: u32) -> u64 {
    let mut s = seed ^ (image as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
    splitmix64(&mut s)
}

/// The P3P RANSAC's angular inlier threshold from the pixel bound.
fn angular_threshold(cam: &CameraIntrinsics) -> f64 {
    let (fx, fy) = cam.focal_lengths();
    (P3P_MAX_ERROR_PX / (0.5 * (fx + fy))).atan()
}

/// One image's gathered 2D-3D candidates: observation row indexes, observed
/// pixels, world points, and unit bearings.
type Gathered = (Vec<usize>, Vec<[f64; 2]>, Vec<[f64; 3]>, Vec<Vector3<f64>>);

/// Resect one image against known structure: the ladder behind
/// [`resect_pose`](crate::geometry::resect_pose::resect_pose),
/// which documents it, taking the observations' bearings from the caller
/// (growth converts every observation once) and validating nothing.
pub(crate) fn resect_one(
    cam: &CameraIntrinsics,
    uv: &[[f64; 2]],
    world: &[[f64; 3]],
    bearings: &[Vector3<f64>],
    init_poses: &[(UnitQuaternion<f64>, Vector3<f64>)],
    options: &ResectPoseOptions,
) -> Option<PoseResection> {
    if uv.len() >= 3 {
        let opts = AbsolutePoseOptions {
            max_angular_error: angular_threshold(cam),
            seed: options.seed,
            ..Default::default()
        };
        let points: Vec<Point3<f64>> = world
            .iter()
            .map(|x| Point3::new(x[0], x[1], x[2]))
            .collect();
        if let Some(est) = estimate_absolute_pose(bearings, &points, &opts) {
            let rows: Vec<usize> = (0..uv.len()).filter(|&k| est.inliers[k]).collect();
            if rows.len() >= options.min_consensus {
                // Polish on the consensus subset only (mostly inliers), then
                // score against ALL supplied observations so the gate stays
                // coherent with the fallback path and the median-based bar.
                let refined = if options.refine_on_consensus {
                    let uv_c: Vec<[f64; 2]> = rows.iter().map(|&k| uv[k]).collect();
                    let world_c: Vec<[f64; 3]> = rows.iter().map(|&k| world[k]).collect();
                    refine_absolute_pose(
                        cam,
                        &uv_c,
                        &world_c,
                        &est.rotation,
                        &est.translation,
                        REFINE_TRIM_ROUNDS,
                        REFINE_KEEP_FRACTION,
                        INLIER_PX,
                    )
                } else {
                    refine_absolute_pose(
                        cam,
                        uv,
                        world,
                        &est.rotation,
                        &est.translation,
                        REFINE_TRIM_ROUNDS,
                        REFINE_KEEP_FRACTION,
                        INLIER_PX,
                    )
                };
                let inl = inlier_fraction_within(
                    cam,
                    &refined.rotation,
                    &refined.translation,
                    uv,
                    world,
                    INLIER_PX,
                );
                return Some(PoseResection {
                    rotation: refined.rotation,
                    translation: refined.translation,
                    inlier_fraction: inl,
                    consensus: Some(rows),
                });
            }
        }
    }

    let mut best: Option<PoseResection> = None;
    for (r0, t0) in init_poses {
        let refined = refine_absolute_pose(
            cam,
            uv,
            world,
            r0,
            t0,
            REFINE_TRIM_ROUNDS,
            REFINE_KEEP_FRACTION,
            INLIER_PX,
        );
        let inl = refined.inlier_fraction;
        if best.as_ref().is_none_or(|b| inl > b.inlier_fraction) {
            best = Some(PoseResection {
                rotation: refined.rotation,
                translation: refined.translation,
                inlier_fraction: inl,
                consensus: None,
            });
        }
        if inl > FALLBACK_EARLY_INLIER {
            break;
        }
    }
    best
}

/// The dense covisibility over the cluster runs, when the image count fits
/// the dense bound (`None` beyond it: neighbour ranking and the spread
/// subsets then degrade to registration-order fallbacks).
pub(crate) fn build_covisibility(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    n_img: usize,
    n_cl: usize,
) -> Option<ClusterCovisibility> {
    let mut starts = vec![0u32; n_cl + 1];
    for &c in cluster_indexes {
        starts[c as usize + 1] += 1;
    }
    for c in 0..n_cl {
        starts[c + 1] += starts[c];
    }
    ClusterCovisibility::from_clusters(&starts, image_indexes, None, n_img).ok()
}

/// Per-observation adjustment-set mask under `ba_cluster_cap`: the best-`cap`
/// clusters by span (distinct observing images, ties broken by ascending
/// cluster id). All-true when the cap is 0 or not binding.
fn ba_cluster_mask(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    n_cl: usize,
    cap: usize,
) -> Vec<bool> {
    let n_obs = cluster_indexes.len();
    if cap == 0 || cap >= n_cl {
        return vec![true; n_obs];
    }
    let mut span = vec![0u32; n_cl];
    let mut run_start = 0usize;
    let mut imgs: Vec<u32> = Vec::new();
    while run_start < n_obs {
        let cid = cluster_indexes[run_start];
        let mut run_end = run_start + 1;
        while run_end < n_obs && cluster_indexes[run_end] == cid {
            run_end += 1;
        }
        imgs.clear();
        imgs.extend_from_slice(&image_indexes[run_start..run_end]);
        imgs.sort_unstable();
        imgs.dedup();
        span[cid as usize] = imgs.len() as u32;
        run_start = run_end;
    }
    let mut order: Vec<u32> = (0..n_cl as u32).collect();
    order.sort_unstable_by(|&a, &b| span[b as usize].cmp(&span[a as usize]).then(a.cmp(&b)));
    let mut keep_cl = vec![false; n_cl];
    for &c in order.iter().take(cap) {
        keep_cl[c as usize] = true;
    }
    cluster_indexes
        .iter()
        .map(|&c| keep_cl[c as usize])
        .collect()
}

/// One image's gathered 2D-3D candidates: those of its observation `rows`
/// whose cluster is a finite point ([`gather_image_correspondences`] over the
/// image's rows), with the bearing of each.
fn gather_correspondences(
    rows: &[usize],
    cluster_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    bearings: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
) -> Gathered {
    let gathered = gather_rows(
        rows.iter().copied(),
        cluster_indexes,
        positions_xy,
        points,
        |c| is_dir[c],
    );
    let brs = gathered
        .observation_indexes
        .iter()
        .map(|&k| bearings[k])
        .collect();
    (
        gathered.observation_indexes,
        gathered.uv,
        gathered.points,
        brs,
    )
}

/// The next-best-view count of every image: for an un-posed image, how many of
/// its observations are of finite points
/// ([`count_observations_of_finite_points`] over the un-posed images); 0 for a
/// posed one.
fn next_best_view_counts(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    posed: &[bool],
    points: &[[f64; 3]],
    is_dir: &[bool],
) -> Vec<usize> {
    count_finite_point_observations(
        cluster_indexes,
        image_indexes,
        points,
        |c| is_dir[c],
        |i| !posed[i],
        posed.len(),
    )
}

/// The all-observation inlier fraction of one image under `(r, t)`: of its
/// observation `rows` whose cluster is a finite point, the fraction within
/// [`INLIER_PX`] ([`pose_inlier_fraction`] of the image's gathered
/// correspondences). The denominator is the one a resection of the image
/// would score against; 0 where there is none.
#[allow(clippy::too_many_arguments)]
fn image_inlier_fraction(
    cam: &CameraIntrinsics,
    r: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    rows: &[usize],
    cluster_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    points: &[[f64; 3]],
    is_dir: &[bool],
) -> f64 {
    let gathered = gather_rows(
        rows.iter().copied(),
        cluster_indexes,
        positions_xy,
        points,
        |c| is_dir[c],
    );
    inlier_fraction_within(cam, r, t, &gathered.uv, &gathered.points, INLIER_PX)
}

/// The growth state a force-accept's verification adjustment changes, saved
/// before it so that a rejected force-accept leaves nothing behind: the poses,
/// the structure and each cluster's representation, the adjustment-set mask,
/// and the adjustment cadence.
#[derive(Clone, Debug, PartialEq)]
struct Rollback {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    is_dir: Vec<bool>,
    ba_mask: Vec<bool>,
    since_ba: usize,
}

impl Rollback {
    /// Save the state.
    fn take(
        quats: &[UnitQuaternion<f64>],
        trans: &[Vector3<f64>],
        points: &[[f64; 3]],
        is_dir: &[bool],
        ba_mask: &[bool],
        since_ba: usize,
    ) -> Self {
        Rollback {
            quats: quats.to_vec(),
            trans: trans.to_vec(),
            points: points.to_vec(),
            is_dir: is_dir.to_vec(),
            ba_mask: ba_mask.to_vec(),
            since_ba,
        }
    }

    /// Put the saved state back.
    fn restore(
        self,
        quats: &mut Vec<UnitQuaternion<f64>>,
        trans: &mut Vec<Vector3<f64>>,
        points: &mut Vec<[f64; 3]>,
        is_dir: &mut Vec<bool>,
        ba_mask: &mut Vec<bool>,
        since_ba: &mut usize,
    ) {
        *quats = self.quats;
        *trans = self.trans;
        *points = self.points;
        *is_dir = self.is_dir;
        *ba_mask = self.ba_mask;
        *since_ba = self.since_ba;
    }
}

/// Pack the final state into the result struct, computing per-observation
/// residual norms from the FULL observation set at the final camera.
#[allow(clippy::too_many_arguments)]
fn build_result(
    cam_final: &CameraIntrinsics,
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    posed: &[bool],
    points: Vec<[f64; 3]>,
    is_dir: Vec<bool>,
    focal: f64,
) -> ReconstructionGrowth {
    let residual_norms: Vec<f64> = cluster_indexes
        .iter()
        .zip(image_indexes)
        .zip(positions_xy)
        .map(|((&cid, &img), uv)| {
            if !posed[img as usize] {
                return f64::INFINITY;
            }
            pose_residual_norm(
                cam_final,
                &quats[img as usize],
                &trans[img as usize],
                &points[cid as usize],
                is_dir[cid as usize],
                uv,
            )
            .unwrap_or(f64::INFINITY)
        })
        .collect();
    let quaternions_wxyz = quats
        .iter()
        .map(|q| {
            let q = q.into_inner();
            [q.w, q.i, q.j, q.k]
        })
        .collect();
    let translations = trans.iter().map(|t| [t.x, t.y, t.z]).collect();
    ReconstructionGrowth {
        quaternions_wxyz,
        translations,
        posed: posed.to_vec(),
        points,
        point_at_infinity: is_dir,
        focal,
        residual_norms,
    }
}

// ── grow_reconstruction ──────────────────────────────────────────────────────

/// Grow a seeded reconstruction to full registration by next-best-view
/// resection, incremental triangulation, and bounded adjustments in passes. See
/// `specs/core/geometry/grow-reconstruction.md` and the module docs for the
/// mechanism.
///
/// `cluster_indexes` must be nondecreasing (each distinct cluster is a
/// contiguous run); `image_indexes` and `positions_xy` are the image id and
/// full-pixel keypoint position per observation. `quaternions_wxyz` /
/// `translations` / `posed_indexes` are parallel seed-pose arrays. All images
/// share `camera`; growth runs at its focal, and the finishing adjustment
/// releases the focal for SIMPLE_PINHOLE.
///
/// Deterministic: same inputs and options give identical output.
///
/// `progress` reports a `Register images` phase holding the count of posed
/// images and a `Growth adjustment` phase per bundle adjustment, then a
/// `Finishing adjustment` phase; each adjustment reports its rounds and
/// iterations under its phase. It is also how the call is asked to stop,
/// which it is before each candidate and inside each adjustment.
///
/// # Errors
///
/// A [`GrowError`], before anything is computed, when `image_indexes` or
/// `positions_xy` is not as long as `cluster_indexes`, `quaternions_wxyz` or
/// `translations` is not as long as `posed_indexes`, `cluster_indexes`
/// decreases, `camera` carries a rolling shutter the projection cannot
/// apply, `options.accept_gate` is negative or not finite, or
/// `options.min_obs` is 0; [`GrowError::Cancelled`] when `progress` was
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub fn grow_reconstruction(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    quaternions_wxyz: &[[f64; 4]],
    translations: &[[f64; 3]],
    posed_indexes: &[u32],
    options: &GrowOptions,
    progress: &Progress<'_>,
) -> Result<ReconstructionGrowth, GrowError> {
    let n_obs = cluster_indexes.len();
    let n_seed = posed_indexes.len();
    for (array, len, reference, expected) in [
        (
            "image_indexes",
            image_indexes.len(),
            "cluster_indexes",
            n_obs,
        ),
        ("positions_xy", positions_xy.len(), "cluster_indexes", n_obs),
        (
            "quaternions_wxyz",
            quaternions_wxyz.len(),
            "posed_indexes",
            n_seed,
        ),
        ("translations", translations.len(), "posed_indexes", n_seed),
    ] {
        if len != expected {
            return Err(GrowError::Length {
                array,
                len,
                reference,
                expected,
            });
        }
    }
    if let Some(index) = cluster_indexes.windows(2).position(|w| w[0] > w[1]) {
        return Err(GrowError::ClusterIndexesDecrease { index: index + 1 });
    }
    camera.check_rolling_shutter().map_err(GrowError::Camera)?;
    if !(options.accept_gate.is_finite() && options.accept_gate >= 0.0) {
        return Err(GrowError::AcceptGate {
            value: options.accept_gate,
        });
    }
    if options.min_obs == 0 {
        return Err(GrowError::MinObs);
    }
    progress.check_cancel()?;

    let n_img = image_indexes
        .iter()
        .chain(posed_indexes)
        .map(|&i| i as usize + 1)
        .max()
        .unwrap_or(0);
    let n_cl = cluster_indexes.last().map(|&c| c as usize + 1).unwrap_or(0);
    let f0 = camera.focal_lengths().0;

    // Per-image observation rows, the covisibility, and the (fixed-focal)
    // observation bearings.
    let mut image_obs: Vec<Vec<usize>> = vec![Vec::new(); n_img];
    for (k, &i) in image_indexes.iter().enumerate() {
        image_obs[i as usize].push(k);
    }
    let covis = build_covisibility(cluster_indexes, image_indexes, n_img, n_cl);
    // A keypoint the lens maps no ray to has a `NaN` bearing, which the
    // resection never counts as an inlier.
    let bearings: Vec<Vector3<f64>> = positions_xy
        .iter()
        .map(|p| Vector3::from(camera.pixel_to_ray(p[0], p[1]).unwrap_or([f64::NAN; 3])))
        .collect();
    let inp = GrowInputs {
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        options,
        n_img,
        n_cl,
        image_obs,
        covis,
        bearings,
        equal_rank: PointOrder::Rank(vec![0.0; n_cl]),
    };

    let mut st = seed_state(&inp, quaternions_wxyz, translations, posed_indexes);

    // ── Growth loop ──────────────────────────────────────────────────────
    let ba_every = (n_img / 10).clamp(3, 8);
    let [grow_progress, finish_progress] = progress.split([0.9, 0.1]);

    if n_seed > 0 {
        let mut phase = grow_progress.phase("Register images");
        st.report_posed(&phase);
        loop {
            // Register images, the one with the most correspondences first,
            // until the next adjustment is due or no candidate clears the
            // floor; the deferred images are not candidates.
            let registered = st.resect_most_correspondences_first(&inp, ba_every, &phase)?;
            if registered.limit_reached {
                st.since_ba = 0;
                st.run_ba(&inp, &phase)?;
                continue;
            }
            // No candidate clears the floor. With no image left to resect
            // (every un-posed image, deferred or not, sees no finite point),
            // growth is over.
            let cnt_all = next_best_view_counts(
                cluster_indexes,
                image_indexes,
                &st.posed,
                &st.points,
                &st.is_dir,
            );
            if cnt_all.iter().all(|&c| c == 0) {
                break;
            }
            // Every eligible image is deferred or too weak. One adjustment +
            // refill pass may repair the frontier; afterwards the deferred
            // images get a second chance.
            if !st.blocked.is_empty() && st.ba_retry {
                st.ba_retry = false;
                st.blocked.clear();
                st.run_ba(&inp, &phase)?;
                st.since_ba = 0;
                continue;
            }
            // Verified force-accept: pose the strongest deferred candidate
            // WITHOUT building points from it, adjust, and keep it only if its
            // inliers rose into the accepted band.
            let Some(j) = force_accept_trial(&st, &cnt_all, options.min_obs) else {
                break;
            };
            force_accept(&inp, &mut st, j, &phase)?;
        }
        progress_note!(phase, "{} images registered", st.grown);
    }

    // ── Finishing: release the focal on a covisibility-spread subset ────
    if st.grown == 0 {
        // Degenerate inputs / empty growth: the input state passes through.
        return Ok(build_result(
            camera,
            cluster_indexes,
            image_indexes,
            positions_xy,
            &st.quats,
            &st.trans,
            &st.posed,
            st.points,
            st.is_dir,
            f0,
        ));
    }

    Ok(finish(&inp, st, &finish_progress)?)
}

/// Why [`grow_reconstruction`] returned no growth: input it refused, or a
/// cancellation.
#[derive(Debug, Clone, PartialEq)]
pub enum GrowError {
    /// An array's length differs from that of `reference`, the array it is
    /// parallel to.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// The array it is parallel to.
        reference: &'static str,
        /// That array's length.
        expected: usize,
    },
    /// `cluster_indexes[index]` is less than the entry before it, so the
    /// clusters are not contiguous runs.
    ClusterIndexesDecrease {
        /// The first entry that decreases.
        index: usize,
    },
    /// The camera carries a rolling shutter the projection cannot apply
    /// (`CameraIntrinsics::check_rolling_shutter`), with the reason.
    Camera(String),
    /// `accept_gate` is negative or not finite.
    AcceptGate {
        /// Its value.
        value: f64,
    },
    /// `min_obs` is 0: an image with no observation of a finite point has
    /// nothing to be resected against.
    MinObs,
    /// The caller cancelled the `Progress`.
    Cancelled,
}

impl From<Cancelled> for GrowError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl std::fmt::Display for GrowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length {
                array,
                len,
                reference,
                expected,
            } => write!(
                f,
                "{array} has {len} entries but {reference} has {expected}"
            ),
            Self::ClusterIndexesDecrease { index } => write!(
                f,
                "cluster_indexes must be nondecreasing, and cluster_indexes[{index}] is less \
                 than the entry before it"
            ),
            Self::Camera(reason) => write!(f, "camera: {reason}"),
            Self::AcceptGate { value } => write!(
                f,
                "accept_gate is {value}, and must be finite and not negative"
            ),
            Self::MinObs => write!(f, "min_obs is 0, and must be at least 1"),
            Self::Cancelled => write!(f, "the growth was cancelled"),
        }
    }
}

impl std::error::Error for GrowError {}

/// The inputs every growth stage reads, with what is derived from them once.
struct GrowInputs<'a> {
    camera: &'a CameraIntrinsics,
    cluster_indexes: &'a [u32],
    image_indexes: &'a [u32],
    positions_xy: &'a [[f64; 2]],
    options: &'a GrowOptions,
    n_img: usize,
    n_cl: usize,
    /// Per image, its observation rows.
    image_obs: Vec<Vec<usize>>,
    covis: Option<ClusterCovisibility>,
    /// Per observation, its bearing at the input focal, for the force-accept
    /// resections.
    bearings: Vec<Vector3<f64>>,
    /// Every cluster at the same rank: the order the adjustments' point
    /// subsets are taken in. They run with no cap, so the order decides
    /// nothing.
    equal_rank: PointOrder,
}

/// The state growth changes as it registers images.
struct GrowState {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    posed: Vec<bool>,
    /// Registration order: seed images ascending, then acceptance order.
    posed_order: Vec<usize>,
    points: Vec<[f64; 3]>,
    is_dir: Vec<bool>,
    /// Per observation, whether the adjustments see it.
    ba_mask: Vec<bool>,
    ba_calls: usize,
    since_ba: usize,
    accepted_inl: Vec<f64>,
    blocked: BTreeSet<usize>,
    force_tried: BTreeSet<usize>,
    ba_retry: bool,
    grown: usize,
}

impl GrowState {
    /// Report how many images are posed, as a count of `progress`.
    fn report_posed(&self, progress: &Progress<'_>) {
        progress.count(
            self.posed_order.len() as u64,
            Some(self.posed.len() as u64),
            "image",
        );
    }

    /// One growth adjustment over the current state, in a phase of
    /// `progress`.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] when `progress` was cancelled before the adjustment
    /// returned; the state is then the one the stopped adjustment reached.
    fn run_ba(&mut self, inp: &GrowInputs, progress: &Progress<'_>) -> Result<(), Cancelled> {
        // The adjustment reports its fraction inside the share of the range
        // that registering the next image covers.
        let n_posed = self.posed_order.len();
        let [_, share, _] = progress.split([
            n_posed as f32,
            1.0,
            inp.n_img.saturating_sub(n_posed + 1) as f32,
        ]);
        let phase = share.phase("Growth adjustment");
        let adjusted = run_grow_ba(
            inp.camera,
            inp.cluster_indexes,
            inp.image_indexes,
            inp.positions_xy,
            &mut self.quats,
            &mut self.trans,
            &mut self.points,
            &mut self.is_dir,
            &self.posed,
            &self.posed_order,
            &self.ba_mask,
            inp.covis.as_ref(),
            &inp.equal_rank,
            inp.options,
            &mut self.ba_calls,
            &phase,
        );
        drop(phase);
        adjusted
    }

    /// Resect images until the next adjustment is due, `ba_every`
    /// acceptances after the last one, or no candidate clears the floor
    /// ([`resect_images_most_correspondences_first`] over the un-posed images
    /// that are not deferred, gated against the median accepted fraction):
    /// an accepted image is posed and its new points filled, and a failed or
    /// gated one is deferred.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] when `progress` was cancelled before a candidate.
    fn resect_most_correspondences_first(
        &mut self,
        inp: &GrowInputs,
        ba_every: usize,
        progress: &Progress<'_>,
    ) -> Result<MostCorrespondencesFirstResection, Cancelled> {
        let options = inp.options;
        let candidates: Option<Vec<bool>> = (!self.blocked.is_empty())
            .then(|| (0..inp.n_img).map(|i| !self.blocked.contains(&i)).collect());
        let registered = resect_checked_most_correspondences_first(
            inp.camera,
            inp.cluster_indexes,
            inp.image_indexes,
            inp.positions_xy,
            &inp.image_obs,
            candidates.as_deref(),
            &mut self.quats,
            &mut self.trans,
            &mut self.posed,
            &mut self.points,
            Some(&mut self.is_dir),
            &self.accepted_inl,
            inp.covis.as_ref(),
            &MostCorrespondencesFirstOptions {
                min_correspondences: options.min_obs,
                accept_gate: options.accept_gate,
                max_resected: Some(ba_every - self.since_ba),
                max_init_poses: GROW_FALLBACK_INITS,
                resect_pose: ResectPoseOptions {
                    seed: options.seed,
                    ..Default::default()
                },
            },
            progress,
        )?;
        let accepted = registered.resected.len();
        self.posed_order
            .extend(registered.resected.iter().map(|&i| i as usize));
        self.accepted_inl
            .extend_from_slice(&registered.inlier_fractions);
        self.blocked
            .extend(registered.rejected.iter().map(|&i| i as usize));
        self.grown += accepted;
        self.since_ba += accepted;
        if accepted > 0 {
            self.ba_retry = true;
        }
        Ok(registered)
    }

    /// Triangulate every cluster that lacks a finite point but has posed
    /// observations ([`triangulate_unplaced_points`]).
    fn fill_points(&mut self, inp: &GrowInputs) {
        let is_dir = &mut self.is_dir;
        fill_unplaced_points(
            inp.camera,
            inp.cluster_indexes,
            inp.image_indexes,
            inp.positions_xy,
            &self.posed,
            &self.quats,
            &self.trans,
            &mut self.points,
            |c| is_dir[c] = false,
        );
    }
}

/// The growth state at the seed: the seed poses, every other image at the
/// identity and un-posed, the adjustment-set cluster mask, and the initial
/// structure.
fn seed_state(
    inp: &GrowInputs,
    quaternions_wxyz: &[[f64; 4]],
    translations: &[[f64; 3]],
    posed_indexes: &[u32],
) -> GrowState {
    let n_img = inp.n_img;
    let n_cl = inp.n_cl;
    // Seed state. Un-posed images carry the identity pose until accepted.
    let mut quats = vec![UnitQuaternion::identity(); n_img];
    let mut trans = vec![Vector3::zeros(); n_img];
    let mut posed = vec![false; n_img];
    for (k, &i) in posed_indexes.iter().enumerate() {
        let q = quaternions_wxyz[k];
        quats[i as usize] =
            UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
        trans[i as usize] =
            Vector3::new(translations[k][0], translations[k][1], translations[k][2]);
        posed[i as usize] = true;
    }
    // Registration order: seed images ascending, then acceptance order.
    let posed_order: Vec<usize> = (0..n_img).filter(|&i| posed[i]).collect();

    let ba_mask = ba_cluster_mask(
        inp.cluster_indexes,
        inp.image_indexes,
        n_cl,
        inp.options.ba_cluster_cap,
    );

    // Initial structure from the seed poses, every row a position until an
    // adjustment decides otherwise.
    let mut st = GrowState {
        quats,
        trans,
        posed,
        posed_order,
        points: vec![[f64::NAN; 3]; n_cl],
        is_dir: vec![false; n_cl],
        ba_mask,
        ba_calls: 0,
        since_ba: 0,
        accepted_inl: Vec::new(),
        blocked: BTreeSet::new(),
        force_tried: BTreeSet::new(),
        ba_retry: true,
        grown: 0,
    };
    st.fill_points(inp);
    st
}

/// The deferred image a force-accept tries next: the strongest one not yet
/// tried that still has `min_obs` observations of valid points.
fn force_accept_trial(st: &GrowState, cnt_all: &[usize], min_obs: usize) -> Option<usize> {
    st.blocked
        .iter()
        .filter(|&&j| !st.force_tried.contains(&j) && cnt_all[j] >= min_obs)
        .max_by_key(|&&j| (cnt_all[j], std::cmp::Reverse(j)))
        .copied()
}

/// Verified force-accept of deferred image `j`: pose it WITHOUT building
/// points from it, adjust, and keep it only if its inliers rose into the
/// accepted band or its P3P consensus survived the adjustment. A rejected
/// force-accept restores the state the adjustment changed.
///
/// # Errors
///
/// [`Cancelled`] when `progress` was cancelled during the adjustment.
fn force_accept(
    inp: &GrowInputs,
    st: &mut GrowState,
    j: usize,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    let camera = inp.camera;
    let cluster_indexes = inp.cluster_indexes;
    let positions_xy = inp.positions_xy;
    let options = inp.options;
    st.force_tried.insert(j);
    st.blocked.remove(&j);

    let (rows, uv_j, world_j, brs_j) = gather_correspondences(
        &inp.image_obs[j],
        cluster_indexes,
        positions_xy,
        &inp.bearings,
        &st.points,
        &st.is_dir,
    );
    let inits = init_poses(
        inp.covis.as_ref(),
        j,
        GROW_FALLBACK_INITS,
        &st.posed,
        &st.quats,
        &st.trans,
    );
    let Some(outcome) = resect_one(
        camera,
        &uv_j,
        &world_j,
        &brs_j,
        &inits,
        &ResectPoseOptions {
            seed: options.seed,
            ..Default::default()
        },
    ) else {
        return Ok(());
    };

    // Snapshot for the restore-on-reject contract.
    let saved = Rollback::take(
        &st.quats,
        &st.trans,
        &st.points,
        &st.is_dir,
        &st.ba_mask,
        st.since_ba,
    );

    st.quats[j] = outcome.rotation;
    st.trans[j] = outcome.translation;
    st.posed[j] = true;
    st.posed_order.push(j);
    // A P3P-registered image's observations are mostly wrong
    // matches; anchor it on its own verified evidence: the WHOLE
    // consensus clusters enter the adjustment set (all members'
    // observations, so the inter-round retriangulation keeps
    // their points), its non-consensus observations leave it.
    let consensus_rows: Option<Vec<usize>> = outcome
        .consensus
        .as_ref()
        .map(|cons| cons.iter().map(|&r| rows[r]).collect());
    if let Some(cons_rows) = &consensus_rows {
        let mut cons_cl = vec![false; inp.n_cl];
        for &k in cons_rows {
            cons_cl[cluster_indexes[k] as usize] = true;
        }
        for (k, m) in st.ba_mask.iter_mut().enumerate() {
            if cons_cl[cluster_indexes[k] as usize] {
                *m = true;
            }
        }
        for &k in &inp.image_obs[j] {
            st.ba_mask[k] = false;
        }
        for &k in cons_rows {
            st.ba_mask[k] = true;
        }
    }
    st.run_ba(inp, progress)?;
    st.since_ba = 0;

    let inl_after = image_inlier_fraction(
        camera,
        &st.quats[j],
        &st.trans[j],
        &inp.image_obs[j],
        cluster_indexes,
        positions_xy,
        &st.points,
        &st.is_dir,
    );
    let bar = if st.accepted_inl.is_empty() {
        0.0
    } else {
        options.accept_gate * median(&st.accepted_inl)
    };
    // Verification: the all-observation inlier bar, OR — for a
    // P3P-registered image whose observations are mostly wrong
    // matches — survival of the consensus set through the
    // adjustment (the registration claim is those observations).
    let surv = consensus_rows.as_ref().map(|cons_rows| {
        let n_in = cons_rows
            .iter()
            .filter(|&&k| {
                let c = cluster_indexes[k] as usize;
                pose_residual_norm(
                    camera,
                    &st.quats[j],
                    &st.trans[j],
                    &st.points[c],
                    st.is_dir[c],
                    &positions_xy[k],
                )
                .is_some_and(|rn| rn < INLIER_PX)
            })
            .count();
        n_in as f64 / cons_rows.len().max(1) as f64
    });
    if inl_after >= bar || surv.is_some_and(|s| s >= CONSENSUS_SURVIVAL) {
        st.accepted_inl.push(inl_after.max(bar));
        st.grown += 1;
        st.fill_points(inp);
        st.ba_retry = true;
        st.blocked.clear();
        st.report_posed(progress);
    } else {
        // Rejected: restore the prior poses, structure, and
        // adjustment set; the image stays un-posed for good.
        st.posed[j] = false;
        if st.posed_order.last() == Some(&j) {
            st.posed_order.pop();
        }
        saved.restore(
            &mut st.quats,
            &mut st.trans,
            &mut st.points,
            &mut st.is_dir,
            &mut st.ba_mask,
            &mut st.since_ba,
        );
    }
    Ok(())
}

/// Why the growth's adjustments never see input the adjustment step refuses:
/// one camera, whose rolling shutter [`grow_reconstruction`] checked, a pose
/// per image and a point per cluster sized from the indexes, observation
/// arrays whose lengths and order it checked, and a release decided by the
/// camera's model.
const CONSISTENT_BA_INPUT: &str = "the adjustment's input is consistent";

/// One of growth's adjustments: [`bundle_adjust_point_subset`] over every
/// observation the adjustment-set mask `ba_mask` keeps of a placed cluster in
/// `images`, in passes under `passes` with its guard sparing `guard_spared`.
/// The point subset runs with no cap
/// and a minimum track length of 1, so it keeps every such observation and
/// its order decides nothing.
///
/// # Errors
///
/// [`Cancelled`] when `progress` was cancelled; the state is then the one
/// the stopped adjustment reached.
#[allow(clippy::too_many_arguments)]
fn adjust_images(
    camera: &CameraIntrinsics,
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &[bool],
    ba_mask: &[bool],
    images: Vec<bool>,
    equal_rank: &PointOrder,
    release: CameraRelease,
    passes: AdjustmentPassesOptions,
    free_points: FreePointPolicy,
    guard_spared: Option<&[bool]>,
    progress: &Progress<'_>,
) -> Result<PointSubsetAdjustment, Cancelled> {
    let adjusted = bundle_adjust_point_subset(
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        Some(ba_mask),
        quats,
        trans,
        points,
        Some(is_dir),
        equal_rank,
        &PointSubsetOptions {
            max_points: None,
            max_observations_per_image: None,
            min_observations_per_image: 0,
            min_track_length: 1,
            images: Some(images),
        },
        &PointSubsetAdjustmentOptions {
            release,
            free_points,
            passes,
            guard_spared,
        },
        progress,
    );
    match adjusted {
        Ok(adjusted) => Ok(adjusted),
        Err(PointSubsetAdjustmentError::Cancelled) => Err(Cancelled),
        Err(refused) => panic!("{CONSISTENT_BA_INPUT}: {refused}"),
    }
}

/// Per observation, whether it is among the nearest `fraction` of its image's
/// own: its residual at the poses and points given is no more than that
/// quantile of the residuals the image's observations of placed clusters have.
/// The bound is each image's own, so an image whose residuals are all large
/// and point one way, as a misplaced camera's do, keeps its nearest ones,
/// while the farther ones, where most of an image's mismatches are, are not
/// marked. A position and a direction count alike, a residual that is not
/// valid counts as `+∞`, and no observation of an image not `posed` is marked.
#[allow(clippy::too_many_arguments)]
fn nearest_observations(
    camera: &CameraIntrinsics,
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    posed: &[bool],
    fraction: f64,
) -> Vec<bool> {
    // `None` for an observation that is not read.
    let norms: Vec<Option<f64>> = cluster_indexes
        .iter()
        .zip(image_indexes)
        .zip(positions_xy)
        .map(|((&c, &i), uv)| {
            let (c, i) = (c as usize, i as usize);
            (posed[i] && points[c][0].is_finite()).then(|| {
                pose_residual_norm(camera, &quats[i], &trans[i], &points[c], is_dir[c], uv)
                    .unwrap_or(f64::INFINITY)
            })
        })
        .collect();
    let mut of_image: Vec<Vec<f64>> = vec![Vec::new(); posed.len()];
    for (norm, &i) in norms.iter().zip(image_indexes) {
        of_image[i as usize].extend(*norm);
    }
    let bounds: Vec<Option<f64>> = of_image
        .iter_mut()
        .map(|own| (!own.is_empty()).then(|| quantile_in_place(own, fraction)))
        .collect();
    norms
        .iter()
        .zip(image_indexes)
        .map(|(norm, &i)| {
            norm.zip(bounds[i as usize])
                .is_some_and(|(norm, bound)| norm <= bound)
        })
        .collect()
}

/// One bounded growth adjustment + the full-set refill.
///
/// # Errors
///
/// [`Cancelled`] when `progress` was cancelled before the adjustment
/// returned.
#[allow(clippy::too_many_arguments)]
fn run_grow_ba(
    camera: &CameraIntrinsics,
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    posed: &[bool],
    posed_order: &[usize],
    ba_mask: &[bool],
    covis: Option<&ClusterCovisibility>,
    equal_rank: &PointOrder,
    options: &GrowOptions,
    ba_calls: &mut usize,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    *ba_calls += 1;
    // The frontier window or the anchor subset, or every posed camera.
    let images = grow_ba_window(posed, posed_order, covis, options, *ba_calls)
        .unwrap_or_else(|| posed.to_vec());
    // An image can start an adjustment tens of pixels off, a force-accepted
    // one above all, and a guard in units of the noise would then leave out
    // every observation that could bring it in.
    let guard_spared = nearest_observations(
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        quats,
        trans,
        points,
        is_dir,
        posed,
        GROW_SPARED_FRACTION,
    );
    let adjusted = adjust_images(
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        quats,
        trans,
        points,
        is_dir,
        ba_mask,
        images,
        equal_rank,
        CameraRelease::HELD,
        AdjustmentPassesOptions {
            max_passes: GROW_MAX_PASSES,
            set_aside_floor_fraction: GROW_SET_ASIDE_FLOOR_FRACTION,
            // Growth reads no report of the poses set-aside observations
            // agree on.
            set_aside_poses: false,
            ..AdjustmentPassesOptions::default()
        },
        options.free_points,
        Some(&guard_spared),
        progress,
    )?;
    is_dir.copy_from_slice(&adjusted.point_at_infinity);
    // The adjustment re-triangulates only the observations it was given,
    // wiping every other cluster's point — refill from the full
    // observation set at the updated poses, or the next-best-view count
    // sees only adjustment-set connectivity and growth stalls at its
    // boundary.
    fill_unplaced_points(
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        posed,
        quats,
        trans,
        points,
        |c| is_dir[c] = false,
    );
    Ok(())
}

/// The camera subset growth adjustment number `ba_calls` refines, as a
/// per-image mask: the frontier window, or (every `anchor_every`-th call) a
/// covisibility-spread subset of all posed cameras. `None` when the
/// adjustment refines every posed camera.
fn grow_ba_window(
    posed: &[bool],
    posed_order: &[usize],
    covis: Option<&ClusterCovisibility>,
    options: &GrowOptions,
    ba_calls: usize,
) -> Option<Vec<bool>> {
    let n_img = posed.len();
    let n_posed = posed.iter().filter(|&&p| p).count();

    // Camera subset: the frontier window, or (every anchor_every-th
    // call) a covisibility-spread subset of all posed cameras.
    let mut win = vec![false; n_img];
    let mut windowed = false;
    if options.ba_window > 0 {
        let anchor = options.anchor_every > 0
            && ba_calls.is_multiple_of(options.anchor_every)
            && n_posed > options.ba_window;
        if let Some(cv) = if anchor { covis } else { None } {
            for &i in &cv.thin_to(n_posed.min(ANCHOR_CAP)) {
                if posed[i as usize] {
                    win[i as usize] = true;
                    windowed = true;
                }
            }
        } else if posed_order.len() > options.ba_window {
            for &i in &posed_order[posed_order.len() - options.ba_window..] {
                win[i] = true;
                windowed = true;
            }
        }
    }
    windowed.then_some(win)
}

/// The finishing adjustment: release the focal on a covisibility-spread
/// subset of the posed cameras, re-triangulate at the released focal, and
/// pack the result.
///
/// # Errors
///
/// [`Cancelled`] when `progress` was cancelled during the adjustment.
fn finish(
    inp: &GrowInputs,
    mut st: GrowState,
    progress: &Progress<'_>,
) -> Result<ReconstructionGrowth, Cancelled> {
    let camera = inp.camera;
    let cluster_indexes = inp.cluster_indexes;
    let image_indexes = inp.image_indexes;
    let positions_xy = inp.positions_xy;
    let n_img = inp.n_img;
    let posed = &st.posed;

    let n_posed = posed.iter().filter(|&&p| p).count();
    let sub: Vec<bool> = match &inp.covis {
        Some(cv) if n_posed > FINISH_CAP => {
            let mut s = vec![false; n_img];
            for &i in &cv.thin_to(FINISH_CAP) {
                if posed[i as usize] {
                    s[i as usize] = true;
                }
            }
            s
        }
        _ => posed.clone(),
    };
    // The focal is released where the kernel's focal column is exact for the
    // camera's model, and held otherwise.
    let release = if focal_is_releasable(&camera.model) {
        CameraRelease::FOCAL
    } else {
        CameraRelease::HELD
    };
    let phase = progress.phase("Finishing adjustment");
    let adjusted = adjust_images(
        camera,
        cluster_indexes,
        image_indexes,
        positions_xy,
        &mut st.quats,
        &mut st.trans,
        &mut st.points,
        &st.is_dir,
        &st.ba_mask,
        sub,
        &inp.equal_rank,
        release,
        AdjustmentPassesOptions {
            set_aside_poses: false,
            ..AdjustmentPassesOptions::default()
        },
        inp.options.free_points,
        None,
        &phase,
    );
    drop(phase);
    let adjusted = adjusted?;
    st.is_dir = adjusted.point_at_infinity;
    let cam_final = adjusted.camera;
    let focal = cam_final.focal_lengths().0;
    // Re-triangulation at the released focal (the finishing adjustment wiped
    // every cluster outside its observation set).
    let is_dir = &mut st.is_dir;
    fill_unplaced_points(
        &cam_final,
        cluster_indexes,
        image_indexes,
        positions_xy,
        &st.posed,
        &st.quats,
        &st.trans,
        &mut st.points,
        |c| is_dir[c] = false,
    );

    Ok(build_result(
        &cam_final,
        cluster_indexes,
        image_indexes,
        positions_xy,
        &st.quats,
        &st.trans,
        &st.posed,
        st.points,
        st.is_dir,
        focal,
    ))
}

#[cfg(test)]
mod tests;
