// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Displacement-neighborhood pose verification and repair
//! ([`verify_poses`] / [`repair_poses`]).
//!
//! Detects and repairs misregistered cameras in a reconstruction without a
//! reference solve, an image ordering, or a motion model. The screens compare
//! the current poses with the [`DisplacementNeighborhood`] substrate, which
//! records which images are near-duplicate viewpoints of which, measured by
//! keypoint displacement over the 2D cluster tracks. [`verify_poses`] runs two
//! screens: self-resection of each camera against its own 2D-3D support, and the
//! measured relative rotation of each low-displacement neighbour pair against
//! the pose-implied one. [`repair_poses`] re-initializes a flagged camera from
//! its registered near neighbours and re-refines it pose-only.
//!
//! Everything runs in the canonical camera frame — the camera looks along `−Z`,
//! poses are world-to-camera `x_cam = R·X + t` — so the second screen's `K⁻¹HK`,
//! an *optical*-frame rotation, is conjugated by `S = diag(1, −1, −1)` on both
//! sides before it is compared. Both screens are read-only on the observation
//! data, images are independent and run in parallel, and every random draw
//! derives deterministically from the input seed.
//!
//! See `specs/core/geometry/pose-verification.md` for the design.

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use rayon::prelude::*;

use crate::features::cluster_match::covisibility::DisplacementNeighborhood;
use crate::geometry::batch_resection::{
    check_fraction_option, check_resection_inputs, per_image, resect_checked_images,
    BatchResectionError, PosedPoses, ResectOptions,
};
use crate::geometry::homography_estimation::{estimate_homography, HomographyOptions};
use crate::geometry::pose_refine::refine_absolute_pose;
use crate::geometry::reconstruction_growth::{inlier_fraction_within, per_image_seed};
use crate::geometry::rotation::{polar_rotation, rotation_angle};
use crate::numeric::median;
use crate::CameraIntrinsics;

// ── Tuning (see the spec) ────────────────────────────────────────────────────

/// Final-inlier pixel bound of the repair's pose-only refinement and of the
/// inlier fractions its acceptance compares (the same value as the growth
/// kernel's). The screens do not read it: screen A scores at
/// `resect_images_batch`'s own bound and screen B's homography uses
/// [`HomographyOptions`]' default.
const INLIER_PX: f64 = 3.0;
/// Trim rounds for the repair's pose-only refinement.
const REFINE_TRIM_ROUNDS: usize = 5;
/// Fraction of observations retained per trim round.
const REFINE_KEEP_FRACTION: f64 = 0.6;
/// Registered neighbours a repair blends its initial pose from.
const REPAIR_INIT_NEIGHBORS: usize = 2;

/// Options for [`verify_poses`].
#[derive(Clone, Debug)]
pub struct VerifyOptions {
    /// Screen A: skip a camera with fewer observations of valid points than
    /// this (it cannot be re-derived and is flagged).
    pub resect_min_obs: usize,
    /// Screen A: a re-resection at or above this all-observation inlier
    /// fraction clears the screen.
    pub resect_accept_gate: f64,
    /// Screen B: lowest-displacement registered neighbours examined per
    /// camera.
    pub max_neighbors: usize,
    /// Substrate shared-cluster floor for a pair to count as a neighbour.
    pub min_shared: u32,
    /// Screen B: a pair below this many shared-cluster correspondences is
    /// skipped.
    pub min_pair_correspondences: usize,
    /// Screen B: a homography supported by fewer inliers than this is
    /// skipped.
    pub min_h_inliers: usize,
    /// Screen B: a camera needs at least this many neighbour measurements to
    /// be scored (below it the screen abstains).
    pub min_rotation_measurements: usize,
    /// Screen B: flag at or above this median angular discrepancy (degrees).
    pub rotation_threshold_deg: f64,
    /// Base seed for the per-image resection RANSAC and the per-pair
    /// homography RANSAC (each draw is a pure function of the seed and the
    /// image indexes involved).
    pub seed: u64,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            resect_min_obs: 8,
            resect_accept_gate: 0.30,
            max_neighbors: 4,
            min_shared: 50,
            min_pair_correspondences: 30,
            min_h_inliers: 20,
            min_rotation_measurements: 2,
            rotation_threshold_deg: 3.0,
            seed: 0,
        }
    }
}

/// Result of [`verify_poses`]; every array is aligned with the input
/// `posed_indexes`.
#[derive(Clone, Debug)]
pub struct PoseVerification {
    /// Screen A: the camera failed self-resection.
    pub resect_flags: Vec<bool>,
    /// Screen A score: the re-resection's all-observation inlier fraction.
    pub resect_inlier_fractions: Vec<f64>,
    /// Screen B: the camera's median measured-versus-posed relative-rotation
    /// discrepancy is at or above the threshold.
    pub rotation_flags: Vec<bool>,
    /// Screen B score: the median discrepancy (degrees); `NaN` when the
    /// screen abstained (fewer than `min_rotation_measurements` usable
    /// neighbours).
    pub rotation_scores_deg: Vec<f64>,
    /// Union of both screens.
    pub flagged: Vec<bool>,
}

/// Options for [`repair_poses`].
#[derive(Clone, Debug)]
pub struct RepairOptions {
    /// The verification pass that selects the repair candidates.
    pub verify: VerifyOptions,
    /// Skip a flagged camera with fewer observations of valid points than
    /// this (the flag stands).
    pub min_obs: usize,
    /// Absolute inlier-fraction floor a repair must reach.
    pub inlier_floor: f64,
    /// Improvement margin over the pre-repair inlier fraction a repair must
    /// reach.
    pub inlier_margin: f64,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            verify: VerifyOptions::default(),
            min_obs: 12,
            inlier_floor: 0.10,
            inlier_margin: 0.05,
        }
    }
}

/// Result of [`repair_poses`]; every array is aligned with the input
/// `posed_indexes`.
#[derive(Clone, Debug)]
pub struct PoseRepair {
    /// The verification that selected the repair candidates.
    pub verification: PoseVerification,
    /// Updated world-to-camera rotations (WXYZ); unrepaired cameras carry
    /// their input pose.
    pub quaternions_wxyz: Vec<[f64; 4]>,
    /// Updated world-to-camera translations.
    pub translations: Vec<[f64; 3]>,
    /// Whether the camera's repair was accepted.
    pub repaired: Vec<bool>,
    /// All-observation inlier fraction before the repair attempt; `NaN`
    /// where no attempt ran (unflagged, too few neighbours, too few
    /// observations).
    pub inlier_before: Vec<f64>,
    /// All-observation inlier fraction the attempted repair reached; `NaN`
    /// where no attempt ran.
    pub inlier_after: Vec<f64>,
}

// ── Small numeric helpers ────────────────────────────────────────────────────

/// Unit quaternion from a WXYZ row.
fn quat_of(q: &[f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

// ── Shared assembly ──────────────────────────────────────────────────────────

/// Per-image `(cluster id, observation row)` lists, sorted by cluster id with
/// duplicate cluster observations deduplicated (last wins). `Err` when the
/// `n_img` list headers cannot be allocated.
fn image_cluster_rows(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    n_img: usize,
) -> Result<Vec<Vec<(u32, usize)>>, BatchResectionError> {
    let mut lists: Vec<Vec<(u32, usize)>> = per_image(Vec::new(), n_img)?;
    // Cluster ids are nondecreasing, so per-image lists build sorted.
    for (k, (&c, &i)) in cluster_indexes.iter().zip(image_indexes).enumerate() {
        let list = &mut lists[i as usize];
        match list.last_mut() {
            Some(last) if last.0 == c => last.1 = k,
            _ => list.push((c, k)),
        }
    }
    Ok(lists)
}

/// Merge-join of two images' cluster lists: the shared-cluster observation
/// rows `(row in a, row in b)`.
fn shared_rows(lists: &[Vec<(u32, usize)>], a: usize, b: usize) -> Vec<(usize, usize)> {
    let (la, lb) = (&lists[a], &lists[b]);
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < la.len() && j < lb.len() {
        match la[i].0.cmp(&lb[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push((la[i].1, lb[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// Registered `nearest` neighbours of `subject`: partners at or above the
/// shared-cluster floor with a registered pose, sorted by ascending mean
/// displacement magnitude (ties: ascending index), truncated to `k`.
/// `subject` is an image `neighborhood` covers.
fn nearest_registered(
    neighborhood: &DisplacementNeighborhood,
    subject: u32,
    posed: &[bool],
    k: usize,
    min_shared: u32,
) -> Vec<u32> {
    let mut ranked: Vec<(f64, u32)> = neighborhood
        .neighbors_magnitude(subject)
        .expect("verify_poses refuses a neighborhood that does not cover the registered images")
        // The substrate can cover images past the last one the observations
        // and the poses name; such a partner has no pose.
        .filter(|&(j, shared, _)| {
            shared >= min_shared && j != subject && posed.get(j as usize) == Some(&true)
        })
        .map(|(j, _, d)| (d, j))
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked.truncate(k);
    ranked.into_iter().map(|(_, j)| j).collect()
}

/// What [`verify_poses`] and [`repair_poses`] refuse: input that does not
/// fit, or per-image arrays they cannot allocate.
#[derive(Debug, Clone, PartialEq)]
pub enum PoseVerificationError {
    /// The observations, the points, the camera, the registered poses or an
    /// inlier-fraction option break a rule these functions share with
    /// `resect_images_batch`, or an array with an entry per image could not
    /// be allocated
    /// ([`OutOfMemory`](BatchResectionError::OutOfMemory)).
    Input(BatchResectionError),
    /// `neighborhood` covers fewer images than the observations and the
    /// registered poses name.
    NeighborhoodTooSmall {
        /// The number of images the neighborhood covers.
        num_images: usize,
        /// One more than the largest image index among `image_indexes` and
        /// `posed_indexes`.
        image_count: usize,
    },
    /// The camera is `EQUIRECTANGULAR`. The rotation screen fits a homography
    /// between two images' pixels, which a rotation gives only between
    /// perspective images.
    PanoramaCamera,
    /// The option named is NaN.
    NanOption {
        /// The option's field name.
        option: &'static str,
    },
}

impl From<BatchResectionError> for PoseVerificationError {
    fn from(e: BatchResectionError) -> Self {
        Self::Input(e)
    }
}

impl std::fmt::Display for PoseVerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(e) => e.fmt(f),
            Self::NeighborhoodTooSmall {
                num_images,
                image_count,
            } => write!(
                f,
                "the neighborhood covers {num_images} images but the observations and poses \
                 name {image_count}"
            ),
            Self::PanoramaCamera => write!(
                f,
                "an EQUIRECTANGULAR camera's poses cannot be verified: the rotation screen \
                 fits a homography between two images, and a full panorama has none"
            ),
            Self::NanOption { option } => write!(f, "{option} is NaN"),
        }
    }
}

impl std::error::Error for PoseVerificationError {}

/// `Err` when `value`, the option `option`, is NaN.
fn check_not_nan(option: &'static str, value: f64) -> Result<(), PoseVerificationError> {
    if value.is_nan() {
        Err(PoseVerificationError::NanOption { option })
    } else {
        Ok(())
    }
}

// ── Screen B ─────────────────────────────────────────────────────────────────

/// Measured relative rotation `b → a` in the canonical frame via the
/// conjugate homography over the pair's shared-cluster correspondences, or
/// `None` when the pair has too few correspondences, the homography fails, or
/// its consensus is below the inlier floor.
#[allow(clippy::too_many_arguments)]
fn measured_relative_rotation(
    lists: &[Vec<(u32, usize)>],
    positions_xy: &[[f64; 2]],
    k_m: &Matrix3<f64>,
    k_inv: &Matrix3<f64>,
    a: u32,
    b: u32,
    options: &VerifyOptions,
) -> Option<Matrix3<f64>> {
    let shared = shared_rows(lists, a as usize, b as usize);
    if shared.len() < options.min_pair_correspondences {
        return None;
    }
    let xa: Vec<[f64; 2]> = shared.iter().map(|&(ra, _)| positions_xy[ra]).collect();
    let xb: Vec<[f64; 2]> = shared.iter().map(|&(_, rb)| positions_xy[rb]).collect();
    let h_opts = HomographyOptions {
        min_inliers: options.min_h_inliers,
        seed: per_image_seed(per_image_seed(options.seed, a), b),
        ..Default::default()
    };
    // H maps b's pixels onto a's, so K⁻¹ H K is the optical-frame rotation
    // b → a; conjugation by S = diag(1, −1, −1) moves it to the canonical
    // frame.
    let hest = estimate_homography(&xb, &xa, &h_opts)?;
    let m = k_inv * hest.h_matrix * k_m;
    let r_opt = polar_rotation(&m)?;
    let s = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
    Some(s * r_opt * s)
}

// ── The kernels ──────────────────────────────────────────────────────────────

/// Verify the registered cameras' poses against the displacement
/// neighborhood. See the module docs and `specs/core/geometry/pose-verification.md`.
///
/// `cluster_indexes` must be nondecreasing (each distinct cluster is a
/// contiguous run); `image_indexes` and `positions_xy` are the image id and
/// full-pixel keypoint position per observation; `points` is the current
/// structure indexed by cluster id (`NaN` rows invalid);
/// `quaternions_wxyz` / `translations` / `posed_indexes` are the registered
/// world-to-camera poses; `neighborhood` is the substrate over the same image
/// index space (build it with
/// [`DisplacementNeighborhood::from_clusters`] or reload it with
/// [`DisplacementNeighborhood::from_arrays`]).
///
/// Both screens are read-only; cameras are independent and run in parallel;
/// identical inputs and seed reproduce identical output bit for bit.
///
/// # Errors
///
/// A [`PoseVerificationError`], before anything is computed:
/// [`Input`](PoseVerificationError::Input) when `image_indexes` or
/// `positions_xy` is not as long as `cluster_indexes`, `quaternions_wxyz` or
/// `translations` is not as long as `posed_indexes`, `cluster_indexes`
/// decreases or names a cluster `points` has no row for, an image index is
/// [`MAX_RESECTION_IMAGES`](crate::geometry::batch_resection::MAX_RESECTION_IMAGES)
/// or more, `posed_indexes` names an image twice, a pose is not finite or its
/// quaternion has zero norm, `camera` carries a rolling shutter the
/// projection cannot apply, or `options.resect_accept_gate` is not in
/// `0..=1`;
/// [`NeighborhoodTooSmall`](PoseVerificationError::NeighborhoodTooSmall) when
/// `neighborhood` covers fewer images than the observations and poses name;
/// [`NanOption`](PoseVerificationError::NanOption) when
/// `options.rotation_threshold_deg` is NaN;
/// [`PanoramaCamera`](PoseVerificationError::PanoramaCamera) when `camera` is
/// `EQUIRECTANGULAR`.
///
/// [`Input`](PoseVerificationError::Input) holding
/// [`OutOfMemory`](BatchResectionError::OutOfMemory), from either screen,
/// when the allocator refuses one of the arrays that hold an entry per
/// image.
#[allow(clippy::too_many_arguments)]
pub fn verify_poses(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],
    quaternions_wxyz: &[[f64; 4]],
    translations: &[[f64; 3]],
    posed_indexes: &[u32],
    neighborhood: &DisplacementNeighborhood,
    options: &VerifyOptions,
) -> Result<PoseVerification, PoseVerificationError> {
    check_fraction_option("resect_accept_gate", options.resect_accept_gate)?;
    check_not_nan("rotation_threshold_deg", options.rotation_threshold_deg)?;
    if camera.model.is_equirectangular() {
        return Err(PoseVerificationError::PanoramaCamera);
    }
    // Screen A resects the registered images themselves, so they are also
    // the batch's image list.
    let n_img = check_resection_inputs(
        cluster_indexes,
        image_indexes,
        positions_xy,
        camera,
        points,
        posed_indexes,
        &PosedPoses {
            quaternions_wxyz: ("quaternions_wxyz", quaternions_wxyz),
            translations: ("translations", translations),
            posed_indexes,
        },
    )?;
    if neighborhood.num_images() < n_img {
        return Err(PoseVerificationError::NeighborhoodTooSmall {
            num_images: neighborhood.num_images(),
            image_count: n_img,
        });
    }

    // Screen A: batch self-resection of every registered camera against the
    // shared structure. The registered poses serve only as fallback inits
    // for a camera whose minimal estimate fails, drawn from its
    // most-covisible registered neighbours; its own pose is not among them
    // (an image has no covisibility with itself). Above
    // `MAX_DENSE_IMAGES` there is no covisibility table and the fallback
    // takes the first registered poses in index order, which can include
    // the camera's own.
    let resect = resect_checked_images(
        cluster_indexes,
        image_indexes,
        positions_xy,
        camera,
        points,
        posed_indexes,
        quaternions_wxyz,
        translations,
        posed_indexes,
        &ResectOptions {
            min_obs: options.resect_min_obs,
            accept_gate: options.resect_accept_gate,
            seed: options.seed,
        },
        n_img,
    )?;
    let resect_flags: Vec<bool> = resect.accepted.iter().map(|&a| !a).collect();

    // Screen B: measured-versus-posed relative rotation over each camera's
    // lowest-displacement registered neighbours.
    let mut posed = per_image(false, n_img)?;
    let mut rot_of_img = per_image(Matrix3::<f64>::identity(), n_img)?;
    for (k, &i) in posed_indexes.iter().enumerate() {
        posed[i as usize] = true;
        rot_of_img[i as usize] = quat_of(&quaternions_wxyz[k])
            .to_rotation_matrix()
            .into_inner();
    }
    let lists = image_cluster_rows(cluster_indexes, image_indexes, n_img)?;
    let (fx, fy) = camera.focal_lengths();
    let (cx, cy) = camera.principal_point();
    let k_m = Matrix3::new(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    let k_inv = Matrix3::new(
        1.0 / fx,
        0.0,
        -cx / fx,
        0.0,
        1.0 / fy,
        -cy / fy,
        0.0,
        0.0,
        1.0,
    );

    let scored: Vec<(f64, bool)> = posed_indexes
        .par_iter()
        .map(|&i| {
            let mut errs: Vec<f64> = Vec::new();
            for j in nearest_registered(
                neighborhood,
                i,
                &posed,
                options.max_neighbors,
                options.min_shared,
            ) {
                let Some(r_meas) =
                    measured_relative_rotation(&lists, positions_xy, &k_m, &k_inv, i, j, options)
                else {
                    continue;
                };
                let r_pose = rot_of_img[i as usize] * rot_of_img[j as usize].transpose();
                errs.push(rotation_angle(&(r_meas * r_pose.transpose())).to_degrees());
            }
            if errs.len() >= options.min_rotation_measurements {
                let score = median(&errs);
                (score, score >= options.rotation_threshold_deg)
            } else {
                (f64::NAN, false)
            }
        })
        .collect();
    let rotation_scores_deg: Vec<f64> = scored.iter().map(|&(s, _)| s).collect();
    let rotation_flags: Vec<bool> = scored.iter().map(|&(_, f)| f).collect();

    let flagged = resect_flags
        .iter()
        .zip(&rotation_flags)
        .map(|(&a, &b)| a || b)
        .collect();
    Ok(PoseVerification {
        resect_flags,
        resect_inlier_fractions: resect.inlier_fractions,
        rotation_flags,
        rotation_scores_deg,
        flagged,
    })
}

/// Verify, then repair the flagged cameras against the displacement
/// neighborhood. See the module docs and `specs/core/geometry/pose-verification.md`.
///
/// Runs [`verify_poses`], then attempts a pose-only repair of each flagged
/// camera in ascending image order, as the spec's § Repair describes.
/// Deterministic for identical inputs and seed.
///
/// # Errors
///
/// A [`PoseVerificationError`], before anything is computed, for everything
/// [`verify_poses`] refuses, and also
/// [`Input`](PoseVerificationError::Input) when `options.inlier_floor` is not
/// in `0..=1` and [`NanOption`](PoseVerificationError::NanOption) when
/// `options.inlier_margin` is NaN.
///
/// [`Input`](PoseVerificationError::Input) holding
/// [`OutOfMemory`](BatchResectionError::OutOfMemory), from the verification
/// or before the first repair, when the allocator refuses one of the arrays
/// that hold an entry per image.
#[allow(clippy::too_many_arguments)]
pub fn repair_poses(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],
    quaternions_wxyz: &[[f64; 4]],
    translations: &[[f64; 3]],
    posed_indexes: &[u32],
    neighborhood: &DisplacementNeighborhood,
    options: &RepairOptions,
) -> Result<PoseRepair, PoseVerificationError> {
    check_fraction_option("inlier_floor", options.inlier_floor)?;
    check_not_nan("inlier_margin", options.inlier_margin)?;
    let verification = verify_poses(
        cluster_indexes,
        image_indexes,
        positions_xy,
        camera,
        points,
        quaternions_wxyz,
        translations,
        posed_indexes,
        neighborhood,
        &options.verify,
    )?;

    let n_posed = posed_indexes.len();
    let n_img = image_indexes
        .iter()
        .chain(posed_indexes)
        .map(|&i| i as usize + 1)
        .max()
        .unwrap_or(0);

    // Working per-image pose state (accepted repairs feed later inits).
    let mut posed = per_image(false, n_img)?;
    let mut quats = per_image(UnitQuaternion::identity(), n_img)?;
    let mut trans = per_image(Vector3::zeros(), n_img)?;
    let mut slot_of_img = per_image(usize::MAX, n_img)?;
    for (k, &i) in posed_indexes.iter().enumerate() {
        posed[i as usize] = true;
        quats[i as usize] = quat_of(&quaternions_wxyz[k]);
        trans[i as usize] =
            Vector3::new(translations[k][0], translations[k][1], translations[k][2]);
        slot_of_img[i as usize] = k;
    }

    // Per-image observation rows of valid points.
    let mut image_obs: Vec<Vec<usize>> = per_image(Vec::new(), n_img)?;
    for (k, &i) in image_indexes.iter().enumerate() {
        if points[cluster_indexes[k] as usize][0].is_finite() {
            image_obs[i as usize].push(k);
        }
    }

    let mut repaired = vec![false; n_posed];
    let mut inlier_before = vec![f64::NAN; n_posed];
    let mut inlier_after = vec![f64::NAN; n_posed];
    // Outputs start as the input rows so unrepaired cameras pass through
    // bit for bit (the working arrays above re-normalize quaternions).
    let mut quaternions_out: Vec<[f64; 4]> = quaternions_wxyz.to_vec();
    let mut translations_out: Vec<[f64; 3]> = translations.to_vec();

    // Ascending image order for a deterministic repair sequence.
    let mut flagged_images: Vec<u32> = posed_indexes
        .iter()
        .enumerate()
        .filter(|&(k, _)| verification.flagged[k])
        .map(|(_, &i)| i)
        .collect();
    flagged_images.sort_unstable();

    for &i in &flagged_images {
        let iu = i as usize;
        let near = nearest_registered(
            neighborhood,
            i,
            &posed,
            REPAIR_INIT_NEIGHBORS,
            options.verify.min_shared,
        );
        if near.len() < REPAIR_INIT_NEIGHBORS {
            continue;
        }
        // Chordal mean of the neighbours' rotations, mean of their centres.
        let mut sum = Matrix3::<f64>::zeros();
        let mut c_mean = Vector3::<f64>::zeros();
        for &j in &near {
            let ju = j as usize;
            sum += quats[ju].to_rotation_matrix().into_inner();
            c_mean += -(quats[ju].inverse() * trans[ju]);
        }
        c_mean /= near.len() as f64;
        let Some(r0) = polar_rotation(&sum) else {
            continue;
        };
        let t0 = -(r0 * c_mean);

        let rows = &image_obs[iu];
        if rows.len() < options.min_obs {
            continue;
        }
        let uv: Vec<[f64; 2]> = rows.iter().map(|&k| positions_xy[k]).collect();
        let world: Vec<[f64; 3]> = rows
            .iter()
            .map(|&k| points[cluster_indexes[k] as usize])
            .collect();

        let slot = slot_of_img[iu];
        let inl0 = inlier_fraction_within(camera, &quats[iu], &trans[iu], &uv, &world, INLIER_PX);
        let refined = refine_absolute_pose(
            camera,
            &uv,
            &world,
            &UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(r0)),
            &t0,
            REFINE_TRIM_ROUNDS,
            REFINE_KEEP_FRACTION,
            INLIER_PX,
        );
        let inl1 = refined.inlier_fraction;
        inlier_before[slot] = inl0;
        inlier_after[slot] = inl1;
        // Absolute floor + real margin: a 0% → 0% "improvement" is float
        // noise, and a repair that cannot reach minimal support means the
        // segment's structure is broken (needs re-pose + re-triangulation,
        // not pose-only repair).
        if inl1 >= (inl0 + options.inlier_margin).max(options.inlier_floor) {
            quats[iu] = refined.rotation;
            trans[iu] = refined.translation;
            let q = refined.rotation.into_inner();
            quaternions_out[slot] = [q.w, q.i, q.j, q.k];
            translations_out[slot] = [
                refined.translation.x,
                refined.translation.y,
                refined.translation.z,
            ];
            repaired[slot] = true;
        }
    }

    Ok(PoseRepair {
        verification,
        quaternions_wxyz: quaternions_out,
        translations: translations_out,
        repaired,
        inlier_before,
        inlier_after,
    })
}

#[cfg(test)]
mod tests;
