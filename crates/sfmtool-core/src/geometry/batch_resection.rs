// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Batch pose-only registration against fixed structure.
//!
//! [`resect_images_batch`] is the standalone registration primitive of
//! `specs/core/geometry/batch-resection.md`: each requested image is resected
//! independently against the supplied points (no adjustment, no cross-image
//! coupling), parallelized across images. The per-image estimate-then-refine
//! ladder is shared with the growth kernel
//! (`super::reconstruction_growth::resect_one`).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rayon::prelude::*;

use crate::geometry::reconstruction_growth::{
    build_covisibility, gather_rows, per_image_seed, resect_one,
};
use crate::geometry::resect_pose::ResectPoseOptions;
use crate::CameraIntrinsics;

/// Batch-resection P3P consensus floor.
const P3P_MIN_CONSENSUS_BATCH: usize = 8;
/// Covisible-neighbour inits tried by the batch-resection fallback.
const BATCH_FALLBACK_INITS: usize = 2;

/// The most images [`resect_images_batch`], `verify_poses` and `repair_poses`
/// take: every image index they are given must be below 2²³ (8,388,608).
///
/// Each of the three keeps arrays with one entry for every image index up to
/// the largest it is given, whether or not that image has an observation or
/// a pose. One image costs:
///
/// - 81 bytes in [`resect_images_batch`]: the 24-byte header of its list of
///   observations, a 32-byte rotation, a 24-byte translation and a 1-byte
///   flag.
/// - 97 bytes in `verify_poses`: a 72-byte rotation matrix, the 24-byte
///   header of its list of clusters and a 1-byte flag. `verify_poses` runs
///   the batch resection first and holds these after the resection's arrays
///   are freed.
/// - 89 bytes in `repair_poses`: a 32-byte rotation, a 24-byte translation,
///   an 8-byte index, the 24-byte header of its list of observations and a
///   1-byte flag. `repair_poses` runs `verify_poses` first and holds these
///   after its arrays are freed.
///
/// The check of the input holds one more byte per image while it runs. At
/// the bound the largest of these, the 97 bytes of `verify_poses`, is 776
/// MiB, so the per-image arrays of a call stay under one GiB. The lists of
/// observations themselves, the results and everything else these functions
/// allocate are sized by the lengths of the caller's arrays.
///
/// The bound limits what a call asks for. It does not make the allocation
/// succeed: per-image arrays the allocator refuses are
/// [`BatchResectionError::OutOfMemory`], and an operating system that
/// overcommits memory can grant an allocation it cannot back.
pub const MAX_RESECTION_IMAGES: usize = 1 << 23;

/// Options for [`resect_images_batch`].
#[derive(Clone, Debug)]
pub struct ResectOptions {
    /// Skip an image with fewer observations of valid points than this.
    pub min_obs: usize,
    /// Accept an image at or above this all-observation inlier fraction.
    pub accept_gate: f64,
    /// Base seed; each image's RANSAC is seeded as a pure function of
    /// `(seed, image index)`.
    pub seed: u64,
}

impl Default for ResectOptions {
    fn default() -> Self {
        Self {
            min_obs: 8,
            accept_gate: 0.30,
            seed: 0,
        }
    }
}

/// Result of [`resect_images_batch`], aligned with the requested image list.
/// Skipped or failed images carry the identity pose and `accepted = false`.
#[derive(Clone, Debug)]
pub struct BatchResection {
    /// World-to-camera rotations (WXYZ), one per requested image.
    pub quaternions_wxyz: Vec<[f64; 4]>,
    /// World-to-camera translations, one per requested image.
    pub translations: Vec<[f64; 3]>,
    /// All-observation inlier fraction at the 3 px final-inlier bound, one
    /// per requested image.
    pub inlier_fractions: Vec<f64>,
    /// Whether the image cleared `accept_gate`.
    pub accepted: Vec<bool>,
}

/// Pose-only resection of many images against fixed structure, each image
/// independent (no adjustment, no cross-image coupling), parallelized across
/// images. See `specs/core/geometry/batch-resection.md`.
///
/// For each image of `image_list`: gather its observations of clusters with a
/// finite `points` row; below `min_obs` skip. Estimate by RANSAC P3P polished
/// by trimmed pose-only refinement on the consensus subset; when the minimal
/// estimate fails, fall back to trimmed refinement initialized from the poses
/// of the image's most-covisible registered neighbours
/// (`posed_quaternions_wxyz` / `posed_translations` / `posed_indexes`; the
/// fallback is unavailable when they are empty). Score by the all-observation
/// inlier fraction at 3 px; accept at or above `accept_gate`.
///
/// Each image's RANSAC is seeded as a pure function of `(seed, image index)`,
/// so the parallel execution is deterministic and a one-image call matches
/// its batch row bit for bit.
///
/// A `points` row whose first coordinate is finite and another is not, and an
/// observation whose pixel is not finite, are read as they are: neither is
/// within 3 px of anything, so each counts against its image's inlier
/// fraction.
///
/// # Errors
///
/// A [`BatchResectionError`], before anything is computed, when
/// `image_indexes` or `positions_xy` is not as long as `cluster_indexes`,
/// `posed_quaternions_wxyz` or `posed_translations` is not as long as
/// `posed_indexes`, `cluster_indexes` decreases or names a cluster `points`
/// has no row for, an image index is [`MAX_RESECTION_IMAGES`] or more,
/// `posed_indexes` names an image twice, a registered pose is not finite or
/// its quaternion has zero norm, `camera` carries a rolling shutter the
/// projection cannot apply, or `options.accept_gate` is not in `0..=1`.
/// [`BatchResectionError::OutOfMemory`] when the allocator refuses one of
/// the arrays that hold an entry per image.
#[allow(clippy::too_many_arguments)]
pub fn resect_images_batch(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],
    image_list: &[u32],
    posed_quaternions_wxyz: &[[f64; 4]],
    posed_translations: &[[f64; 3]],
    posed_indexes: &[u32],
    options: &ResectOptions,
) -> Result<BatchResection, BatchResectionError> {
    check_fraction_option("accept_gate", options.accept_gate)?;
    let n_img = check_resection_inputs(
        cluster_indexes,
        image_indexes,
        positions_xy,
        camera,
        points,
        image_list,
        &PosedPoses {
            quaternions_wxyz: ("posed_quaternions_wxyz", posed_quaternions_wxyz),
            translations: ("posed_translations", posed_translations),
            posed_indexes,
        },
    )?;
    resect_checked_images(
        cluster_indexes,
        image_indexes,
        positions_xy,
        camera,
        points,
        image_list,
        posed_quaternions_wxyz,
        posed_translations,
        posed_indexes,
        options,
        n_img,
    )
}

/// What [`resect_images_batch`] refuses: input that does not fit, or
/// per-image arrays it cannot allocate. `verify_poses` and `repair_poses`
/// take the same observations, points and registered poses and refuse them by
/// the same rules, inside their own
/// [`PoseVerificationError`](crate::geometry::pose_verification::PoseVerificationError).
#[derive(Debug, Clone, PartialEq)]
pub enum BatchResectionError {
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
    /// `cluster_indexes[index]` is not below the number of `points` rows.
    ClusterIndex {
        /// The first such observation.
        index: usize,
        /// The cluster it names.
        cluster: u32,
        /// The number of `points` rows.
        point_count: usize,
    },
    /// `array[index]` is an image index of [`MAX_RESECTION_IMAGES`] or
    /// more. The call keeps arrays with an entry for every image index up to
    /// the largest one it is given, and that constant is the most entries it
    /// asks for.
    ImageIndexTooLarge {
        /// The array holding the index: `image_indexes`, `image_list` or
        /// `posed_indexes`.
        array: &'static str,
        /// The first such entry.
        index: usize,
        /// The image it names.
        image: u32,
    },
    /// `posed_indexes[index]` is an image an earlier entry already names, so
    /// the image would have two poses.
    PosedIndexRepeats {
        /// The first entry that repeats an earlier one.
        index: usize,
        /// The image it names.
        image: u32,
    },
    /// The registered pose at `index` is not a pose: a quaternion or
    /// translation component is not finite, or the quaternion's norm is zero
    /// or not finite.
    InvalidPose {
        /// The first such pose.
        index: usize,
    },
    /// The camera carries a rolling shutter the projection cannot apply
    /// (`CameraIntrinsics::check_rolling_shutter`), with the reason.
    Camera(String),
    /// The option named is an inlier fraction and its value is NaN or
    /// outside `0..=1`.
    FractionOption {
        /// The option's field name.
        option: &'static str,
        /// Its value.
        value: f64,
    },
    /// An array with one entry for each of `image_count` images could not be
    /// allocated.
    OutOfMemory {
        /// One more than the largest image index the call was given.
        image_count: usize,
    },
}

impl std::fmt::Display for BatchResectionError {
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
            Self::ClusterIndex {
                index,
                cluster,
                point_count,
            } => write!(
                f,
                "cluster_indexes[{index}] is {cluster}, and there are {point_count} points"
            ),
            Self::ImageIndexTooLarge {
                array,
                index,
                image,
            } => write!(
                f,
                "{array}[{index}] is {image}, and an image index must be below \
                 {MAX_RESECTION_IMAGES}"
            ),
            Self::PosedIndexRepeats { index, image } => write!(
                f,
                "posed_indexes[{index}] is {image}, which an earlier entry already names"
            ),
            Self::InvalidPose { index } => write!(
                f,
                "the registered pose {index} has a component that is not finite or a \
                 quaternion of zero norm"
            ),
            Self::Camera(reason) => write!(f, "camera: {reason}"),
            Self::FractionOption { option, value } => {
                write!(f, "{option} is {value}, and must be between 0 and 1")
            }
            Self::OutOfMemory { image_count } => write!(
                f,
                "could not allocate the per-image arrays of {image_count} images"
            ),
        }
    }
}

impl std::error::Error for BatchResectionError {}

/// The registered poses of a call, with the names its two pose arrays have
/// in that call's signature (`posed_indexes` has the same name in all three).
pub(crate) struct PosedPoses<'a> {
    /// `(name, rows)` of the world-to-camera rotations (WXYZ).
    pub(crate) quaternions_wxyz: (&'static str, &'a [[f64; 4]]),
    /// `(name, rows)` of the world-to-camera translations.
    pub(crate) translations: (&'static str, &'a [[f64; 3]]),
    /// The image each pose belongs to.
    pub(crate) posed_indexes: &'a [u32],
}

/// `Err` when `value`, the inlier-fraction option `option`, is NaN or
/// outside `0..=1`.
pub(crate) fn check_fraction_option(
    option: &'static str,
    value: f64,
) -> Result<(), BatchResectionError> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(BatchResectionError::FractionOption { option, value })
    }
}

/// A `Vec` of `image_count` copies of `value`, one for each image, or
/// [`BatchResectionError::OutOfMemory`] when the allocator refuses it.
pub(crate) fn per_image<T: Clone>(
    value: T,
    image_count: usize,
) -> Result<Vec<T>, BatchResectionError> {
    let mut values: Vec<T> = Vec::new();
    values
        .try_reserve_exact(image_count)
        .map_err(|_| BatchResectionError::OutOfMemory { image_count })?;
    values.resize(image_count, value);
    Ok(values)
}

/// `Err` when an entry of `images`, the array named `array`, is
/// [`MAX_RESECTION_IMAGES`] or more.
fn check_image_indexes(array: &'static str, images: &[u32]) -> Result<(), BatchResectionError> {
    match images
        .iter()
        .position(|&i| i as usize >= MAX_RESECTION_IMAGES)
    {
        Some(index) => Err(BatchResectionError::ImageIndexTooLarge {
            array,
            index,
            image: images[index],
        }),
        None => Ok(()),
    }
}

/// The one check of the observations, points, camera and registered poses
/// that [`resect_images_batch`], `verify_poses` and `repair_poses` share:
/// every rule of [`BatchResectionError`] but the option's. Returns the image
/// count, one more than the largest image index among the observations,
/// `image_list` and the registered images (0 when there is none), which is
/// at most [`MAX_RESECTION_IMAGES`].
pub(crate) fn check_resection_inputs(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],
    image_list: &[u32],
    posed: &PosedPoses<'_>,
) -> Result<usize, BatchResectionError> {
    let n_obs = cluster_indexes.len();
    let n_posed = posed.posed_indexes.len();
    for (array, len, reference, expected) in [
        (
            "image_indexes",
            image_indexes.len(),
            "cluster_indexes",
            n_obs,
        ),
        ("positions_xy", positions_xy.len(), "cluster_indexes", n_obs),
        (
            posed.quaternions_wxyz.0,
            posed.quaternions_wxyz.1.len(),
            "posed_indexes",
            n_posed,
        ),
        (
            posed.translations.0,
            posed.translations.1.len(),
            "posed_indexes",
            n_posed,
        ),
    ] {
        if len != expected {
            return Err(BatchResectionError::Length {
                array,
                len,
                reference,
                expected,
            });
        }
    }
    if let Some(index) = cluster_indexes.windows(2).position(|w| w[0] > w[1]) {
        return Err(BatchResectionError::ClusterIndexesDecrease { index: index + 1 });
    }
    if let Some(index) = cluster_indexes
        .iter()
        .position(|&c| c as usize >= points.len())
    {
        return Err(BatchResectionError::ClusterIndex {
            index,
            cluster: cluster_indexes[index],
            point_count: points.len(),
        });
    }
    // `verify_poses` passes its `posed_indexes` as `image_list` too, and has
    // no argument of that name, so the registered images are checked first.
    check_image_indexes("image_indexes", image_indexes)?;
    check_image_indexes("posed_indexes", posed.posed_indexes)?;
    check_image_indexes("image_list", image_list)?;
    let n_img = image_indexes
        .iter()
        .chain(image_list)
        .chain(posed.posed_indexes)
        .map(|&i| i as usize + 1)
        .max()
        .unwrap_or(0);

    let mut seen = per_image(false, n_img)?;
    for (index, &image) in posed.posed_indexes.iter().enumerate() {
        if std::mem::replace(&mut seen[image as usize], true) {
            return Err(BatchResectionError::PosedIndexRepeats { index, image });
        }
    }
    let is_pose = |q: &[f64; 4], t: &[f64; 3]| {
        let norm = q.iter().map(|c| c * c).sum::<f64>().sqrt();
        norm.is_finite() && norm > 0.0 && t.iter().all(|c| c.is_finite())
    };
    if let Some(index) = posed
        .quaternions_wxyz
        .1
        .iter()
        .zip(posed.translations.1)
        .position(|(q, t)| !is_pose(q, t))
    {
        return Err(BatchResectionError::InvalidPose { index });
    }
    camera
        .check_rolling_shutter()
        .map_err(BatchResectionError::Camera)?;
    Ok(n_img)
}

/// [`resect_images_batch`] on arrays and options already checked, with
/// `n_img` the image count [`check_resection_inputs`] returned for them.
/// `Err` is [`BatchResectionError::OutOfMemory`] alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resect_checked_images(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    camera: &CameraIntrinsics,
    points: &[[f64; 3]],
    image_list: &[u32],
    posed_quaternions_wxyz: &[[f64; 4]],
    posed_translations: &[[f64; 3]],
    posed_indexes: &[u32],
    options: &ResectOptions,
    n_img: usize,
) -> Result<BatchResection, BatchResectionError> {
    let n_cl = points.len();

    let mut image_obs: Vec<Vec<usize>> = per_image(Vec::new(), n_img)?;
    for (k, &i) in image_indexes.iter().enumerate() {
        image_obs[i as usize].push(k);
    }
    let covis = build_covisibility(cluster_indexes, image_indexes, n_img, n_cl);

    let mut posed = per_image(false, n_img)?;
    let mut posed_quats = per_image(UnitQuaternion::identity(), n_img)?;
    let mut posed_trans = per_image(Vector3::zeros(), n_img)?;
    for (k, &i) in posed_indexes.iter().enumerate() {
        let q = posed_quaternions_wxyz[k];
        posed_quats[i as usize] =
            UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
        posed_trans[i as usize] = Vector3::new(
            posed_translations[k][0],
            posed_translations[k][1],
            posed_translations[k][2],
        );
        posed[i as usize] = true;
    }
    let posed_idx: Vec<u32> = (0..n_img as u32).filter(|&j| posed[j as usize]).collect();

    let results: Vec<(UnitQuaternion<f64>, Vector3<f64>, f64, bool)> = image_list
        .par_iter()
        .map(|&j| {
            let ju = j as usize;
            // Every finite row is read as a position: the caller keeps no
            // at-infinity flags here.
            let gathered = gather_rows(
                image_obs[ju].iter().copied(),
                cluster_indexes,
                positions_xy,
                points,
                |_| false,
            );
            let (uv, world) = (gathered.uv, gathered.points);
            if uv.len() < options.min_obs {
                return (UnitQuaternion::identity(), Vector3::zeros(), 0.0, false);
            }
            // A keypoint the lens maps no ray to has a `NaN` bearing, which
            // the resection never counts as an inlier.
            let bearings: Vec<Vector3<f64>> = uv
                .iter()
                .map(|p| Vector3::from(camera.pixel_to_ray(p[0], p[1]).unwrap_or([f64::NAN; 3])))
                .collect();
            let inits: Vec<(UnitQuaternion<f64>, Vector3<f64>)> = match &covis {
                Some(c) => c
                    .rank_by_covisibility(j, &posed_idx)
                    .expect("the matrix covers the n_img images j and posed_idx index")
                    .into_iter()
                    .take(BATCH_FALLBACK_INITS)
                    .map(|n| (posed_quats[n as usize], posed_trans[n as usize]))
                    .collect(),
                None => posed_idx
                    .iter()
                    .take(BATCH_FALLBACK_INITS)
                    .map(|&n| (posed_quats[n as usize], posed_trans[n as usize]))
                    .collect(),
            };
            match resect_one(
                camera,
                &uv,
                &world,
                &bearings,
                &inits,
                &ResectPoseOptions {
                    min_consensus: P3P_MIN_CONSENSUS_BATCH,
                    seed: per_image_seed(options.seed, j),
                    refine_on_consensus: true,
                },
            ) {
                Some(out) => {
                    let accepted = out.inlier_fraction >= options.accept_gate;
                    (out.rotation, out.translation, out.inlier_fraction, accepted)
                }
                None => (UnitQuaternion::identity(), Vector3::zeros(), 0.0, false),
            }
        })
        .collect();

    let mut quaternions_wxyz = Vec::with_capacity(results.len());
    let mut translations = Vec::with_capacity(results.len());
    let mut inlier_fractions = Vec::with_capacity(results.len());
    let mut accepted = Vec::with_capacity(results.len());
    for (r, t, inl, acc) in results {
        let q = r.into_inner();
        quaternions_wxyz.push([q.w, q.i, q.j, q.k]);
        translations.push([t.x, t.y, t.z]);
        inlier_fractions.push(inl);
        accepted.push(acc);
    }
    Ok(BatchResection {
        quaternions_wxyz,
        translations,
        inlier_fractions,
        accepted,
    })
}

#[cfg(test)]
mod tests;
