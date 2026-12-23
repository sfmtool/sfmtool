// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Resection of images one at a time, the image with the most correspondences
//! first ([`resect_images_most_correspondences_first`]): the registration of a
//! growth loop between two of its adjustments, built from the growth steps and
//! the ladder behind `resect_pose`. See
//! `specs/core/geometry/most-correspondences-first-resection.md`.

use nalgebra::{UnitQuaternion, Vector3};

use super::steps::{
    check_image_indexes, check_length, check_point_at_infinity, check_point_indexes,
    count_finite_point_observations, fill_unplaced_points, gather_rows, GrowthStepError,
    ImageCorrespondences,
};
use super::{resect_one, GROW_FALLBACK_INITS};
use crate::features::cluster_match::covisibility::ClusterCovisibility;
use crate::geometry::resect_pose::ResectPoseOptions;
use crate::numeric::median;
use crate::progress::{Cancelled, Progress};
use crate::CameraIntrinsics;

/// Options for [`resect_images_most_correspondences_first`].
#[derive(Clone, Debug)]
pub struct MostCorrespondencesFirstOptions {
    /// The call stops when the candidate with the most correspondences has
    /// fewer than this many. A candidate with none is never resected, so 0
    /// acts as 1.
    pub min_correspondences: usize,
    /// A resection whose inlier fraction is below `accept_gate ×` the median
    /// of the accepted inlier fractions (the caller's and this call's) is
    /// rejected. With no accepted fraction yet, nothing is gated. Finite and
    /// not negative.
    pub accept_gate: f64,
    /// The call stops once it has resected this many images; `None` for no
    /// limit.
    pub max_resected: Option<usize>,
    /// When RANSAC gives no usable consensus, the resection refines from the
    /// poses of up to this many posed images, those sharing the most points
    /// with the image first; 0 tries no pose.
    pub max_init_poses: usize,
    /// The options of each resection, the seed included: every image is
    /// resected with the same seed.
    pub resect_pose: ResectPoseOptions,
}

impl Default for MostCorrespondencesFirstOptions {
    fn default() -> Self {
        Self {
            min_correspondences: 8,
            accept_gate: 0.35,
            max_resected: None,
            max_init_poses: GROW_FALLBACK_INITS,
            resect_pose: ResectPoseOptions::default(),
        }
    }
}

/// What [`resect_images_most_correspondences_first`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MostCorrespondencesFirstResection {
    /// The images it posed, in the order it posed them.
    pub resected: Vec<u32>,
    /// The inlier fraction of each resected image's pose, parallel to
    /// `resected`: the share of its correspondences, when it was resected,
    /// within 3 px.
    pub inlier_fractions: Vec<f64>,
    /// The images it tried and did not pose, in the order it tried them:
    /// the resection gave no pose, or a pose under the gate. It tries none of
    /// them again.
    pub rejected: Vec<u32>,
    /// `true` when it stopped because it had resected `max_resected` images;
    /// `false` when no candidate was left with `min_correspondences`
    /// correspondences.
    pub limit_reached: bool,
}

/// Resect images one at a time against the points, the image with the most
/// correspondences first, triangulating the points each new pose places.
///
/// - `point_indexes`, `image_indexes`, `uv`: the observations, with
///   `point_indexes` nondecreasing, so that each point's observations are one
///   contiguous run.
/// - `images`: per image, whether it is a candidate; `None` makes every image
///   one. A posed image is never a candidate.
/// - `quaternions`, `translations`, `posed`: one world-to-camera pose per
///   image (canonical frame) and whether the image is posed; a resected image
///   is written and marked posed. The pose of an image that is not posed is
///   not read.
/// - `points`, `point_at_infinity`: one row per point and whether it is a
///   direction, as [`triangulate_unplaced_points`](super::triangulate_unplaced_points)
///   takes them, changed in place by the triangulation after each resection.
/// - `accepted_inlier_fractions`: the inlier fractions the caller has already
///   accepted, which the gate's median starts from.
/// - `covisibility`: the shared-point counts of the images, which rank the
///   posed images whose poses a failed RANSAC refines from; `None` without
///   them.
///
/// Each round counts the candidates' observations of finite points
/// ([`count_observations_of_finite_points`](super::count_observations_of_finite_points)),
/// takes the candidate with the largest count (the lowest index among ties)
/// and stops when that count is under `options.min_correspondences`. It
/// gathers the image's correspondences
/// ([`gather_image_correspondences`](super::gather_image_correspondences))
/// and resects them by the ladder of
/// [`resect_pose`](crate::geometry::resect_pose::resect_pose) with
/// `options.resect_pose`, the initial poses being those of the posed images
/// that share the most points with the image. A resection that gives no pose,
/// or an inlier fraction under `options.accept_gate ×` the median of the
/// accepted fractions, rejects the image; otherwise the image is posed, its
/// fraction accepted, and the unplaced points that two or more posed images
/// now see are triangulated
/// ([`triangulate_unplaced_points`](super::triangulate_unplaced_points)). The
/// call stops when it has resected `options.max_resected` images.
///
/// Only finite points take part in the count and the gathering; a direction
/// is left as it is. Deterministic: the same inputs give the same output.
///
/// `progress` receives, after each resected image, the count of posed images
/// of all images, in the unit `image`, and is checked for cancellation before
/// each candidate.
///
/// # Errors
///
/// A [`GrowthStepError`], before anything is computed, when `image_indexes`
/// or `uv` is not as long as `point_indexes`, `translations`, `posed` or
/// `images` is not as long as `quaternions`, `point_at_infinity` is not as
/// long as `points`, an index is not below its count, `point_indexes`
/// decreases, `camera` carries a rolling shutter the projection cannot apply,
/// `covisibility` covers another number of images, a posed image's pose has a
/// component that is not finite, `options.accept_gate` is negative or not
/// finite, or an accepted inlier fraction is not in `0..=1`;
/// [`GrowthStepError::Cancelled`] when `progress` was cancelled, with the
/// images resected until then posed in the arrays.
#[allow(clippy::too_many_arguments)]
pub fn resect_images_most_correspondences_first(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    images: Option<&[bool]>,
    quaternions: &mut [UnitQuaternion<f64>],
    translations: &mut [Vector3<f64>],
    posed: &mut [bool],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&mut [bool]>,
    accepted_inlier_fractions: &[f64],
    covisibility: Option<&ClusterCovisibility>,
    options: &MostCorrespondencesFirstOptions,
    progress: &Progress<'_>,
) -> Result<MostCorrespondencesFirstResection, GrowthStepError> {
    let n_obs = point_indexes.len();
    let image_count = quaternions.len();
    check_length("image_indexes", image_indexes.len(), "point_indexes", n_obs)?;
    check_length("uv", uv.len(), "point_indexes", n_obs)?;
    check_length(
        "translations",
        translations.len(),
        "quaternions",
        image_count,
    )?;
    check_length("posed", posed.len(), "quaternions", image_count)?;
    if let Some(images) = images {
        check_length("images", images.len(), "quaternions", image_count)?;
    }
    check_point_at_infinity(point_at_infinity.as_deref(), points.len())?;
    check_point_indexes(point_indexes, points.len())?;
    check_image_indexes(image_indexes, image_count)?;
    if let Some(index) = point_indexes.windows(2).position(|w| w[0] > w[1]) {
        return Err(GrowthStepError::PointIndexesDecrease { index: index + 1 });
    }
    camera
        .check_rolling_shutter()
        .map_err(GrowthStepError::Camera)?;
    if let Some(covisibility) = covisibility {
        if covisibility.num_images() != image_count {
            return Err(GrowthStepError::CovisibilityImageCount {
                covisibility_images: covisibility.num_images(),
                image_count,
            });
        }
    }
    let finite = |x: &[f64]| x.iter().all(|c| c.is_finite());
    if let Some(image) = (0..image_count).find(|&i| {
        posed[i]
            && !(finite(quaternions[i].coords.as_slice()) && finite(translations[i].as_slice()))
    }) {
        return Err(GrowthStepError::NonFinitePose { image });
    }
    if !(options.accept_gate.is_finite() && options.accept_gate >= 0.0) {
        return Err(GrowthStepError::AcceptGate {
            value: options.accept_gate,
        });
    }
    if let Some(index) = accepted_inlier_fractions
        .iter()
        .position(|f| !(0.0..=1.0).contains(f))
    {
        return Err(GrowthStepError::AcceptedInlierFraction {
            index,
            value: accepted_inlier_fractions[index],
        });
    }
    progress.check_cancel()?;

    let mut image_rows: Vec<Vec<usize>> = vec![Vec::new(); image_count];
    for (k, &i) in image_indexes.iter().enumerate() {
        image_rows[i as usize].push(k);
    }
    Ok(resect_checked_most_correspondences_first(
        camera,
        point_indexes,
        image_indexes,
        uv,
        &image_rows,
        images,
        quaternions,
        translations,
        posed,
        points,
        point_at_infinity,
        accepted_inlier_fractions,
        covisibility,
        options,
        progress,
    )?)
}

/// [`resect_images_most_correspondences_first`] on checked arrays and
/// options, with `image_rows` each image's observation rows in ascending
/// order. `Err` is a cancellation alone.
#[allow(clippy::too_many_arguments)]
pub(super) fn resect_checked_most_correspondences_first(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    image_rows: &[Vec<usize>],
    images: Option<&[bool]>,
    quaternions: &mut [UnitQuaternion<f64>],
    translations: &mut [Vector3<f64>],
    posed: &mut [bool],
    points: &mut [[f64; 3]],
    mut point_at_infinity: Option<&mut [bool]>,
    accepted_inlier_fractions: &[f64],
    covisibility: Option<&ClusterCovisibility>,
    options: &MostCorrespondencesFirstOptions,
    progress: &Progress<'_>,
) -> Result<MostCorrespondencesFirstResection, Cancelled> {
    let image_count = posed.len();
    let mut candidate: Vec<bool> = (0..image_count)
        .map(|i| !posed[i] && images.is_none_or(|flags| flags[i]))
        .collect();
    let mut gate_fractions = accepted_inlier_fractions.to_vec();
    let mut posed_count = posed.iter().filter(|&&p| p).count();
    let mut out = MostCorrespondencesFirstResection::default();
    loop {
        if options
            .max_resected
            .is_some_and(|limit| out.resected.len() >= limit)
        {
            out.limit_reached = true;
            break;
        }
        progress.check_cancel()?;
        let at_infinity = point_at_infinity.as_deref();
        let is_direction = |c: usize| at_infinity.is_some_and(|flags| flags[c]);
        let counts = count_finite_point_observations(
            point_indexes,
            image_indexes,
            points,
            is_direction,
            |i| candidate[i],
            image_count,
        );
        // The candidate with the largest count, the lowest index among ties.
        let mut image = 0;
        let mut count = 0;
        for (i, &c) in counts.iter().enumerate() {
            if c > count {
                (image, count) = (i, c);
            }
        }
        if count == 0 || count < options.min_correspondences {
            break;
        }

        candidate[image] = false;
        let (found, bearings) = gather_for_resection(
            camera,
            &image_rows[image],
            point_indexes,
            uv,
            points,
            is_direction,
        );
        let inits = init_poses(
            covisibility,
            image,
            options.max_init_poses,
            posed,
            quaternions,
            translations,
        );
        let resection = resect_one(
            camera,
            &found.uv,
            &found.points,
            &bearings,
            &inits,
            &options.resect_pose,
        );
        let Some(resection) = resection.filter(|r| {
            gate_fractions.is_empty()
                || r.inlier_fraction >= options.accept_gate * median(&gate_fractions)
        }) else {
            out.rejected.push(image as u32);
            continue;
        };

        gate_fractions.push(resection.inlier_fraction);
        out.resected.push(image as u32);
        out.inlier_fractions.push(resection.inlier_fraction);
        quaternions[image] = resection.rotation;
        translations[image] = resection.translation;
        posed[image] = true;
        let flags = point_at_infinity.as_deref_mut();
        match flags {
            Some(flags) => fill_unplaced_points(
                camera,
                point_indexes,
                image_indexes,
                uv,
                posed,
                quaternions,
                translations,
                points,
                |c| flags[c] = false,
            ),
            None => fill_unplaced_points(
                camera,
                point_indexes,
                image_indexes,
                uv,
                posed,
                quaternions,
                translations,
                points,
                |_| {},
            ),
        };
        posed_count += 1;
        progress.count(posed_count as u64, Some(image_count as u64), "image");
    }
    Ok(out)
}

/// One image's correspondences, gathered from its observation `rows`
/// ([`gather_image_correspondences`](super::gather_image_correspondences)),
/// with the bearing of each observed pixel.
fn gather_for_resection(
    camera: &CameraIntrinsics,
    rows: &[usize],
    point_indexes: &[u32],
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    is_direction: impl Fn(usize) -> bool,
) -> (ImageCorrespondences, Vec<Vector3<f64>>) {
    let found = gather_rows(
        rows.iter().copied(),
        point_indexes,
        uv,
        points,
        is_direction,
    );
    let bearings = found
        .uv
        .iter()
        // A keypoint the lens maps no ray to has a `NaN` bearing, which the
        // resection never counts as an inlier.
        .map(|p| Vector3::from(camera.pixel_to_ray(p[0], p[1]).unwrap_or([f64::NAN; 3])))
        .collect();
    (found, bearings)
}

/// The poses a resection of `image` refines from when RANSAC gives no usable
/// consensus: those of up to `max` posed images, ranked by how many points
/// they share with `image` (ties by index, an image sharing none left out);
/// when that leaves none, as without `covisibility`, the pose of the posed
/// image with the lowest index. None when `max` is 0.
///
/// `image` is below `posed.len()`, and `covisibility` covers that many
/// images.
pub(super) fn init_poses(
    covisibility: Option<&ClusterCovisibility>,
    image: usize,
    max: usize,
    posed: &[bool],
    quaternions: &[UnitQuaternion<f64>],
    translations: &[Vector3<f64>],
) -> Vec<(UnitQuaternion<f64>, Vector3<f64>)> {
    if max == 0 {
        return Vec::new();
    }
    let posed_images: Vec<u32> = (0..posed.len() as u32)
        .filter(|&j| posed[j as usize])
        .collect();
    let mut chosen: Vec<u32> = match covisibility {
        Some(c) => c
            .rank_by_covisibility(image as u32, &posed_images)
            .expect("the matrix covers the images posed has an entry for")
            .into_iter()
            .take(max)
            .collect(),
        None => Vec::new(),
    };
    if chosen.is_empty() {
        chosen = posed_images.iter().take(1).copied().collect();
    }
    chosen
        .iter()
        .map(|&j| (quaternions[j as usize], translations[j as usize]))
        .collect()
}

#[cfg(test)]
mod tests;
