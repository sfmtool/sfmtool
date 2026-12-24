// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image pair graph utilities for computing covisibility and frustum intersection pairs.
//!
//! This module provides functions for identifying which image pairs should be
//! matched based on either:
//! 1. Covisibility - images that share 3D points in the reconstruction
//! 2. Frustum intersection - images whose view frustums overlap in 3D space
//!
//! See `specs/core/analysis/image-pair-graph.md`.

use std::cmp::Reverse;
use std::collections::HashMap;

use nalgebra::{Quaternion, UnitQuaternion};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::camera::frustum;
use crate::reconstruction::SfmrReconstruction;

/// Compute camera viewing directions from world-to-camera quaternions in the
/// canonical `.sfmr` convention (camera looks down **−Z**, +Y up).
///
/// For each quaternion, builds a rotation matrix `R_cam_from_world`, transposes to get
/// `R_world_from_cam`, then computes `direction = R_world_from_cam · (0, 0, −1)
/// = −column(2)` — the world-space viewing direction of a −Z-forward camera.
/// (Sign locked by `camera_direction_sign_*` tests: an identity pose views
/// along world −Z; the canonical look-at fixture views toward its target.)
///
/// # Arguments
/// * `quaternions_wxyz` - Flat slice of `N*4` values `[w0,x0,y0,z0, w1,...]`
/// * `num_images` - Number of images N
///
/// # Returns
/// Flat `Vec<f64>` of `N*3` normalized direction vectors.
pub fn compute_camera_directions(quaternions_wxyz: &[f64], num_images: usize) -> Vec<f64> {
    debug_assert_eq!(quaternions_wxyz.len(), num_images * 4);

    let mut directions = vec![0.0; num_images * 3];

    for img_idx in 0..num_images {
        let qo = img_idx * 4;
        let quat = UnitQuaternion::new_normalize(Quaternion::new(
            quaternions_wxyz[qo],
            quaternions_wxyz[qo + 1],
            quaternions_wxyz[qo + 2],
            quaternions_wxyz[qo + 3],
        ));

        let r_cam_from_world = quat.to_rotation_matrix();
        let r_world_from_cam = r_cam_from_world.transpose();

        // The canonical camera looks down −Z in camera space, so
        // direction = R_world_from_cam · (0, 0, −1) = −column(2).
        let col2 = r_world_from_cam.matrix().column(2);
        let mut dir = [-col2[0], -col2[1], -col2[2]];

        // Normalize
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if norm > 0.0 {
            dir[0] /= norm;
            dir[1] /= norm;
            dir[2] /= norm;
        }

        let do_ = img_idx * 3;
        directions[do_] = dir[0];
        directions[do_ + 1] = dir[1];
        directions[do_ + 2] = dir[2];
    }

    directions
}

/// Build covisibility pairs from track observations.
///
/// Finds all image pairs that share 3D points, filtered by camera viewing angle.
///
/// # Arguments
/// * `quaternions_wxyz` - Flat `N*4` slice of quaternions in WXYZ format
/// * `num_images` - Number of images
/// * `track_point_indexes` - Point ID for each observation
/// * `track_image_indexes` - Image index for each observation
/// * `angle_threshold_deg` - Max angle between camera directions (90.0 typical)
///
/// # Returns
/// `Vec<(u32, u32, u32)>` of `(img_i, img_j, shared_count)`, sorted by
/// `shared_count` descending.
///
/// # Errors
/// [`ImagePairGraphError::ArrayLength`] when `quaternions_wxyz` does not hold
/// `num_images * 4` values, [`ImagePairGraphError::TrackColumnLength`] when
/// the two track columns differ in length, and
/// [`ImagePairGraphError::ImageIndexOutOfRange`] when an image index is
/// `num_images` or more.
pub fn build_covisibility_pairs(
    quaternions_wxyz: &[f64],
    num_images: usize,
    track_point_indexes: &[u32],
    track_image_indexes: &[u32],
    angle_threshold_deg: f64,
) -> Result<Vec<(u32, u32, u32)>, ImagePairGraphError> {
    check_array_length("quaternions_wxyz", quaternions_wxyz.len(), num_images, 4)?;
    if track_point_indexes.len() != track_image_indexes.len() {
        return Err(ImagePairGraphError::TrackColumnLength {
            track_point_indexes: track_point_indexes.len(),
            track_image_indexes: track_image_indexes.len(),
        });
    }
    if let Some(&image) = track_image_indexes
        .iter()
        .find(|&&image| image as usize >= num_images)
    {
        return Err(ImagePairGraphError::ImageIndexOutOfRange { image, num_images });
    }

    // Step 1: Build mapping from point_id -> list of image_ids
    let mut point_to_images: HashMap<u32, Vec<u32>> = HashMap::new();
    for (obs_idx, &point_id) in track_point_indexes.iter().enumerate() {
        let image_id = track_image_indexes[obs_idx];
        point_to_images.entry(point_id).or_default().push(image_id);
    }

    // Step 2: For each point, count covisibility between all pairs
    let mut covis: HashMap<(u32, u32), u32> = HashMap::new();

    for image_list in point_to_images.values() {
        let mut unique_images: Vec<u32> = image_list.clone();
        unique_images.sort_unstable();
        unique_images.dedup();

        for i in 0..unique_images.len() {
            for j in (i + 1)..unique_images.len() {
                let key = (unique_images[i], unique_images[j]);
                *covis.entry(key).or_insert(0) += 1;
            }
        }
    }

    // Step 3: Compute camera directions
    let directions = compute_camera_directions(quaternions_wxyz, num_images);

    // Step 4: Filter by angle and collect pairs
    let cos_threshold = angle_threshold_deg.to_radians().cos();

    let mut pairs: Vec<(u32, u32, u32)> = covis
        .into_iter()
        .filter(|&((img_i, img_j), _)| {
            let oi = img_i as usize * 3;
            let oj = img_j as usize * 3;
            let dot = directions[oi] * directions[oj]
                + directions[oi + 1] * directions[oj + 1]
                + directions[oi + 2] * directions[oj + 2];
            dot >= cos_threshold
        })
        .map(|((i, j), count)| (i, j, count))
        .collect();

    // Step 5: Sort by count descending
    pairs.sort_by_key(|p| Reverse(p.2));

    Ok(pairs)
}

/// Estimate Z value at given percentile from histogram.
///
/// Computes the cumulative sum, finds the bin containing the target count
/// (`percentile / 100 * total`), and returns the bin center value via
/// linear interpolation.
///
/// # Arguments
/// * `hist_counts` - Histogram bin counts
/// * `min_z` - Minimum Z value (left edge of first bin)
/// * `max_z` - Maximum Z value (right edge of last bin)
/// * `percentile` - Percentile to estimate (0-100)
pub fn estimate_z_from_histogram(
    hist_counts: &[u32],
    min_z: f64,
    max_z: f64,
    percentile: f64,
) -> f64 {
    let total_count: u64 = hist_counts.iter().map(|&c| c as u64).sum();
    if total_count == 0 {
        return (min_z + max_z) / 2.0;
    }

    // Compute cumulative distribution and find bin containing target
    let target_count = (percentile / 100.0) * total_count as f64;

    let mut cumsum: u64 = 0;
    let mut bin_idx = hist_counts.len() - 1;
    for (i, &count) in hist_counts.iter().enumerate() {
        cumsum += count as u64;
        if cumsum as f64 >= target_count {
            bin_idx = i;
            break;
        }
    }

    // Linear interpolation at bin center
    let num_bins = hist_counts.len();
    let bin_width = (max_z - min_z) / num_bins as f64;
    min_z + (bin_idx as f64 + 0.5) * bin_width
}

/// Build frustum intersection pairs using Monte Carlo volume estimation.
///
/// Uses rayon for parallel pair comparison. Each thread gets a deterministic
/// RNG seeded from `seed + i`.
///
/// # Arguments
/// * `quaternions_wxyz` - Flat `N*4` slice of quaternions in WXYZ format
/// * `translations` - Flat `N*3` slice of camera translations
/// * `num_images` - Number of images N
/// * `fx`, `fy`, `cx`, `cy` - Per-image camera intrinsics (length N each)
/// * `widths`, `heights` - Per-image dimensions (length N each)
/// * `histogram_counts` - Flat `N*num_bins` slice of depth histogram counts
/// * `histogram_min_z`, `histogram_max_z` - Per-image (length N, `f64::NAN` for missing)
/// * `num_bins` - Number of histogram bins per image
/// * `near_percentile`, `far_percentile` - For Z estimation (5.0, 95.0 typical)
/// * `num_samples` - Monte Carlo samples per pair (100 typical)
/// * `angle_threshold_deg` - Max viewing angle (90.0 typical)
/// * `seed` - RNG seed for reproducibility
///
/// # Returns
/// `Vec<(u32, u32, f64)>` of `(img_i, img_j, intersection_volume)` sorted by
/// volume descending.
///
/// # Errors
/// [`ImagePairGraphError::ArrayLength`] when a per-image array does not hold
/// its length above.
#[allow(clippy::too_many_arguments)]
pub fn build_frustum_intersection_pairs(
    quaternions_wxyz: &[f64],
    translations: &[f64],
    num_images: usize,
    fx: &[f64],
    fy: &[f64],
    cx: &[f64],
    cy: &[f64],
    widths: &[u32],
    heights: &[u32],
    histogram_counts: &[u32],
    histogram_min_z: &[f64],
    histogram_max_z: &[f64],
    num_bins: usize,
    near_percentile: f64,
    far_percentile: f64,
    num_samples: usize,
    angle_threshold_deg: f64,
    seed: u64,
) -> Result<Vec<(u32, u32, f64)>, ImagePairGraphError> {
    check_array_length("quaternions_wxyz", quaternions_wxyz.len(), num_images, 4)?;
    check_array_length("translations", translations.len(), num_images, 3)?;
    for (array, len) in [
        ("fx", fx.len()),
        ("fy", fy.len()),
        ("cx", cx.len()),
        ("cy", cy.len()),
        ("widths", widths.len()),
        ("heights", heights.len()),
        ("histogram_min_z", histogram_min_z.len()),
        ("histogram_max_z", histogram_max_z.len()),
    ] {
        check_array_length(array, len, num_images, 1)?;
    }
    check_array_length(
        "histogram_counts",
        histogram_counts.len(),
        num_images,
        num_bins,
    )?;

    // Step 1: Compute camera directions for angle culling
    let directions = compute_camera_directions(quaternions_wxyz, num_images);
    let cos_threshold = angle_threshold_deg.to_radians().cos();

    // Step 2: Pre-compute frustum data for each image
    // Each entry is Option<(corners: [f64; 24], planes: [f64; 24], volume: f64)>
    #[allow(clippy::type_complexity)]
    let frustum_data: Vec<Option<([f64; 24], [f64; 24], f64)>> = (0..num_images)
        .map(|img_idx| {
            // Skip images without depth data
            if histogram_min_z[img_idx].is_nan() {
                return None;
            }

            let min_z = histogram_min_z[img_idx];
            let max_z = histogram_max_z[img_idx];

            // Estimate near/far Z from histogram percentiles
            let hist_slice = &histogram_counts[img_idx * num_bins..(img_idx + 1) * num_bins];

            let mut near_z = estimate_z_from_histogram(hist_slice, min_z, max_z, near_percentile);
            let mut far_z = estimate_z_from_histogram(hist_slice, min_z, max_z, far_percentile);

            // Ensure near < far
            if near_z >= far_z {
                near_z = min_z;
                far_z = max_z;
            }

            // Build rotation and compute camera center
            let qo = img_idx * 4;
            let quat = UnitQuaternion::new_normalize(Quaternion::new(
                quaternions_wxyz[qo],
                quaternions_wxyz[qo + 1],
                quaternions_wxyz[qo + 2],
                quaternions_wxyz[qo + 3],
            ));

            let r_cam_from_world = quat.to_rotation_matrix();
            let r_world_from_cam = r_cam_from_world.transpose();

            // Camera center: C = -R_world_from_cam @ translation
            let to = img_idx * 3;
            let t = nalgebra::Vector3::new(
                translations[to],
                translations[to + 1],
                translations[to + 2],
            );
            let camera_center = -(r_world_from_cam.matrix() * t);

            // Build R_world_from_cam as row-major [f64; 9]
            let rwc = r_world_from_cam.matrix();
            let r_flat: [f64; 9] = [
                rwc[(0, 0)],
                rwc[(0, 1)],
                rwc[(0, 2)],
                rwc[(1, 0)],
                rwc[(1, 1)],
                rwc[(1, 2)],
                rwc[(2, 0)],
                rwc[(2, 1)],
                rwc[(2, 2)],
            ];

            let center: [f64; 3] = [camera_center[0], camera_center[1], camera_center[2]];

            let corners = frustum::compute_frustum_corners(
                &center,
                &r_flat,
                fx[img_idx],
                fy[img_idx],
                cx[img_idx],
                cy[img_idx],
                widths[img_idx],
                heights[img_idx],
                near_z,
                far_z,
            );
            let planes = frustum::compute_frustum_planes(&center, &corners);
            let volume = frustum::compute_frustum_volume(
                widths[img_idx],
                heights[img_idx],
                fx[img_idx],
                fy[img_idx],
                near_z,
                far_z,
            );

            Some((corners, planes, volume))
        })
        .collect();

    // Step 3: Parallel pair loop with rayon
    let mut pairs: Vec<(u32, u32, f64)> = (0..num_images)
        .into_par_iter()
        .flat_map(|i| {
            let mut rng = StdRng::seed_from_u64(seed.wrapping_add(i as u64));
            let mut local_pairs = Vec::new();

            let frustum_i = match &frustum_data[i] {
                Some(fd) => fd,
                None => return local_pairs,
            };

            let (corners_i, planes_i, volume_i) = frustum_i;

            #[allow(clippy::needless_range_loop)]
            for j in (i + 1)..num_images {
                let frustum_j = match &frustum_data[j] {
                    Some(fd) => fd,
                    None => continue,
                };

                let (corners_j, planes_j, volume_j) = frustum_j;

                // Angle culling
                let oi = i * 3;
                let oj = j * 3;
                let dot = directions[oi] * directions[oj]
                    + directions[oi + 1] * directions[oj + 1]
                    + directions[oi + 2] * directions[oj + 2];
                if dot < cos_threshold {
                    continue;
                }

                // Separating plane test
                if !frustum::frustums_can_intersect(corners_i, planes_i, corners_j, planes_j) {
                    continue;
                }

                // Monte Carlo volume estimate from both directions, averaged
                let vol_i_to_j = frustum::estimate_frustum_intersection_volume(
                    corners_i,
                    planes_i,
                    *volume_i,
                    planes_j,
                    num_samples,
                    &mut rng,
                );
                let vol_j_to_i = frustum::estimate_frustum_intersection_volume(
                    corners_j,
                    planes_j,
                    *volume_j,
                    planes_i,
                    num_samples,
                    &mut rng,
                );

                let intersection_vol = (vol_i_to_j + vol_j_to_i) / 2.0;

                if intersection_vol > 0.0 {
                    local_pairs.push((i as u32, j as u32, intersection_vol));
                }
            }

            local_pairs
        })
        .collect();

    // Step 4: Sort by volume descending
    pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    Ok(pairs)
}

/// [`compute_camera_directions`] over a reconstruction's poses: each image's
/// world-space viewing direction, as a flat `Vec<f64>` of `N*3` unit vectors
/// in image order.
pub fn reconstruction_camera_directions(recon: &SfmrReconstruction) -> Vec<f64> {
    compute_camera_directions(&pose_quaternions(recon), recon.image_count())
}

/// [`build_covisibility_pairs`] over a reconstruction's images and tracks:
/// the pairs of images that share points, with how many, sorted by that
/// count descending.
///
/// # Errors
/// The errors of [`build_covisibility_pairs`], which a reconstruction whose
/// columns agree never gives.
pub fn reconstruction_covisibility_pairs(
    recon: &SfmrReconstruction,
    angle_threshold_deg: f64,
) -> Result<Vec<(u32, u32, u32)>, ImagePairGraphError> {
    let tracks = &recon.point_set.tracks;
    let point_indexes: Vec<u32> = tracks.iter().map(|t| t.point_index).collect();
    let image_indexes: Vec<u32> = tracks.iter().map(|t| t.image_index).collect();
    build_covisibility_pairs(
        &pose_quaternions(recon),
        recon.image_count(),
        &point_indexes,
        &image_indexes,
        angle_threshold_deg,
    )
}

/// Settings of [`reconstruction_frustum_intersection_pairs`], each passed to
/// [`build_frustum_intersection_pairs`] as the argument of the same name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumIntersectionOptions {
    /// Depth percentile of an image's near plane. Default 5.
    pub near_percentile: f64,
    /// Depth percentile of an image's far plane. Default 95.
    pub far_percentile: f64,
    /// Monte Carlo samples per pair and direction. Default 100.
    pub num_samples: usize,
    /// Largest angle between two viewing directions of a pair. Default 90.
    pub angle_threshold_deg: f64,
    /// Seed of the per-row random generators. Default 42.
    pub seed: u64,
}

impl Default for FrustumIntersectionOptions {
    fn default() -> Self {
        Self {
            near_percentile: 5.0,
            far_percentile: 95.0,
            num_samples: 100,
            angle_threshold_deg: 90.0,
            seed: 42,
        }
    }
}

/// [`build_frustum_intersection_pairs`] over a reconstruction's poses, the
/// pinhole part of each image's intrinsics (its focal lengths and principal
/// point, with the image's own adjustment applied) and its stored depth
/// histograms: the pairs of images whose view frustums overlap, with the
/// estimated volume of the overlap, sorted by that volume descending. An
/// image whose depth statistics hold no histogram range is left out.
///
/// # Errors
/// [`ImagePairGraphError::NoFrustum`] when an image is a full panorama, which
/// sees every direction and so has no view frustum,
/// [`ImagePairGraphError::NoDepthStatistics`] when no image's depth
/// statistics hold a histogram range, and otherwise the errors of
/// [`build_frustum_intersection_pairs`], which a reconstruction whose
/// columns agree never gives.
pub fn reconstruction_frustum_intersection_pairs(
    recon: &SfmrReconstruction,
    options: &FrustumIntersectionOptions,
) -> Result<Vec<(u32, u32, f64)>, ImagePairGraphError> {
    let n = recon.image_count();
    let image_set = &recon.image_set;
    let depth = &image_set.depth_statistics;
    let range = |i: usize| {
        depth
            .images
            .get(i)
            .and_then(|stats| stats.histogram_min_z.zip(stats.histogram_max_z))
    };
    if let Some(image) = (0..n).find(|&i| {
        let camera = image_set.images[i].camera_index as usize;
        image_set.cameras[camera].model.is_equirectangular()
    }) {
        return Err(ImagePairGraphError::NoFrustum {
            image,
            camera: image_set.images[image].camera_index,
        });
    }
    if !(0..n).any(|i| range(i).is_some()) {
        return Err(ImagePairGraphError::NoDepthStatistics);
    }

    let translations: Vec<f64> = image_set
        .images
        .iter()
        .flat_map(|im| {
            [
                im.translation_xyz.x,
                im.translation_xyz.y,
                im.translation_xyz.z,
            ]
        })
        .collect();
    let (mut fx, mut fy, mut cx, mut cy) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let (mut widths, mut heights) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let camera = recon.image_intrinsics(i);
        let k = camera.intrinsic_matrix();
        fx.push(k[(0, 0)]);
        fy.push(k[(1, 1)]);
        cx.push(k[(0, 2)]);
        cy.push(k[(1, 2)]);
        widths.push(camera.width);
        heights.push(camera.height);
    }
    let (min_z, max_z): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| range(i).unwrap_or((f64::NAN, f64::NAN)))
        .unzip();
    let num_bins = depth.num_histogram_buckets as usize;
    let counts: Vec<u32> = image_set.depth_histogram_counts.concat();

    build_frustum_intersection_pairs(
        &pose_quaternions(recon),
        &translations,
        n,
        &fx,
        &fy,
        &cx,
        &cy,
        &widths,
        &heights,
        &counts,
        &min_z,
        &max_z,
        num_bins,
        options.near_percentile,
        options.far_percentile,
        options.num_samples,
        options.angle_threshold_deg,
        options.seed,
    )
}

/// The images' pose quaternions as one flat `w, x, y, z` slice.
fn pose_quaternions(recon: &SfmrReconstruction) -> Vec<f64> {
    recon
        .image_set
        .images
        .iter()
        .flat_map(|im| {
            let q = im.quaternion_wxyz.quaternion();
            [q.w, q.i, q.j, q.k]
        })
        .collect()
}

/// Why [`build_covisibility_pairs`], [`build_frustum_intersection_pairs`] or
/// their reconstruction forms refused their input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImagePairGraphError {
    /// A per-image array does not hold `num_images × width` values. `array`
    /// is the parameter name.
    ArrayLength {
        array: &'static str,
        len: usize,
        num_images: usize,
        width: usize,
    },
    /// The two track columns differ in length.
    TrackColumnLength {
        track_point_indexes: usize,
        track_image_indexes: usize,
    },
    /// An observation names an image past the end of the cameras.
    ImageIndexOutOfRange { image: u32, num_images: usize },
    /// [`reconstruction_frustum_intersection_pairs`]: no image's depth
    /// statistics hold a histogram range, so no image has a frustum.
    NoDepthStatistics,
    /// [`reconstruction_frustum_intersection_pairs`]: an image's camera is
    /// `EQUIRECTANGULAR`, a full panorama, which has no view frustum.
    NoFrustum { image: usize, camera: u32 },
}

impl std::fmt::Display for ImagePairGraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFrustum { image, camera } => write!(
                f,
                "image {image} is taken through camera {camera}, an EQUIRECTANGULAR one: a \
                 full panorama sees every direction and has no view frustum to intersect \
                 (pair the images by covisibility instead)"
            ),
            Self::ArrayLength {
                array,
                len,
                num_images,
                width,
            } => write!(
                f,
                "{array} has {len} values but {num_images} images of {width} values each need {}",
                num_images.saturating_mul(*width)
            ),
            Self::TrackColumnLength {
                track_point_indexes,
                track_image_indexes,
            } => write!(
                f,
                "track_point_indexes has {track_point_indexes} entries but \
                 track_image_indexes has {track_image_indexes}"
            ),
            Self::ImageIndexOutOfRange { image, num_images } => write!(
                f,
                "track_image_indexes holds image {image}, out of range for {num_images} images"
            ),
            Self::NoDepthStatistics => write!(
                f,
                "no image of the reconstruction has depth statistics, which frustum \
                 intersection pairs need"
            ),
        }
    }
}

impl std::error::Error for ImagePairGraphError {}

/// `Err` unless an array of `len` values holds `num_images × width` of them.
fn check_array_length(
    array: &'static str,
    len: usize,
    num_images: usize,
    width: usize,
) -> Result<(), ImagePairGraphError> {
    if num_images.checked_mul(width) == Some(len) {
        Ok(())
    } else {
        Err(ImagePairGraphError::ArrayLength {
            array,
            len,
            num_images,
            width,
        })
    }
}

#[cfg(test)]
mod tests;
