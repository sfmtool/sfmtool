// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Rotation edges for any lens ([`ray_rotation_edges`]): per given image
//! pair, a robust rotation of the rays of the pair's shared clusters through
//! each image's own camera. See `specs/core/geometry/rotation-only-start.md`
//! § "Ray rotation edges".

use nalgebra::Vector3;

use super::pairs::check_repeated_pairs;
use super::{
    check_cluster_observations, image_clusters_of, pair_correspondences, try_filled,
    EdgeCorrespondences, RotationEdge, RotationOnlyError,
};
use crate::geometry::focal_vote::column_scan::rotation_residuals;
use crate::geometry::relative_pose::{fit_ray_rotation, RayRotationOptions, MAX_RAY_SAMPLES};
use crate::progress::Progress;
use crate::CameraIntrinsics;

/// Settings of [`ray_rotation_edges`]. The defaults are the settings of the
/// seed prototype's `ray_rotation_edges` (`scripts/exp_fast_seed.py` on the
/// seed work's branch), each named after the prototype's constant.
#[derive(Clone, Debug)]
pub struct RayRotationEdgesOptions {
    /// The pixel tolerance the angular consensus bound comes from: the bound
    /// is `max_error_px / f`, with `f` the largest focal length of the pair's
    /// two cameras (default 3.0, the prototype's `FISHEYE_TOL_PX`, the focal
    /// vote's scan tolerance).
    pub max_error_px: f64,
    /// The most correspondences of a pair the fit reads, taken by an even
    /// stride over the pair's correspondences when it has more (default 600,
    /// the prototype's `FISHEYE_PAIR_CORR`, the focal vote's column cap).
    pub max_correspondences: usize,
    /// A pair whose fit has fewer inliers than this is not an edge
    /// (default 20, the prototype's `FISHEYE_ROT_MIN_INL`).
    pub min_inliers: usize,
    /// Three-ray minimal samples drawn per pair, at most
    /// [`MAX_RAY_SAMPLES`] (default 256, the prototype's
    /// `FISHEYE_PAIR_SAMPLES`).
    pub samples: usize,
    /// SplitMix64 seed of every pair's sampling (default 0, the prototype's
    /// `seed=0`); same inputs and seed give bit-identical edges.
    pub seed: u64,
}

impl Default for RayRotationEdgesOptions {
    fn default() -> Self {
        Self {
            max_error_px: 3.0,
            max_correspondences: 600,
            min_inliers: 20,
            samples: 256,
            seed: 0,
        }
    }
}

/// Result of [`ray_rotation_edges`]: the edges, in the order of the pairs
/// they came from, with each edge's inlier count and correspondences aligned
/// with them.
#[derive(Clone, Debug, PartialEq)]
pub struct RayRotationEdges {
    /// The edges, each with the images in the order its pair gave them.
    pub edges: Vec<RotationEdge>,
    /// Per edge, the inliers of its fit among the correspondences the fit
    /// read: the edge's weight for
    /// [`average_rotations`](super::average_rotations()).
    pub inlier_counts: Vec<usize>,
    /// Per edge, its correspondences and far/near partition: the far field is
    /// every correspondence the fitted rotation explains within the angular
    /// bound, the near field the rest.
    pub correspondences: Vec<EdgeCorrespondences>,
}

/// The indexes an even stride of `cap` takes over `n` items, `n > cap`: the
/// truncated `i · (n − 1) / (cap − 1)` for `i < cap`, ending at `n − 1`.
/// It is `numpy.linspace(0, n - 1, cap).astype(int64)`, entry for entry.
fn stride_indexes(n: usize, cap: usize) -> Vec<usize> {
    if cap == 1 {
        return vec![0];
    }
    let step = (n - 1) as f64 / (cap - 1) as f64;
    let mut idx: Vec<usize> = (0..cap).map(|i| (i as f64 * step) as usize).collect();
    idx[cap - 1] = n - 1;
    idx
}

/// `ray` scaled to unit length, or `None` when there is no ray (the lens maps
/// none to the pixel) or it is not finite or has no length.
fn unit_ray(ray: Option<[f64; 3]>) -> Option<Vector3<f64>> {
    let v = Vector3::from(ray?);
    let n = v.norm();
    (n.is_finite() && n > 0.0).then(|| v / n)
}

/// The rotation edges of the given image pairs, for any camera model: per
/// pair, a robust rotation `x_b ≈ R · x_a` of the unit rays of the pair's
/// shared clusters through each image's camera, with the correspondences
/// split into the far field the rotation explains and the near field.
///
/// Per pair, each shared cluster's two pixels become rays through the two
/// images' cameras; a correspondence either of whose pixels has no finite ray
/// takes no part and is in the near field. When more remain than
/// `options.max_correspondences`, the fit reads an even stride of that many
/// of them. [`fit_ray_rotation`] then fits the rotation at the angular bound
/// `options.max_error_px / f`, `f` the largest focal length of the two
/// cameras, with `options.min_inliers`, `options.samples` and
/// `options.seed`; a pair it finds no consensus for is not an edge. Rays are
/// directions, so a lens that sees past 90° off axis takes part with every
/// ray, and the far field is made of points at infinity by construction.
///
/// - `cameras`, `camera_indexes`: the cameras, and per image the index of the
///   camera that took it. `camera_indexes` has one entry per image.
/// - `cluster_indexes`, `image_indexes`, `positions_xy`: per observation, its
///   cluster, its image and its pixel position. The clusters are
///   nondecreasing, so each cluster is one contiguous run; an image that
///   observes a cluster twice keeps its last observation.
/// - `image_pairs`: the pairs to try, `[image_a, image_b]`, such as
///   [`rotation_edge_candidates_by_shared_clusters`](super::rotation_edge_candidates_by_shared_clusters())
///   gives them. Each edge keeps its pair's order.
///
/// The call runs one RANSAC per pair: on the prototype's settings a pair
/// takes about half a millisecond, so a few thousand pairs, the budget of
/// four pairs per image on a capture of 500 images or more, take over a
/// second. `progress` gets a
/// count of the pairs tried, in the unit `pair`, and is checked for
/// cancellation before each.
///
/// # Errors
///
/// [`RotationOnlyError`] when the observation arrays differ in length,
/// `cluster_indexes` decreases, a position is not finite, an image index in
/// `image_indexes` or `image_pairs` has no `camera_indexes` entry, a camera
/// index is not below the camera count, a camera carries a rolling shutter
/// the projection cannot apply or a focal length that is not finite and
/// positive, a pair joins an image to itself or repeats an earlier pair in
/// either order, `options.max_error_px` is not finite and positive,
/// `options.max_correspondences` is 0, `options.samples` is 0 or above
/// [`MAX_RAY_SAMPLES`], a table cannot be allocated, or `progress` is
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub fn ray_rotation_edges(
    cameras: &[CameraIntrinsics],
    camera_indexes: &[u32],
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    image_pairs: &[[u32; 2]],
    options: &RayRotationEdgesOptions,
    progress: &Progress,
) -> Result<RayRotationEdges, RotationOnlyError> {
    check_cluster_observations(cluster_indexes, image_indexes, positions_xy)?;
    let n_img = camera_indexes.len();
    if let Some((image, &camera)) = camera_indexes
        .iter()
        .enumerate()
        .find(|&(_, &c)| c as usize >= cameras.len())
    {
        return Err(RotationOnlyError::CameraIndex {
            image,
            camera,
            camera_count: cameras.len(),
        });
    }
    let mut focal_of: Vec<f64> = try_filled(cameras.len(), 0.0, "per-camera focal lengths")?;
    for (camera, c) in cameras.iter().enumerate() {
        c.check_rolling_shutter()
            .map_err(|reason| RotationOnlyError::Camera { camera, reason })?;
        let (fx, fy) = c.focal_lengths();
        if !(fx.is_finite() && fx > 0.0 && fy.is_finite() && fy > 0.0) {
            return Err(RotationOnlyError::Camera {
                camera,
                reason: format!(
                    "its focal lengths are ({fx}, {fy}), and must be finite and positive"
                ),
            });
        }
        focal_of[camera] = fx.max(fy);
    }
    if let Some(index) = image_indexes.iter().position(|&i| i as usize >= n_img) {
        return Err(RotationOnlyError::ImageIndex {
            array: "image_indexes",
            index,
            image: image_indexes[index],
            image_count: n_img,
        });
    }
    for (index, &[a, b]) in image_pairs.iter().enumerate() {
        for image in [a, b] {
            if image as usize >= n_img {
                return Err(RotationOnlyError::ImageIndex {
                    array: "image_pairs",
                    index,
                    image,
                    image_count: n_img,
                });
            }
        }
        if a == b {
            return Err(RotationOnlyError::SelfPair {
                array: "image_pairs",
                index,
            });
        }
    }
    check_repeated_pairs("image_pairs", image_pairs.iter().copied())?;
    if !(options.max_error_px.is_finite() && options.max_error_px > 0.0) {
        return Err(RotationOnlyError::MaxError {
            value: options.max_error_px,
        });
    }
    if options.max_correspondences == 0 {
        return Err(RotationOnlyError::Setting {
            name: "max_correspondences",
            value: "0".to_string(),
            requirement: "at least 1",
        });
    }
    if !(1..=MAX_RAY_SAMPLES).contains(&options.samples) {
        return Err(RotationOnlyError::Setting {
            name: "samples",
            value: options.samples.to_string(),
            requirement: "from 1 to 65536",
        });
    }

    let image_clusters = image_clusters_of(cluster_indexes, image_indexes, positions_xy, n_img)?;
    let total = image_pairs.len() as u64;
    let mut out = RayRotationEdges {
        edges: Vec::new(),
        inlier_counts: Vec::new(),
        correspondences: Vec::new(),
    };
    for (done, &[a, b]) in image_pairs.iter().enumerate() {
        progress.check_cancel()?;
        progress.count(done as u64, Some(total), "pair");
        let (cam_a, cam_b) = (
            camera_indexes[a as usize] as usize,
            camera_indexes[b as usize] as usize,
        );
        let (ca, cb) = (&cameras[cam_a], &cameras[cam_b]);
        let (cids, x1, x2) = pair_correspondences(&image_clusters, a as usize, b as usize);
        let mut valid: Vec<usize> = Vec::with_capacity(cids.len());
        let mut r1: Vec<Vector3<f64>> = Vec::with_capacity(cids.len());
        let mut r2: Vec<Vector3<f64>> = Vec::with_capacity(cids.len());
        for k in 0..cids.len() {
            let (Some(u), Some(v)) = (
                unit_ray(ca.pixel_to_ray(x1[k][0], x1[k][1])),
                unit_ray(cb.pixel_to_ray(x2[k][0], x2[k][1])),
            ) else {
                continue;
            };
            valid.push(k);
            r1.push(u);
            r2.push(v);
        }
        let (s1, s2): (Vec<Vector3<f64>>, Vec<Vector3<f64>>) =
            if valid.len() > options.max_correspondences {
                stride_indexes(valid.len(), options.max_correspondences)
                    .into_iter()
                    .map(|i| (r1[i], r2[i]))
                    .unzip()
            } else {
                (r1.clone(), r2.clone())
            };
        let tol = options.max_error_px / focal_of[cam_a].max(focal_of[cam_b]);
        let Some(fit) = fit_ray_rotation(
            &s1,
            &s2,
            &RayRotationOptions {
                max_angle_rad: tol,
                min_inliers: options.min_inliers,
                samples: options.samples,
                seed: options.seed,
            },
        ) else {
            continue;
        };
        // The far field over every correspondence, by the residual the fit
        // scores its own consensus with: over the correspondences the fit read
        // it is the fit's inlier mask.
        let all: Vec<usize> = (0..r1.len()).collect();
        let mut resid = vec![0.0f64; r1.len()];
        rotation_residuals(&fit.rotation, &r1, &r2, &all, &mut resid);
        let mut far_field = vec![false; cids.len()];
        for (j, &k) in valid.iter().enumerate() {
            far_field[k] = resid[j] < tol;
        }
        out.edges.push(RotationEdge {
            image_a: a,
            image_b: b,
            rotation: fit.rotation,
        });
        out.inlier_counts
            .push(fit.inliers.iter().filter(|&&i| i).count());
        out.correspondences.push(EdgeCorrespondences {
            cluster_indexes: cids,
            positions_a: x1,
            positions_b: x2,
            far_field,
        });
    }
    progress.count(total, Some(total), "pair");
    Ok(out)
}

#[cfg(test)]
mod tests;
