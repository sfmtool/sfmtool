// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rotation-only start: rotations at one shared centre, and every cluster
//! a bearing.
//!
//! Separate calls, used in order or on their own:
//!
//! - [`covisible_image_pairs`]: every covisible image pair's shared-cluster
//!   count and mean displacement, and two rules that pick the pairs to try as
//!   rotation edges from that table,
//!   [`rotation_edge_candidates_by_displacement`] (`rotation_init`'s) and
//!   [`rotation_edge_candidates_by_shared_clusters`] (the seed prototype's).
//! - [`homography_rotation_edges`]: per given image pair, a homography over
//!   the pair's shared clusters, kept as a **rotation edge** when it is a
//!   conjugate rotation `H = K R K⁻¹` at a shared pinhole focal; the edge's
//!   homography inliers are its far field and the rest its near field.
//! - [`ray_rotation_edges`]: per given image pair, a robust rotation of the
//!   pair's rays through each image's own camera, for any lens; the rays the
//!   rotation explains are its far field.
//! - [`average_rotations`]: world-to-camera rotations over the largest
//!   connected component of any set of rotation edges, by spanning-tree
//!   propagation and chordal rotation averaging.
//! - [`fit_rotation_only`]: given rotations at one centre, each cluster's
//!   bearing (the mean viewing direction of its rays) and which observations
//!   that model refuses at a pixel bound.
//!
//! [`rotation_init`](super::rotation_init()) is the pair table, the
//! displacement rule, the homography edges and the averaging, followed by a
//! metric seed and translation growth. See
//! `specs/core/geometry/rotation-only-start.md`.
//!
//! Everything runs in the canonical camera frame (the camera looks along
//! `−Z`); the conjugate-homography rotation is extracted in the optical pixel
//! frame and conjugated by `S = diag(1, −1, −1)` where an edge is built. The
//! pair table pass and all selections are deterministic, and the RANSAC
//! estimator derives its sampling from the input seed, so identical inputs and
//! seed give identical output.

use std::collections::{BinaryHeap, VecDeque};

use nalgebra::{Matrix3, Vector3};

use crate::geometry::focal_vote::ortho_cost;
use crate::geometry::homography_estimation::{estimate_homography, HomographyOptions};
use crate::geometry::pose_residual::{observed_ray, residual_norm};
use crate::geometry::rotation::{polar_rotation, rotation_angle};
use crate::progress::{Cancelled, Progress};
use crate::CameraIntrinsics;

mod pairs;
mod ray_edges;

pub use pairs::{
    covisible_image_pairs, rotation_edge_candidates_by_displacement,
    rotation_edge_candidates_by_shared_clusters, CovisibleImagePair, RotationEdgeCandidates,
    RotationEdgeCandidatesByDisplacementOptions, RotationEdgeCandidatesBySharedClustersOptions,
    PAIR_TABLE_PROGRESS_CHUNK,
};
pub(crate) use pairs::{covisible_image_pairs_and_clusters, ImageClusters};
pub use ray_edges::{ray_rotation_edges, RayRotationEdges, RayRotationEdgesOptions};

// ── Tuning (see the spec) ────────────────────────────────────────────────────

/// Inlier gate (px, symmetric transfer) for the per-edge homography.
const H_MAX_ERROR_PX: f64 = 3.0;
/// A homography supported by fewer inliers than this is rejected.
const MIN_H_INLIERS: usize = 12;
/// Conjugate-rotation orthogonality residual ceiling at `f0` (a finite-plane
/// homography never passes).
const ORTHO_MAX_RESIDUAL: f64 = 0.12;
/// Rotation-averaging convergence: stop when the largest single-image update
/// falls below this (radians; 0.1°).
const AVG_TOL_RAD: f64 = 0.1 * std::f64::consts::PI / 180.0;
/// Rotation-averaging sweep budget.
pub const MAX_AVERAGING_SWEEPS: usize = 20;
/// How far a caller's rotation matrix may be from orthonormal, as the largest
/// entry of `RᵀR − I`, before it is refused as not a rotation (its determinant
/// must also be positive).
const ROTATION_TOLERANCE: f64 = 1e-6;

/// The most images the pair table, the candidate rules and
/// [`homography_rotation_edges`] size their per-image tables for: 2²⁷, the
/// limit
/// [`MAX_COUNTED_IMAGES`](crate::geometry::reconstruction_growth::MAX_COUNTED_IMAGES)
/// puts on the growth steps' per-image counts. An image index at or above it
/// is refused rather than allocated for.
pub const MAX_ROTATION_IMAGES: usize = 1 << 27;
/// How many observations [`fit_rotation_only`] processes between two reports
/// to its `Progress`, and two checks for cancellation: about 20 ms of work.
pub const FIT_PROGRESS_CHUNK: usize = 1 << 16;
/// The most clusters [`fit_rotation_only`] returns bearings for, and
/// [`rotation_init`](super::rotation_init()) returns points for: 2²⁷ rows of
/// 24 bytes, three GiB. A cluster index at or above it is refused rather than
/// allocated for.
pub const MAX_ROTATION_ONLY_CLUSTERS: usize = 1 << 27;

/// What the rotation-only calls refuse: input that does not fit, a table they
/// cannot allocate, or a cancellation.
#[derive(Debug, Clone, PartialEq)]
pub enum RotationOnlyError {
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
    /// observations of a cluster are not one contiguous run.
    ClusterIndexesDecrease {
        /// The first entry that decreases.
        index: usize,
    },
    /// `positions_xy[index]` has a coordinate that is not finite.
    NonFinitePosition {
        /// The first such observation.
        index: usize,
    },
    /// The focal is not finite and positive.
    Focal {
        /// Its value.
        value: f64,
    },
    /// An image index is at or above [`MAX_ROTATION_IMAGES`].
    ImageIndexTooLarge {
        /// The image index.
        image: u32,
    },
    /// A cluster index is at or above [`MAX_ROTATION_ONLY_CLUSTERS`].
    ClusterIndexTooLarge {
        /// The cluster index.
        cluster: u32,
    },
    /// An image index, or a pair's image, has no entry in `camera_indexes`.
    ImageIndex {
        /// The array the index is in.
        array: &'static str,
        /// The first such entry.
        index: usize,
        /// The image it names.
        image: u32,
        /// The number of images `camera_indexes` covers.
        image_count: usize,
    },
    /// `camera_indexes[image]` is not below the number of cameras.
    CameraIndex {
        /// The image.
        image: usize,
        /// The camera it names.
        camera: u32,
        /// The number of cameras.
        camera_count: usize,
    },
    /// The camera carries a rolling shutter the projection cannot apply
    /// (`CameraIntrinsics::check_rolling_shutter`), with the reason.
    Camera {
        /// The camera.
        camera: usize,
        /// Why it was refused.
        reason: String,
    },
    /// An edge joins an image to itself.
    SelfEdge {
        /// The edge.
        edge: usize,
    },
    /// A pair to try joins an image to itself.
    SelfPair {
        /// The array it is in.
        array: &'static str,
        /// Its index there.
        index: usize,
    },
    /// A pair to try repeats an earlier one, in either order.
    RepeatedPair {
        /// The array it is in.
        array: &'static str,
        /// The index of the first repeat.
        index: usize,
    },
    /// A pair to try names an image that no observation names.
    PairImage {
        /// The pair's index in `image_pairs`.
        index: usize,
        /// The image.
        image: u32,
        /// The number of images the observations name: their largest image
        /// index plus one.
        image_count: usize,
    },
    /// A covisible pair's mean displacement is not finite or is negative.
    Displacement {
        /// The first such pair.
        index: usize,
        /// Its value.
        value: f64,
    },
    /// A setting or scalar argument is out of its range.
    Setting {
        /// Its name.
        name: &'static str,
        /// Its value.
        value: String,
        /// What it must be.
        requirement: &'static str,
    },
    /// A rotation has an entry that is not finite, or is not orthonormal with
    /// determinant +1 to within 1e-6.
    NotARotation {
        /// The array it is in.
        array: &'static str,
        /// Its index there.
        index: usize,
    },
    /// An image is listed twice in `posed_images`.
    DuplicatePosedImage {
        /// The image.
        image: u32,
    },
    /// An edge weight is not finite and positive.
    Weight {
        /// The first such edge.
        index: usize,
        /// Its weight.
        value: f64,
    },
    /// `max_error_px` is not finite and positive.
    MaxError {
        /// Its value.
        value: f64,
    },
    /// A table of `count` entries could not be allocated.
    OutOfMemory {
        /// What the table holds.
        what: &'static str,
        /// The entries asked for.
        count: usize,
    },
    /// The caller cancelled the `Progress`.
    Cancelled,
}

impl From<Cancelled> for RotationOnlyError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl std::fmt::Display for RotationOnlyError {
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
            Self::NonFinitePosition { index } => {
                write!(f, "positions_xy[{index}] is not finite")
            }
            Self::Focal { value } => write!(f, "f0 is {value}, and must be finite and positive"),
            Self::ImageIndexTooLarge { image } => write!(
                f,
                "image index {image} is too large: at most {MAX_ROTATION_IMAGES} images are \
                 supported"
            ),
            Self::ClusterIndexTooLarge { cluster } => write!(
                f,
                "cluster index {cluster} is too large: at most {MAX_ROTATION_ONLY_CLUSTERS} \
                 clusters are supported"
            ),
            Self::ImageIndex {
                array,
                index,
                image,
                image_count,
            } => write!(
                f,
                "{array}[{index}] names image {image}, and camera_indexes covers {image_count} \
                 images"
            ),
            Self::CameraIndex {
                image,
                camera,
                camera_count,
            } => write!(
                f,
                "camera_indexes[{image}] is {camera}, and there are {camera_count} cameras"
            ),
            Self::Camera { camera, reason } => write!(f, "camera {camera}: {reason}"),
            Self::SelfEdge { edge } => write!(f, "edge {edge} joins an image to itself"),
            Self::SelfPair { array, index } => {
                write!(f, "{array}[{index}] joins an image to itself")
            }
            Self::RepeatedPair { array, index } => write!(
                f,
                "{array}[{index}] repeats an earlier pair (in either order)"
            ),
            Self::PairImage {
                index,
                image,
                image_count,
            } => write!(
                f,
                "image_pairs[{index}] names image {image}, and the observations name \
                 {image_count} images"
            ),
            Self::Displacement { index, value } => write!(
                f,
                "pairs[{index}] has a mean displacement of {value}, and it must be finite and \
                 not negative"
            ),
            Self::Setting {
                name,
                value,
                requirement,
            } => write!(f, "{name} is {value}, and must be {requirement}"),
            Self::NotARotation { array, index } => write!(
                f,
                "{array}[{index}] is not a rotation: its entries must be finite and it must be \
                 orthonormal with determinant +1"
            ),
            Self::DuplicatePosedImage { image } => {
                write!(f, "image {image} is listed twice in posed_images")
            }
            Self::Weight { index, value } => write!(
                f,
                "weights[{index}] is {value}, and must be finite and positive"
            ),
            Self::MaxError { value } => write!(
                f,
                "max_error_px is {value}, and must be finite and positive"
            ),
            Self::OutOfMemory { what, count } => {
                write!(f, "could not allocate {what} for {count} entries")
            }
            Self::Cancelled => write!(f, "the call was cancelled"),
        }
    }
}

impl std::error::Error for RotationOnlyError {}

// ── Public types ─────────────────────────────────────────────────────────────

/// A relative rotation between two images: `R_b = rotation · R_a` for their
/// world-to-camera rotations, so a camera-frame direction maps as
/// `x_b = rotation · x_a`. Canonical camera frame.
#[derive(Clone, Debug, PartialEq)]
pub struct RotationEdge {
    /// The first image.
    pub image_a: u32,
    /// The second image.
    pub image_b: u32,
    /// The rotation from `image_a`'s camera frame to `image_b`'s.
    pub rotation: Matrix3<f64>,
}

/// The shared-cluster correspondences of one [`RotationEdge`] that
/// [`homography_rotation_edges`] built, and their far/near partition.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeCorrespondences {
    /// The clusters both images observe, ascending.
    pub cluster_indexes: Vec<u32>,
    /// Each cluster's position in `image_a`, pixels.
    pub positions_a: Vec<[f64; 2]>,
    /// Each cluster's position in `image_b`, pixels.
    pub positions_b: Vec<[f64; 2]>,
    /// Per cluster, whether the homography explained it (an inlier): the
    /// edge's far field. The rest are its near field.
    pub far_field: Vec<bool>,
}

/// Settings of [`homography_rotation_edges`].
#[derive(Clone, Debug, Default)]
pub struct HomographyRotationEdgesOptions {
    /// SplitMix64 seed for the homography RANSAC; same inputs and seed give
    /// bit-identical output.
    pub seed: u64,
}

/// Result of [`homography_rotation_edges`]: the validated edges, in the order
/// they were built, and their correspondences, aligned with them.
#[derive(Clone, Debug, PartialEq)]
pub struct HomographyRotationEdges {
    /// The validated edges, `image_a < image_b`.
    pub edges: Vec<RotationEdge>,
    /// Each edge's correspondences and far/near partition.
    pub correspondences: Vec<EdgeCorrespondences>,
}

/// Result of [`average_rotations`]: world-to-camera rotations of the largest
/// connected component of the edge graph.
#[derive(Clone, Debug, PartialEq)]
pub struct AveragedRotations {
    /// The component's images, ascending. Empty when there are no edges.
    pub image_indexes: Vec<u32>,
    /// World-to-camera rotations, canonical frame, aligned with
    /// `image_indexes`.
    pub rotations: Vec<Matrix3<f64>>,
    /// The image the spanning tree was rooted at, whose rotation started at
    /// the identity; `None` when there are no edges.
    pub root: Option<u32>,
    /// Averaging sweeps run, at most [`MAX_AVERAGING_SWEEPS`].
    pub sweeps: usize,
}

/// Result of [`fit_rotation_only`].
#[derive(Clone, Debug, PartialEq)]
pub struct RotationOnlyFit {
    /// Per cluster id, its unit world-frame bearing: the mean viewing
    /// direction of its observations in the posed images. `NaN` for a cluster
    /// with no observation in a posed image, or whose rays sum to zero.
    pub bearings: Vec<[f64; 3]>,
    /// Per observation, the pixel distance between the observation and its
    /// cluster's bearing projected through the image's rotation. `NaN` for an
    /// observation in an image that is not posed; `+∞` where the camera does
    /// not see the bearing (by the rule of `geometry::pose_residual`: behind a
    /// perspective camera, 90° or more from the observation's ray for a
    /// ray-path camera, or observed at a pixel the lens maps no ray to), where
    /// it is outside the lens model's domain, or where the cluster has no
    /// bearing.
    pub residuals_px: Vec<f64>,
    /// Per observation, whether the rotation-only model refuses it: the image
    /// is posed and the residual is not below `max_error_px`.
    pub refused: Vec<bool>,
}

// ── Checks ───────────────────────────────────────────────────────────────────

fn check_length(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> Result<(), RotationOnlyError> {
    if len == expected {
        Ok(())
    } else {
        Err(RotationOnlyError::Length {
            array,
            len,
            reference,
            expected,
        })
    }
}

/// The number of images `image_indexes` names (its largest entry plus one, 0
/// when empty), refused at [`MAX_ROTATION_IMAGES`].
fn image_count_of(image_indexes: impl Iterator<Item = u32>) -> Result<usize, RotationOnlyError> {
    match image_indexes.max() {
        None => Ok(0),
        Some(image) if image as usize >= MAX_ROTATION_IMAGES => {
            Err(RotationOnlyError::ImageIndexTooLarge { image })
        }
        Some(image) => Ok(image as usize + 1),
    }
}

/// A `Vec` of `n` clones of `value`, or [`RotationOnlyError::OutOfMemory`].
fn try_filled<T: Clone>(
    n: usize,
    value: T,
    what: &'static str,
) -> Result<Vec<T>, RotationOnlyError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| RotationOnlyError::OutOfMemory { what, count: n })?;
    v.resize(n, value);
    Ok(v)
}

/// Whether `r` is finite and orthonormal with determinant +1 to within
/// [`ROTATION_TOLERANCE`].
fn is_rotation(r: &Matrix3<f64>) -> bool {
    if !r.iter().all(|x| x.is_finite()) {
        return false;
    }
    let off = r.transpose() * r - Matrix3::identity();
    off.amax() <= ROTATION_TOLERANCE && r.determinant() > 0.0
}

/// Check the flat cluster-observation arrays shared by the edge builder:
/// equal lengths, nondecreasing clusters, finite positions. Returns the image
/// count.
fn check_cluster_observations(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
) -> Result<usize, RotationOnlyError> {
    let n_obs = cluster_indexes.len();
    check_length(
        "image_indexes",
        image_indexes.len(),
        "cluster_indexes",
        n_obs,
    )?;
    check_length("positions_xy", positions_xy.len(), "cluster_indexes", n_obs)?;
    if let Some(k) = cluster_indexes.windows(2).position(|w| w[1] < w[0]) {
        return Err(RotationOnlyError::ClusterIndexesDecrease { index: k + 1 });
    }
    if let Some(index) = positions_xy
        .iter()
        .position(|p| !(p[0].is_finite() && p[1].is_finite()))
    {
        return Err(RotationOnlyError::NonFinitePosition { index });
    }
    image_count_of(image_indexes.iter().copied())
}

// ── Per-image cluster lists ──────────────────────────────────────────────────

/// Each image's (cluster, position) list, sorted by cluster, from checked
/// observations whose images are below `n_img`; an image that observes a
/// cluster twice keeps its last observation, as the pair table does.
fn image_clusters_of(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    n_img: usize,
) -> Result<ImageClusters, RotationOnlyError> {
    let mut lists: ImageClusters = try_filled(n_img, Vec::new(), "per-image cluster lists")?;
    for k in 0..cluster_indexes.len() {
        let list = &mut lists[image_indexes[k] as usize];
        match list.last_mut() {
            // The clusters are nondecreasing, so an image's repeat of a
            // cluster is the last entry of its list.
            Some(last) if last.0 == cluster_indexes[k] => last.1 = positions_xy[k],
            _ => list.push((cluster_indexes[k], positions_xy[k])),
        }
    }
    Ok(lists)
}

/// Full-correspondence merge-join of two images over their shared clusters.
/// Returns `(cluster ids, positions in a, positions in b)`.
fn pair_correspondences(
    image_clusters: &ImageClusters,
    a: usize,
    b: usize,
) -> (Vec<u32>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let (la, lb) = (&image_clusters[a], &image_clusters[b]);
    let mut cids = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < la.len() && j < lb.len() {
        match la[i].0.cmp(&lb[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                cids.push(la[i].0);
                x1.push(la[i].1);
                x2.push(lb[j].1);
                i += 1;
                j += 1;
            }
        }
    }
    (cids, x1, x2)
}

// ── Homography rotation edges ────────────────────────────────────────────────

/// The homography edges of checked `image_pairs` over the per-image cluster
/// lists: each pair validated as a conjugate rotation at `f0`, in the pairs'
/// order. [`rotation_init`](super::rotation_init()) calls this with the lists
/// it built beside its pair table.
pub(crate) fn homography_edges_of_pairs(
    image_clusters: &ImageClusters,
    image_pairs: &[[u32; 2]],
    pp: [f64; 2],
    f0: f64,
    seed: u64,
    progress: &Progress,
) -> Result<HomographyRotationEdges, Cancelled> {
    let h_opts = HomographyOptions {
        max_error_px: H_MAX_ERROR_PX,
        seed,
        min_inliers: MIN_H_INLIERS,
        ..Default::default()
    };
    // Optical ↔ canonical conjugation and the calibration at f0.
    let s = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
    let k = Matrix3::new(f0, 0.0, 0.0, 0.0, f0, 0.0, 0.0, 0.0, 1.0);
    let kinv = Matrix3::new(1.0 / f0, 0.0, 0.0, 0.0, 1.0 / f0, 0.0, 0.0, 0.0, 1.0);

    let total = image_pairs.len() as u64;
    let mut out = HomographyRotationEdges {
        edges: Vec::new(),
        correspondences: Vec::new(),
    };
    for (done, &[a, b]) in image_pairs.iter().enumerate() {
        progress.check_cancel()?;
        progress.count(done as u64, Some(total), "pair");
        let (cids, x1, x2) = pair_correspondences(image_clusters, a as usize, b as usize);
        // Centre on the principal point: H = K R K⁻¹ has K at the origin.
        let x1c: Vec<[f64; 2]> = x1.iter().map(|p| [p[0] - pp[0], p[1] - pp[1]]).collect();
        let x2c: Vec<[f64; 2]> = x2.iter().map(|p| [p[0] - pp[0], p[1] - pp[1]]).collect();
        let Some(hest) = estimate_homography(&x1c, &x2c, &h_opts) else {
            continue;
        };
        if ortho_cost(&hest.h_matrix, f0) >= ORTHO_MAX_RESIDUAL {
            continue;
        }
        let m = kinv * hest.h_matrix * k;
        let Some(r_opt) = polar_rotation(&m) else {
            continue;
        };
        out.edges.push(RotationEdge {
            image_a: a,
            image_b: b,
            rotation: s * r_opt * s,
        });
        out.correspondences.push(EdgeCorrespondences {
            cluster_indexes: cids,
            positions_a: x1,
            positions_b: x2,
            far_field: hest.inliers,
        });
    }
    progress.count(total, Some(total), "pair");
    Ok(out)
}

/// The rotation edges of the given image pairs from homographies: per pair,
/// the rotation a conjugate homography `H = K R K⁻¹` at the shared focal `f0`
/// gives, with the pair's shared-cluster correspondences split into its far
/// field (the homography's inliers) and its near field (the rest).
///
/// A pair is an edge when a homography over its correspondences, centred on
/// the principal point, has at least 12 inliers at 3 px of symmetric
/// transfer error and an orthogonality residual at `f0` under 0.12
/// (`specs/core/geometry/rotation-only-start.md`).
///
/// - `cluster_indexes`, `image_indexes`, `positions_xy`: per observation, its
///   cluster, its image and its full-pixel keypoint position. The clusters
///   are nondecreasing, so each cluster is one contiguous run; an image that
///   observes a cluster twice keeps its last observation.
/// - `image_pairs`: the pairs to try, `[image_a, image_b]`, in the order to
///   try them, such as
///   [`rotation_edge_candidates_by_displacement`] gives them. Each edge keeps
///   its pair's order.
/// - `width`, `height`: the image size every image shares; the principal
///   point is the image centre.
/// - `f0`: the focal every image shares, pixels.
///
/// Every image is read as a distortion-free pinhole at `f0`, so the positions
/// must be pinhole pixels: distorted input gives wrong rotations with no
/// error; [`ray_rotation_edges`] reads each image through its own camera. The
/// `progress` reports a count of the pairs tried, in the unit `pair`, and is
/// checked for cancellation before each.
///
/// # Errors
///
/// [`RotationOnlyError`] when the arrays differ in length, `cluster_indexes`
/// decreases, a position is not finite, `f0` is not finite and positive, an
/// image index is at or above [`MAX_ROTATION_IMAGES`], a pair names an image
/// no observation names, joins an image to itself or repeats an earlier pair
/// in either order, the per-image tables cannot be allocated, or `progress`
/// is cancelled.
#[allow(clippy::too_many_arguments)]
pub fn homography_rotation_edges(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    image_pairs: &[[u32; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &HomographyRotationEdgesOptions,
    progress: &Progress,
) -> Result<HomographyRotationEdges, RotationOnlyError> {
    let n_img = check_cluster_observations(cluster_indexes, image_indexes, positions_xy)?;
    if !(f0.is_finite() && f0 > 0.0) {
        return Err(RotationOnlyError::Focal { value: f0 });
    }
    for (index, &[a, b]) in image_pairs.iter().enumerate() {
        for image in [a, b] {
            if image as usize >= n_img {
                return Err(RotationOnlyError::PairImage {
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
    pairs::check_repeated_pairs("image_pairs", image_pairs.iter().copied())?;
    let image_clusters = image_clusters_of(cluster_indexes, image_indexes, positions_xy, n_img)?;
    let pp = [width as f64 / 2.0, height as f64 / 2.0];
    Ok(homography_edges_of_pairs(
        &image_clusters,
        image_pairs,
        pp,
        f0,
        options.seed,
        progress,
    )?)
}

// ── Rotation averaging ───────────────────────────────────────────────────────

/// Per-image neighbour lists `(neighbor, edge index)`, sorted for
/// deterministic traversal.
fn neighbor_lists(edges: &[RotationEdge], n_img: usize) -> Vec<Vec<(usize, usize)>> {
    let mut nbrs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_img];
    for (idx, e) in edges.iter().enumerate() {
        nbrs[e.image_a as usize].push((e.image_b as usize, idx));
        nbrs[e.image_b as usize].push((e.image_a as usize, idx));
    }
    for l in nbrs.iter_mut() {
        l.sort_unstable();
    }
    nbrs
}

/// Largest connected component of the edge graph (ties: the one containing
/// the smallest image index), sorted ascending.
fn largest_component(nbrs: &[Vec<(usize, usize)>]) -> Vec<usize> {
    let n_img = nbrs.len();
    let mut seen = vec![false; n_img];
    let mut best: Vec<usize> = Vec::new();
    for start in 0..n_img {
        if seen[start] || nbrs[start].is_empty() {
            continue;
        }
        let mut comp = vec![start];
        seen[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(x) = queue.pop_front() {
            for &(y, _) in &nbrs[x] {
                if !seen[y] {
                    seen[y] = true;
                    comp.push(y);
                    queue.push_back(y);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    best.sort_unstable();
    best
}

/// A tree edge waiting in [`propagate_tree`]'s frontier: the heaviest pops
/// first, and among equal weights the one pushed first.
struct Frontier {
    weight: f64,
    seq: usize,
    from: usize,
    to: usize,
    edge: usize,
}

impl PartialEq for Frontier {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Frontier {}

impl PartialOrd for Frontier {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Frontier {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then(other.seq.cmp(&self.seq))
    }
}

/// Spanning-tree propagation of the edge rotations: a maximum-weight spanning
/// tree grown from the image of the component with the largest summed edge
/// weight (Prim's order), whose rotation is the identity. The frontier pops
/// its heaviest edge, and among equal weights the edge pushed first, with each
/// image's edges pushed in its sorted neighbour order when it joins; with
/// every weight equal that is the breadth-first tree over the sorted
/// neighbour lists. Returns the root and world-to-camera rotations in the
/// root's gauge (`rot[root] = I`).
fn propagate_tree(
    edges: &[RotationEdge],
    weights: &[f64],
    nbrs: &[Vec<(usize, usize)>],
    comp: &[usize],
) -> (usize, Vec<Option<Matrix3<f64>>>) {
    let strength = |i: usize| nbrs[i].iter().map(|&(_, e)| weights[e]).sum::<f64>();
    let mut root = comp[0];
    let mut root_strength = strength(root);
    for &i in comp {
        let s = strength(i);
        if s > root_strength {
            root = i;
            root_strength = s;
        }
    }
    let mut rot: Vec<Option<Matrix3<f64>>> = vec![None; nbrs.len()];
    rot[root] = Some(Matrix3::identity());
    let mut frontier = BinaryHeap::new();
    let mut seq = 0usize;
    let mut push_edges = |frontier: &mut BinaryHeap<Frontier>, from: usize| {
        for &(to, edge) in &nbrs[from] {
            frontier.push(Frontier {
                weight: weights[edge],
                seq,
                from,
                to,
                edge,
            });
            seq += 1;
        }
    };
    push_edges(&mut frontier, root);
    while let Some(Frontier { from, to, edge, .. }) = frontier.pop() {
        if rot[to].is_some() {
            continue;
        }
        let r_from = rot[from].expect("an edge is pushed once its image's rotation is set");
        let e = &edges[edge];
        rot[to] = Some(if e.image_a as usize == from {
            e.rotation * r_from
        } else {
            e.rotation.transpose() * r_from
        });
        push_edges(&mut frontier, to);
    }
    (root, rot)
}

/// Iterative chordal-mean rotation averaging over the component: each image's
/// rotation is re-estimated as the chordal mean of its neighbours' propagated
/// estimates weighted by their edges (`R_j ← polar(Σ over edges (i,j) of
/// w_ij · R_ij · R_i)`), sweeping
/// (Gauss–Seidel, ascending image order) until the largest single-image
/// update falls below [`AVG_TOL_RAD`] or [`MAX_AVERAGING_SWEEPS`]. Returns the
/// number of sweeps run.
fn average_sweeps(
    edges: &[RotationEdge],
    weights: &[f64],
    nbrs: &[Vec<(usize, usize)>],
    comp: &[usize],
    rot: &mut [Option<Matrix3<f64>>],
    progress: &Progress,
) -> Result<usize, Cancelled> {
    let get = |rot: &[Option<Matrix3<f64>>], i: u32| {
        rot[i as usize].expect("every image of the component was propagated")
    };
    let total = Some(MAX_AVERAGING_SWEEPS as u64);
    for sweep in 0..MAX_AVERAGING_SWEEPS {
        progress.check_cancel()?;
        progress.count(sweep as u64, total, "sweep");
        let mut max_update = 0.0f64;
        for &j in comp {
            let mut sum = Matrix3::<f64>::zeros();
            for &(_nbr, eidx) in &nbrs[j] {
                let e = &edges[eidx];
                let term = if e.image_b as usize == j {
                    e.rotation * get(rot, e.image_a)
                } else {
                    e.rotation.transpose() * get(rot, e.image_b)
                };
                sum += term * weights[eidx];
            }
            if let Some(new_r) = polar_rotation(&sum) {
                let old = rot[j].expect("every image of the component was propagated");
                max_update = max_update.max(rotation_angle(&(new_r * old.transpose())));
                rot[j] = Some(new_r);
            }
        }
        if max_update < AVG_TOL_RAD {
            progress.count(sweep as u64 + 1, total, "sweep");
            return Ok(sweep + 1);
        }
    }
    progress.count(MAX_AVERAGING_SWEEPS as u64, total, "sweep");
    Ok(MAX_AVERAGING_SWEEPS)
}

/// What [`average_rotations_by_image`] returns: the component, the rotations
/// by image, the root and the sweeps.
pub(crate) type AveragedByImage = (Vec<usize>, Vec<Option<Matrix3<f64>>>, Option<usize>, usize);

/// The largest component of `edges` over `n_img` images and its averaged
/// rotations, indexed by image (`None` outside the component), with the root
/// and the sweeps run. The edges' images are below `n_img`, no edge joins an
/// image to itself, and `weights` has one finite positive entry per edge.
pub(crate) fn average_rotations_by_image(
    edges: &[RotationEdge],
    weights: &[f64],
    n_img: usize,
    progress: &Progress,
) -> Result<AveragedByImage, Cancelled> {
    progress.check_cancel()?;
    let nbrs = neighbor_lists(edges, n_img);
    let comp = largest_component(&nbrs);
    if comp.is_empty() {
        return Ok((comp, vec![None; n_img], None, 0));
    }
    let (root, mut rot) = propagate_tree(edges, weights, &nbrs, &comp);
    let sweeps = average_sweeps(edges, weights, &nbrs, &comp, &mut rot, progress)?;
    Ok((comp, rot, Some(root), sweeps))
}

/// World-to-camera rotations from relative rotations between image pairs,
/// over the largest connected component of the graph the pairs form.
///
/// The rotations are propagated along a maximum-weight spanning tree grown from
/// the image with the largest summed edge weight (the lowest index among
/// ties), which starts at the identity, and then averaged: each image's
/// rotation is re-estimated as the weighted chordal mean of what its edges and
/// its neighbours' rotations give,
/// sweeping the images in ascending order until no rotation moves by more
/// than 0.1° in a sweep, or for [`MAX_AVERAGING_SWEEPS`] sweeps. Averaging
/// spreads over the graph's loops the error a chain of edges passes to the
/// end of a tree. The largest component is the one with the most images, the
/// one with the lowest image index among ties.
///
/// The edges may come from [`homography_rotation_edges`] or from any other
/// estimate of pair rotations, such as
/// [`fit_ray_rotation`](crate::geometry::fit_ray_rotation) on a pair's rays.
/// `weights`, one per edge, say how much each edge is trusted, such as the
/// inlier count of its fit: the tree prefers the heaviest edges, so a chain
/// of rotations reaches each image through the best-supported path, and each
/// edge's term in the chordal mean is scaled by its weight, so a well-supported
/// edge pulls its images harder than a weak one. Among equal weights the tree
/// takes edges in breadth-first order. `None` gives every edge the weight 1,
/// and is the breadth-first tree from the image with the most edges and the
/// plain chordal mean.
///
/// The work is linear in the edges for each of at most
/// [`MAX_AVERAGING_SWEEPS`] sweeps; a long chain of 100,000 images that does
/// not converge runs all of them in over a second. `progress` gets the count
/// of sweeps run, in the unit `sweep` with the sweep cap as its total (the
/// call stops below it once the rotations settle), and is checked for
/// cancellation before the tree is built and before each sweep.
///
/// # Errors
///
/// [`RotationOnlyError::SelfEdge`] for an edge whose two images are the same,
/// [`RotationOnlyError::NotARotation`] for an edge rotation that is not
/// finite or not orthonormal with determinant +1 to within 1e-6,
/// [`RotationOnlyError::Length`] or [`RotationOnlyError::Weight`] for weights
/// not one per edge or not finite and positive, and
/// [`RotationOnlyError::Cancelled`] when `progress` is cancelled.
pub fn average_rotations(
    edges: &[RotationEdge],
    weights: Option<&[f64]>,
    progress: &Progress,
) -> Result<AveragedRotations, RotationOnlyError> {
    if let Some(w) = weights {
        check_length("weights", w.len(), "edges", edges.len())?;
        if let Some(index) = w.iter().position(|x| !(x.is_finite() && *x > 0.0)) {
            return Err(RotationOnlyError::Weight {
                index,
                value: w[index],
            });
        }
    }
    for (edge, e) in edges.iter().enumerate() {
        if e.image_a == e.image_b {
            return Err(RotationOnlyError::SelfEdge { edge });
        }
        if !is_rotation(&e.rotation) {
            return Err(RotationOnlyError::NotARotation {
                array: "edges",
                index: edge,
            });
        }
    }
    // The images the edges name, ascending, and the edges over their ranks
    // in that list: the per-image tables then grow with the edges rather than
    // with the largest image index. The map keeps the order of the images, so
    // every ordering the averaging makes (component, root, sweep) is the same
    // as over the images' own indexes.
    let mut images: Vec<u32> = edges.iter().flat_map(|e| [e.image_a, e.image_b]).collect();
    images.sort_unstable();
    images.dedup();
    let rank = |image: u32| {
        images
            .binary_search(&image)
            .expect("every edge image is in the list built from them")
    };
    let dense: Vec<RotationEdge> = edges
        .iter()
        .map(|e| RotationEdge {
            image_a: rank(e.image_a) as u32,
            image_b: rank(e.image_b) as u32,
            rotation: e.rotation,
        })
        .collect();
    let ones;
    let weights = match weights {
        Some(w) => w,
        None => {
            ones = vec![1.0; edges.len()];
            &ones[..]
        }
    };
    let (comp, rot, root, sweeps) =
        average_rotations_by_image(&dense, weights, images.len(), progress)?;
    let rotations = comp
        .iter()
        .map(|&i| rot[i].expect("every image of the component was propagated"))
        .collect();
    Ok(AveragedRotations {
        image_indexes: comp.iter().map(|&i| images[i]).collect(),
        rotations,
        root: root.map(|r| images[r]),
        sweeps,
    })
}

// ── The rotation-only fit ────────────────────────────────────────────────────

/// Fit the rotation-only model to observations: every posed image's camera at
/// one shared centre with the given rotation, and every cluster a bearing, a
/// direction at infinity. Returns each cluster's bearing, each observation's
/// reprojection residual under that model, and which observations the model
/// refuses.
///
/// A cluster's bearing is the mean viewing direction of its observations in
/// the posed images: the normalised sum of their unit world-frame rays,
/// `Rᵢᵀ · ray(xᵢ)`. It depends on the observations and not on their order.
/// Each observation in a posed image is then reprojected from its cluster's
/// bearing through the image's rotation alone, since a translation does not
/// move a point at infinity, and is refused when the pixel distance to the
/// observation is not below `max_error_px`, or the camera does not see the
/// bearing: behind a perspective camera, 90° or more from the observation's
/// ray for a ray-path camera, observed at a pixel the lens maps no ray to, or
/// outside a lens model's domain. Observations in images that are not posed
/// take no part.
///
/// - `cameras`, `camera_indexes`: the cameras, and per image the index of the
///   camera that took it. `camera_indexes` has one entry per image.
/// - `posed_images`, `rotations`: the posed images, each once, and their
///   world-to-camera rotations in the canonical frame, aligned.
/// - `cluster_indexes`, `image_indexes`, `positions_xy`: per observation, its
///   cluster, its image and its pixel position, in any order.
/// - `max_error_px`: the residual at or above which an observation is
///   refused.
///
/// The call makes two passes over the observations, an unprojection each in
/// the first and a projection each in the second, which on a capture of four
/// million observations takes over a second. `progress` gets a count of the
/// observations behind it over both passes, in the unit `observation` with a
/// total of twice the observation count, and is checked for cancellation
/// every [`FIT_PROGRESS_CHUNK`] observations.
///
/// # Errors
///
/// [`RotationOnlyError`] when `rotations` is not as long as `posed_images`,
/// the observation arrays differ in length, an image index has no
/// `camera_indexes` entry, a camera index is not below the camera count, a
/// camera carries a rolling shutter the projection cannot apply, a rotation
/// is not a rotation to within 1e-6, a posed image is listed twice, a
/// position is not finite, `max_error_px` is not finite and positive, a
/// cluster index is at or above [`MAX_ROTATION_ONLY_CLUSTERS`], or a table
/// cannot be allocated; [`RotationOnlyError::Cancelled`] when `progress` is
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub fn fit_rotation_only(
    cameras: &[CameraIntrinsics],
    camera_indexes: &[u32],
    posed_images: &[u32],
    rotations: &[Matrix3<f64>],
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    max_error_px: f64,
    progress: &Progress,
) -> Result<RotationOnlyFit, RotationOnlyError> {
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
    for (camera, c) in cameras.iter().enumerate() {
        c.check_rolling_shutter()
            .map_err(|reason| RotationOnlyError::Camera { camera, reason })?;
    }
    check_length(
        "rotations",
        rotations.len(),
        "posed_images",
        posed_images.len(),
    )?;
    let n_obs = cluster_indexes.len();
    check_length(
        "image_indexes",
        image_indexes.len(),
        "cluster_indexes",
        n_obs,
    )?;
    check_length("positions_xy", positions_xy.len(), "cluster_indexes", n_obs)?;
    if !(max_error_px.is_finite() && max_error_px > 0.0) {
        return Err(RotationOnlyError::MaxError {
            value: max_error_px,
        });
    }
    let check_image = |array: &'static str, index: usize, image: u32| {
        if (image as usize) < n_img {
            Ok(())
        } else {
            Err(RotationOnlyError::ImageIndex {
                array,
                index,
                image,
                image_count: n_img,
            })
        }
    };
    for (index, &image) in image_indexes.iter().enumerate() {
        check_image("image_indexes", index, image)?;
    }
    if let Some(index) = positions_xy
        .iter()
        .position(|p| !(p[0].is_finite() && p[1].is_finite()))
    {
        return Err(RotationOnlyError::NonFinitePosition { index });
    }
    let n_clusters = match cluster_indexes.iter().max() {
        None => 0,
        Some(&cluster) if cluster as usize >= MAX_ROTATION_ONLY_CLUSTERS => {
            return Err(RotationOnlyError::ClusterIndexTooLarge { cluster });
        }
        Some(&cluster) => cluster as usize + 1,
    };

    // Per image, its rotation where posed.
    let mut rotation_of: Vec<Option<Matrix3<f64>>> =
        try_filled(n_img, None, "per-image rotations")?;
    for (index, (&image, r)) in posed_images.iter().zip(rotations).enumerate() {
        check_image("posed_images", index, image)?;
        if !is_rotation(r) {
            return Err(RotationOnlyError::NotARotation {
                array: "rotations",
                index,
            });
        }
        let slot = &mut rotation_of[image as usize];
        if slot.is_some() {
            return Err(RotationOnlyError::DuplicatePosedImage { image });
        }
        *slot = Some(*r);
    }

    // Bearings: the normalised sum of each cluster's unit world rays.
    let mut sums: Vec<Vector3<f64>> = try_filled(n_clusters, Vector3::zeros(), "bearing sums")?;
    let mut residuals_px: Vec<f64> = try_filled(n_obs, f64::NAN, "residuals")?;
    let mut refused: Vec<bool> = try_filled(n_obs, false, "refusals")?;
    // Each observation's ray, from the first pass, for the second's test of
    // whether the camera sees the bearing.
    let mut rays: Vec<Option<Vector3<f64>>> = try_filled(n_obs, None, "observed rays")?;
    // Two passes over the observations, counted together.
    let total = 2 * n_obs as u64;
    let tick = |done: usize| -> Result<(), Cancelled> {
        if done.is_multiple_of(FIT_PROGRESS_CHUNK) {
            progress.check_cancel()?;
            progress.count(done as u64, Some(total), "observation");
        }
        Ok(())
    };
    for k in 0..n_obs {
        tick(k)?;
        let image = image_indexes[k] as usize;
        let Some(r) = rotation_of[image] else {
            continue;
        };
        let cam = &cameras[camera_indexes[image] as usize];
        let Some(ray) = observed_ray(cam, &positions_xy[k]) else {
            continue;
        };
        sums[cluster_indexes[k] as usize] += r.transpose() * ray.normalize();
        rays[k] = Some(ray);
    }
    let bearings: Vec<[f64; 3]> = sums
        .iter()
        .map(|s| {
            let n = s.norm();
            if n > 1e-12 {
                let u = s / n;
                [u.x, u.y, u.z]
            } else {
                [f64::NAN; 3]
            }
        })
        .collect();

    // Residuals under the rotation-only model, and the refusals.
    for k in 0..n_obs {
        tick(n_obs + k)?;
        let image = image_indexes[k] as usize;
        let Some(r) = rotation_of[image] else {
            continue;
        };
        let cam = &cameras[camera_indexes[image] as usize];
        let b = bearings[cluster_indexes[k] as usize];
        let pc = r * Vector3::from(b);
        let residual =
            residual_norm(cam, &positions_xy[k], rays[k].as_ref(), &pc).unwrap_or(f64::INFINITY);
        residuals_px[k] = residual;
        // A NaN residual cannot arise here, so `>=` is the refusal.
        refused[k] = residual >= max_error_px;
    }
    progress.count(total, Some(total), "observation");

    Ok(RotationOnlyFit {
        bearings,
        residuals_px,
        refused,
    })
}

#[cfg(test)]
pub(crate) mod test_scenes;
#[cfg(test)]
mod tests;
