// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Core `.sfmr` data types: [`SfmrReconstruction`] and its parts.
//!
//! [`SfmrReconstruction`] holds all data from a `.sfmr` file using nalgebra
//! geometric types — the in-memory side of the format's I/O boundary, described
//! in `specs/formats/sfmr-file-format.md`. This file owns the type definitions
//! and their accessors; the rest of the type's surface lives in its children:
//!
//! - [`conversion`] — the `.sfmr` boundary: the [`sfmtool_sfmr_format::SfmrData`] round
//!   trip (the raw columnar I/O representation) plus the `load`/`save` wrappers.
//! - [`recompute`] — derived quantities recomputed from geometry: per-observation
//!   and per-point reprojection errors, and the depth statistics/histograms.
//! - [`affine_shape`] — an observation's keypoint affine shape, projected out of
//!   the point's patch frame.
//! - [`demo`] — a synthetic reconstruction with no files behind it.
//! - [`demo_scene`] — the demo scene: a textured ground and cube rendered
//!   into five photographs, for a reconstruction with ground truth.
//! - [`sift_keypoints`] — a `sift_files` reconstruction's inline keypoint
//!   column, filled from its `.sift` files.
//! - [`select_rows`] — the value with some observation rows and points taken
//!   out, every per-point and per-observation column kept in step.
//! - [`patch_surface`] — the patch surface a point set holds, and the one rule
//!   every edit carries each patch's rows and status by.
//!
//! The type itself is two owned halves: an [`ImageSet`] of the cameras, the
//! posed images and the per-image columns, and a [`PointSet`] of the points,
//! the tracks and the per-point and per-observation columns. Those live in
//! [`image_set`] and [`point_set`]; `specs/core/reconstruction/edited-reconstruction.md`
//! says why the line falls where it does.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use sfmtool_archive_io::parse_hash_bytes;
use sfmtool_sfmr_format::{
    AnnotationsData, ContentHash, MeasurementsData, SfmrMetadata, NO_REFERENCE_IMAGE,
    POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED,
};
use sfmtool_sift_format::{SiftContentHash, SiftError};

use crate::camera::intrinsics::IntrinsicAdjustment;
use crate::camera::CameraIntrinsics;
use crate::features::sift::ImageReadings;
use crate::reconstruction::colour_model::{ColourModelError, StoredColourModel};

mod affine_shape;
mod conversion;
mod demo;
mod demo_scene;
mod image_set;
mod patch_surface;
mod point_set;
mod readings;
mod recompute;
mod select_rows;
mod sift_keypoints;
mod view_direction_terms;

pub use affine_shape::patch_affine_shape;
#[cfg(test)]
pub(crate) use demo::rewrite_as_version_16_without_keypoints;
#[cfg(test)]
pub(crate) use demo_scene::{default_demo_scene, value_noise};
pub use demo_scene::{DemoScene, DemoSceneError, DemoSceneOptions};
pub use image_set::{ImageSet, PerImageAdjustments};
#[cfg(test)]
pub(crate) mod test_support {
    pub(crate) use super::patch_surface::test_support::*;
    pub(crate) use super::view_direction_terms::test_support::*;
}
pub use patch_surface::{
    carry_patch_surface_rows, carry_visibility_row, march_patch_surface, OldPatchRows,
    PatchFrameEdit, PatchSurfaceCarry, PatchSurfaceHeights, StoredPatchFrame,
    PATCH_SURFACE_KEEP_TEXELS, PATCH_SURFACE_MIN_RESAMPLED_SHARE,
};
pub(crate) use patch_surface::{
    mirrored_patch_codes, ray_box_entry, stored_surface_seen_texels, surface_seen_texels,
    texel_world, MARCH_BOX_PADDING,
};
pub(crate) use point_set::observation_confidence_byte;
pub use point_set::{patch_bitmap_is_stored, ObservationSource, PointSet, PointSetRowError};
pub use readings::{
    observation_reading_options, ObservationReading, ObservationReadingOptions,
    ObservationReadings, ReadingSampler, ReadingWindow,
};
/// The frame half of the rule [`patch_bitmap_is_stored`] is the bitmap half
/// of, defined by the format crate beside the derived normals that read it.
pub use sfmtool_sfmr_format::patch_frame_is_stored;
pub use sift_keypoints::SiftKeypointFill;
pub use view_direction_terms::{
    carry_view_direction_term, view_direction_in_patch_frame, view_direction_term_bounds,
    view_direction_term_mean_stops, view_direction_term_range_stops,
    view_direction_term_size_stops, view_direction_term_stops, view_direction_term_values,
    ViewDirectionTermBounds, ViewDirectionTermValue,
};

// Re-exported at the old path: `analysis::infinity::discover` imports it as
// `crate::reconstruction::data::observation_reprojection_error`.
pub(crate) use recompute::{
    observation_reprojection_error, observation_reprojection_residual, rms_reprojection_error_px,
    track_blocks, OBSERVATION_BLOCK, PARALLEL_OBSERVATION_BLOCK,
};

pub use conversion::unit_quaternion_preserving;

/// Errors from reconstruction operations that require external data.
#[derive(Debug)]
pub enum ReconstructionError {
    /// The `.sift` file at `path` could not be read, or does not hold what the
    /// reconstruction needs of it, or is not the file the reconstruction was
    /// built from ([`SiftError::OtherExtraction`]). `source` names the file
    /// ([`SiftError::in_file`]), so it is the whole message.
    SiftRead { path: PathBuf, source: SiftError },
    /// The operation is not supported for this reconstruction's feature source
    /// (e.g. a `.sift`-dependent step run on an `embedded_patches` recon).
    Unsupported(String),
    /// The caller named an image the reconstruction does not have.
    ImageIndexOutOfRange {
        /// The index asked for.
        index: usize,
        /// How many images the reconstruction has.
        count: usize,
    },
    /// The caller asked the operation to stop, and it did, so there is no
    /// result to hand back.
    Cancelled,
    /// A photograph the operation renders from could not be read.
    Photograph(String),
}

impl std::fmt::Display for ReconstructionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReconstructionError::SiftRead { source, .. } => write!(f, "{source}"),
            ReconstructionError::Unsupported(msg) => write!(f, "{msg}"),
            ReconstructionError::ImageIndexOutOfRange { index, count } => {
                write!(f, "image index {index} is out of range ({count} images)")
            }
            ReconstructionError::Photograph(msg) => {
                write!(f, "a photograph could not be read: {msg}")
            }
            ReconstructionError::Cancelled => write!(
                f,
                "the operation was asked to stop before it had an answer, so nothing was produced"
            ),
        }
    }
}

impl std::error::Error for ReconstructionError {
    /// The cause of a `SiftRead` is that of its `source`, whose message is
    /// its own.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SiftRead { source, .. } => source.source(),
            Self::Unsupported(_)
            | Self::ImageIndexOutOfRange { .. }
            | Self::Cancelled
            | Self::Photograph(_) => None,
        }
    }
}

impl ReconstructionError {
    /// A [`Self::SiftRead`] for `source`, which came of reading the `.sift`
    /// file at `path`.
    pub(crate) fn sift_read(path: PathBuf, source: SiftError) -> Self {
        Self::SiftRead {
            source: source.in_file(&path),
            path,
        }
    }
}

impl From<crate::progress::Cancelled> for ReconstructionError {
    fn from(_: crate::progress::Cancelled) -> Self {
        ReconstructionError::Cancelled
    }
}

/// A 3D point in the reconstruction.
///
/// Points are homogeneous: the on-disk `.sfmr` v2 format stores `(x, y, z, w)`.
/// Here the representation is normalised — a finite point (`w != 0`) stores its
/// Euclidean position in `position` with `w == 1.0`; a point at infinity
/// (`w == 0`) stores a unit-length direction in `position` with `w == 0.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Point3D {
    /// Euclidean position (finite point) or unit direction (point at infinity),
    /// in world coordinates. Disambiguated by `w`.
    pub position: Point3<f64>,
    /// Homogeneous coordinate: `1.0` for a finite point, `0.0` for a point
    /// at infinity.
    pub w: f64,
    /// RGB color (0-255 each).
    pub color: [u8; 3],
    /// RMS reprojection error in pixels.
    pub rms_reprojection_error: f32,
    /// Surface normal (unit vector in world coordinates). The default
    /// mean-viewing estimate leaves this `(0, 0, 0)` for a point at infinity.
    pub normal: Vector3<f32>,
}

impl Point3D {
    /// Whether this point is at infinity (`w == 0`).
    pub fn is_at_infinity(&self) -> bool {
        self.w == 0.0
    }
}

/// What the solve owns of each point, and what a caller-owned distance is
/// measured from -- the in-memory form of the `.sfmr` constraint triple
/// (`points3d/point_constraints`, `points3d/constraint_distances`,
/// `points3d/constraint_reference_images`).
///
/// The three vectors are parallel to [`PointSet::points`] and travel
/// as a set, because a constraint that named no distance and a distance that
/// named no constraint would each be half a statement. A reconstruction that
/// carries no constraints at all holds `None`, which is every point [free]; the
/// columns exist to say something other than that.
///
/// The codes are the format's own ([`POINT_CONSTRAINT_FREE`],
/// [`POINT_CONSTRAINT_RANGED`], [`POINT_CONSTRAINT_HELD`],
/// [`NO_REFERENCE_IMAGE`]) rather than a Rust enum, so this
/// layer neither re-encodes nor re-validates what the file states; the kernel's
/// `PointConstraints` is where a caller builds the adjustment's own typed form.
/// A file may number the constraints differently and states its own legend for
/// them, but that stops at the format boundary: the reader resolves a stored
/// code through the file's legend and hands back these codes, so what this layer
/// holds is always the canonical numbering.
///
/// [free]: POINT_CONSTRAINT_FREE
#[derive(Debug, Clone, PartialEq)]
pub struct PointConstraintColumns {
    /// One constraint per point: [`POINT_CONSTRAINT_FREE`],
    /// [`POINT_CONSTRAINT_RANGED`] or [`POINT_CONSTRAINT_HELD`].
    pub point_constraints: Vec<u8>,
    /// One distance per point: positive scene units or `+∞` where the
    /// constraint is ranged, `NaN` everywhere else.
    pub constraint_distances: Vec<f64>,
    /// One image index per point where a finite distance is measured from that
    /// image's camera centre, [`NO_REFERENCE_IMAGE`] everywhere else.
    pub constraint_reference_images: Vec<u32>,
}

impl PointConstraintColumns {
    /// `n_pt` free points -- the state the columns say nothing beyond, and the
    /// base a caller edits.
    pub fn all_free(n_pt: usize) -> Self {
        Self {
            point_constraints: vec![POINT_CONSTRAINT_FREE; n_pt],
            constraint_distances: vec![f64::NAN; n_pt],
            constraint_reference_images: vec![NO_REFERENCE_IMAGE; n_pt],
        }
    }

    /// How many points the columns describe.
    pub fn len(&self) -> usize {
        self.point_constraints.len()
    }

    /// Whether the columns describe no points at all.
    pub fn is_empty(&self) -> bool {
        self.point_constraints.is_empty()
    }

    /// Whether every point is free, which is the same statement as carrying no
    /// columns. The writer drops the columns in that case.
    pub fn is_all_free(&self) -> bool {
        self.point_constraints
            .iter()
            .all(|&k| k == POINT_CONSTRAINT_FREE)
    }

    /// Release point `p`: free, at no distance, from no image.
    pub fn free(&mut self, p: usize) {
        self.point_constraints[p] = POINT_CONSTRAINT_FREE;
        self.constraint_distances[p] = f64::NAN;
        self.constraint_reference_images[p] = NO_REFERENCE_IMAGE;
    }

    /// The rows at `idx`, in the order given -- the selection every edit that
    /// drops or reorders points applies. A constraint describes its own point,
    /// so the rows travel verbatim.
    pub fn select(&self, idx: &[usize]) -> Self {
        Self {
            point_constraints: idx.iter().map(|&i| self.point_constraints[i]).collect(),
            constraint_distances: idx.iter().map(|&i| self.constraint_distances[i]).collect(),
            constraint_reference_images: idx
                .iter()
                .map(|&i| self.constraint_reference_images[i])
                .collect(),
        }
    }

    /// Move every reference onto a re-indexed image set, `old_to_new[old]`
    /// holding the new index of a kept image and `None` for a removed one.
    ///
    /// A point whose reference image is gone becomes free: the distance was a
    /// statement about that camera's centre, and a reconstruction that no longer
    /// holds the camera cannot honour it. Releasing the point is the honest
    /// outcome -- the alternative, keeping a distance measured from nothing,
    /// would hand the next adjustment a constraint it cannot resolve.
    pub fn remap_images(&mut self, old_to_new: &[Option<u32>]) {
        for p in 0..self.len() {
            let old = self.constraint_reference_images[p];
            if old == NO_REFERENCE_IMAGE {
                continue;
            }
            match old_to_new.get(old as usize).copied().flatten() {
                Some(new) => self.constraint_reference_images[p] = new,
                None => self.free(p),
            }
        }
    }
}

/// An image in the reconstruction with its pose.
#[derive(Debug, Clone)]
pub struct SfmrImage {
    /// Image path relative to workspace (POSIX format).
    pub name: String,
    /// Index into the cameras array.
    pub camera_index: u32,
    /// World-to-camera rotation quaternion (WXYZ).
    pub quaternion_wxyz: UnitQuaternion<f64>,
    /// World-to-camera translation vector.
    pub translation_xyz: Vector3<f64>,
    /// How the intrinsics this image was taken with differ from its camera's:
    /// zero, the default, for an image read through its camera exactly.
    ///
    /// It travels with the image, so an edit that reorders, filters, merges or
    /// copies images carries it. Read an image's lens through
    /// [`ImageSet::image_intrinsics`], which applies it, rather than from this
    /// field.
    pub intrinsic_adjustment: IntrinsicAdjustment,
    /// The image's sharpness and gradient structure tensor, computed through
    /// [`ImageSet::image_to_gray`], or `None` where this value holds no row
    /// for the image (a value a solve or an import built, or an image added
    /// since). A row is meaningful only under that conversion, so
    /// an image is `None` whenever `image_to_gray` is.
    ///
    /// It travels with the image like `intrinsic_adjustment`. A save fills
    /// every `None` from the image's `.sift` or its photograph
    /// ([`SfmrReconstruction::fill_image_readings`]), since a `.sfmr` file
    /// stores a row for every image.
    pub readings: Option<ImageReadings>,
}

impl SfmrImage {
    /// Whether this image carries a pose: every component of its rotation and
    /// of its translation finite.
    ///
    /// Every `.sfmr` image row has the two fields, and a non-finite one is a
    /// placeholder rather than a registration, so an unposed image states no
    /// ray and has no centre. The one rule for every reader of a stored pose:
    /// which images a bundle adjustment solves, whether
    /// [`move_camera`](crate::reconstruction::move_camera::move_camera) has a
    /// pose to replace, which images a resection treats as already
    /// registered, which centres [`ImageSet::camera_centroid`] averages, and
    /// what the viewer greys an image's pose-dependent entries by.
    pub fn is_posed(&self) -> bool {
        self.quaternion_wxyz.coords.iter().all(|c| c.is_finite())
            && self.translation_xyz.iter().all(|c| c.is_finite())
    }

    /// Compute the camera center in world coordinates.
    ///
    /// For world-to-camera transform `(R, t)`, the camera center is `C = -R^T * t`.
    pub fn camera_center(&self) -> Point3<f64> {
        let r = self.quaternion_wxyz.to_rotation_matrix();
        Point3::from(-(r.transpose() * self.translation_xyz))
    }

    /// Compute the camera-to-world rotation matrix as a row-major `[f64; 9]`.
    ///
    /// This is R^T where R is the world-to-camera rotation from `quaternion_wxyz`.
    /// The result is in the format expected by [`crate::camera::frustum::compute_frustum_corners`].
    pub fn camera_to_world_rotation_flat(&self) -> [f64; 9] {
        let r = self.quaternion_wxyz.inverse().to_rotation_matrix();
        let m = r.matrix();
        [
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
        ]
    }
}

/// A single track observation linking an image to a 3D point.
///
/// The mode-specific 2D pixel — a `.sift` feature index (`sift_files`) or an
/// inline keypoint (`embedded_patches`) — lives in
/// [`PointSet::observations`], a column parallel to the track array,
/// rather than in this struct (so neither mode pays for the other's field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackObservation {
    /// Index into the images array.
    pub image_index: u32,
    /// Index into the points array.
    pub point_index: u32,
}

/// A full SfM reconstruction with all `.sfmr` data in ergonomic Rust types.
///
/// This is the Rust equivalent of Python's `SfmrReconstruction` class.
/// All fields from the `.sfmr` format are represented.
///
/// The data is two owned halves. [`ImageSet`] holds everything addressed by
/// image index -- the cameras, the posed images, the thumbnails, the depth
/// statistics and histograms, the rig grouping. [`PointSet`] holds everything
/// addressed by point or by observation -- the points, the CSR tracks, the
/// observation source, the patch frames and bitmaps, the optional per-point and
/// per-observation columns, and the derived indexes. The three fields above them
/// belong to neither: they describe the file this value came from or will become.
/// The forwarding methods below reach the halves for the reads a caller makes
/// most, so a caller that only wants a count or a point's observations does not
/// have to know which half answers.
#[derive(Clone)]
pub struct SfmrReconstruction {
    /// Resolved workspace directory path.
    pub workspace_dir: PathBuf,
    /// Top-level reconstruction metadata.
    pub metadata: SfmrMetadata,
    /// Content integrity hashes **of the file this value was read from**, or
    /// empty for a value that was not read from one.
    ///
    /// An invariant, not a cache:
    /// [`EditedReconstruction::base_content_hash`](crate::EditedReconstruction::base_content_hash)
    /// takes a non-empty value here at its word rather than spending a
    /// serialisation of the whole reconstruction to re-derive what the file
    /// already said. A copy that is about to be changed must therefore not
    /// carry these along, which is what [`SfmrReconstruction::clone_for_edit`]
    /// is for.
    pub content_hash: ContentHash,
    /// The cameras, the posed images, and every per-image column.
    pub image_set: ImageSet,
    /// The points, the tracks, and every per-point and per-observation column.
    pub point_set: PointSet,
}

impl SfmrReconstruction {
    /// Returns the point set's feature-source discriminator (`"sift_files"` or
    /// `"embedded_patches"`). See [`PointSet::feature_source`].
    pub fn feature_source(&self) -> &str {
        self.point_set.feature_source()
    }

    /// Returns the point set's per-observation feature indexes. See
    /// [`PointSet::feature_indexes`].
    pub fn feature_indexes(&self) -> Option<&[u32]> {
        self.point_set.feature_indexes()
    }

    /// Returns the point set's inline sub-pixel keypoints. See
    /// [`PointSet::keypoints_xy`].
    pub fn keypoints_xy(&self) -> Option<&Array2<f32>> {
        self.point_set.keypoints_xy()
    }

    /// Returns the point set's per-image feature-tool hashes. See
    /// [`PointSet::feature_tool_hashes`].
    pub fn feature_tool_hashes(&self) -> Option<&[[u8; 16]]> {
        self.point_set.feature_tool_hashes()
    }

    /// Returns the point set's per-image `.sift`-content hashes. See
    /// [`PointSet::sift_content_hashes`].
    pub fn sift_content_hashes(&self) -> Option<&[[u8; 16]]> {
        self.point_set.sift_content_hashes()
    }

    /// Returns the point set's per-image source-image hashes. See
    /// [`PointSet::image_file_hashes`].
    pub fn image_file_hashes(&self) -> Option<&[[u8; 16]]> {
        self.point_set.image_file_hashes()
    }

    /// Validates the point set's tracks, observation counts and
    /// observation-source columns against its points and this reconstruction's
    /// image count. See
    /// [`PointSet::validate_observation_columns`].
    pub fn validate_observation_columns(&self) -> Result<(), String> {
        self.point_set
            .validate_observation_columns(self.image_set.image_count())
    }

    /// Check that the patch frame and bitmap columns are parallel to `points`
    /// ([`PointSet::validate_patch_columns`]), that the normal confidence is
    /// parallel to `points`, that the optional per-point
    /// constraint columns are parallel to
    /// `points`, carry a constraint this format defines, and reference only images
    /// this reconstruction holds, and that each reference observation is `-1` or
    /// within its point's track and present only with the patch frame, with or
    /// without the patch bitmaps, and that the display-only marks are parallel
    /// to `points` and present only with the references. Returns a message
    /// describing the first violation.
    ///
    /// The companion of [`Self::validate_observation_columns`] on the point
    /// axis: the same in-memory editors that can leave an observation column out
    /// of step with the tracks can leave this one out of step with the points,
    /// and a stale image reference is the failure a file-level check would only
    /// catch at write time.
    pub fn validate_point_columns(&self) -> Result<(), String> {
        self.point_set.validate_patch_columns()?;
        if let Some(confidence) = &self.point_set.normal_confidence {
            if confidence.len() != self.point_set.points.len() {
                return Err(format!(
                    "normal_confidence length ({}) must match point count ({})",
                    confidence.len(),
                    self.point_set.points.len()
                ));
            }
        }
        if let Some(marks) = &self.point_set.display_only_references {
            if self.point_set.reference_observations.is_none() {
                return Err("display_only_references requires reference_observations".to_string());
            }
            if marks.len() != self.point_set.points.len() {
                return Err(format!(
                    "display_only_references length ({}) must match point count ({})",
                    marks.len(),
                    self.point_set.points.len()
                ));
            }
        }
        if let Some(references) = &self.point_set.reference_observations {
            // A save writes the column only with the patch frame, so one
            // without it would be dropped without a word.
            if self.point_set.patch_u_halfvec_xyz.is_none() {
                return Err("reference_observations requires the patch frame".to_string());
            }
            let counts = &self.point_set.observation_counts;
            if references.len() != counts.len() {
                return Err(format!(
                    "reference_observations length ({}) must match point count ({})",
                    references.len(),
                    counts.len()
                ));
            }
            for (p, (&r, &count)) in references.iter().zip(counts).enumerate() {
                if r != -1 && !(r >= 0 && (r as u32) < count) {
                    return Err(format!(
                        "point {p} names reference observation {r}, which is neither -1 \
                         nor one of its {count} observations"
                    ));
                }
            }
        }
        let Some(constraints) = &self.point_set.point_constraints else {
            return Ok(());
        };
        let n_pt = self.point_set.points.len();
        for (name, len) in [
            ("point_constraints", constraints.point_constraints.len()),
            (
                "constraint_distances",
                constraints.constraint_distances.len(),
            ),
            (
                "constraint_reference_images",
                constraints.constraint_reference_images.len(),
            ),
        ] {
            if len != n_pt {
                return Err(format!(
                    "point constraint column '{name}' length ({len}) must match point \
                     count ({n_pt})"
                ));
            }
        }
        let n_img = self.image_set.images.len();
        for p in 0..n_pt {
            let k = constraints.point_constraints[p];
            if !matches!(
                k,
                POINT_CONSTRAINT_FREE | POINT_CONSTRAINT_RANGED | POINT_CONSTRAINT_HELD
            ) {
                return Err(format!(
                    "point {p} has constraint {k}, which is not defined"
                ));
            }
            let c = constraints.constraint_reference_images[p];
            if c != NO_REFERENCE_IMAGE && c as usize >= n_img {
                return Err(format!(
                    "point {p} measures its distance from image {c}, past the {n_img} images"
                ));
            }
        }
        Ok(())
    }

    /// Number of registered images.
    pub fn image_count(&self) -> usize {
        self.image_set.image_count()
    }

    /// Returns the number of 3D points. See [`PointSet::point_count`].
    pub fn point_count(&self) -> usize {
        self.point_set.point_count()
    }

    /// Returns the number of track observations. See [`PointSet::observation_count`].
    pub fn observation_count(&self) -> usize {
        self.point_set.observation_count()
    }

    /// Number of camera models.
    pub fn camera_count(&self) -> usize {
        self.image_set.camera_count()
    }

    /// Number of physical distance measurements (`0` when absent). See
    /// [`ImageSet::distance_measurement_count`].
    pub fn distance_measurement_count(&self) -> usize {
        self.image_set.distance_measurement_count()
    }

    /// The measurements stored on this reconstruction, one field per kind,
    /// every kind `None` when there are none.
    pub fn measurements(&self) -> &MeasurementsData {
        &self.image_set.measurements
    }

    /// Number of edges drawn in the photographs (`0` when absent). See
    /// [`ImageSet::annotation_edge_count`].
    pub fn annotation_edge_count(&self) -> usize {
        self.image_set.annotation_edge_count()
    }

    /// Number of vertices of all the edges together (`0` when there are no
    /// edges). See [`ImageSet::edge_vertex_count`].
    pub fn edge_vertex_count(&self) -> usize {
        self.image_set.edge_vertex_count()
    }

    /// The geometric annotations stored on this reconstruction, one field per
    /// kind, every kind `None` when there are none.
    pub fn annotations(&self) -> &AnnotationsData {
        &self.image_set.annotations
    }

    /// The colour model of the reconstruction: one record per image and one
    /// vignetting curve per camera, each record's standard error, and what
    /// the last joint calibration measured. See [`ImageSet::colour_model`].
    pub fn colour_model(&self) -> &StoredColourModel {
        self.image_set.colour_model()
    }

    /// This reconstruction with its colour model replaced by `model`, as a
    /// new value that is no longer the file this one was read from
    /// ([`Self::clone_for_edit`]). The points' view-direction terms go as
    /// [`Self::set_colour_model`] says.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Counts`] where `model` does not hold one record
    /// per image and one vignetting curve per camera of this reconstruction.
    pub fn with_colour_model(&self, model: StoredColourModel) -> Result<Self, ColourModelError> {
        let mut out = self.clone_for_edit();
        out.set_colour_model(model)?;
        Ok(out)
    }

    /// Replace the colour model.
    ///
    /// The points' view-direction terms belong to the calibration they were
    /// fitted with, so they are kept only where `model` holds the figures the
    /// present model holds for them
    /// ([`ColourCalibrationRecord::view_direction_term`]), as one that adds
    /// the records of newly calibrated images does. The identity model and a
    /// new joint calibration hold none, and another calibration's figures
    /// are not those of these terms.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Counts`] where `model` does not hold one record
    /// per image and one vignetting curve per camera of this reconstruction;
    /// the value is then left as it is.
    ///
    /// [`ColourCalibrationRecord::view_direction_term`]: sfmtool_sfmr_format::ColourCalibrationRecord::view_direction_term
    pub fn set_colour_model(&mut self, model: StoredColourModel) -> Result<(), ColourModelError> {
        let figures = |r: &Self| Some(r.colour_model().calibration()?.view_direction_term);
        let held = figures(self);
        self.image_set.set_colour_model(model)?;
        if figures(self) != held {
            self.point_set.view_direction_terms = None;
        }
        self.drop_view_direction_terms_without_figures();
        Ok(())
    }

    /// The intrinsics image `image_index` was taken with. See
    /// [`ImageSet::image_intrinsics`].
    pub fn image_intrinsics(&self, image_index: usize) -> Cow<'_, CameraIntrinsics> {
        self.image_set.image_intrinsics(image_index)
    }

    /// Returns a point's observations, or `None` for an index past the points.
    /// See [`PointSet::observations_for_point`].
    pub fn observations_for_point(&self, point_idx: usize) -> Option<&[TrackObservation]> {
        self.point_set.observations_for_point(point_idx)
    }

    /// Looks up the row for an `(image, point, feature)` observation. See
    /// [`PointSet::observation_row`].
    pub fn observation_row(
        &self,
        image_index: usize,
        point_index: u32,
        feature_index: u32,
    ) -> Option<usize> {
        self.point_set
            .observation_row(image_index, point_index, feature_index)
    }

    /// Returns the image indices that observe a point, or `None` for an index
    /// past the points. See [`PointSet::track_image_indices`].
    pub fn track_image_indices(&self, point_idx: usize) -> Option<Vec<usize>> {
        self.point_set.track_image_indices(point_idx)
    }

    /// The path image `image_idx`'s `.sift` file has in the workspace, whether
    /// or not there is a file: [`Self::sift_path_for_image_name`] of the
    /// image's name. A caller that holds the image takes the path from that
    /// method, which has no index to refuse.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::ImageIndexOutOfRange`] for an index past the
    /// images.
    pub fn sift_path_for_image(&self, image_idx: usize) -> Result<PathBuf, ReconstructionError> {
        self.check_image_index(image_idx)?;
        Ok(self.sift_path_for_image_name(&self.image_set.images[image_idx].name))
    }

    /// The path the `.sift` file of the image named `image_name` has in the
    /// workspace, whether or not there is a file or an image of that name.
    ///
    /// The path follows the convention:
    /// `{workspace_dir}/{image_parent}/{feature_prefix_dir}/{image_basename}.sift`
    ///
    /// where `feature_prefix_dir` (e.g., `"features/sift-colmap-{hash}"`) is
    /// stored in `metadata.workspace.feature_prefix_dir`.
    ///
    /// ```no_run
    /// # fn run(recon: &sfmtool_core::SfmrReconstruction) {
    /// for image in &recon.image_set.images {
    ///     let path = recon.sift_path_for_image_name(&image.name);
    ///     println!("{}: {}", image.name, path.display());
    /// }
    /// # }
    /// ```
    pub fn sift_path_for_image_name(&self, image_name: &str) -> PathBuf {
        sift_path(
            &self.workspace_dir,
            &self.metadata.workspace.contents.feature_prefix_dir,
            image_name,
        )
    }

    /// [`Self::sift_path_for_image`], checked to be the `.sift` file this
    /// reconstruction was built from.
    ///
    /// The feature indexes of a `sift_files` reconstruction are rows of that
    /// very file: in another extraction of the photograph they are other
    /// features. So whatever looks a feature up by its index, or adds
    /// observations by index, takes the path from here. Only the file's
    /// metadata and stored content hash are read
    /// ([`Self::check_sift_content`]), about 0.2 ms.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::SiftRead`], which names the file, when there is
    /// no readable file or it is another extraction, and
    /// [`ReconstructionError::ImageIndexOutOfRange`] for an index past the
    /// images.
    ///
    /// ```no_run
    /// # fn run(recon: &sfmtool_core::SfmrReconstruction) {
    /// match recon.checked_sift_path(0) {
    ///     Ok(path) => println!("built from {}", path.display()),
    ///     Err(e) => println!("{e}"),
    /// }
    /// # }
    /// ```
    pub fn checked_sift_path(&self, image_idx: usize) -> Result<PathBuf, ReconstructionError> {
        let path = self.sift_path_for_image(image_idx)?;
        match sfmtool_sift_format::read_sift_metadata(&path) {
            Ok((_, _, content_hash)) => self.check_sift_content(image_idx, &content_hash)?,
            Err(e) => return Err(ReconstructionError::sift_read(path, e)),
        }
        Ok(path)
    }

    /// Check `content_hash`, as read from image `image_idx`'s `.sift` file,
    /// against the image's entry of [`Self::sift_content_hashes`]. For a
    /// caller whose read of the file returns the hash, which
    /// [`Self::checked_sift_path`] would open the file once more for.
    ///
    /// An `embedded_patches` reconstruction records no such hash and has no
    /// feature indexes, so any file passes.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::SiftRead`], which names the file, when the hash
    /// is not the recorded one, and
    /// [`ReconstructionError::ImageIndexOutOfRange`] for an index past the
    /// images.
    pub fn check_sift_content(
        &self,
        image_idx: usize,
        content_hash: &SiftContentHash,
    ) -> Result<(), ReconstructionError> {
        self.check_image_index(image_idx)?;
        let Some(hashes) = self.sift_content_hashes() else {
            return Ok(());
        };
        let stored = parse_hash_bytes(&content_hash.content_xxh128).ok();
        if stored.is_some() && stored.as_ref() == hashes.get(image_idx) {
            return Ok(());
        }
        Err(ReconstructionError::sift_read(
            self.sift_path_for_image(image_idx)?,
            SiftError::OtherExtraction,
        ))
    }

    fn check_image_index(&self, index: usize) -> Result<(), ReconstructionError> {
        let count = self.image_set.images.len();
        if index < count {
            return Ok(());
        }
        Err(ReconstructionError::ImageIndexOutOfRange { index, count })
    }

    /// The positions of the first `count` features of image `image_idx`'s
    /// `.sift` file, or of all of them when it has fewer, once
    /// [`Self::checked_sift_path`] has accepted the file. Its errors are that
    /// method's.
    pub fn read_sift_positions(
        &self,
        image_idx: usize,
        count: usize,
    ) -> Result<Vec<[f32; 2]>, ReconstructionError> {
        let path = self.checked_sift_path(image_idx)?;
        sfmtool_sift_format::read_sift_positions(&path, count)
            .map_err(|e| ReconstructionError::sift_read(path, e))
    }

    /// Rebuild derived fields (observation offsets, feature→point maps, and the
    /// `infinity_point_count` cache) from the current `tracks`,
    /// `observation_counts`, `images`, and `points`.
    ///
    /// Call this after mutating tracks, observation counts, or point
    /// `w`-values externally.
    pub fn rebuild_derived_fields(&mut self) {
        let image_count = self.image_set.image_count();
        self.point_set.rebuild_derived_fields(image_count);
    }
}

/// The `.sift` file of the image `image_name` in the workspace at
/// `workspace_dir`, by the convention
/// [`SfmrReconstruction::sift_path_for_image_name`] gives, for a caller that has read
/// a `.sfmr` file's metadata and image names and no more.
pub(crate) fn sift_path(
    workspace_dir: &Path,
    feature_prefix_dir: &str,
    image_name: &str,
) -> PathBuf {
    let image_rel = Path::new(image_name);
    let image_parent = image_rel.parent().unwrap_or(Path::new(""));
    let image_basename = image_rel.file_name().unwrap_or_default();
    let sift_filename = format!("{}.sift", image_basename.to_string_lossy());

    workspace_dir
        .join(image_parent)
        .join(feature_prefix_dir)
        .join(&sift_filename)
}

/// Count 3D points at infinity (`w == 0`) in a slice. Shared by every
/// constructor and refresh site so the cached `infinity_point_count` stays
/// consistent.
pub(crate) fn count_points_at_infinity(points: &[Point3D]) -> usize {
    points.iter().filter(|p| p.is_at_infinity()).count()
}

/// Compute prefix sum offsets from observation counts.
///
/// Returns a vector of length `counts.len() + 1` where `offsets[i]` is the
/// index into the tracks array where point `i`'s observations begin.
pub(super) fn compute_observation_offsets(counts: &[u32]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    offsets.push(0);
    for &count in counts {
        offsets.push(offsets.last().unwrap() + count as usize);
    }
    offsets
}

#[cfg(test)]
pub(crate) mod adjusted_fixture;
#[cfg(test)]
mod tests;
