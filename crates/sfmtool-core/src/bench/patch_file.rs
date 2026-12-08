// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Saving one patch or one track to a `.sfmr-patch.json` file, and loading
//! such a file as an editable track.
//!
//! A patch file holds what someone needs to look at one patch again without
//! the reconstruction it came from: the point, its patch frame, its surface
//! and bitmap, and for each photograph that sees it the keypoint, the camera
//! centre, the visibility bits and the photograph pixel each texel lands on.
//! [`patch_file_data`] builds that from a track and the reconstruction whose
//! cameras, images and columns it is read against; [`save_patch`] writes it,
//! and [`save_point_patch`] does both for a point of a version.
//!
//! Loading matches the file's observations to the target's images by name and
//! returns an editable track ([`load_patch`], [`track_from_patch`]). It never
//! refuses because the two disagree about world coordinates: it measures how
//! far the target's camera centres are from the file's and how far the patch
//! centre projects from the file's keypoints through the target's cameras,
//! reports both, warns where they are past a tolerance, and loads anyway. The
//! track carries the file's source as provenance and no origin, so committing
//! it appends a point; a caller that knows the version the file came from can
//! set an origin explicitly.
//!
//! `specs/core/bench/patch-file.md` is the design, and
//! `specs/formats/sfmr-patch-file-format.md` the format.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use ndarray::{Array2, Array3};
use sfmtool_sfmr_format::{pack_visibility_bits, unpack_visibility_bits, PatchSurfaceStatus};
use sfmtool_sfmr_patch_format::{
    read_sfmr_patch, write_sfmr_patch, SfmrPatchData, SfmrPatchError, SfmrPatchObservation,
    SfmrPatchSource, SfmrPatchSurface, SFMR_PATCH_MIN_OBSERVATIONS,
};

use crate::camera::WarpMap;
use crate::geometry::RigidTransform;
use crate::patch::cloud::{split_halfvec, OrientedPatch};
use crate::progress::{progress_warn, Progress};
use crate::reconstruction::data::observation_reprojection_error;
use crate::reconstruction::{PatchSurfaceHeights, SfmrImage, StoredPatchFrame};

use super::patch_surface::{stored_frame, TrackPatchSurface};
use super::steps::{track_of_point, CreateTrackError};
use super::track::{
    EditableTrack, Observation, Origin, PatchFileRows, Provenance, Stage, TrackMeasurement,
    TrackPayload, TrackSource, Verdict,
};
use super::{Bench, BenchItem};
use crate::reconstruction::EditedReconstruction;

#[cfg(test)]
mod tests;

/// The share of the median distance from the file's camera centres to the
/// patch centre by which a target's camera centre may differ from the file's
/// before loading warns. A camera centre moved by `δ` at distance `d` moves
/// the patch centre's projection by at most `f · δ / d` px for a focal length
/// of `f` px, so at `δ / d = 10⁻⁴` a camera of focal length up to 5000 px
/// moves it by at most half a pixel, under the reprojection tolerance's floor.
pub const CAMERA_CENTER_TOLERANCE_SHARE: f64 = 1e-4;

/// The least reprojection tolerance, in pixels. A point whose stored RMS
/// error is near zero would otherwise warn on any difference at all.
pub const MIN_REPROJECTION_TOLERANCE_PX: f64 = 1.0;

/// Why a patch could not be saved or loaded.
#[derive(Debug)]
pub enum PatchFileError {
    /// The point index is past the reconstruction's points.
    NoSuchPoint {
        /// The index asked for.
        point: usize,
        /// How many points the reconstruction holds.
        point_count: usize,
    },
    /// The point has no patch to save: the reconstruction holds no patch
    /// frames, or the point's `u` is zero or its frame gives no normal.
    NoPatch(usize),
    /// The track has no patch to save: no patch frame, a zero `u` or a frame
    /// that gives no normal.
    NoTrackPatch,
    /// The track carries no position, so nothing has triangulated it.
    NoPosition,
    /// The reconstruction holds no inline keypoints to save the observations'
    /// keypoints from (a `sift_files` value read from a version 16 file
    /// without them).
    NoKeypoints,
    /// An observation to save carries no keypoint.
    NoKeypoint {
        /// Its index in the track's observations.
        observation: usize,
        /// The image it names.
        image: u32,
    },
    /// An observation to save names an image the reconstruction does not hold.
    ImageOutOfRange {
        /// The index named.
        image: u32,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// An observation of the point is of an image with no pose, which has no
    /// camera centre and no texel pixels.
    UnposedImage {
        /// The image's name.
        image_name: String,
    },
    /// The target identifies its observations by `.sift` features, and a
    /// patch file's observations name pixels, not features.
    SiftFilesTarget,
    /// Fewer of the file's observations name an image of the target than a
    /// point needs.
    TooFewObservations {
        /// How many name one of its images.
        matched: usize,
        /// The image names it does not hold.
        missing: Vec<String>,
    },
    /// The file's source point index does not fit the `u32` an origin names.
    SourcePointIndex(u64),
    /// A label for a bench item is empty or holds a control character.
    Label(super::BenchError),
    /// The file could not be read or written, or breaks a rule of the format.
    Format(SfmrPatchError),
}

impl std::fmt::Display for PatchFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchPoint { point, point_count } => write!(
                f,
                "point {point} is past the reconstruction's {point_count} points"
            ),
            Self::NoPatch(point) => write!(
                f,
                "point {point} has no patch: the reconstruction holds no patch frames, or the \
                 point's u is zero or its frame gives no normal"
            ),
            Self::NoTrackPatch => write!(
                f,
                "the track has no patch: it carries no patch frame, or its u is zero or its \
                 frame gives no normal"
            ),
            Self::NoPosition => write!(
                f,
                "the track has no position; fit or triangulate it before saving"
            ),
            Self::NoKeypoints => write!(
                f,
                "the reconstruction holds no inline keypoints to save the observations from"
            ),
            Self::NoKeypoint { observation, image } => write!(
                f,
                "observation {observation} of the track, in image {image}, has no keypoint to \
                 save"
            ),
            Self::ImageOutOfRange { image, image_count } => write!(
                f,
                "image {image} is past the {image_count} images of the reconstruction"
            ),
            Self::UnposedImage { image_name } => write!(
                f,
                "the point is observed in {image_name}, which has no pose, so the image has no \
                 camera centre and the patch no pixels in it"
            ),
            Self::SiftFilesTarget => write!(
                f,
                "the target identifies its observations by .sift features, and a patch file's \
                 observations name pixels rather than features; load it into an \
                 embedded_patches reconstruction"
            ),
            Self::TooFewObservations { matched, missing } => write!(
                f,
                "{matched} of the file's observations name an image of the target, and a point \
                 needs at least {SFMR_PATCH_MIN_OBSERVATIONS}; the target holds none of {}",
                missing.join(", ")
            ),
            Self::SourcePointIndex(index) => write!(
                f,
                "the file's source point index {index} does not fit the u32 an origin names"
            ),
            Self::Label(e) => write!(f, "{e}"),
            Self::Format(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PatchFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Label(e) => Some(e),
            Self::Format(e) => Some(e),
            _ => None,
        }
    }
}

impl From<SfmrPatchError> for PatchFileError {
    fn from(e: SfmrPatchError) -> Self {
        Self::Format(e)
    }
}

/// What became of the file's patch surface in the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadedSurface {
    /// The target holds the file's height field, status and visibility bits.
    Kept,
    /// The target holds patch surfaces and the point is unmeasured there: the
    /// file holds no surface, or one at another resolution than the target's.
    Unmeasured,
    /// The target holds no patch surfaces, or no patch frames.
    NotHeld,
}

impl LoadedSurface {
    /// The name Python reads: `"kept"`, `"unmeasured"` or `"not_held"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::Unmeasured => "unmeasured",
            Self::NotHeld => "not_held",
        }
    }
}

/// What became of the file's patch bitmap in the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadedBitmap {
    /// The target holds the file's bitmap.
    Kept,
    /// The target holds bitmaps and the point's row stores none: the file
    /// holds no bitmap, or one at another resolution than the target's.
    Blank,
    /// The target holds no patch bitmaps.
    NotHeld,
}

impl LoadedBitmap {
    /// The name Python reads: `"kept"`, `"blank"` or `"not_held"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::Blank => "blank",
            Self::NotHeld => "not_held",
        }
    }
}

/// One of the file's observations the target holds the image of.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedObservation {
    /// The image's name.
    pub image_name: String,
    /// Its index in the target.
    pub image_index: u32,
    /// The distance between the file's camera centre and the target's, in
    /// world units, or `None` where the target's image has no pose.
    pub camera_center_distance: Option<f64>,
    /// The pixel distance between the file's keypoint and where the file's
    /// patch centre projects through the target's camera, or `None` where it
    /// does not project (the image has no pose, or the point is behind it or
    /// outside its lens model's domain).
    pub reprojection_error_px: Option<f64>,
}

/// How well a patch file matched the reconstruction it was loaded into, and
/// what became of its parts.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadPatchReport {
    /// Always `None`: loading adds no point. A caller that commits the
    /// returned track reads the new index from the commit's report.
    pub point_index: Option<u32>,
    /// The observations loaded, in the file's order.
    pub observations: Vec<LoadedObservation>,
    /// The file's image names the target does not hold, in the file's order;
    /// their observations are left off.
    pub missing_image_names: Vec<String>,
    /// The largest [`LoadedObservation::camera_center_distance`], `None` where
    /// none was measured.
    pub max_camera_center_distance: Option<f64>,
    /// The camera-centre distance past which loading warns:
    /// [`CAMERA_CENTER_TOLERANCE_SHARE`] of the median distance from the
    /// file's camera centres to its patch centre. `None` for a point at
    /// infinity, whose projection no camera centre moves.
    pub camera_center_tolerance: Option<f64>,
    /// The median of the measured reprojection errors, in px.
    pub median_reprojection_error_px: Option<f64>,
    /// The largest of them.
    pub max_reprojection_error_px: Option<f64>,
    /// The median past which loading warns: twice the file's stored RMS
    /// error, and at least [`MIN_REPROJECTION_TOLERANCE_PX`].
    pub median_reprojection_tolerance_px: f64,
    /// The largest error past which loading warns: twice the most one
    /// observation can reach at the file's stored RMS error, `√N` times it for
    /// the file's `N` observations, and at least
    /// [`MIN_REPROJECTION_TOLERANCE_PX`].
    pub max_reprojection_tolerance_px: f64,
    /// What became of the file's patch surface.
    pub patch_surface: LoadedSurface,
    /// What became of the file's patch bitmap.
    pub patch_bitmap: LoadedBitmap,
    /// Whether the target held the patch frame.
    pub patch_frame_kept: bool,
    /// One sentence per warning, as `progress` was told them.
    pub warnings: Vec<String>,
}

/// What saving a patch wrote, for the caller's log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavePatchReport {
    /// The `source.point_index` written.
    pub point_index: u64,
    /// The `source.content_xxh128` written, `None` for a value read from no
    /// file.
    pub content_xxh128: Option<String>,
}

impl SavePatchReport {
    fn of(source: &SfmrPatchSource) -> Self {
        Self {
            point_index: source.point_index,
            content_xxh128: source.content_xxh128.clone(),
        }
    }
}

/// How a load reads a patch file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadPatchOptions {
    /// The label [`load_patch_on_bench`] puts the track under. `None` mints
    /// `patch_<source point index>`, or `patch` where the file names none.
    pub label: Option<String>,
    /// Set the loaded track's origin to the file's source point index at this
    /// version, so a commit replaces that point. `None`, the default, leaves
    /// no origin, so a commit appends a new point: the file's source point
    /// index is provenance, not a claim that the target holds the same point
    /// at that index. Set this only when the target is that version.
    pub origin_version: Option<u64>,
}

/// The contents of a `.sfmr-patch.json` file for `track`, read against
/// `edited`.
///
/// `edited` supplies the camera poses, the image names and intrinsics, the
/// world unit and the columns a source reconstruction holds; `track` supplies
/// the patch. The observations are the track's `in` observations, in track
/// order, so saving a track writes what a commit of it would write. Each
/// observation's texel pixels are where each texel centre of the patch, slid
/// onto that observation's keypoint as its tile is cut
/// ([`OrientedPatch::seen_at_keypoint`]), lands in the photograph through the
/// image's camera, through the patch's surface where it is measured
/// ([`WarpMap::from_patch_surface`]); `NaN` where it lands on none. The RMS
/// error is over the observations whose keypoint the point projects to a pixel
/// for.
///
/// The grids share one resolution `R`: the context's patch surface's where it
/// holds one, else its saved bitmaps', else its default bitmap resolution.
/// The track's surface and bitmap are written only where the context holds
/// that kind of column.
///
/// The source is the track's [`TrackSource`] where it has one, and otherwise
/// a value read from no file at the origin's point index, or `0` with no
/// origin. A track on the bench from a point carries its source
/// ([`track_of_point`]); a loaded track carries its file's.
///
/// # Errors
///
/// [`PatchFileError::NoTrackPatch`] at the cluster stage or without a usable
/// patch frame, [`PatchFileError::NoPosition`] before anything has placed the
/// track, [`PatchFileError::NoKeypoints`] where the context holds no inline
/// keypoints, [`PatchFileError::NoKeypoint`] for an `in` observation without
/// one, [`PatchFileError::ImageOutOfRange`], [`PatchFileError::UnposedImage`],
/// and [`PatchFileError::Format`] where the result breaks a rule of the format
/// (fewer than two `in` observations, or a non-finite value).
pub fn patch_file_data(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<SfmrPatchData, PatchFileError> {
    let payload = match &track.stage {
        Stage::Track(payload) => payload,
        Stage::Cluster(_) => return Err(PatchFileError::NoTrackPatch),
    };
    let set = &edited.base.point_set;
    let position = payload.position.ok_or(PatchFileError::NoPosition)?;
    let at_infinity = payload.at_infinity;
    let frame = {
        let patch = payload
            .patch_frame
            .as_ref()
            .ok_or(PatchFileError::NoTrackPatch)?;
        let [u, v] = patch.stored_halfvecs();
        let frame = StoredPatchFrame {
            position: [position.x, position.y, position.z],
            w: if at_infinity { 0.0 } else { 1.0 },
            u,
            v,
        };
        if !frame.has_patch_surface() {
            return Err(PatchFileError::NoTrackPatch);
        }
        frame
    };
    if !edited.has_keypoints() {
        return Err(PatchFileError::NoKeypoints);
    }
    let surface_columns = set.patch_surface();
    let saved_bitmaps = set
        .saved_patch_bitmap_resolution()
        .and(set.patch_bitmaps_y_x_rgba.as_deref());
    let r = surface_columns
        .map(|s| s.resolution)
        .or(saved_bitmaps.map(|b| b.shape()[1]))
        .unwrap_or(set.default_bitmap_resolution() as usize);

    let track_surface = surface_columns
        .is_some()
        .then(|| payload.patch_surface_in_frame())
        .flatten()
        .filter(|surface| surface.resolution == r);
    let surface = track_surface.as_ref().map(|surface| SfmrPatchSurface {
        status: surface.status,
        height_codes_y_x: Array2::from_shape_vec((r, r), surface.height_codes_y_x.clone())
            .expect("a track surface holds R² height codes"),
    });
    let heights = track_surface.as_ref().and_then(|surface| {
        (surface.status == PatchSurfaceStatus::Measured)
            .then(|| PatchSurfaceHeights::from_codes(&surface.height_codes_y_x, r))?
    });

    let (u_axis, hu) = split_halfvec(frame.u);
    let (v_axis, hv) = split_halfvec(frame.v);
    let mut patch = OrientedPatch::new(position, u_axis, v_axis, [hu, hv]);
    patch.w = frame.w;

    let kept = track.in_observations();
    let mut squared = Vec::with_capacity(kept.len());
    let mut observations = Vec::with_capacity(kept.len());
    for &i in &kept {
        let observation = &track.observations[i];
        let image_index = observation.image as usize;
        let image = edited.base.image_set.images.get(image_index).ok_or(
            PatchFileError::ImageOutOfRange {
                image: observation.image,
                image_count: edited.base.image_set.images.len(),
            },
        )?;
        if !image.is_posed() {
            return Err(PatchFileError::UnposedImage {
                image_name: image.name.clone(),
            });
        }
        let measurement = observation
            .track
            .as_ref()
            .ok_or(PatchFileError::NoKeypoint {
                observation: i,
                image: observation.image,
            })?;
        let keypoint = measurement.keypoint.ok_or(PatchFileError::NoKeypoint {
            observation: i,
            image: observation.image,
        })?;
        let camera = edited.base.image_intrinsics(image_index);
        let pose = pose_of(image);
        let keypoint_f64 = keypoint.map(f64::from);
        if let Some(e) = observation_reprojection_error(
            &image.quaternion_wxyz,
            &image.translation_xyz,
            &camera,
            &position,
            at_infinity,
            keypoint_f64,
        ) {
            squared.push(e * e);
        }
        let seen = patch.seen_at_keypoint(&camera, &pose, Some(keypoint_f64));
        let map = WarpMap::from_patch_surface(&seen, heights.as_ref(), &camera, &pose, r as u32);
        let texel_pixels = Array3::from_shape_fn((r, r, 2), |(y, x, c)| {
            let (px, py) = map.source_xy(x as u32, y as u32);
            if c == 0 {
                px
            } else {
                py
            }
        });
        let visibility = track_surface.as_ref().map(|surface| {
            // A patch file stores visibility per observation, and a track
            // read from a point or a patch file carries those rows. The
            // bench's own surface is per image, so the rows are used only
            // while they are stated against the frame the track now stands
            // in; otherwise the carried per-image row is the current one.
            let bits = payload
                .patch_file_rows
                .as_ref()
                .filter(|rows| Some(rows.frame) == track_surface.as_ref().map(|s| s.frame))
                .and_then(|rows| rows.rows.get(i).cloned().flatten())
                .unwrap_or_else(|| surface.visibility_row(observation.image));
            Array2::from_shape_vec((r, r), unpack_visibility_bits(&bits, r * r)).expect("R² bits")
        });
        let center = image.camera_center();
        observations.push(SfmrPatchObservation {
            image_name: image.name.clone(),
            keypoint_xy: keypoint,
            camera_center_xyz: [center.x, center.y, center.z],
            patch_visibility_y_x: visibility,
            texel_pixels_y_x_xy: texel_pixels,
        });
    }
    let rms = if squared.is_empty() {
        0.0
    } else {
        (squared.iter().sum::<f64>() / squared.len() as f64).sqrt()
    };

    let bitmap = saved_bitmaps
        .and_then(|_| payload.bitmap.clone())
        .filter(|b| crate::reconstruction::patch_bitmap_is_stored(b.view()));
    // A reference the display render alone picked is written as `-1`, as a
    // save of the reconstruction writes it; a reference the track has moved
    // to since is a reference the bench holds, and is written.
    let reference_observation = if edited.has_reference_observations()
        && payload.display_only_reference != payload.reference
    {
        payload
            .reference
            .and_then(|reference| kept.iter().position(|&i| i == reference))
    } else {
        None
    };
    let source = match &track.source {
        Some(source) => SfmrPatchSource {
            content_xxh128: source.content_xxh128.clone(),
            point_index: source
                .point_index
                .or_else(|| track.origin.map(|origin| u64::from(origin.point)))
                .unwrap_or(0),
            world_space_unit: source.world_space_unit.clone(),
        },
        None => SfmrPatchSource {
            content_xxh128: None,
            point_index: track.origin.map_or(0, |origin| u64::from(origin.point)),
            world_space_unit: edited.base.metadata.world_space_unit.clone(),
        },
    };
    let data = SfmrPatchData {
        source,
        position_xyzw: [
            position.x,
            position.y,
            position.z,
            if at_infinity { 0.0 } else { 1.0 },
        ],
        color_rgb: payload.color,
        rms_reprojection_error_px: rms,
        normal_confidence: set
            .normal_confidence
            .as_ref()
            .and(payload.normal_confidence),
        patch_u_halfvec_xyz: frame.u,
        patch_v_halfvec_xyz: frame.v,
        resolution: r,
        patch_surface: surface,
        patch_bitmap_y_x_rgba: bitmap,
        reference_observation,
        observations,
    };
    data.validate()
        .map_err(|e| PatchFileError::Format(SfmrPatchError::InvalidFormat(e)))?;
    Ok(data)
}

/// Write `track`'s patch to `path` as a `.sfmr-patch.json` file
/// ([`patch_file_data`]).
///
/// # Errors
///
/// As [`patch_file_data`], and [`PatchFileError::Format`] where the file
/// cannot be written.
pub fn save_patch(
    edited: &EditedReconstruction,
    track: &EditableTrack,
    path: &Path,
) -> Result<SavePatchReport, PatchFileError> {
    write_patch(path, patch_file_data(edited, track)?)
}

/// Write point `point` of `edited` to `path` as a `.sfmr-patch.json` file, the
/// way the viewer's *Save Patch...* does.
///
/// A point the version has not edited is saved from the version's base, so the
/// file names the base's content hash and the point's index in it. A point an
/// edit added or rewrote is saved from the version materialised, so the file's
/// index is the one a save of the version gives it and the file names no
/// content hash. The reference observation is the one a save of that value
/// writes, with a display-only pick written as no reference (the
/// reconstruction's `-1`). The returned report carries the source point index
/// and content hash written, for the caller's log.
///
/// # Errors
///
/// [`PatchFileError::NoSuchPoint`], and as [`patch_file_data`] for the point
/// read as a track.
pub fn save_point_patch(
    edited: &EditedReconstruction,
    point: u32,
    path: &Path,
) -> Result<SavePatchReport, PatchFileError> {
    let point_count = edited.point_count();
    if edited.point(point).is_none() {
        return Err(PatchFileError::NoSuchPoint {
            point: point as usize,
            point_count,
        });
    }
    let base_count = edited.base_point_count();
    let (context, context_point, source) = if (point as usize) < base_count {
        let source = source_of_point(&edited.base, point);
        (edited.clone(), point, source)
    } else {
        let (value, map) = edited.materialize();
        let materialised = map.forward(point).ok_or(PatchFileError::NoSuchPoint {
            point: point as usize,
            point_count,
        })?;
        let source = source_of_point(&value, materialised);
        (
            EditedReconstruction::new(Arc::new(value)),
            materialised,
            source,
        )
    };
    let track = track_of_point(&context, context_point, None).map_err(|e| match e {
        CreateTrackError::NoSuchPoint(point) => PatchFileError::NoSuchPoint {
            point: point as usize,
            point_count: context.point_count(),
        },
        CreateTrackError::Label(_) => PatchFileError::NoTrackPatch,
    })?;
    let mut data = match patch_file_data(&context, &track) {
        Err(PatchFileError::NoTrackPatch) => {
            return Err(PatchFileError::NoPatch(context_point as usize));
        }
        other => other?,
    };
    data.source = source;
    write_patch(path, data)
}

/// Put the patch of the `.sfmr-patch.json` file at `path` on `bench` as an
/// editable track, and return the bench, the track and the match report.
///
/// The track has no origin unless [`LoadPatchOptions::origin_version`] names
/// one, so a commit of it appends a point rather than replacing a point that
/// happens to share the file's source index.
///
/// # Errors
///
/// As [`load_patch`], and [`PatchFileError::Label`] for
/// [`LoadPatchOptions::label`].
pub fn load_patch_on_bench(
    bench: &Bench,
    edited: &EditedReconstruction,
    path: &Path,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(Bench, EditableTrack, LoadPatchReport), PatchFileError> {
    if let Some(label) = &options.label {
        super::check_label(label).map_err(PatchFileError::Label)?;
    }
    let (track, report) = load_patch(edited, path, options, progress)?;
    let base = options.label.clone().unwrap_or_else(|| {
        track
            .source
            .as_ref()
            .and_then(|source| source.point_index)
            .map_or_else(|| "patch".to_string(), |point| format!("patch_{point}"))
    });
    let (bench, _) = bench.put(&base, BenchItem::Track(Arc::new(track.clone())));
    Ok((bench, track, report))
}

/// Read the `.sfmr-patch.json` file at `path` as an editable track, with the
/// report of how well it matches `edited`.
///
/// The track's observations are the file's observations whose image the
/// target holds, in the file's order, each `in` and pinned. Its source is the
/// file's, and its origin is `None` unless [`LoadPatchOptions::origin_version`]
/// asks for one, so by default a commit appends a point. Nothing is added to
/// `edited`.
///
/// # Errors
///
/// [`PatchFileError::Format`] where the file cannot be read or breaks a rule
/// of the format, and as [`track_from_patch`].
pub fn load_patch(
    edited: &EditedReconstruction,
    path: &Path,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, LoadPatchReport), PatchFileError> {
    let data = read_sfmr_patch(path)?;
    track_from_patch(edited, &data, options, progress)
}

/// The editable track and match report for `data`, as [`load_patch`] reads
/// them.
///
/// The track's source is the file's. Its origin is `None` unless
/// [`LoadPatchOptions::origin_version`] names a version, in which case it is
/// the file's source point index at that version.
///
/// # Errors
///
/// [`PatchFileError::SiftFilesTarget`] where `edited` identifies its
/// observations by `.sift` features, [`PatchFileError::TooFewObservations`]
/// where fewer of the file's images than a point needs are in `edited`, and
/// [`PatchFileError::Format`] where `data` breaks a rule of the format.
pub fn track_from_patch(
    edited: &EditedReconstruction,
    data: &SfmrPatchData,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, LoadPatchReport), PatchFileError> {
    data.validate()
        .map_err(|e| PatchFileError::Format(SfmrPatchError::InvalidFormat(e)))?;
    if edited.has_feature_indexes() {
        return Err(PatchFileError::SiftFilesTarget);
    }
    let base = &edited.base;
    let images = &base.image_set.images;
    let mut by_name: HashMap<&str, u32> = HashMap::with_capacity(images.len());
    for (i, image) in images.iter().enumerate() {
        by_name.entry(image.name.as_str()).or_insert(i as u32);
    }

    let [x, y, z, w] = data.position_xyzw;
    let position = nalgebra::Point3::new(x, y, z);
    let at_infinity = w == 0.0;
    let r = data.resolution;

    let mut warnings: Vec<String> = Vec::new();
    let mut kept: Vec<(usize, u32)> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for (k, obs) in data.observations.iter().enumerate() {
        match by_name.get(obs.image_name.as_str()) {
            Some(&i) => kept.push((k, i)),
            None => missing.push(obs.image_name.clone()),
        }
    }
    if kept.len() < SFMR_PATCH_MIN_OBSERVATIONS {
        return Err(PatchFileError::TooFewObservations {
            matched: kept.len(),
            missing,
        });
    }
    if !missing.is_empty() {
        warnings.push(format!(
            "{} of the file's {} images are not in the target, and their observations are \
             left off: {}",
            missing.len(),
            data.observations.len(),
            missing.join(", ")
        ));
    }

    // ---- How well the file matches the target ----
    let mut loaded = Vec::with_capacity(kept.len());
    for &(k, i) in &kept {
        let obs = &data.observations[k];
        let image = &images[i as usize];
        let (distance, error) = if image.is_posed() {
            let c = image.camera_center();
            let f = obs.camera_center_xyz;
            let distance =
                ((c.x - f[0]).powi(2) + (c.y - f[1]).powi(2) + (c.z - f[2]).powi(2)).sqrt();
            let camera = base.image_intrinsics(i as usize);
            let error = observation_reprojection_error(
                &image.quaternion_wxyz,
                &image.translation_xyz,
                &camera,
                &position,
                at_infinity,
                obs.keypoint_xy.map(f64::from),
            );
            (Some(distance), error)
        } else {
            (None, None)
        };
        loaded.push(LoadedObservation {
            image_name: obs.image_name.clone(),
            image_index: i,
            camera_center_distance: distance,
            reprojection_error_px: error,
        });
    }
    let distances: Vec<f64> = loaded
        .iter()
        .filter_map(|o| o.camera_center_distance)
        .collect();
    let max_distance = distances.iter().copied().reduce(f64::max);
    let center_tolerance = (!at_infinity).then(|| {
        let viewing: Vec<f64> = data
            .observations
            .iter()
            .map(|o| {
                let c = o.camera_center_xyz;
                ((c[0] - x).powi(2) + (c[1] - y).powi(2) + (c[2] - z).powi(2)).sqrt()
            })
            .collect();
        CAMERA_CENTER_TOLERANCE_SHARE * crate::numeric::median(&viewing)
    });
    if let (Some(max), Some(tolerance)) = (max_distance, center_tolerance) {
        if max > tolerance {
            warnings.push(format!(
                "the target's camera centres are up to {max:.6} world units from the file's, \
                 past the tolerance of {tolerance:.6}: the target's world coordinates differ \
                 from the file's source"
            ));
        }
    }
    let unposed: Vec<&str> = loaded
        .iter()
        .filter(|o| o.camera_center_distance.is_none())
        .map(|o| o.image_name.as_str())
        .collect();
    if !unposed.is_empty() {
        warnings.push(format!(
            "{} of the target's images that see the patch have no pose, so nothing was \
             measured in them: {}",
            unposed.len(),
            unposed.join(", ")
        ));
    }
    let errors: Vec<f64> = loaded
        .iter()
        .filter_map(|o| o.reprojection_error_px)
        .collect();
    let median_error = (!errors.is_empty()).then(|| crate::numeric::median(&errors));
    let max_error = errors.iter().copied().reduce(f64::max);
    let rms = data.rms_reprojection_error_px;
    let median_tolerance = MIN_REPROJECTION_TOLERANCE_PX.max(2.0 * rms);
    let max_tolerance =
        MIN_REPROJECTION_TOLERANCE_PX.max(2.0 * (data.observations.len() as f64).sqrt() * rms);
    if median_error.is_some_and(|e| e > median_tolerance)
        || max_error.is_some_and(|e| e > max_tolerance)
    {
        warnings.push(format!(
            "the patch centre projects through the target's cameras a median {:.3} px and at \
             most {:.3} px from the file's keypoints, past the tolerances of {median_tolerance:.3} \
             px and {max_tolerance:.3} px",
            median_error.unwrap_or(f64::NAN),
            max_error.unwrap_or(f64::NAN),
        ));
    }
    let unprojected = loaded
        .iter()
        .filter(|o| o.camera_center_distance.is_some() && o.reprojection_error_px.is_none())
        .count();
    if unprojected > 0 {
        warnings.push(format!(
            "the patch centre does not project into {unprojected} of the target's images that \
             see it: it is behind the camera or outside its lens model's domain"
        ));
    }

    // ---- The parts of the patch the target holds ----
    let frame_kept = edited.has_patch_frames();
    if !frame_kept {
        warnings.push(
            "the target holds no patch frames, so the point is loaded without its patch"
                .to_string(),
        );
    }
    let frame = StoredPatchFrame {
        position: [x, y, z],
        w: if at_infinity { 0.0 } else { 1.0 },
        u: data.patch_u_halfvec_xyz,
        v: data.patch_v_halfvec_xyz,
    };
    let target_surface_r = base
        .point_set
        .patch_surface()
        .filter(|_| frame_kept)
        .map(|s| s.resolution);
    let file_measured = data
        .patch_surface
        .as_ref()
        .is_some_and(|s| s.status == PatchSurfaceStatus::Measured);
    let surface_outcome = match target_surface_r {
        None => LoadedSurface::NotHeld,
        Some(tr) if tr == r && data.patch_surface.is_some() => LoadedSurface::Kept,
        Some(_) => LoadedSurface::Unmeasured,
    };
    if file_measured && surface_outcome != LoadedSurface::Kept {
        warnings.push(match target_surface_r {
            None => "the file's patch surface is measured, and the target holds no patch \
                     surfaces, so the point is loaded as its flat square"
                .to_string(),
            Some(tr) => format!(
                "the file's patch surface is measured at resolution {r}, and the target holds \
                 patch surfaces at resolution {tr}, so the point is loaded unmeasured"
            ),
        });
    }
    let target_bitmap_r = base
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_deref()
        .map(|b| b.shape()[1]);
    let bitmap_outcome = match target_bitmap_r {
        None => LoadedBitmap::NotHeld,
        Some(tr) if tr == r && data.patch_bitmap_y_x_rgba.is_some() => LoadedBitmap::Kept,
        Some(_) => LoadedBitmap::Blank,
    };
    if data.patch_bitmap_y_x_rgba.is_some() && bitmap_outcome != LoadedBitmap::Kept {
        warnings.push(match target_bitmap_r {
            None => {
                "the target holds no patch bitmaps, so the file's bitmap is left off".to_string()
            }
            Some(tr) => format!(
                "the file's bitmap is {r} × {r}, and the target's bitmaps are {tr} × {tr}, so \
                 the point stores no bitmap"
            ),
        });
    }

    // ---- The track ----
    let patch_frame = frame_kept.then(|| {
        let (u_axis, hu) = split_halfvec(frame.u);
        let (v_axis, hv) = split_halfvec(frame.v);
        let mut patch = OrientedPatch::new(position, u_axis, v_axis, [hu, hv]);
        patch.w = frame.w;
        patch
    });
    let track_surface = match target_surface_r {
        None => None,
        Some(tr) if tr == r && data.patch_surface.is_some() => {
            let file = data.patch_surface.as_ref().expect("checked above");
            if file.status == PatchSurfaceStatus::Measured {
                let mut visibility_y_x_bits: Vec<(u32, Vec<u8>)> = Vec::new();
                for &(k, image) in &kept {
                    if visibility_y_x_bits.iter().any(|(i, _)| *i == image) {
                        continue;
                    }
                    if let Some(bits) = &data.observations[k].patch_visibility_y_x {
                        visibility_y_x_bits.push((
                            image,
                            pack_visibility_bits(&bits.iter().copied().collect::<Vec<_>>()),
                        ));
                    }
                }
                Some(TrackPatchSurface::measured(
                    frame,
                    tr,
                    file.height_codes_y_x.iter().copied().collect(),
                    visibility_y_x_bits,
                ))
            } else {
                Some(TrackPatchSurface::unmeasured(frame, tr))
            }
        }
        Some(tr) => Some(TrackPatchSurface::unmeasured(frame, tr)),
    };
    // A patch file's visibility is per observation, which the bench's
    // per-image surface cannot hold. Keep those rows for a save and for the
    // commit of this loaded track, where the format's rows are what the
    // point must get back.
    let patch_file_rows = (surface_outcome == LoadedSurface::Kept).then(|| {
        kept.iter()
            .map(|&(k, _)| {
                data.observations[k]
                    .patch_visibility_y_x
                    .as_ref()
                    .map(|bits| pack_visibility_bits(&bits.iter().copied().collect::<Vec<_>>()))
            })
            .collect::<Vec<_>>()
    });
    let bitmap = target_bitmap_r.map(|tr| match bitmap_outcome {
        LoadedBitmap::Kept => data
            .patch_bitmap_y_x_rgba
            .clone()
            .expect("a kept bitmap is the file's"),
        _ => Array3::zeros((tr, tr, 4)),
    });
    let reference = edited
        .has_reference_observations()
        .then(|| {
            data.reference_observation
                .and_then(|reference| kept.iter().position(|&(k, _)| k == reference))
        })
        .flatten();
    let observations: Vec<Observation> = kept
        .iter()
        .zip(&loaded)
        .map(|(&(k, image), measured)| Observation {
            image,
            provenance: Provenance::Origin,
            verdict: Verdict::In,
            pinned: true,
            cluster: None,
            track: Some(TrackMeasurement {
                keypoint: Some(data.observations[k].keypoint_xy),
                reprojection_error: measured.reprojection_error_px,
                ..TrackMeasurement::default()
            }),
        })
        .collect();
    let origin = match options.origin_version {
        None => None,
        Some(version) => {
            let point = u32::try_from(data.source.point_index)
                .map_err(|_| PatchFileError::SourcePointIndex(data.source.point_index))?;
            Some(Origin { version, point })
        }
    };
    let mut payload = TrackPayload {
        position: Some(position),
        at_infinity,
        patch_frame,
        bitmap,
        bitmap_for_judging: false,
        bitmap_pending: false,
        reference,
        display_only_reference: None,
        color: data.color_rgb,
        color_is_explicit: true,
        normal_confidence: edited
            .has_normal_confidence()
            .then(|| data.normal_confidence.filter(|_| !at_infinity).unwrap_or(0)),
        condition_number: None,
        patch_surface: track_surface.map(Box::new),
        patch_file_rows: None,
    };
    if let Some(rows) = patch_file_rows {
        if let Some(frame) = stored_frame(&payload) {
            payload.patch_file_rows = Some(Box::new(PatchFileRows {
                frame,
                rows,
                apply_on_commit: true,
            }));
        }
    }
    let track = EditableTrack {
        observations,
        stage: Stage::Track(payload),
        origin,
        thresholds: Default::default(),
        repaint: Default::default(),
        source: Some(TrackSource {
            content_xxh128: data.source.content_xxh128.clone(),
            point_index: Some(data.source.point_index),
            world_space_unit: data.source.world_space_unit.clone(),
        }),
    };

    for warning in &warnings {
        progress_warn!(progress, "{warning}");
    }
    let report = LoadPatchReport {
        point_index: None,
        observations: loaded,
        missing_image_names: missing,
        max_camera_center_distance: max_distance,
        camera_center_tolerance: center_tolerance,
        median_reprojection_error_px: median_error,
        max_reprojection_error_px: max_error,
        median_reprojection_tolerance_px: median_tolerance,
        max_reprojection_tolerance_px: max_tolerance,
        patch_surface: surface_outcome,
        patch_bitmap: bitmap_outcome,
        patch_frame_kept: frame_kept,
        warnings,
    };
    Ok((track, report))
}

/// The source a save of point `point` of `recon` records.
fn source_of_point(recon: &crate::SfmrReconstruction, point: u32) -> SfmrPatchSource {
    let content = &recon.content_hash.content_xxh128;
    SfmrPatchSource {
        content_xxh128: (!content.is_empty()).then(|| content.clone()),
        point_index: u64::from(point),
        world_space_unit: recon.metadata.world_space_unit.clone(),
    }
}

/// Write `data`, which [`patch_file_data`] or [`save_point_patch`] built.
fn write_patch(path: &Path, data: SfmrPatchData) -> Result<SavePatchReport, PatchFileError> {
    let report = SavePatchReport::of(&data.source);
    write_sfmr_patch(path, &data)?;
    Ok(report)
}

/// The world-to-camera pose of `image`.
fn pose_of(image: &SfmrImage) -> RigidTransform {
    let q = image.quaternion_wxyz;
    let t = image.translation_xyz;
    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
}
