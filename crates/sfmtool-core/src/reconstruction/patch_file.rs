// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Saving one point's patch to a `.sfmr-patch.json` file, and loading such a
//! file into a reconstruction as a new point.
//!
//! A patch file holds what someone needs to look at one patch again without
//! the reconstruction it came from: the point, its patch frame, its surface
//! and bitmap, and for each photograph that sees it the keypoint, the camera
//! centre, the visibility bits and the photograph pixel each texel lands on.
//! [`SfmrReconstruction::patch_file_data`] builds that from a point, and
//! [`SfmrReconstruction::save_patch`] writes it.
//!
//! Loading matches the file's observations to the target's images by name
//! and adds the point as a new one ([`patch_point_record`],
//! [`SfmrReconstruction::with_patch`]). It never refuses because the two
//! disagree about world coordinates: it measures how far the target's camera
//! centres are from the file's and how far the patch centre projects from the
//! file's keypoints through the target's cameras, reports both, warns where
//! they are past a tolerance, and loads anyway.
//!
//! `specs/core/reconstruction/patch-file.md` is the design, and
//! `specs/formats/sfmr-patch-file-format.md` the format.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use ndarray::{Array2, Array3};
use sfmtool_sfmr_format::{
    pack_visibility_bits, patch_normal, unpack_visibility_bits, PatchSurfaceStatus,
    NO_REFERENCE_IMAGE, NO_REFERENCE_OBSERVATION, POINT_CONSTRAINT_FREE,
};
use sfmtool_sfmr_patch_format::{
    read_sfmr_patch, write_sfmr_patch, SfmrPatchData, SfmrPatchError, SfmrPatchObservation,
    SfmrPatchSource, SfmrPatchSurface, SFMR_PATCH_MIN_OBSERVATIONS,
};

use crate::camera::WarpMap;
use crate::geometry::RigidTransform;
use crate::patch::cloud::{split_halfvec, OrientedPatch};
use crate::progress::{progress_warn, Progress};
use crate::reconstruction::data::observation_reprojection_error;

use super::{
    EditError, EditedReconstruction, PatchSurfaceHeights, Point3D, PointRecord, RecordObservation,
    SfmrImage, SfmrReconstruction,
};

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
    /// The reconstruction holds no inline keypoints to save the observations'
    /// keypoints from (a `sift_files` value read from a version 16 file
    /// without them).
    NoKeypoints,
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
    /// The file could not be read or written, or breaks a rule of the format.
    Format(SfmrPatchError),
    /// The target refused the point.
    Edit(EditError),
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
            Self::NoKeypoints => write!(
                f,
                "the reconstruction holds no inline keypoints to save the observations from"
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
            Self::Format(e) => write!(f, "{e}"),
            Self::Edit(e) => write!(f, "the target refused the point: {e}"),
        }
    }
}

impl std::error::Error for PatchFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Format(e) => Some(e),
            Self::Edit(e) => Some(e),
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
    /// The new point's index, once it is added
    /// ([`SfmrReconstruction::with_patch`]); `None` from
    /// [`patch_point_record`], which adds nothing.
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

impl SfmrReconstruction {
    /// The contents of a `.sfmr-patch.json` file for point `point`: the point,
    /// its patch frame, its patch surface and stored bitmap where this value
    /// holds them, and for each observation in track order its image name,
    /// keypoint, camera centre, visibility bits and texel pixels.
    ///
    /// The grids share one resolution `R`: the patch surface's where this
    /// value holds one, else the saved bitmaps', else
    /// [`PointSet::default_bitmap_resolution`](super::PointSet::default_bitmap_resolution).
    /// Each observation's texel pixels are where each texel centre of the
    /// patch, slid onto that observation's keypoint as its tile is cut
    /// ([`OrientedPatch::seen_at_keypoint`]), lands in the photograph through
    /// the image's camera, through the patch's surface where it is measured
    /// ([`WarpMap::from_patch_surface`]); `NaN` where it lands on none. The
    /// RMS error is over the observations whose keypoint the point projects
    /// to a pixel for.
    ///
    /// # Errors
    ///
    /// [`PatchFileError::NoSuchPoint`], [`PatchFileError::NoPatch`],
    /// [`PatchFileError::NoKeypoints`], [`PatchFileError::UnposedImage`], and
    /// [`PatchFileError::Format`] where the point breaks a rule of the format
    /// (it has fewer observations than a point needs, or a non-finite value).
    pub fn patch_file_data(&self, point: usize) -> Result<SfmrPatchData, PatchFileError> {
        let set = &self.point_set;
        if point >= set.points.len() {
            return Err(PatchFileError::NoSuchPoint {
                point,
                point_count: set.points.len(),
            });
        }
        let frame = set
            .stored_patch_frame(point)
            .filter(|f| f.has_patch_surface())
            .ok_or(PatchFileError::NoPatch(point))?;
        let keypoints = set.keypoints_xy().ok_or(PatchFileError::NoKeypoints)?;
        let surface_columns = set.patch_surface();
        let saved_bitmaps = set
            .saved_patch_bitmap_resolution()
            .and(set.patch_bitmaps_y_x_rgba.as_deref());
        let r = surface_columns
            .map(|s| s.resolution)
            .or(saved_bitmaps.map(|b| b.shape()[1]))
            .unwrap_or(set.default_bitmap_resolution() as usize);
        let rows = set.observation_offsets[point]..set.observation_offsets[point + 1];

        let surface = surface_columns.and_then(|columns| {
            let status = columns.status_of(point)?;
            let codes = columns
                .height_codes_y_x
                .index_axis(ndarray::Axis(0), point)
                .to_owned();
            Some((columns, status, codes))
        });
        let heights = surface.as_ref().and_then(|(_, status, codes)| {
            (*status == PatchSurfaceStatus::Measured).then(|| {
                let flat: Vec<i8> = codes.iter().copied().collect();
                PatchSurfaceHeights::from_codes(&flat, r)
            })?
        });

        let point3d = &set.points[point];
        let (u_axis, hu) = split_halfvec(frame.u);
        let (v_axis, hv) = split_halfvec(frame.v);
        let mut patch = OrientedPatch::new(point3d.position, u_axis, v_axis, [hu, hv]);
        patch.w = if point3d.is_at_infinity() { 0.0 } else { 1.0 };

        let mut squared = Vec::with_capacity(rows.len());
        let mut observations = Vec::with_capacity(rows.len());
        for row in rows.clone() {
            let image_index = set.tracks[row].image_index as usize;
            let image = &self.image_set.images[image_index];
            if !image.is_posed() {
                return Err(PatchFileError::UnposedImage {
                    image_name: image.name.clone(),
                });
            }
            let camera = self.image_intrinsics(image_index);
            let pose = pose_of(image);
            let keypoint = [keypoints[[row, 0]], keypoints[[row, 1]]];
            let keypoint_f64 = keypoint.map(f64::from);
            if let Some(e) = observation_reprojection_error(
                &image.quaternion_wxyz,
                &image.translation_xyz,
                &camera,
                &point3d.position,
                point3d.is_at_infinity(),
                keypoint_f64,
            ) {
                squared.push(e * e);
            }
            let seen = patch.seen_at_keypoint(&camera, &pose, Some(keypoint_f64));
            let map =
                WarpMap::from_patch_surface(&seen, heights.as_ref(), &camera, &pose, r as u32);
            let texel_pixels = Array3::from_shape_fn((r, r, 2), |(y, x, c)| {
                let (px, py) = map.get(x as u32, y as u32);
                if c == 0 {
                    px
                } else {
                    py
                }
            });
            let visibility = surface.as_ref().map(|(columns, _, _)| {
                let bits =
                    unpack_visibility_bits(&columns.visibility_y_x_bits.row(row).to_vec(), r * r);
                Array2::from_shape_vec((r, r), bits).expect("R² bits")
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
            .map(|b| b.index_axis(ndarray::Axis(0), point).to_owned())
            .filter(|b| super::patch_bitmap_is_stored(b.view()));
        let reference_observation = set
            .saved_reference_observations()
            .and_then(|r| usize::try_from(r[point]).ok())
            .filter(|&k| k < rows.len());
        let content = &self.content_hash.content_xxh128;
        let data = SfmrPatchData {
            source: SfmrPatchSource {
                content_xxh128: (!content.is_empty()).then(|| content.clone()),
                point_index: point as u64,
                world_space_unit: self.metadata.world_space_unit.clone(),
            },
            position_xyzw: [
                point3d.position.x,
                point3d.position.y,
                point3d.position.z,
                point3d.w,
            ],
            color_rgb: point3d.color,
            rms_reprojection_error_px: rms,
            normal_confidence: set.normal_confidence.as_ref().map(|c| c[point]),
            patch_u_halfvec_xyz: frame.u,
            patch_v_halfvec_xyz: frame.v,
            resolution: r,
            patch_surface: surface.map(|(_, status, codes)| SfmrPatchSurface {
                status,
                height_codes_y_x: codes,
            }),
            patch_bitmap_y_x_rgba: bitmap,
            reference_observation,
            observations,
        };
        data.validate()
            .map_err(|e| PatchFileError::Format(SfmrPatchError::InvalidFormat(e)))?;
        Ok(data)
    }

    /// Write point `point`'s patch to `path` as a `.sfmr-patch.json` file
    /// ([`Self::patch_file_data`]).
    ///
    /// # Errors
    ///
    /// As [`Self::patch_file_data`], and [`PatchFileError::Format`] where
    /// the file cannot be written.
    pub fn save_patch(&self, point: usize, path: &Path) -> Result<(), PatchFileError> {
        let data = self.patch_file_data(point)?;
        write_sfmr_patch(path, &data)?;
        Ok(())
    }

    /// This reconstruction with the patch of the `.sfmr-patch.json` file at
    /// `path` added as a new point ([`Self::with_patch`]).
    ///
    /// # Errors
    ///
    /// [`PatchFileError::Format`] where the file cannot be read or breaks a
    /// rule of the format, and as [`Self::with_patch`].
    pub fn load_patch(
        &self,
        path: &Path,
        progress: &Progress<'_>,
    ) -> Result<(SfmrReconstruction, LoadPatchReport), PatchFileError> {
        let data = read_sfmr_patch(path)?;
        self.with_patch(&data, progress)
    }

    /// This reconstruction with `data`'s patch added as a new point, after
    /// every point it holds, and the report of how well the two matched
    /// ([`patch_point_record`]). Every other point, track and column is kept
    /// as it is.
    ///
    /// # Errors
    ///
    /// As [`patch_point_record`].
    pub fn with_patch(
        &self,
        data: &SfmrPatchData,
        progress: &Progress<'_>,
    ) -> Result<(SfmrReconstruction, LoadPatchReport), PatchFileError> {
        let mut edited = EditedReconstruction::new(Arc::new(self.clone_for_edit()));
        let (record, mut report) = patch_point_record(&edited, data, progress)?;
        let index = edited.add_point(record).map_err(PatchFileError::Edit)?;
        let (value, map) = edited.materialize();
        report.point_index = map.forward(index);
        Ok((value, report))
    }
}

/// The world-to-camera pose of `image`.
fn pose_of(image: &SfmrImage) -> RigidTransform {
    let q = image.quaternion_wxyz;
    let t = image.translation_xyz;
    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
}

/// The record that adds `data`'s patch to `target` as a new point, and the
/// report of how well the file matches `target`.
///
/// Each of the file's observations whose image name `target` holds becomes
/// an observation of that image at the file's keypoint, in the file's order;
/// the others are left off and named in the report. The point's position,
/// colour and patch frame are the file's, its normal is the frame's for a
/// finite point where `target` holds normals and zero otherwise, and its RMS
/// error is the one measured against `target`'s cameras. Where `target`
/// holds patch surfaces at the file's resolution, the point keeps the file's
/// height field, status and visibility bits; where it holds them at another
/// resolution, or the file holds none, the point is unmeasured; and where it
/// holds none, it gets none. Its bitmap is the file's where `target` holds
/// bitmaps at the file's resolution, and an empty row, which stores no
/// patch, where it holds them at another or the file holds none. Its
/// reference observation is the file's, renumbered to the observations kept,
/// or none where the file names none or names one left off. Its normal
/// confidence, where `target` holds the column, is the file's, and `0` where
/// the file states none or the point is at infinity. Every column the file
/// says nothing about gets its "nothing measured" value: a free constraint,
/// zero observation confidences, and no observation readings.
///
/// The report measures, for each observation kept, how far `target`'s
/// camera centre is from the file's and how far the file's patch centre
/// projects through `target`'s camera from the file's keypoint, and states
/// the tolerances past which they are a mismatch. Each mismatch, each image
/// left off, and each part of the patch `target` cannot hold, is told to
/// `progress` as a warning and listed in the report. None of them refuses
/// the load.
///
/// # Errors
///
/// [`PatchFileError::SiftFilesTarget`] where `target` identifies its
/// observations by `.sift` features, [`PatchFileError::TooFewObservations`]
/// where fewer of the file's images than a point needs are in `target`, and
/// [`PatchFileError::Format`] where `data` breaks a rule of the format.
pub fn patch_point_record(
    target: &EditedReconstruction,
    data: &SfmrPatchData,
    progress: &Progress<'_>,
) -> Result<(PointRecord, LoadPatchReport), PatchFileError> {
    data.validate()
        .map_err(|e| PatchFileError::Format(SfmrPatchError::InvalidFormat(e)))?;
    if target.has_feature_indexes() {
        return Err(PatchFileError::SiftFilesTarget);
    }
    let base = &target.base;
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
    let frame_kept = target.has_patch_frames();
    if !frame_kept {
        warnings.push(
            "the target holds no patch frames, so the point is loaded without its patch"
                .to_string(),
        );
    }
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

    // ---- The record ----
    let surface_kept = surface_outcome == LoadedSurface::Kept;
    let observations: Vec<RecordObservation> = kept
        .iter()
        .map(|&(k, i)| {
            let obs = &data.observations[k];
            RecordObservation {
                image_index: i,
                feature_index: None,
                keypoint_xy: target.has_keypoints().then_some(obs.keypoint_xy),
                confidence: target.has_observation_confidence().then_some(0),
                reading: None,
                patch_visibility_y_x_bits: obs
                    .patch_visibility_y_x
                    .as_ref()
                    .filter(|_| surface_kept)
                    .map(|bits| pack_visibility_bits(&bits.iter().copied().collect::<Vec<_>>())),
            }
        })
        .collect();
    let normal = patch_normal(data.patch_u_halfvec_xyz, data.patch_v_halfvec_xyz)
        .filter(|_| !at_infinity && base.point_set.has_normals)
        .map_or_else(nalgebra::Vector3::zeros, |n| {
            nalgebra::Vector3::new(n[0], n[1], n[2])
        });
    let rms_target = if errors.is_empty() {
        0.0
    } else {
        (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt()
    };
    let surface = data.patch_surface.as_ref().filter(|_| surface_kept);
    let record = PointRecord {
        point: Point3D {
            position,
            w,
            color: data.color_rgb,
            rms_reprojection_error: rms_target as f32,
            normal,
        },
        observations,
        patch_u_halfvec: frame_kept.then_some(data.patch_u_halfvec_xyz),
        patch_v_halfvec: frame_kept.then_some(data.patch_v_halfvec_xyz),
        patch_bitmap: target_bitmap_r.map(|tr| match bitmap_outcome {
            LoadedBitmap::Kept => data
                .patch_bitmap_y_x_rgba
                .clone()
                .expect("a kept bitmap is the file's"),
            _ => Array3::zeros((tr, tr, 4)),
        }),
        patch_height_codes_y_x: surface.map(|s| s.height_codes_y_x.clone()),
        patch_surface_status: surface.map(|s| s.status),
        // The file's, where it states one; a point at infinity carries none, as
        // its normal is zero.
        normal_confidence: target
            .has_normal_confidence()
            .then(|| data.normal_confidence.filter(|_| !at_infinity).unwrap_or(0)),
        constraint: target.has_point_constraints().then_some((
            POINT_CONSTRAINT_FREE,
            f64::NAN,
            NO_REFERENCE_IMAGE,
        )),
        reference_observation: target.has_reference_observations().then(|| {
            data.reference_observation
                .and_then(|reference| kept.iter().position(|&(k, _)| k == reference))
                .map_or(NO_REFERENCE_OBSERVATION, |k| k as i32)
        }),
        display_only_reference: false,
        reading_options: None,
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
    Ok((record, report))
}
