// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Data types for the `.sfmr` file format.

use std::path::PathBuf;

use ndarray::{Array1, Array2, Array4, ArrayView2};
use serde::{Deserialize, Serialize};
use sfmtool_archive_io::{version_no_longer_read_message, version_no_longer_read_reason};
use std::collections::BTreeMap;
use thiserror::Error;

/// Edge length, in pixels, of the square RGB thumbnails a `.sfmr` carries, one
/// per image.
///
/// The format pins this: it is written into the archive entry's *name*
/// (`images/thumbnails_y_x_rgb.<image_count>.<size>.<size>.3.uint8.zst`) and into the
/// `images` section metadata as `thumbnail_size` (`null` in a file without
/// thumbnails, see [`SfmrData::thumbnails_y_x_rgb`]), so a reader locates the entry
/// by a string that embeds the size. Changing it changes the on-disk format and
/// makes existing files unreadable — this constant exists so that the several
/// places which must agree cannot drift apart, not because the value is
/// adjustable.
///
/// These thumbnails are copied verbatim out of the per-image `.sift` files, so
/// this must equal `sfmtool_sift_format::THUMBNAIL_SIZE`, which the assertion
/// below enforces at compile time.
pub const THUMBNAIL_SIZE: usize = 128;

const _: () = assert!(THUMBNAIL_SIZE == sfmtool_sift_format::THUMBNAIL_SIZE);

/// Errors that can occur when reading or writing `.sfmr` files.
#[derive(Error, Debug)]
pub enum SfmrError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },

    /// What is wrong with the file at `path`, as `source` says. The readers
    /// and [`crate::verify_sfmr`] return an error whose own message does not
    /// name the file inside this one.
    #[error("Failed to read '{path}': {source}")]
    InFile {
        /// The file.
        path: PathBuf,
        /// The error, never itself an `InFile`.
        source: Box<SfmrError>,
    },

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format: {0}")]
    InvalidFormat(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    /// A file of a version some release wrote and this build no longer reads,
    /// below [`SFMR_OLDEST_READ_VERSION`]. The message names the last release
    /// that reads it, [`SFMR_LAST_RELEASE_READING_OLDER_VERSIONS`], so the
    /// user can upgrade the workspace with that release.
    #[error(
        "{}",
        version_no_longer_read_message(
            path,
            ".sfmr",
            *version,
            SFMR_OLDEST_READ_VERSION,
            SFMR_LAST_RELEASE_READING_OLDER_VERSIONS
        )
    )]
    VersionNoLongerRead {
        /// The file.
        path: PathBuf,
        /// Its `metadata.version`.
        version: u32,
    },

    /// The caller asked the call to stop, through its `Progress`.
    ///
    /// Carried as a variant with a `From` so that `progress.check_cancel()?`
    /// propagates out of a call by the same mechanism as every other failure.
    #[error("{0}")]
    Cancelled(#[from] sfmtool_progress::Cancelled),
}

sfmtool_archive_io::impl_from_archive_io_error!(SfmrError);
sfmtool_archive_io::impl_archive_file_error!(SfmrError, kept: VersionNoLongerRead, kept: Cancelled);

impl SfmrError {
    /// What is wrong, without the path of the file, for a report that gives the
    /// path beside the reason. The error's own message names the file.
    pub fn reason(&self) -> String {
        match self {
            Self::IoPath {
                operation, source, ..
            } => format!("{operation}: {source}"),
            Self::InFile { source, .. } => source.reason(),
            Self::VersionNoLongerRead { version, .. } => version_no_longer_read_reason(
                ".sfmr",
                *version,
                SFMR_OLDEST_READ_VERSION,
                SFMR_LAST_RELEASE_READING_OLDER_VERSIONS,
            ),
            other => other.to_string(),
        }
    }
}

/// Check that every camera has exactly its model's parameters, each with a value
/// the model can use, in the form current files store. The reader, the writer
/// and the verifier share it.
pub(crate) fn validate_stored_cameras(cameras: &[SfmrCamera]) -> Result<(), String> {
    sfmtool_archive_io::validate_stored_cameras(
        cameras
            .iter()
            .map(|c| (c.model.as_str(), c.width, c.height, &c.parameters)),
    )
}

/// Convert the cameras of a file older than
/// [`COLMAP_CAMERA_MODELS_FORMAT_VERSION`] to their current form, or say which
/// one has none. The reader and the verifier share it.
pub(crate) fn convert_former_cameras(cameras: &mut [SfmrCamera]) -> Result<(), String> {
    for (index, camera) in cameras.iter_mut().enumerate() {
        sfmtool_archive_io::convert_former_camera(
            index,
            &mut camera.model,
            camera.width,
            camera.height,
            &mut camera.parameters,
        )?;
    }
    Ok(())
}

/// Camera intrinsics as stored in the `.sfmr` JSON format.
///
/// This mirrors the on-disk JSON representation in `cameras/metadata.json.zst`,
/// where parameters are stored as a flat string-keyed map (e.g., `"focal_length_x"`,
/// `"radial_distortion_k1"`, etc.) that varies by camera model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfmrCamera {
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub parameters: BTreeMap<String, f64>,
    /// The parameters that vary per image for this camera, each
    /// a name from [`PER_IMAGE_ADJUSTMENT_NAMES`], in that order: `"focal"`
    /// when its images' rows of `images/focal_adjustments` are in use, and
    /// `"principal_point"` when their rows of
    /// `images/principal_point_adjustments_xy` are.
    ///
    /// Empty for a camera whose images are all read through it exactly, and
    /// then left out of the JSON. The key is what tells a zero adjustment that
    /// was solved for from one never enabled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_image_adjustments: Vec<String>,
    /// Whether this camera's sensor reads its image one row at a time or one
    /// column at a time: the axis the readout position of its
    /// images' rolling-shutter rates is measured along.
    ///
    /// Required on a camera that lists `"rolling_shutter"` in
    /// [`Self::per_image_adjustments`] and allowed on any other, so that a
    /// known setting can be recorded before any rates are solved. `None` is
    /// left out of the JSON. An absent setting means the scanlines
    /// are not known, not [`RollingShutterScanlines::Rows`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolling_shutter_scanlines: Option<RollingShutterScanlines>,
}

/// Whether a rolling-shutter sensor reads its image one row at a time
/// (`ROWS`) or one column at a time (`COLUMNS`): a camera's
/// `rolling_shutter_scanlines` key.
///
/// Only rows against columns is stored, not the direction the scan advances
/// in: a scan that advances the other way fits with every rate negated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RollingShutterScanlines {
    /// One row at a time. The readout position is `(v − cy)/min(width,
    /// height)`, which grows down the image.
    #[serde(rename = "ROWS")]
    Rows,
    /// One column at a time. The readout position is `(u − cx)/min(width,
    /// height)`, which grows to the right.
    #[serde(rename = "COLUMNS")]
    Columns,
}

impl RollingShutterScanlines {
    /// The stored spelling, `"ROWS"` or `"COLUMNS"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rows => "ROWS",
            Self::Columns => "COLUMNS",
        }
    }

    /// The setting a stored spelling names, or a message saying that it
    /// names none.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "ROWS" => Ok(Self::Rows),
            "COLUMNS" => Ok(Self::Columns),
            other => Err(format!(
                "rolling_shutter_scanlines is {other:?}, not \"ROWS\" or \"COLUMNS\""
            )),
        }
    }
}

/// Workspace contents configuration (mirrors `.sfm-workspace.json`).
pub use sfmtool_archive_io::WorkspaceContents;

/// Workspace metadata embedded in the `.sfmr` top-level metadata.
pub use sfmtool_archive_io::WorkspaceMetadata;

/// What `written.json.zst` records about the act of writing the file, as
/// against what the file says about the reconstruction.
///
/// It sits outside every section digest, in the same standing as
/// `content_hash.json.zst`, so nothing here reaches `content_xxh128`. That is
/// the whole reason it exists: a reconstruction's hash names the
/// reconstruction, so two saves of one value a moment apart agree, and a value
/// held in memory can be hashed before anyone decides to write it. Only facts
/// about the writing belong here.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WriteRecord {
    /// When the file was written, ISO 8601 with a timezone offset.
    pub timestamp: String,
}

/// Top-level reconstruction metadata from `metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfmrMetadata {
    pub version: u32,
    pub operation: String,
    pub tool: String,
    pub tool_version: String,
    pub tool_options: BTreeMap<String, serde_json::Value>,
    pub workspace: WorkspaceMetadata,
    /// When the file was written, ISO 8601 with a timezone offset.
    ///
    /// In memory it belongs to the metadata like anything else, and every
    /// caller reads it here. On disk it is **not** part of `metadata.json`: it
    /// lives in `written.json`, outside the content digest, because a value's
    /// hash cannot depend on the moment someone chose to save it. So the writer
    /// clears this field on the copy it serialises (the `skip_serializing_if`
    /// then drops the key entirely) and stores the timestamp in the separate
    /// entry, and the reader puts it back here from `written.json`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub timestamp: String,
    pub image_count: u32,
    /// Number of points (finite and at infinity combined).
    pub point_count: u32,
    /// Number of points at infinity (rows of `positions_xyzw` with `w = 0`).
    ///
    /// Required in a file's `metadata.json`, which the reader checks before it
    /// deserialises; a value built in memory may leave it out, and a write
    /// computes it from the `w` column.
    #[serde(default)]
    pub infinity_point_count: u32,
    pub observation_count: u32,
    pub camera_count: u32,
    /// Number of rig definitions. Present only when rig data exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rig_count: Option<u32>,
    /// Total sensors across all rigs. Present only when rig data exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sensor_count: Option<u32>,
    /// Number of frames (temporal instants). Present only when rig data exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<u32>,
    /// Number of physical distances (`>= 1`). Present only when the optional
    /// `annotations/distance/` kind exists. Each kind of annotation has its
    /// own `annotation_<kind>_count`. A file older than
    /// [`ANNOTATION_DISTANCE_FORMAT_VERSION`] names it
    /// `distance_measurement_count`, which the readers read into this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation_distance_count: Option<u32>,
    /// Number of edges drawn in the photographs (`>= 1`). Present only when
    /// the optional `annotations/edge/` kind exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation_edge_count: Option<u32>,
    /// Physical unit of 3D world-space coordinates (point positions and camera
    /// translations). One of `"mm"`, `"cm"`, `"m"`, `"in"`, `"ft"`. Absent when
    /// the reconstruction is in arbitrary (unscaled) units — the default after
    /// an SfM solve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_space_unit: Option<String>,
    /// Observation source:
    /// [`FEATURE_SOURCE_SIFT_FILES`] — observations reference external `.sift`
    /// files via `feature_indexes`, alongside each observation's coordinate in
    /// `tracks/keypoints_xy`; or [`FEATURE_SOURCE_EMBEDDED_PATCHES`]
    /// — per-observation keypoints are stored inline in `tracks/keypoints_xy`
    /// and there is no `.sift` link at all.
    ///
    /// Required in a file's `metadata.json`, which the reader checks before it
    /// deserialises; a value built in memory may leave it out, and is then a
    /// `sift_files` value.
    #[serde(default = "default_feature_source")]
    pub feature_source: String,
}

/// Validate per-observation keypoints: every `(u, v)` must be finite and lie
/// within `[0, width) × [0, height)` of the image's camera intrinsics. Returns a
/// descriptive message on the first violation. Used on both read and verify,
/// wherever the column is present. Index arrays are bounds-checked so malformed
/// input yields an error rather than a panic.
pub fn validate_keypoints(
    keypoints: &Array2<f32>,
    image_indexes: &[u32],
    camera_indexes: &[u32],
    cameras: &[SfmrCamera],
) -> Result<(), String> {
    if keypoints.nrows() != image_indexes.len() {
        return Err(format!(
            "keypoints_xy rows {} != observation count {}",
            keypoints.nrows(),
            image_indexes.len()
        ));
    }
    for j in 0..keypoints.nrows() {
        let (u, v) = (keypoints[[j, 0]], keypoints[[j, 1]]);
        if !u.is_finite() || !v.is_finite() {
            return Err(format!("keypoints_xy row {j} is not finite: ({u}, {v})"));
        }
        let img = image_indexes[j] as usize;
        let cam = *camera_indexes
            .get(img)
            .ok_or_else(|| format!("keypoints_xy row {j}: image index {img} out of range"))?
            as usize;
        let c = cameras
            .get(cam)
            .ok_or_else(|| format!("keypoints_xy row {j}: camera index {cam} out of range"))?;
        if !(u >= 0.0 && u < c.width as f32 && v >= 0.0 && v < c.height as f32) {
            return Err(format!(
                "keypoints_xy row {j} = ({u}, {v}) is outside image bounds \
                 [0, {}) x [0, {})",
                c.width, c.height
            ));
        }
    }
    Ok(())
}

/// What a solve owns of one point -- the meaning behind a
/// `points3d/point_constraints` code.
///
/// The stored column is numeric, and a number is only as self-describing as the
/// legend beside it: `points3d/metadata.json` carries `point_constraint_names`,
/// and a stored code is an index into *that* list rather than a number the file
/// format fixes. The legend is a file-level concern, though: a reader resolves
/// every code through it and hands back the **canonical** numbering this enum
/// defines ([`POINT_CONSTRAINT_FREE`], [`POINT_CONSTRAINT_RANGED`],
/// [`POINT_CONSTRAINT_HELD`]), and a writer states that same canonical legend.
/// So in memory there is exactly one numbering, and a consumer of
/// [`SfmrData::point_constraints`] reads it with the constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PointConstraint {
    /// The solve owns the point outright.
    Free = 0,
    /// The caller owns the point's distance from a reference image and the
    /// solve owns its direction.
    Ranged = 1,
    /// The caller owns the point's coordinate outright.
    Held = 2,
}

impl PointConstraint {
    /// Every constraint this format defines, in canonical order: a constraint's
    /// position here is its [`Self::code`], and this is the legend a writer
    /// states and a reader normalises onto.
    pub const ALL: [PointConstraint; 3] = [Self::Free, Self::Ranged, Self::Held];

    /// The canonical legend, one name per entry of [`Self::ALL`].
    pub const NAMES: [&'static str; 3] = ["free", "ranged", "held"];

    /// The canonical code for this constraint: its index in [`Self::ALL`].
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The legend name for this constraint.
    pub const fn name(self) -> &'static str {
        Self::NAMES[self.code() as usize]
    }

    /// The constraint a legend name denotes, or `None` for a name this format
    /// does not define.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }
}

/// In-memory [`SfmrData::point_constraints`] code for [`PointConstraint::Free`].
pub const POINT_CONSTRAINT_FREE: u8 = PointConstraint::Free.code();
/// In-memory [`SfmrData::point_constraints`] code for [`PointConstraint::Ranged`].
pub const POINT_CONSTRAINT_RANGED: u8 = PointConstraint::Ranged.code();
/// In-memory [`SfmrData::point_constraints`] code for [`PointConstraint::Held`].
pub const POINT_CONSTRAINT_HELD: u8 = PointConstraint::Held.code();
/// `points3d/constraint_reference_images` value for a row that names no image:
/// every free and held point, and a ranged point at an infinite distance, which
/// needs no reference.
pub const NO_REFERENCE_IMAGE: u32 = u32::MAX;

/// The constraint each legend name denotes, in the order given -- the legend a
/// stored code indexes.
///
/// A legend has to name at least one constraint, name only constraints this
/// format defines, and name each of them once: a repeat would give one
/// constraint two codes and leave the file saying which of them a row means
/// only by accident. Read and verify both resolve their codes through a legend
/// this accepted, so a file states its own numbering and a reader normalises it
/// away rather than assuming one.
pub(crate) fn parse_point_constraint_names<S: AsRef<str>>(
    names: &[S],
) -> Result<Vec<PointConstraint>, String> {
    if names.is_empty() {
        return Err("point_constraint_names is empty, so it names no constraint at all".into());
    }
    let mut legend = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let name = name.as_ref();
        let constraint = PointConstraint::from_name(name).ok_or_else(|| {
            format!(
                "point_constraint_names[{i}] is {name:?}, not one of {:?}",
                PointConstraint::NAMES
            )
        })?;
        if legend.contains(&constraint) {
            return Err(format!(
                "point_constraint_names[{i}] repeats {name:?}, which already has a code"
            ));
        }
        legend.push(constraint);
    }
    Ok(legend)
}

/// The `point_constraint_names` legend of a `points3d/metadata.json` that flags
/// the constraint columns present.
///
/// The legend is part of that metadata entry, which is inside the `points3d`
/// section hash, so it is covered by the same integrity envelope as the column
/// it describes.
pub(crate) fn read_point_constraint_legend(
    points3d_meta: &serde_json::Value,
) -> Result<Vec<PointConstraint>, String> {
    let value = points3d_meta.get("point_constraint_names").ok_or_else(|| {
        "points3d/metadata.json says has_point_constraints but carries no \
         point_constraint_names to read the codes through"
            .to_string()
    })?;
    let names: Vec<String> = value
        .as_array()
        .and_then(|items| {
            items
                .iter()
                .map(|v| Some(v.as_str()?.to_string()))
                .collect::<Option<Vec<String>>>()
        })
        .ok_or_else(|| {
            format!(
                "points3d/metadata.json's point_constraint_names is {value}, not a list of names"
            )
        })?;
    parse_point_constraint_names(&names)
}

/// The constraint each code names, resolved through `legend`.
///
/// A code past the legend's end is the one thing a legend cannot explain, so it
/// is rejected here rather than guessed at. The reader passes the file's legend
/// and so normalises the column onto [`PointConstraint::ALL`]; the writer passes
/// [`PointConstraint::ALL`] itself, which is the same call refusing a code
/// outside the canonical numbering it is about to state.
pub(crate) fn resolve_point_constraints(
    codes: &[u8],
    legend: &[PointConstraint],
) -> Result<Vec<PointConstraint>, String> {
    codes
        .iter()
        .enumerate()
        .map(|(p, &code)| {
            legend.get(code as usize).copied().ok_or_else(|| {
                format!(
                    "points3d/point_constraints row {p} is {code}, past the {} names its \
                     legend gives",
                    legend.len()
                )
            })
        })
        .collect()
}

/// Validate the per-point constraint triple against the positions it annotates.
///
/// The three columns are present together or absent together, so this takes the
/// three `Option`s and reports the first violation as a message the caller wraps
/// in its own error type. Read, write and verify all route through it, so the
/// rules are stated once.
///
/// The constraints arrive resolved through the file's legend
/// ([`resolve_point_constraints`]), so what a stored code meant is settled
/// before any of these rules is applied.
///
/// With all three absent every point is free and there is nothing to check.
pub(crate) fn validate_point_constraints(
    point_constraints: Option<&[PointConstraint]>,
    constraint_distances: Option<&[f64]>,
    constraint_reference_images: Option<&[u32]>,
    positions_xyzw: &Array2<f64>,
    point_count: usize,
    image_count: usize,
) -> Result<(), String> {
    let present = [
        point_constraints.is_some(),
        constraint_distances.is_some(),
        constraint_reference_images.is_some(),
    ];
    if present.iter().all(|&p| !p) {
        return Ok(());
    }
    if !present.iter().all(|&p| p) {
        return Err(format!(
            "points3d/point_constraints, points3d/constraint_distances and \
             points3d/constraint_reference_images are present together or absent \
             together (point_constraints={}, constraint_distances={}, \
             constraint_reference_images={})",
            present[0], present[1], present[2]
        ));
    }
    let (point_constraints, constraint_distances, constraint_reference_images) = (
        point_constraints.unwrap(),
        constraint_distances.unwrap(),
        constraint_reference_images.unwrap(),
    );
    for (name, len) in [
        ("point_constraints", point_constraints.len()),
        ("constraint_distances", constraint_distances.len()),
        (
            "constraint_reference_images",
            constraint_reference_images.len(),
        ),
    ] {
        if len != point_count {
            return Err(format!(
                "points3d/{name} len {len} != point_count {point_count}"
            ));
        }
    }
    let has_w = positions_xyzw.nrows() == point_count && positions_xyzw.ncols() == 4;
    for p in 0..point_count {
        let (k, r, c) = (
            point_constraints[p],
            constraint_distances[p],
            constraint_reference_images[p],
        );
        let name = k.name();
        match k {
            PointConstraint::Free | PointConstraint::Held => {
                if !r.is_nan() {
                    return Err(format!(
                        "points3d/constraint_distances row {p} is {r} on a {name} \
                         point, which carries no distance (expected NaN)"
                    ));
                }
                if c != NO_REFERENCE_IMAGE {
                    return Err(format!(
                        "points3d/constraint_reference_images row {p} names image {c} on a \
                         {name} point, which is measured from nothing"
                    ));
                }
            }
            PointConstraint::Ranged => {
                if r.is_nan() || r <= 0.0 {
                    return Err(format!(
                        "points3d/constraint_distances row {p} is {r} on a ranged point, \
                         which needs a strictly positive distance (+inf for a direction)"
                    ));
                }
                if r.is_finite() {
                    if c as usize >= image_count {
                        return Err(format!(
                            "points3d/constraint_reference_images row {p} = {c} is past the \
                             {image_count} images, and a finite distance is measured from \
                             one of them"
                        ));
                    }
                } else if c != NO_REFERENCE_IMAGE {
                    return Err(format!(
                        "points3d/constraint_reference_images row {p} names image {c} on a \
                         point at an infinite distance, which is measured from nothing"
                    ));
                }
                if has_w {
                    let w_is_zero = positions_xyzw[[p, 3]] == 0.0;
                    if w_is_zero != r.is_infinite() {
                        return Err(format!(
                            "positions_xyzw row {p} has w = {} but its distance is {r}: a \
                             ranged point is a direction exactly at an infinite distance",
                            positions_xyzw[[p, 3]]
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Check a file's `world_space_unit` against [`WORLD_SPACE_UNITS`].
///
/// An absent unit is valid (the coordinates are in scene units). Read, write
/// and verify all route through this, so a file the writer accepts is one the
/// reader and the verifier accept.
pub(crate) fn validate_world_space_unit(unit: Option<&str>) -> Result<(), String> {
    match unit {
        Some(unit) if world_space_unit_in_metres(unit).is_none() => {
            let names: Vec<&str> = WORLD_SPACE_UNITS.iter().map(|&(name, _)| name).collect();
            Err(format!(
                "unknown world_space_unit {unit:?} (expected one of {names:?})"
            ))
        }
        _ => Ok(()),
    }
}

/// Check `tracks/reference_observations` against the observation counts: one
/// row per point, each `-1` or an index within the point's own track. The
/// column is checked the same with or without stored patch bitmaps, since a
/// reference names the observation the bitmap is, or is to be, rendered from.
///
/// Read, write and verify all route through this, so a file the writer
/// accepts is one the reader and the verifier accept.
pub(crate) fn validate_reference_observations(
    reference_observations: &[i32],
    observation_counts: &[u32],
) -> Result<(), String> {
    if reference_observations.len() != observation_counts.len() {
        return Err(format!(
            "reference_observations len {} != point_count {}",
            reference_observations.len(),
            observation_counts.len()
        ));
    }
    for (p, (&r, &count)) in reference_observations
        .iter()
        .zip(observation_counts)
        .enumerate()
    {
        if r != NO_REFERENCE_OBSERVATION && (r < 0 || i64::from(r) >= i64::from(count)) {
            return Err(format!(
                "tracks/reference_observations row {p} = {r} is neither -1 nor an index \
                 into the point's {count} observations"
            ));
        }
    }
    Ok(())
}

/// Check that every row of `images/camera_indexes` names one of
/// `camera_count` cameras, or return a message naming the first that does not.
///
/// The writer, the verifier and the in-memory reconstruction of
/// `sfmtool-core` all route through this.
pub fn validate_camera_indexes(camera_indexes: &[u32], camera_count: usize) -> Result<(), String> {
    match camera_indexes
        .iter()
        .position(|&c| c as usize >= camera_count)
    {
        Some(i) => Err(format!(
            "camera_indexes row {i}: camera index {} out of range for {camera_count} cameras",
            camera_indexes[i]
        )),
        None => Ok(()),
    }
}

/// Check that the track rows are in point order and that
/// `observation_counts`, one entry per point, gives each point exactly the
/// rows that name it: the first `observation_counts[0]` rows name point `0`,
/// the next `observation_counts[1]` name point `1`, and so on to the last row.
///
/// `point_indexes` is `tracks/point_indexes`, one entry per observation. A
/// count of zero passes, since a reconstruction in memory may hold a point
/// that no image observes, and so does any order of the images within a
/// point's rows; the writer and the verifier check the file's rules on both
/// themselves.
///
/// The writer, the verifier and the in-memory reconstruction of
/// `sfmtool-core` all route through this. Columns that pass are read once,
/// with no allocation.
///
/// # Errors
///
/// A message naming the first row whose point is past the points; or else the
/// first point whose count is not the number of rows that name it; or else
/// the first row out of point order.
pub fn validate_track_points(
    point_indexes: impl ExactSizeIterator<Item = u32> + Clone,
    observation_counts: &[u32],
) -> Result<(), String> {
    let mut rows = point_indexes.clone();
    let in_step = observation_counts.iter().enumerate().all(|(p, &count)| {
        (0..count).all(|_| rows.next().is_some_and(|named| named as usize == p))
    });
    if in_step && rows.len() == 0 {
        return Ok(());
    }
    Err(track_points_error(point_indexes, observation_counts))
}

/// What [`validate_track_points`] says of columns it refuses.
#[cold]
fn track_points_error(
    point_indexes: impl Iterator<Item = u32> + Clone,
    observation_counts: &[u32],
) -> String {
    let point_count = observation_counts.len();
    let mut naming = vec![0u64; point_count];
    for (j, p) in point_indexes.clone().enumerate() {
        match naming.get_mut(p as usize) {
            Some(rows) => *rows += 1,
            None => {
                return format!(
                    "track row {j}: point index {p} out of range for {point_count} points"
                )
            }
        }
    }
    for (p, (&rows, &count)) in naming.iter().zip(observation_counts).enumerate() {
        if rows != u64::from(count) {
            return format!(
                "observation_counts row {p} is {count}, but {rows} track rows name point {p}"
            );
        }
    }
    // Every count is right, so what is left is a row that names an earlier
    // point than the row before it.
    let mut before = 0;
    for (j, p) in point_indexes.enumerate() {
        if p < before {
            return format!(
                "track row {j} names point {p}, after a row that names point {before}: the track \
                 rows must be in point order"
            );
        }
        before = p;
    }
    "the track rows must be in point order".to_string()
}

/// The names a camera's `per_image_adjustments` may list, in the order it
/// lists them: index `0` is the focal, `1` the principal point, `2` the radial
/// B-spline correction and `3` the rolling shutter.
pub const PER_IMAGE_ADJUSTMENT_NAMES: [&str; 4] = [
    "focal",
    "principal_point",
    "radial_bspline",
    "rolling_shutter",
];

/// Which parameters a camera's `per_image_adjustments` lists, as one flag per
/// entry of [`PER_IMAGE_ADJUSTMENT_NAMES`]:
/// `[focal, principal_point, radial_bspline, rolling_shutter]`.
///
/// A list names only those four, each at most once, in that order, so every
/// list has one spelling and two files that say the same thing hash the same.
pub fn parse_per_image_adjustment_names<S: AsRef<str>>(names: &[S]) -> Result<[bool; 4], String> {
    let mut flags = [false; 4];
    let mut last: Option<usize> = None;
    for name in names {
        let name = name.as_ref();
        let Some(k) = PER_IMAGE_ADJUSTMENT_NAMES.iter().position(|&n| n == name) else {
            return Err(format!(
                "per_image_adjustments names {name:?}, not one of {PER_IMAGE_ADJUSTMENT_NAMES:?}"
            ));
        };
        if flags[k] {
            return Err(format!("per_image_adjustments names {name:?} twice"));
        }
        if last.is_some_and(|l| l > k) {
            return Err(format!(
                "per_image_adjustments lists {names:?}, out of the order {PER_IMAGE_ADJUSTMENT_NAMES:?}",
                names = names.iter().map(AsRef::as_ref).collect::<Vec<_>>()
            ));
        }
        flags[k] = true;
        last = Some(k);
    }
    Ok(flags)
}

/// The only camera model whose `per_image_adjustments` may list
/// `"radial_bspline"`, the change to its radial spline, and whose images may
/// carry non-zero rolling-shutter rates, which the format defines on this
/// model's image plane alone.
const PER_IMAGE_CORRECTION_MODEL: &str = "SFMTOOL_PINHOLE";

/// The camera model with no parameters, whose `per_image_adjustments` may list
/// neither `"focal"` nor `"principal_point"`: every image of it is the full
/// panorama of the camera's size.
const PARAMETERLESS_MODEL: &str = "EQUIRECTANGULAR";

/// Check the per-image intrinsic adjustment columns against the cameras that
/// list them: each camera's `per_image_adjustments` well formed, with
/// `"radial_bspline"` only on an `SFMTOOL_PINHOLE` camera, `"focal"` and
/// `"principal_point"` on none that is `EQUIRECTANGULAR`, and
/// `"rolling_shutter"` only on a camera with a `rolling_shutter_scanlines`
/// setting; a column present exactly when some camera lists its parameter,
/// one row per image (two values per row for the principal point and the
/// radial B-spline correction, three for the rolling-shutter rates); every
/// value finite and every focal adjustment above `-1`; every row of an
/// image whose camera does not list the parameter exactly `0`; and every
/// rolling-shutter row of an image whose camera is not `SFMTOOL_PINHOLE`
/// exactly `0`, since the format defines the rates on that model alone.
///
/// Read, write and verify all route through this, so a file the writer
/// accepts is one the reader and the verifier accept.
pub fn validate_per_image_adjustments(
    cameras: &[SfmrCamera],
    camera_indexes: &[u32],
    focal_adjustments: Option<&Array1<f64>>,
    principal_point_adjustments_xy: Option<&Array2<f64>>,
    radial_bspline_adjustments: Option<&Array2<f64>>,
    rolling_shutter_rates_xyz: Option<&Array2<f64>>,
) -> Result<(), String> {
    let mut flags = Vec::with_capacity(cameras.len());
    for (c, camera) in cameras.iter().enumerate() {
        let camera_flags = parse_per_image_adjustment_names(&camera.per_image_adjustments)
            .map_err(|e| format!("camera {c}: {e}"))?;
        if camera_flags[2] && camera.model != PER_IMAGE_CORRECTION_MODEL {
            return Err(format!(
                "camera {c}: per_image_adjustments lists \"radial_bspline\" on a {} camera, \
                 and only an {PER_IMAGE_CORRECTION_MODEL} camera may list it",
                camera.model
            ));
        }
        if camera.model == PARAMETERLESS_MODEL {
            if let Some(k) = (0..2).find(|&k| camera_flags[k]) {
                return Err(format!(
                    "camera {c}: per_image_adjustments lists {:?} on an {PARAMETERLESS_MODEL} \
                     camera, which has no focal length or principal point to adjust",
                    PER_IMAGE_ADJUSTMENT_NAMES[k]
                ));
            }
        }
        if camera_flags[3] && camera.rolling_shutter_scanlines.is_none() {
            return Err(format!(
                "camera {c}: per_image_adjustments lists \"rolling_shutter\" but the camera \
                 has no rolling_shutter_scanlines"
            ));
        }
        flags.push(camera_flags);
    }
    let image_count = camera_indexes.len();
    // Each column as its name, its rows of values (`None` where it is
    // absent), its shape and the shape it must have.
    let rows_of =
        |a: &Array2<f64>| -> Vec<Vec<f64>> { a.rows().into_iter().map(|r| r.to_vec()).collect() };
    let columns = [
        (
            "images/focal_adjustments",
            focal_adjustments.map(|a| a.iter().map(|&v| vec![v]).collect::<Vec<_>>()),
            focal_adjustments.map(|a| a.shape().to_vec()),
            vec![image_count],
        ),
        (
            "images/principal_point_adjustments_xy",
            principal_point_adjustments_xy.map(rows_of),
            principal_point_adjustments_xy.map(|a| a.shape().to_vec()),
            vec![image_count, 2],
        ),
        (
            "images/radial_bspline_adjustments",
            radial_bspline_adjustments.map(rows_of),
            radial_bspline_adjustments.map(|a| a.shape().to_vec()),
            vec![image_count, 2],
        ),
        (
            "images/rolling_shutter_rates_xyz",
            rolling_shutter_rates_xyz.map(rows_of),
            rolling_shutter_rates_xyz.map(|a| a.shape().to_vec()),
            vec![image_count, 3],
        ),
    ];
    for (k, (name, column, shape, expected_shape)) in columns.into_iter().enumerate() {
        let listed = flags.iter().any(|f| f[k]);
        let parameter = PER_IMAGE_ADJUSTMENT_NAMES[k];
        let Some(rows) = column else {
            if listed {
                return Err(format!(
                    "a camera lists {parameter:?} in per_image_adjustments but {name} is absent"
                ));
            }
            continue;
        };
        if !listed {
            return Err(format!(
                "{name} is present but no camera lists {parameter:?} in per_image_adjustments"
            ));
        }
        let shape = shape.unwrap_or_default();
        if shape != expected_shape {
            return Err(format!(
                "{name} has shape {shape:?}, not {expected_shape:?} for {image_count} images"
            ));
        }
        for (i, row) in rows.iter().enumerate() {
            if let Some(v) = row.iter().find(|v| !v.is_finite()) {
                return Err(format!("{name} row {i} is not finite: {v}"));
            }
            if k == 0 && row[0] <= -1.0 {
                return Err(format!(
                    "{name} row {i} is {}, at or below -1, which leaves the image no focal",
                    row[0]
                ));
            }
            let c = camera_indexes[i] as usize;
            let camera_lists = flags
                .get(c)
                .ok_or_else(|| format!("image {i}: camera index {c} out of range"))?[k];
            if !camera_lists && row.iter().any(|&v| v != 0.0) {
                return Err(format!(
                    "{name} row {i} is {row:?}, but image {i}'s camera {c} does not list \
                     {parameter:?} in per_image_adjustments, so its row must be 0"
                ));
            }
            if k == 3
                && cameras[c].model != PER_IMAGE_CORRECTION_MODEL
                && row.iter().any(|&v| v != 0.0)
            {
                return Err(format!(
                    "{name} row {i} is {row:?}, but image {i}'s camera {c} is a {} camera, \
                     and only an {PER_IMAGE_CORRECTION_MODEL} camera's images may carry \
                     non-zero rolling-shutter rates",
                    cameras[c].model
                ));
            }
        }
    }
    Ok(())
}

/// Which of the optional pieces that the presence rules relate a file carries.
///
/// The writer fills this from the columns it was handed, and the reader and
/// the verifier from the `has_*` flags of `points3d/metadata.json` and the
/// top-level `feature_source`, so the three apply
/// [`presence_violations`](Self::presence_violations) to the same statement.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OptionalPresence {
    /// `feature_source` is `embedded_patches`.
    pub(crate) embedded_patches: bool,
    /// `points3d/normals_xyz` is present.
    pub(crate) normals: bool,
    /// `points3d/normal_confidence` is present.
    pub(crate) normal_confidence: bool,
    /// The patch frame (`patch_u_halfvec_xyz` and `patch_v_halfvec_xyz`) is
    /// present.
    pub(crate) patch_frame: bool,
    /// `points3d/patch_bitmaps_y_x_rgba` is present.
    pub(crate) patch_bitmaps: bool,
    /// The patch surface (`points3d/patch_height_codes_y_x` and
    /// `tracks/patch_visibility_y_x_bits`) is present.
    pub(crate) patch_surface: bool,
}

impl OptionalPresence {
    /// One message for each presence rule this combination breaks, in a fixed
    /// order; empty when it breaks none.
    ///
    /// The rules are: normal confidence requires normals, patch bitmaps
    /// require the patch frame, the patch surface requires the patch frame,
    /// and an `embedded_patches` file requires the patch frame. Every other
    /// combination is valid.
    pub(crate) fn presence_violations(&self) -> Vec<String> {
        let mut violations = Vec::new();
        if self.normal_confidence && !self.normals {
            violations.push(
                "normal_confidence requires normals_xyz (a confidence rates the stored normals)"
                    .to_string(),
            );
        }
        if self.patch_bitmaps && !self.patch_frame {
            violations.push(
                "patch_bitmaps_y_x_rgba requires the patch frame (patch_u_halfvec_xyz and \
                 patch_v_halfvec_xyz)"
                    .to_string(),
            );
        }
        if self.patch_surface && !self.patch_frame {
            violations.push(
                "the patch surface (has_patch_surface) requires the patch frame \
                 (patch_u_halfvec_xyz and patch_v_halfvec_xyz), since its heights are along \
                 the frame's normal"
                    .to_string(),
            );
        }
        if self.embedded_patches && !self.patch_frame {
            violations.push(format!(
                "feature_source = {FEATURE_SOURCE_EMBEDDED_PATCHES:?} requires \
                 patch_u_halfvec_xyz and patch_v_halfvec_xyz (the keypoint anchors each \
                 observation's patch)"
            ));
        }
        violations
    }

    /// The first broken presence rule, for a caller that stops at one.
    pub(crate) fn check(&self) -> Result<(), String> {
        match self.presence_violations().into_iter().next() {
            Some(violation) => Err(violation),
            None => Ok(()),
        }
    }
}

/// Current `.sfmr` format version. [`crate::write_sfmr`] always writes this
/// version; [`crate::read_sfmr`] accepts every version from
/// [`SFMR_OLDEST_READ_VERSION`] to this one. See
/// `specs/formats/sfmr-file-format.md` § "Format versions".
pub const SFMR_FORMAT_VERSION: u32 = 23;

/// First `.sfmr` format version that stores the parent of each patch,
/// `points3d/patch_parent_point_indexes`: a file of this version or a later one
/// holds the column exactly where it has the patch frame. A file of an older
/// version holds none and, with the frame, reads with no patch having a
/// parent.
pub const PATCH_PARENTS_FORMAT_VERSION: u32 = 23;

/// First `.sfmr` format version that stores distances as a kind of annotation:
/// under `annotations/distance/`, counted by `annotation_distance_count` and
/// covered by `annotations_xxh128`. A file of [`MEASUREMENTS_FORMAT_VERSION`]
/// up to the version before this one stores the same entries under
/// `measurements/distance/`, counted by `distance_measurement_count` and
/// covered by `measurements_xxh128`, and reads as the same distances. Neither
/// layout is accepted in a file of the other's versions.
pub const ANNOTATION_DISTANCE_FORMAT_VERSION: u32 = 22;

/// First `.sfmr` format version whose `colour_model/` section holds the
/// view-direction terms: the two `point_view_direction_*` entries
/// ([`crate::ViewDirectionTermColumns`]), the
/// `point_view_direction_status_names` legend, the calibration's
/// `view_direction_term` ([`crate::ViewDirectionTermFigures`]) and that
/// setting of the colour test. A file of an older version holds none of them
/// and reads with no point fitted.
pub const VIEW_DIRECTION_TERM_FORMAT_VERSION: u32 = 21;

/// First `.sfmr` format version whose colour model calibration record holds
/// the colour test: the `colour_test` key of the `calibration` object of
/// `colour_model/metadata.json`, which holds the noise floors, the bar and
/// the minimum region the calibration read from the reconstruction
/// ([`crate::StoredColourTest`]), or `null`. A file of
/// [`COLOUR_MODEL_FORMAT_VERSION`] up to the version before this one holds
/// no such key and reads with no colour test stored.
pub const COLOUR_TEST_FORMAT_VERSION: u32 = 21;

/// First `.sfmr` format version whose `SIMPLE_FISHEYE` and `EQUIRECTANGULAR`
/// camera models are COLMAP's models of those names. A file of an older
/// version names the first `EQUIDISTANT_FISHEYE` and gives the second four
/// parameters where it has none now. [`crate::read_sfmr`] converts both, and
/// refuses an older panorama that is not a full one; a file of this version or
/// later that holds either old form is refused.
pub const COLMAP_CAMERA_MODELS_FORMAT_VERSION: u32 = 21;

/// First `.sfmr` format version whose `colour_model/` section holds the
/// camera response: the three `camera_response_*` entries, the
/// `camera_response_status_names` legend, the `response` stage of the
/// `model` text and the calibration's `held_out_leftover_levels_rgb`. A file
/// of [`COLOUR_MODEL_FORMAT_VERSION`] up to the version before this one
/// holds the section without them and reads with the identity response on
/// every camera and that leftover not measured.
pub const COLOUR_RESPONSE_FORMAT_VERSION: u32 = 20;

/// First `.sfmr` format version that defines the `colour_model/` section and
/// `colour_model_xxh128` ([`crate::ColourModelColumns`]). Every file of this
/// version or a later one holds the section; a file of an older version holds
/// none and reads as the identity model with no image calibrated.
pub const COLOUR_MODEL_FORMAT_VERSION: u32 = 19;

/// First `.sfmr` format version that stores distances, in a `measurements/`
/// section with the top-level `distance_measurement_count` and
/// `measurements_xxh128`, until [`ANNOTATION_DISTANCE_FORMAT_VERSION`].
pub const MEASUREMENTS_FORMAT_VERSION: u32 = 17;

/// First `.sfmr` format version that defines the optional `annotations/`
/// section, top-level `annotation_edge_count` and `annotations_xxh128`.
pub const ANNOTATIONS_FORMAT_VERSION: u32 = 21;

/// First `.sfmr` format version that defines the optional patch surface:
/// `points3d/patch_height_codes_y_x`, `tracks/patch_visibility_y_x_bits` and the
/// `has_patch_surface` and `patch_surface_resolution` keys of
/// `points3d/metadata.json` ([`crate::PatchSurfaceColumns`]).
pub const PATCH_SURFACE_FORMAT_VERSION: u32 = 18;

/// First `.sfmr` format version in which a `sift_files` file must carry
/// `tracks/keypoints_xy`. A `sift_files` file of an older version may lack it.
pub const SIFT_FILES_KEYPOINTS_FORMAT_VERSION: u32 = 17;

/// The oldest `.sfmr` format version a reader accepts. A file of an older
/// version that a release wrote is refused with
/// [`SfmrError::VersionNoLongerRead`].
pub const SFMR_OLDEST_READ_VERSION: u32 = 16;

/// The last sfmtool release whose readers accept the `.sfmr` versions below
/// [`SFMR_OLDEST_READ_VERSION`], which a refusal of such a file names.
pub const SFMR_LAST_RELEASE_READING_OLDER_VERSIONS: &str = "0.4.1";

/// The value of a [`SfmrData::reference_observations`] row for a point with no
/// reference chosen: no observation its patch bitmap is, or is to be, rendered
/// from.
pub const NO_REFERENCE_OBSERVATION: i32 = -1;

/// The units [`SfmrMetadata::world_space_unit`] may name, each with its length
/// in metres.
///
/// The one table of them in the Rust workspace, so a consumer that converts a
/// length between two of them (the viewer's `set_view` `move.unit`, Track
/// View's length display) reads the factors from where the format declares the
/// list. Python converts no length itself: it reads the names as
/// `sfmtool.fileio.LENGTH_UNIT_NAMES`, and core converts.
pub const WORLD_SPACE_UNITS: [(&str, f64); 5] = [
    ("mm", 0.001),
    ("cm", 0.01),
    ("m", 1.0),
    ("in", 0.0254),
    ("ft", 0.3048),
];

/// The length of one `unit` in metres, or `None` for a name that is not one of
/// [`WORLD_SPACE_UNITS`].
pub fn world_space_unit_in_metres(unit: &str) -> Option<f64> {
    WORLD_SPACE_UNITS
        .iter()
        .find(|(name, _)| *name == unit)
        .map(|&(_, metres)| metres)
}

/// `feature_source` value: observations reference external `.sift` files.
pub const FEATURE_SOURCE_SIFT_FILES: &str = "sift_files";
/// `feature_source` value: per-observation keypoints stored inline in the
/// `.sfmr`, with no `.sift` companion.
pub const FEATURE_SOURCE_EMBEDDED_PATCHES: &str = "embedded_patches";

fn default_feature_source() -> String {
    FEATURE_SOURCE_SIFT_FILES.to_string()
}

/// Content integrity hashes from `content_hash.json.zst`.
///
/// All hash values are plain 32-character lowercase hex strings.
/// The `rigs_xxh128`, `frames_xxh128` and `annotations_xxh128` fields are only
/// present when the `.sfmr` file contains the corresponding optional section,
/// and `colour_model_xxh128` in every file of version
/// [`COLOUR_MODEL_FORMAT_VERSION`] or later.
///
/// [`Default`] is the "no file behind this value" state: every hash the empty
/// string and all optional sections absent. It is what a reconstruction built
/// in memory carries until it is written, and what a value derived from
/// another carries once it stops being the file its source came from.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContentHash {
    pub metadata_xxh128: String,
    pub cameras_xxh128: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rigs_xxh128: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames_xxh128: Option<String>,
    pub images_xxh128: String,
    /// Hash of the `points3d/` section. Covers the optional per-point patch
    /// frame arrays (`patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`, `patch_bitmaps_y_x_rgba`) when
    /// present.
    pub points3d_xxh128: String,
    pub tracks_xxh128: String,
    /// Hash of the optional `annotations/` section, over the entries of every
    /// kind it holds in lexicographic path order. Present only when the
    /// `.sfmr` file carries at least one kind of annotation, and folded into
    /// `content_xxh128` after `tracks_xxh128`.
    ///
    /// A file older than [`ANNOTATION_DISTANCE_FORMAT_VERSION`] covers its
    /// distances by a hash of its own, `measurements_xxh128`, folded in before
    /// this one. The readers and the verifier check that key and this struct
    /// does not hold it, so for such a file this is the hash of its edges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations_xxh128: Option<String>,
    /// Hash of the `colour_model/` section, over its entries in lexicographic
    /// path order. Present in every file of version
    /// [`COLOUR_MODEL_FORMAT_VERSION`] or later and absent from an older one,
    /// and folded into `content_xxh128` last, after `annotations_xxh128`
    /// where the file has it: the colour model is part of what the
    /// reconstruction is, not derived from the rest of the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colour_model_xxh128: Option<String>,
    /// Hash of the `derived/` section.
    ///
    /// Verified like every other section hash, and deliberately **not** folded
    /// into `content_xxh128`: the section holds values computed from content
    /// hashed elsewhere in the file, so two reconstructions that differ only
    /// there are the same reconstruction. See the `.sfmr` spec, "Derived".
    pub derived_xxh128: String,
    pub content_xxh128: String,
}

/// `content_hash.json` as a file of any version read stores it: the
/// [`ContentHash`] and the key that only a file older than
/// [`ANNOTATION_DISTANCE_FORMAT_VERSION`] may hold.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct StoredContentHash {
    #[serde(flatten)]
    pub(crate) hash: ContentHash,
    /// Hash of the `measurements/` section, over its entries in lexicographic
    /// path order, folded into `content_xxh128` after `tracks_xxh128` and
    /// before `annotations_xxh128`.
    #[serde(default)]
    pub(crate) measurements_xxh128: Option<String>,
}

/// Statistics for observed points in a single image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedDepthStats {
    /// Number of observed finite points with positive depth.
    pub count: u32,
    /// Number of observed points at infinity (`w == 0`). Absent in v1 files.
    #[serde(default)]
    pub infinity_count: u32,
    pub min_z: Option<f64>,
    pub max_z: Option<f64>,
    pub median_z: Option<f64>,
    pub mean_z: Option<f64>,
}

/// Per-image depth statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageDepthStats {
    pub histogram_min_z: Option<f64>,
    pub histogram_max_z: Option<f64>,
    pub observed: ObservedDepthStats,
}

/// Depth statistics for the entire reconstruction from `images/depth_statistics.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthStatistics {
    pub num_histogram_buckets: u32,
    pub images: Vec<ImageDepthStats>,
}

/// A single rig definition in the `rigs/metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigDefinition {
    pub name: String,
    pub sensor_count: u32,
    pub sensor_offset: u32,
    pub ref_sensor_name: String,
    pub sensor_names: Vec<String>,
}

/// Rig metadata from `rigs/metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigsMetadata {
    pub rig_count: u32,
    pub sensor_count: u32,
    pub rigs: Vec<RigDefinition>,
}

/// Frames metadata from `frames/metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FramesMetadata {
    pub frame_count: u32,
}

/// Optional rig and frame data stored in the `.sfmr` file.
///
/// When `None`, the reconstruction has no multi-camera rigs and every
/// camera is implicitly a single-sensor rig with identity `sensor_from_rig`.
#[derive(Debug, Clone)]
pub struct RigFrameData {
    // Rigs
    pub rigs_metadata: RigsMetadata,
    /// `(S,)` camera intrinsics index per sensor.
    pub sensor_camera_indexes: Array1<u32>,
    /// `(S, 4)` WXYZ unit quaternions for `sensor_from_rig` rotation.
    pub sensor_quaternions_wxyz: Array2<f64>,
    /// `(S, 3)` XYZ translations for `sensor_from_rig`.
    pub sensor_translations_xyz: Array2<f64>,

    // Frames
    pub frames_metadata: FramesMetadata,
    /// `(F,)` rig definition index per frame.
    pub rig_indexes: Array1<u32>,
    /// `(N,)` global sensor index per image.
    pub image_sensor_indexes: Array1<u32>,
    /// `(N,)` frame index per image.
    pub image_frame_indexes: Array1<u32>,
}

impl RigsMetadata {
    /// How an error names sensor `sensor` of the sensor arrays: by its index,
    /// and by its name and its rig's where the metadata gives them.
    fn sensor_label(&self, sensor: usize) -> String {
        let named = self.rigs.iter().find_map(|rig| {
            let within = sensor.checked_sub(rig.sensor_offset as usize)?;
            if within >= rig.sensor_count as usize {
                return None;
            }
            Some((rig.sensor_names.get(within)?, &rig.name))
        });
        match named {
            Some((name, rig)) => format!("sensor {sensor} ('{name}' of rig '{rig}')"),
            None => format!("sensor {sensor}"),
        }
    }

    /// Check that every `sensor_from_rig` rotation is a finite unit quaternion.
    /// The reader, the writer and the verifier share it.
    pub(crate) fn validate_sensor_quaternions(
        &self,
        quaternions_wxyz: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        sfmtool_archive_io::validate_sensor_quaternions(quaternions_wxyz, |i| self.sensor_label(i))
            .map_err(|e| format!("rigs/sensor_quaternions_wxyz: {e}"))
    }

    /// Check that every `sensor_from_rig` translation is finite. The reader,
    /// the writer and the verifier share it.
    pub(crate) fn validate_sensor_translations(
        &self,
        translations_xyz: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        sfmtool_archive_io::validate_sensor_translations(translations_xyz, |i| self.sensor_label(i))
            .map_err(|e| format!("rigs/sensor_translations_xyz: {e}"))
    }
}

/// Columnar reconstruction data, mirroring the `.sfmr` file layout.
///
/// Each field corresponds to a file in the archive. This is the primary
/// type for I/O — it maps directly to/from numpy arrays on the Python side.
///
/// The `workspace_dir` field is populated by [`crate::read_sfmr`] when
/// reading from a file path, using the workspace resolution strategy from
/// the spec. It is `None` when resolution fails or when the struct is
/// constructed programmatically.
pub struct SfmrData {
    /// Resolved workspace directory path (populated on read, `None` if unresolved).
    pub workspace_dir: Option<PathBuf>,
    pub metadata: SfmrMetadata,
    pub content_hash: ContentHash,
    pub cameras: Vec<SfmrCamera>,

    // Rigs and frames (optional)
    /// Rig definitions and frame groupings. `None` when no multi-camera rigs.
    pub rig_frame_data: Option<RigFrameData>,

    // Images
    pub image_names: Vec<String>,
    /// `(N,)` camera index per image.
    pub camera_indexes: Array1<u32>,
    /// `(N, 4)` WXYZ quaternions (world-to-camera rotation).
    pub quaternions_wxyz: Array2<f64>,
    /// `(N, 3)` XYZ translations (world-to-camera).
    pub translations_xyz: Array2<f64>,
    /// `N` x 16-byte XXH128 hashes identifying feature extraction tool.
    /// `Some` in a `sift_files` file; `None` in an `embedded_patches` file.
    pub feature_tool_hashes: Option<Vec<[u8; 16]>>,
    /// `N` x 16-byte XXH128 hashes of `.sift` file contents.
    /// `Some` in a `sift_files` file; `None` in an `embedded_patches` file.
    pub sift_content_hashes: Option<Vec<[u8; 16]>>,
    /// `N` x 16-byte XXH128 hashes of the source image file bytes (the same
    /// value the `.sift` records as `image_file_xxh128`). `Some` in an
    /// `embedded_patches` file (the direct image-identity link that substitutes
    /// for the `.sift`-mediated one); `None` in a `sift_files` file.
    pub image_file_hashes: Option<Vec<[u8; 16]>>,
    /// `(N, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)` RGB thumbnails of the source
    /// images (see [`THUMBNAIL_SIZE`]), or `None` for a file without them.
    ///
    /// The column is whole or absent: row `i` is a downscale of the
    /// photograph `image_names[i]`, and a writer that cannot produce a row for
    /// every image stores none. A read never fills it in.
    pub thumbnails_y_x_rgb: Option<Array4<u8>>,
    /// `(N,)` per image, its focal scale `s`: the image's focal (both focals
    /// on a two-focal model) is its camera's times `1 + s`. `None` when no
    /// camera lists `"focal"` in [`SfmrCamera::per_image_adjustments`], which
    /// is every image read at its camera's focal.
    ///
    /// On disk this is `images/focal_adjustments`, present
    /// exactly when some camera lists `"focal"`. A row whose image's camera
    /// does not list it is `0`; every row is finite and above `-1`.
    pub focal_adjustments: Option<Array1<f64>>,
    /// `(N, 2)` per image, its principal-point offset `[a_x, a_y]` in the
    /// **short-side unit** `m = min(width, height)` of the image's camera: the
    /// image's principal point is its camera's plus `a_x·m` in x and `a_y·m`
    /// in y. `None` when no camera lists `"principal_point"` in
    /// [`SfmrCamera::per_image_adjustments`].
    ///
    /// On disk this is `images/principal_point_adjustments_xy`,
    /// present exactly when some camera lists `"principal_point"`. A row whose
    /// image's camera does not list it is `[0, 0]`; every value is finite.
    pub principal_point_adjustments_xy: Option<Array2<f64>>,
    /// `(N, 2)` per image, its radial B-spline correction `[e_0, e_1]`: the
    /// coefficients, in units of `ρ`, the normalised radius, of the camera's
    /// centre-anchored two-coefficient cubic B-spline basis on
    /// `[0, bspline_rho_max]`, added to the camera's radial spline for that
    /// image. `None` when no camera lists `"radial_bspline"` in
    /// [`SfmrCamera::per_image_adjustments`], which only an `SFMTOOL_PINHOLE`
    /// camera may.
    ///
    /// On disk this is `images/radial_bspline_adjustments`,
    /// present exactly when some camera lists `"radial_bspline"`. A row whose
    /// image's camera does not list it is `[0, 0]`; every value is finite.
    pub radial_bspline_adjustments: Option<Array2<f64>>,
    /// `(N, 3)` per image, its rolling-shutter rates `[ωx, ωy, ωz]`: the
    /// camera's angular velocity in the `.sfmr` camera frame times the time to
    /// read `min(width, height)` scanlines, in radians of rotation per short
    /// side of readout, along the axis its camera's
    /// [`SfmrCamera::rolling_shutter_scanlines`] names. `None` when no camera
    /// lists `"rolling_shutter"` in [`SfmrCamera::per_image_adjustments`].
    ///
    /// On disk this is `images/rolling_shutter_rates_xyz`,
    /// present exactly when some camera lists `"rolling_shutter"`. A row whose
    /// image's camera does not list it is `[0, 0, 0]`; every value is finite.
    pub rolling_shutter_rates_xyz: Option<Array2<f64>>,
    /// Every image's sharpness and gradient structure tensor, with the grey
    /// conversion they were computed through. Always `Some` in a value
    /// [`crate::read_sfmr`] returns, since every file holds them; `None` in a
    /// value built in memory before they are gathered.
    ///
    /// Required in a file: [`crate::write_sfmr`] refuses a value without
    /// them, and a read never computes them.
    /// [`crate::content_hash_of`] hashes a value without them as it stands,
    /// so the hash it returns for one is not the hash a write stores once the
    /// readings are supplied.
    pub image_readings: Option<crate::ImageReadingColumns>,

    // Points3D
    /// `(P, 4)` homogeneous 3D point positions in world coordinates.
    ///
    /// Each row is `[x, y, z, w]`: `w != 0` is a finite point at
    /// `(x/w, y/w, z/w)`; `w == 0` is a point at infinity whose direction is
    /// `(x, y, z)`.
    pub positions_xyzw: Array2<f64>,
    /// `(P, 3)` RGB colors (0-255).
    pub colors_rgb: Array2<u8>,
    /// `(P,)` RMS reprojection errors in pixels.
    pub reprojection_errors: Array1<f32>,
    /// Optional `(P, 3)` surface normals (unit vectors; the default mean-viewing
    /// estimate leaves `(0, 0, 0)` rows for `w == 0` points). `None` when the
    /// reconstruction carries no normals at all.
    ///
    /// On disk this is `points3d/normals_xyz` (present only when
    /// `points3d/metadata.json`'s `has_normals` is `true`), or, with the patch
    /// frame, the normals the frame does not give in
    /// `points3d/underived_normals_xyz`, the rest derived from the frame.
    pub normals_xyz: Option<Array2<f32>>,
    /// Optional `(P,)` per-point confidence in the stored normal: `0` means the
    /// matching `normals_xyz` row carries no data-derived support (a
    /// placeholder), `255` means fully data-derived, and intermediate values are
    /// reserved as a graded scale for future writers. Consumers must treat it
    /// monotonically rather than switching on exact codes. `None` when the
    /// reconstruction carries no confidence information at all — which is *not*
    /// the same as "all confident".
    ///
    /// On disk this is `points3d/normal_confidence` (present only
    /// when `points3d/metadata.json`'s `has_normal_confidence` is `true`). The
    /// writer passes it through untouched.
    pub normal_confidence: Option<Array1<u8>>,

    // Per-point solve constraints (optional): what an adjustment owns of each
    // point, and what a caller-owned distance is measured from. The three
    // columns are present together or absent together, and absent is "every
    // point free". They annotate `positions_xyzw` without changing its
    // meaning: `w = 0` is still a direction and `w != 0` still a finite point,
    // whatever the constraint.
    /// `(P,)` constraint per point in the canonical numbering:
    /// [`POINT_CONSTRAINT_FREE`], [`POINT_CONSTRAINT_RANGED`] or
    /// [`POINT_CONSTRAINT_HELD`]. `None` when the file carries no constraints,
    /// which is every point free.
    ///
    /// On disk this is `points3d/point_constraints` (present only
    /// when `points3d/metadata.json`'s `has_point_constraints` is `true`), where
    /// a code indexes that entry's `point_constraint_names` legend instead. The
    /// reader resolves every code through the legend the file carries and hands
    /// back the canonical numbering, and the writer states the canonical legend,
    /// so the file's own numbering never reaches a consumer.
    pub point_constraints: Option<Array1<u8>>,
    /// `(P,)` distance a ranged point sits at from its reference: a positive
    /// distance in scene units, or `+inf` for a direction (which needs no
    /// reference). `NaN` on every free and held row. `None` together with
    /// [`Self::point_constraints`].
    ///
    /// On disk this is `points3d/constraint_distances`.
    pub constraint_distances: Option<Array1<f64>>,
    /// `(P,)` image index a finite distance is measured from -- the distance
    /// runs from that image's camera centre at whatever pose the reader holds.
    /// [`NO_REFERENCE_IMAGE`] on every row that names no image: free, held, and
    /// ranged at an infinite distance. `None` together with
    /// [`Self::point_constraints`].
    ///
    /// The file carries the single-image reference only. An adjustment can also
    /// measure a distance from the mean of several camera centres, which is a
    /// call-time construct of the kernel rather than stored state.
    ///
    /// On disk this is `points3d/constraint_reference_images`.
    pub constraint_reference_images: Option<Array1<u32>>,

    // Per-point oriented-patch ("surfel") frame (optional), stored
    // alongside the other `points3d/` arrays. A patch is centred on its 3D point
    // with outward normal `u × v`, so only the in-plane frame is stored: two
    // half-extent vectors `u` and `v` that span the patch corner
    // `(center + s·u + t·v, w)` for `(s, t) ∈ [-1, 1]²`, each carrying the
    // in-plane orientation and half-size. The offset is homogeneous, so this is
    // defined for finite points (planar surfels) and points at infinity alike
    // (a patch of directions tangent to the sphere, whose outward normal is fixed
    // at `normalize(-d)` for direction `d`, so `u × v` points along `-d`). A
    // point with no patch stores all-zero rows (a row is "present" iff its `u` is
    // non-zero), independent of finiteness. `patch_u_halfvec_xyz` and
    // `patch_v_halfvec_xyz` are both present or both `None`; bitmaps require them.
    /// `(P, 3)` in-plane half-extent vector `u`. `None` when no patch frame.
    pub patch_u_halfvec_xyz: Option<Array2<f32>>,
    /// `(P, 3)` in-plane half-extent vector `v`. `None` when no patch frame.
    pub patch_v_halfvec_xyz: Option<Array2<f32>>,
    /// `(P,)` per point, the index of the point whose patch is the **parent** of
    /// this point's patch: the larger patch whose surface this one is a part
    /// of. [`crate::NO_PATCH_PARENT`] where the patch has no parent, and where
    /// the point has no patch. The links form a forest
    /// ([`crate::validate_patch_parents`]).
    ///
    /// On disk this is `points3d/patch_parent_point_indexes` (version 23+). It is
    /// `Some` exactly when the patch frame is present: required in a file with
    /// `has_uv_frames`, absent otherwise. A file with the frame older than
    /// [`PATCH_PARENTS_FORMAT_VERSION`] reads with no patch having a parent.
    pub patch_parent_point_indexes: Option<Array1<u32>>,
    /// `(P, R, R, 4)` RGBA patch textures, one `R×R` bitmap per point, stored
    /// like image thumbnails. The alpha channel holds a per-pixel confidence.
    /// `None` when no patch bitmaps.
    pub patch_bitmaps_y_x_rgba: Option<Array4<u8>>,
    /// The optional patch surface: per point, which texels of its patch square
    /// are the surface and their heights along the frame's normal, and per
    /// observation, which of them its photograph shows. `None` for a file
    /// without it, which every version 16 or 17 file is; a consumer then
    /// treats each patch as the default, every texel included at height `0`
    /// and every texel's bit `1`.
    ///
    /// On disk these are `points3d/patch_height_codes_y_x` and
    /// `tracks/patch_visibility_y_x_bits`, flagged by `points3d/metadata.json`'s
    /// `has_patch_surface` (version 18+). They require the patch frame. The
    /// visibility rows are per observation: the writer permutes them with the
    /// other per-observation columns when it sorts the tracks.
    pub patch_surface: Option<crate::PatchSurfaceColumns>,

    // Tracks
    /// `(M,)` image index per observation.
    pub image_indexes: Array1<u32>,
    /// `(M,)` feature index per observation (index into the per-image `.sift`).
    /// `Some` in a `sift_files` file; `None` in an `embedded_patches` file.
    pub feature_indexes: Option<Array1<u32>>,
    /// `(M, 2)` sub-pixel `(u, v)` keypoint per observation, in image pixel
    /// coordinates. Always `Some` in an `embedded_patches` file, where it *is*
    /// the observation coordinate. In a `sift_files` file it is the file's own
    /// statement of where each observation sits, so a consumer that has only
    /// the `.sfmr` still reads it. Read from a file, it is `None` only for a
    /// `sift_files` file older than [`SIFT_FILES_KEYPOINTS_FORMAT_VERSION`]
    /// that was written without it. [`crate::write_sfmr`] refuses a value
    /// without it, whatever its `feature_source`.
    pub keypoints_xy: Option<Array2<f32>>,
    /// Optional `(M,)` per-observation confidence in that observation's
    /// photometric sharpness *relative to its track's consensus*: how well this
    /// observation's image content resolves the detail the rest of the track
    /// agrees on.
    ///
    /// `0` means **no data-derived support** — nothing measured this
    /// observation (the writer had no estimator, or the track was too short or
    /// unscored to measure against). It is not a claim that the observation is
    /// bad. Measured values occupy `1..=255`: `1` is maximally soft relative to
    /// the track consensus, `255` fully sharp. Consumers must treat the value
    /// monotonically (higher = sharper) rather than switching on exact codes.
    /// `None` means no information at all, which is *not* the same as "every
    /// observation is sharp".
    ///
    /// On disk this is `tracks/observation_confidence` (present
    /// only when `tracks/metadata.json`'s `has_observation_confidence` is
    /// `true`). It is defined for both `sift_files` and `embedded_patches`
    /// files and requires no other array to be present — it rates observations,
    /// which always exist. The writer passes it through untouched, so a writer
    /// that supplies it is responsible for keeping it parallel to the
    /// observations.
    pub observation_confidence: Option<Array1<u8>>,
    /// Optional per-observation readings on each observation's own `R×R`
    /// render: its self-similarity ellipse, the angle, tilt and zoom of that
    /// render, and its plain and blur-matched scores against the point's
    /// stored bitmap, with the options they were read with.
    ///
    /// On disk these are eight `tracks/` columns, present or absent together,
    /// flagged by `tracks/metadata.json`'s `has_observation_readings`
    /// (optional). Defined in both feature sources. Like
    /// `observation_confidence`, the writer passes the rows through untouched
    /// and only permutes them with the other per-observation arrays.
    pub observation_readings: Option<crate::ObservationReadingColumns>,
    /// `(M,)` point index per observation.
    pub point_indexes: Array1<u32>,
    /// `(P,)` number of observations per 3D point.
    pub observation_counts: Array1<u32>,
    /// `(P,)` per point, the index of its **reference observation** among the
    /// point's own observations, `0` to `observation_counts[i] - 1`: the
    /// observation the point's patch bitmap is, or is to be, rendered from.
    /// With `patch_bitmaps_y_x_rgba` stored, the bitmap is that observation's
    /// `R×R` render; without it, a later render (`--add-patch-bitmaps`,
    /// `embed-patches`, the viewer's display bitmaps) renders the point from
    /// this observation. [`NO_REFERENCE_OBSERVATION`] (`-1`) where the point
    /// has no reference observation in its track: a stored bitmap is then not
    /// the render of one of the point's observations -- a fused mean, or the
    /// render of an observation that has since been removed from the point --
    /// and a later render runs the reference-view rule for the point. A writer that
    /// drops the bitmaps keeps the column, since it is required with the patch
    /// frame, not with the bitmaps.
    ///
    /// The index counts from the start of the point's run in the tracks, which
    /// are sorted by `(point_indexes, image_indexes)`, so removing other points
    /// leaves it unchanged. A writer that removes or reorders a point's
    /// observations moves the index with the reference observation, and writes
    /// `-1` where it removes that observation.
    ///
    /// On disk this is `tracks/reference_observations`. It is `Some` exactly
    /// when the patch frame is present: required in a file with
    /// `has_uv_frames`, absent otherwise.
    pub reference_observations: Option<Array1<i32>>,

    // Depth statistics
    pub depth_statistics: DepthStatistics,
    /// `(N, 128)` depth histogram counts per image.
    pub observed_depth_histogram_counts: Array2<u32>,

    // Annotations (optional)
    /// The geometric annotations stored in the optional `annotations/`
    /// section, one field per kind; every kind `None` (the default) when the
    /// file carries no annotations.
    pub annotations: crate::AnnotationsData,

    // Colour model
    /// The colour model stored in the `colour_model/` section. Always `Some`
    /// in a value [`crate::read_sfmr`] returns: a file older than
    /// [`COLOUR_MODEL_FORMAT_VERSION`] reads as the identity model with no
    /// image calibrated. `None` in a value built in memory means that same
    /// identity model, for the value's image and camera counts, and a write
    /// stores it and sets this field to it. An identity model of other
    /// counts ([`crate::ColourModelColumns::is_identity`]) means it too, so a
    /// value whose images or cameras were replaced after it was read still
    /// writes; a model with a fitted value and other counts is refused.
    pub colour_model: Option<crate::ColourModelColumns>,
    /// The points' view-direction terms, the two per-point entries of the
    /// `colour_model/` section. Always `Some` in a value
    /// [`crate::read_sfmr`] returns: a file older than
    /// [`VIEW_DIRECTION_TERM_FORMAT_VERSION`] reads with no point fitted.
    /// `None` in a value built in memory means no point fitted, for the
    /// value's points, and so do columns of another point count that hold no
    /// term ([`crate::ViewDirectionTermColumns::is_not_fitted`]); a write
    /// stores that and sets this field to it. Columns that hold a term and
    /// are of another count are refused.
    pub view_direction_terms: Option<crate::ViewDirectionTermColumns>,
}
