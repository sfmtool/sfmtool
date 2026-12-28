// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Data types for the `.camrig` file format.

use std::collections::BTreeMap;

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use sfmtool_archive_io::{
    check_read_version, unsupported_version_message, version_no_longer_read_message,
};
use thiserror::Error;

use crate::pattern::{count_frame_fields, validate_pattern};

/// Errors that can occur when reading or writing `.camrig` files.
#[derive(Error, Debug)]
pub enum CamRigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: std::path::PathBuf,
        source: std::io::Error,
    },

    /// What is wrong with the file at `path`, as `source` says. The readers
    /// and [`crate::verify_camrig`] return an error whose own message does not
    /// name the file inside this one.
    #[error("Failed to read '{path}': {source}")]
    InFile {
        /// The file.
        path: std::path::PathBuf,
        /// The error, never itself an `InFile`.
        source: Box<CamRigError>,
    },

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format: {0}")]
    InvalidFormat(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    /// A file of a version this build no longer reads, below
    /// [`CAMRIG_OLDEST_READ_VERSION`]. The message names the last release
    /// that reads it, [`CAMRIG_LAST_RELEASE_READING_OLDER_VERSIONS`], so the
    /// user can upgrade the workspace with that release.
    #[error(
        "{}",
        version_no_longer_read_message(
            path,
            ".camrig",
            *version,
            CAMRIG_OLDEST_READ_VERSION,
            CAMRIG_LAST_RELEASE_READING_OLDER_VERSIONS
        )
    )]
    VersionNoLongerRead {
        /// The file.
        path: std::path::PathBuf,
        /// Its `metadata.version`.
        version: u32,
    },
}

sfmtool_archive_io::impl_from_archive_io_error!(CamRigError);
sfmtool_archive_io::impl_archive_file_error!(CamRigError, kept: VersionNoLongerRead);

/// Current `.camrig` format version. [`crate::write_camrig`] always writes
/// this version; [`crate::read_camrig`] accepts every version from
/// [`CAMRIG_OLDEST_READ_VERSION`] to this one. See
/// `specs/formats/camrig-file-format.md` § "Format versions".
pub const CAMRIG_FORMAT_VERSION: u32 = 3;

/// First `.camrig` format version whose `SIMPLE_FISHEYE` and `EQUIRECTANGULAR`
/// camera models are COLMAP's models of those names. A file of an older
/// version names the first `EQUIDISTANT_FISHEYE` and gives the second four
/// parameters where it has none now. [`crate::read_camrig`] converts both, and
/// refuses an older panorama that is not a full one.
pub const COLMAP_CAMERA_MODELS_FORMAT_VERSION: u32 = 3;

/// The oldest `.camrig` format version a reader accepts. A file of an older
/// version is refused with [`CamRigError::VersionNoLongerRead`].
pub const CAMRIG_OLDEST_READ_VERSION: u32 = 2;

/// The last sfmtool release whose readers accept the `.camrig` versions below
/// [`CAMRIG_OLDEST_READ_VERSION`], which a refusal of such a file names.
pub const CAMRIG_LAST_RELEASE_READING_OLDER_VERSIONS: &str = "0.4.1";

/// A camera in the shared camera pool (`cameras/metadata.json.zst`).
///
/// Structurally identical to `sfmtool_sfmr_format::SfmrCamera`: a camera model
/// name, image dimensions, and a name→value parameter map whose keys depend on
/// `model`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CamRigCamera {
    /// Camera model name: a COLMAP model such as `"PINHOLE"`,
    /// `"OPENCV_FISHEYE"`, `"SIMPLE_FISHEYE"` or `"EQUIRECTANGULAR"`, or one of
    /// sfmtool's own models such as `"SFMTOOL_FISHEYE"`. Any other name is
    /// refused, `EQUIDISTANT_FISHEYE`, which a version 2 file has for
    /// `"SIMPLE_FISHEYE"`, included.
    pub model: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Named model parameters: exactly those of `model`, each with a value the
    /// model can use ([`sfmtool_archive_io::check_camera_parameters`]).
    pub parameters: BTreeMap<String, f64>,
}

/// Top-level rig metadata from `metadata.json.zst`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CamRigMetadata {
    /// Format version. The current version is [`CAMRIG_FORMAT_VERSION`].
    pub version: u32,
    /// Human-readable rig name. May be empty.
    pub name: String,
    /// Number of sensors in the rig (`>= 1`).
    pub sensor_count: u32,
    /// Number of distinct cameras in the pool (`>= 1`).
    pub camera_count: u32,
    /// Hint describing how the rig was generated, e.g. `"generic"`,
    /// `"spherical_tiles"`, `"cubemap"`, `"fisheye_360"`, `"stereo_pair"`.
    pub rig_type: String,
    /// `rig_type`-specific attributes. The sensor and camera tables describe
    /// the rig without them; a `spherical_tiles` rig carries the keys
    /// [`SphericalTilesAttributes`] reads.
    pub rig_attributes: serde_json::Value,
}

impl CamRigMetadata {
    /// Check the rules of the format spec (*Data ordering and constraints*)
    /// that concern `metadata.json` alone: a version this build reads, at
    /// least one sensor and one camera, a `rig_attributes` that is a JSON
    /// object, and the `rig_attributes` keys a `spherical_tiles` rig carries.
    ///
    /// [`crate::read_camrig_metadata`] applies it, and
    /// [`CamRigData::validate`] applies it with the rules that need the
    /// tables.
    pub fn validate(&self) -> Result<(), CamRigError> {
        let version = u64::from(self.version);
        // A value in memory has no file to name, so a version no longer read is
        // refused with the message of an unsupported one.
        check_read_version::<CAMRIG_OLDEST_READ_VERSION, CAMRIG_FORMAT_VERSION>(version).map_err(
            |_| {
                CamRigError::InvalidFormat(unsupported_version_message(
                    ".camrig",
                    version,
                    CAMRIG_OLDEST_READ_VERSION,
                    CAMRIG_FORMAT_VERSION,
                ))
            },
        )?;
        if self.sensor_count == 0 {
            return Err(CamRigError::InvalidFormat(
                "rig must have at least one sensor".into(),
            ));
        }
        if self.camera_count == 0 {
            return Err(CamRigError::InvalidFormat(
                "rig must have at least one camera".into(),
            ));
        }
        let kind = match &self.rig_attributes {
            serde_json::Value::Object(_) => None,
            serde_json::Value::Null => Some("null"),
            serde_json::Value::Bool(_) => Some("a boolean"),
            serde_json::Value::Number(_) => Some("a number"),
            serde_json::Value::String(_) => Some("a string"),
            serde_json::Value::Array(_) => Some("an array"),
        };
        if let Some(kind) = kind {
            return Err(CamRigError::InvalidFormat(format!(
                "rig_attributes is {kind}, not a JSON object"
            )));
        }
        if self.rig_type == SPHERICAL_TILES_RIG_TYPE {
            SphericalTilesAttributes::from_rig_attributes(&self.rig_attributes)?;
        }
        Ok(())
    }
}

/// The `rig_type` of a spherical tile rig, whose `rig_attributes` carry the
/// keys [`SphericalTilesAttributes`] reads.
pub const SPHERICAL_TILES_RIG_TYPE: &str = "spherical_tiles";

/// The four `rig_attributes` keys a `spherical_tiles` rig carries
/// (`specs/formats/camrig-file-format.md` § "`spherical_tiles` rigs").
///
/// Every number is finite, since a JSON number cannot be anything else.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalTilesAttributes {
    /// The rig's optical centre in the world frame the rig is used in.
    pub centre: [f64; 3],
    /// The largest angle, in radians, from a tile's look direction to the
    /// nearest other tile's.
    pub measured_max_nn_angle: f64,
    /// The largest angle, in radians, from any direction on the sphere to the
    /// nearest tile look direction.
    pub measured_max_coverage_angle: f64,
    /// The number of tile columns in the atlas, at least 1.
    pub atlas_cols: u32,
}

impl SphericalTilesAttributes {
    /// Read the four keys from a `spherical_tiles` rig's `rig_attributes`,
    /// refusing a missing key or one of the wrong type with an
    /// [`CamRigError::InvalidFormat`] that names it. Other keys are ignored.
    ///
    /// # Example
    ///
    /// ```
    /// use sfmtool_camrig_format::SphericalTilesAttributes;
    /// let attrs = serde_json::json!({
    ///     "centre": [0.0, 0.0, 0.0],
    ///     "measured_max_nn_angle": 0.2,
    ///     "measured_max_coverage_angle": 0.15,
    ///     "atlas_cols": 9,
    /// });
    /// let parsed = SphericalTilesAttributes::from_rig_attributes(&attrs)?;
    /// assert_eq!(parsed.atlas_cols, 9);
    /// # Ok::<(), sfmtool_camrig_format::CamRigError>(())
    /// ```
    pub fn from_rig_attributes(attrs: &serde_json::Value) -> Result<Self, CamRigError> {
        let bad = |key: &str, what: &str| {
            CamRigError::InvalidFormat(format!("spherical_tiles rig_attributes key {key:?} {what}"))
        };
        let number = |key: &str| {
            attrs
                .get(key)
                .ok_or_else(|| bad(key, "is missing"))?
                .as_f64()
                .ok_or_else(|| bad(key, "is not a number"))
        };

        let centre_values = attrs
            .get("centre")
            .ok_or_else(|| bad("centre", "is missing"))?
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| bad("centre", "is not an array of 3 numbers"))?;
        let mut centre = [0.0; 3];
        for (out, value) in centre.iter_mut().zip(centre_values) {
            *out = value
                .as_f64()
                .ok_or_else(|| bad("centre", "is not an array of 3 numbers"))?;
        }

        let measured_max_nn_angle = number("measured_max_nn_angle")?;
        let measured_max_coverage_angle = number("measured_max_coverage_angle")?;
        let atlas_cols = attrs
            .get("atlas_cols")
            .ok_or_else(|| bad("atlas_cols", "is missing"))?
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v >= 1)
            .ok_or_else(|| bad("atlas_cols", "is not an integer from 1 to 2^32 - 1"))?;

        Ok(Self {
            centre,
            measured_max_nn_angle,
            measured_max_coverage_angle,
            atlas_cols,
        })
    }
}

/// Content integrity hashes from `content_hash.json.zst`.
///
/// All hash values are 32-character lowercase hex strings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CamRigContentHash {
    /// XXH128 hex digest of the uncompressed `metadata.json`.
    pub metadata_xxh128: String,
    /// XXH128 hex digest of concatenated member digests (see spec).
    pub content_xxh128: String,
}

/// Columnar camera-rig data, mirroring the `.camrig` file layout.
///
/// `S` denotes `metadata.sensor_count`.
#[derive(Debug, Clone)]
pub struct CamRigData {
    pub metadata: CamRigMetadata,
    pub content_hash: CamRigContentHash,

    /// Shared camera pool. Length `metadata.camera_count`.
    pub cameras: Vec<CamRigCamera>,

    /// Per-sensor image file pattern (see the format spec). Either empty
    /// (geometry-only rig, not backed by workspace images) or length `S`.
    pub sensor_image_patterns: Vec<String>,

    /// Camera pool index per sensor. Length `S`; each value `< camera_count`.
    pub camera_indexes: Vec<u32>,

    /// `sensor_from_rig` rotation per sensor as WXYZ unit quaternions.
    /// Shape `(S, 4)`.
    pub quaternions_wxyz: Array2<f64>,

    /// `sensor_from_rig` translation per sensor as XYZ vectors.
    /// Shape `(S, 3)`.
    pub translations_xyz: Array2<f64>,
}

impl CamRigData {
    /// Number of sensors in the rig.
    pub fn sensor_count(&self) -> usize {
        self.camera_indexes.len()
    }

    /// Whether the rig is geometry-only (no per-sensor image file patterns).
    pub fn is_anonymous(&self) -> bool {
        self.sensor_image_patterns.is_empty()
    }

    /// Check the structural constraints from the format spec
    /// (*Data ordering and constraints*).
    ///
    /// Run on both write and read: a file whose content hashes are valid but
    /// whose tables are inconsistent — an out-of-range camera index, a
    /// non-unit quaternion, a translation that is not finite, a count that
    /// disagrees with a table length —
    /// must be rejected before a downstream consumer can panic on it. The
    /// metadata's own rules come first, through [`CamRigMetadata::validate`].
    pub fn validate(&self) -> Result<(), CamRigError> {
        let m = &self.metadata;
        let s = self.camera_indexes.len();

        m.validate()?;
        if m.sensor_count as usize != s {
            return Err(CamRigError::ShapeMismatch(format!(
                "metadata.sensor_count {} != camera_indexes length {s}",
                m.sensor_count
            )));
        }
        if m.camera_count as usize != self.cameras.len() {
            return Err(CamRigError::ShapeMismatch(format!(
                "metadata.camera_count {} != cameras length {}",
                m.camera_count,
                self.cameras.len()
            )));
        }
        if self.quaternions_wxyz.shape() != [s, 4] {
            return Err(CamRigError::ShapeMismatch(format!(
                "quaternions_wxyz shape {:?} != [{s}, 4]",
                self.quaternions_wxyz.shape()
            )));
        }
        if self.translations_xyz.shape() != [s, 3] {
            return Err(CamRigError::ShapeMismatch(format!(
                "translations_xyz shape {:?} != [{s}, 3]",
                self.translations_xyz.shape()
            )));
        }
        if !self.sensor_image_patterns.is_empty() && self.sensor_image_patterns.len() != s {
            return Err(CamRigError::ShapeMismatch(format!(
                "sensor_image_patterns length {} is neither 0 (geometry-only) \
                 nor sensor_count {s}",
                self.sensor_image_patterns.len()
            )));
        }
        // Each image pattern must be a structurally valid pattern (see
        // `validate_pattern`), and a multi-sensor rig additionally requires a
        // frame field in every pattern. A frame-field-less pattern groups
        // frames positionally, which is well-defined only for a single-sensor
        // rig: with more sensors, frames are paired across sensors by frame
        // index. See the format spec, *How `.camrig` files fit into
        // workspaces*. Geometry-only rigs (empty patterns) are exempt.
        for (i, pattern) in self.sensor_image_patterns.iter().enumerate() {
            validate_pattern(pattern)
                .map_err(|msg| CamRigError::InvalidFormat(format!("sensor {i} {msg}")))?;
            if s > 1 && count_frame_fields(pattern) == 0 {
                return Err(CamRigError::InvalidFormat(format!(
                    "sensor {i} image pattern '{pattern}' has no frame field \
                     (%d / %0Nd); a rig with more than one sensor requires a \
                     frame field in every image pattern"
                )));
            }
        }
        for (i, &ci) in self.camera_indexes.iter().enumerate() {
            if ci as usize >= self.cameras.len() {
                return Err(CamRigError::InvalidFormat(format!(
                    "sensor {i} references camera {ci}, out of range [0, {})",
                    self.cameras.len()
                )));
            }
        }
        sfmtool_archive_io::validate_stored_cameras(
            self.cameras
                .iter()
                .map(|c| (c.model.as_str(), c.width, c.height, &c.parameters)),
        )
        .map_err(CamRigError::InvalidFormat)?;
        // Camera dimensions must be positive: a zero width or height is a
        // degenerate camera that yields a zero-aspect-ratio division in
        // consumers that scale intrinsics to an actual image size.
        for (i, camera) in self.cameras.iter().enumerate() {
            if camera.width == 0 || camera.height == 0 {
                return Err(CamRigError::InvalidFormat(format!(
                    "camera {i} has a non-positive dimension {}x{}; width and \
                     height must both be greater than zero",
                    camera.width, camera.height
                )));
            }
        }
        let sensor = |i: usize| format!("sensor {i}");
        sfmtool_archive_io::validate_sensor_quaternions(self.quaternions_wxyz.view(), sensor)
            .map_err(CamRigError::InvalidFormat)?;
        sfmtool_archive_io::validate_sensor_translations(self.translations_xyz.view(), sensor)
            .map_err(CamRigError::InvalidFormat)?;

        Ok(())
    }
}
