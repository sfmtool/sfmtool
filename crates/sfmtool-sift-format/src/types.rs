// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Data types for the `.sift` file format.

use ndarray::{Array2, Array3};
use serde::{Deserialize, Serialize};
use sfmtool_archive_io::version_no_longer_read_message;
use thiserror::Error;

/// Edge length, in pixels, of the square RGB thumbnail every `.sift` carries.
///
/// The format pins this: it is written into the archive entry's *name*
/// (`thumbnail_y_x_rgb.<size>.<size>.3.uint8.zst`), so a reader locates the entry by
/// a string that embeds the size. Changing it changes the on-disk format and
/// makes existing files unreadable — this constant exists so that the several
/// places which must agree cannot drift apart, not because the value is
/// adjustable.
///
/// `.sfmr` carries the same thumbnails, copied out of the `.sift` files, and so
/// declares the same edge as `sfmtool_sfmr_format::THUMBNAIL_SIZE`. The two crates are
/// independent — neither depends on the other — so the agreement is enforced by
/// a compile-time assertion in `sfmtool-core`, the first crate that sees both.
pub const THUMBNAIL_SIZE: usize = 128;

/// Length of one SIFT descriptor, in bytes, which is the width of every
/// descriptor row a `.sift` file holds.
///
/// The format pins this the way it pins [`THUMBNAIL_SIZE`]: the width is
/// written into the archive entry's *name*
/// (`features/descriptors.<count>.<dim>.uint8.zst`), so a reader locates the
/// entry by a string that embeds it. A reader therefore never has to be told
/// how wide a descriptor is, and a consumer laying several images' descriptors
/// out end to end can size the buffer before it opens a file.
pub const DESCRIPTOR_DIM: usize = 128;

/// Archive entry name for the thumbnail.
///
/// The extent is part of the name, so [`read`](crate::read),
/// [`write`](crate::write) and [`verify`](crate::verify) must all spell it the
/// same way or a lookup fails and a content hash goes wrong. (This crate has no
/// `entries` module of the kind `sfmtool-sfmr-format` and `sfmtool-matches-format` carry; the
/// four below are the names whose text depends on a value declared elsewhere.)
pub(crate) fn thumbnail_entry_name() -> String {
    format!("thumbnail_y_x_rgb.{THUMBNAIL_SIZE}.{THUMBNAIL_SIZE}.3.uint8.zst")
}

/// Archive entry name for the keypoint centres of a `count`-feature file.
pub(crate) fn positions_entry_name(count: usize) -> String {
    format!("features/positions_xy.{count}.2.float32.zst")
}

/// Archive entry name for the affine shapes of a `count`-feature file.
pub(crate) fn affine_shapes_entry_name(count: usize) -> String {
    format!("features/affine_shapes.{count}.2.2.float32.zst")
}

/// Archive entry name for the descriptors of a `count`-feature file.
pub(crate) fn descriptors_entry_name(count: usize) -> String {
    format!("features/descriptors.{count}.{DESCRIPTOR_DIM}.uint8.zst")
}

/// Errors that can occur when reading or writing `.sift` files.
#[derive(Error, Debug)]
pub enum SiftError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{operation} '{path}': {source}")]
    IoPath {
        operation: &'static str,
        path: std::path::PathBuf,
        source: std::io::Error,
    },

    /// What is wrong with the file at `path`, as `source` says. The readers
    /// and [`crate::verify_sift`] return a [`Self::Zip`], [`Self::Json`],
    /// [`Self::InvalidFormat`], [`Self::ShapeMismatch`] or
    /// [`Self::InvalidMetadata`] error inside this one, since none of those
    /// names the file.
    #[error("Failed to read '{path}': {source}")]
    InFile {
        /// The file.
        path: std::path::PathBuf,
        /// The error, never itself an `InFile`.
        source: Box<SiftError>,
    },

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format: {0}")]
    InvalidFormat(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    /// Metadata the format does not allow, handed to a writer or read from a
    /// file, such as `feature_options` that is not a JSON object or that
    /// carries no `image_to_gray`.
    #[error("Invalid metadata: {0}")]
    InvalidMetadata(String),

    /// The file is not the one a reconstruction was built from: its content
    /// hash is another. No reader of this crate returns this, since none knows
    /// what a reconstruction records; a caller that does makes it.
    #[error(
        "its content hash differs from the one the reconstruction records, so the feature \
         indexes of the reconstruction do not refer to this file"
    )]
    OtherExtraction,

    /// A file of a version some release wrote and this build no longer reads,
    /// below [`SIFT_OLDEST_READ_VERSION`]. The message names the last release
    /// that reads it, [`SIFT_LAST_RELEASE_READING_OLDER_VERSIONS`], so the
    /// user can upgrade the workspace with that release.
    #[error(
        "{}",
        version_no_longer_read_message(
            path,
            ".sift",
            *version,
            SIFT_OLDEST_READ_VERSION,
            SIFT_LAST_RELEASE_READING_OLDER_VERSIONS
        )
    )]
    VersionNoLongerRead {
        /// The file.
        path: std::path::PathBuf,
        /// Its `metadata.version`.
        version: u32,
    },

    /// The caller asked a read, write or verify to stop through its
    /// `Progress`, and it did. A cancelled write leaves no file behind and the
    /// previous file, if any, as it was.
    ///
    /// Carried as a variant with a `From` so that `progress.check_cancel()?`
    /// propagates out of a call by the same mechanism as every other failure.
    #[error("{0}")]
    Cancelled(#[from] sfmtool_progress::Cancelled),
}

sfmtool_archive_io::impl_from_archive_io_error!(SiftError);

impl SiftError {
    /// Whether this is [`Self::OtherExtraction`], as it is or in the
    /// [`Self::InFile`] that names the file.
    pub fn is_other_extraction(&self) -> bool {
        match self {
            Self::OtherExtraction => true,
            Self::InFile { source, .. } => source.is_other_extraction(),
            _ => false,
        }
    }

    /// This error of reading the file at `path`, naming the file: an I/O error
    /// as [`Self::IoPath`] and any other as [`Self::InFile`]. An error that
    /// names its file already, and a cancel, are returned as they are.
    ///
    /// The readers of a path return their errors through this, so a caller
    /// prints such an error without adding the path. A caller that finds a
    /// problem of its own in a file it read passes it through this too.
    pub fn in_file(self, path: &std::path::Path) -> Self {
        match self {
            Self::IoPath { .. }
            | Self::InFile { .. }
            | Self::VersionNoLongerRead { .. }
            | Self::Cancelled(_) => self,
            Self::Io(source) => Self::IoPath {
                operation: "Failed to read file",
                path: path.to_path_buf(),
                source,
            },
            Self::Zip(_)
            | Self::Json(_)
            | Self::InvalidFormat(_)
            | Self::ShapeMismatch(_)
            | Self::InvalidMetadata(_)
            | Self::OtherExtraction => Self::InFile {
                path: path.to_path_buf(),
                source: Box::new(self),
            },
        }
    }
}

/// Feature tool metadata from `feature_tool_metadata.json.zst`.
///
/// Deserializing ignores a key the format does not define, as the format asks
/// a reader to; [`FeatureToolMetadata::from_json_for_write`] is the strict
/// parse for a writer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureToolMetadata {
    /// Tool name, e.g. "colmap" or "opencv".
    pub feature_tool: String,
    /// Feature type, e.g. "sift".
    pub feature_type: String,
    /// Tool-specific options, a JSON object. [`crate::write_sift`] refuses
    /// any other JSON value.
    pub feature_options: serde_json::Value,
}

/// Newest `.sift` format version this build understands, and the version a
/// conforming writer writes. A reader accepts every version from
/// [`SIFT_OLDEST_READ_VERSION`] to this one.
pub const SIFT_FORMAT_VERSION: u32 = 2;

/// The oldest `.sift` format version a reader accepts. A file of an older
/// version that a release wrote is refused with
/// [`SiftError::VersionNoLongerRead`].
pub const SIFT_OLDEST_READ_VERSION: u32 = 2;

/// The last sfmtool release whose readers accept the `.sift` versions below
/// [`SIFT_OLDEST_READ_VERSION`], which a refusal of such a file names.
pub const SIFT_LAST_RELEASE_READING_OLDER_VERSIONS: &str = "0.4.1";

/// The most bits `feature_options.image_to_gray.quantize_bits` may round to.
pub const MAX_QUANTIZE_BITS: u64 = 16;

/// The zstd level `.sift` files are written at unless a caller asks for
/// another: the level `sfm sift` writes at and the Python bindings default to.
pub const SIFT_ZSTD_LEVEL: i32 = 5;

/// Image and feature metadata from `metadata.json.zst`.
///
/// Like [`FeatureToolMetadata`], deserializing ignores a key the format does
/// not define, and [`SiftMetadata::from_json_for_write`] is the strict parse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiftMetadata {
    /// Format version number.
    pub version: u32,
    /// Image filename without directory.
    pub image_name: String,
    /// XXH128 hex digest of the image file bytes.
    pub image_file_xxh128: String,
    /// Size of the image file in bytes.
    pub image_file_size: u64,
    /// Image width in pixels.
    pub image_width: u32,
    /// Image height in pixels.
    pub image_height: u32,
    /// Number of SIFT features.
    pub feature_count: u32,
    /// The variance of the Laplacian of the image's reading image, in grey
    /// units squared.
    pub sharpness: f64,
    /// `[Exx, Eyy, Exy]`, the means of `Gx²`, `Gy²` and `Gx·Gy` over the
    /// reading image's interior.
    pub gradient_structure_tensor_xx_yy_xy: [f64; 3],
}

impl FeatureToolMetadata {
    /// Parse the metadata a writer was handed, refusing what a reader would
    /// let pass: a key the format does not define, as well as a missing or
    /// mistyped one ([`SiftError::InvalidMetadata`]). A reader ignores extra
    /// keys so that a later version can add some; a writer of this version
    /// has no such key to write, so one is a caller's mistake.
    pub fn from_json_for_write(value: serde_json::Value) -> Result<Self, SiftError> {
        from_json_for_write("feature_tool_metadata", value)
    }
}

impl SiftMetadata {
    /// The strict parse for a writer, as
    /// [`FeatureToolMetadata::from_json_for_write`] is.
    pub fn from_json_for_write(value: serde_json::Value) -> Result<Self, SiftError> {
        from_json_for_write("metadata", value)
    }
}

/// Parse `value` as a `T`, then refuse any key of it that `T` does not
/// serialize back, which is a key `T` does not define. `entry` names the
/// metadata in the error.
fn from_json_for_write<T: Serialize + serde::de::DeserializeOwned>(
    entry: &str,
    value: serde_json::Value,
) -> Result<T, SiftError> {
    let invalid = |message: String| SiftError::InvalidMetadata(format!("{entry}: {message}"));
    let given: Vec<String> = match value.as_object() {
        Some(object) => object.keys().cloned().collect(),
        None => return Err(invalid(format!("must be a JSON object, got {value}"))),
    };
    let parsed: T = serde_json::from_value(value).map_err(|e| invalid(e.to_string()))?;
    let defined = serde_json::to_value(&parsed)?;
    let defined = defined
        .as_object()
        .expect("a metadata struct serializes to a JSON object");
    let unknown: Vec<String> = given
        .iter()
        .filter(|key| !defined.contains_key(*key))
        .map(|key| format!("`{key}`"))
        .collect();
    if !unknown.is_empty() {
        let defined: Vec<&str> = defined.keys().map(String::as_str).collect();
        return Err(invalid(format!(
            "unknown field {}, the format defines {}",
            unknown.join(", "),
            defined.join(", ")
        )));
    }
    Ok(parsed)
}

/// Content integrity hashes from `content_hash.json.zst`.
///
/// All hash values are plain 32-character lowercase hex strings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SiftContentHash {
    /// XXH128 hex digest of the uncompressed `metadata.json`.
    pub metadata_xxh128: String,
    /// XXH128 hex digest of the uncompressed `feature_tool_metadata.json`.
    pub feature_tool_xxh128: String,
    /// XXH128 hex digest of concatenated hash digests (see spec).
    pub content_xxh128: String,
}

/// Columnar SIFT feature data, mirroring the `.sift` file layout.
///
/// Each array field corresponds to a binary file in the archive.
pub struct SiftData {
    pub feature_tool_metadata: FeatureToolMetadata,
    pub metadata: SiftMetadata,
    pub content_hash: SiftContentHash,

    /// Feature positions as (x, y) pairs in COLMAP convention.
    /// Shape: `(feature_count, 2)`, dtype: `f32`.
    /// Pixel center of upper-left pixel is `(0.5, 0.5)`.
    pub positions_xy: Array2<f32>,

    /// Affine shape matrices `[[a11, a12], [a21, a22]]`.
    /// Shape: `(feature_count, 2, 2)`, dtype: `f32`.
    pub affine_shapes: Array3<f32>,

    /// 128-dimensional SIFT descriptors.
    /// Shape: `(feature_count, 128)`, dtype: `u8`.
    pub descriptors: Array2<u8>,

    /// Square RGB thumbnail of the source image, [`THUMBNAIL_SIZE`] on a side.
    /// Shape: `(THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)`, dtype: `u8`.
    pub thumbnail_y_x_rgb: Array3<u8>,
}

/// Every feature of one `.sift` file, laid out flat, and the hashes that say
/// which archive they came out of.
///
/// The three columns are one entry per feature in feature order and are all the
/// same length, which the entry-size checks of the read guarantee. Descriptors
/// are row-major, [`DESCRIPTOR_DIM`] bytes to the feature, so a consumer
/// concatenating several images' descriptors copies a slice rather than a row
/// at a time.
pub struct SiftFeatures {
    /// The file's own content hashes, for a consumer recording which archive it
    /// read.
    pub content_hash: SiftContentHash,

    /// Feature positions as (x, y) pairs in COLMAP convention. Pixel center of
    /// the upper-left pixel is `(0.5, 0.5)`.
    pub positions_xy: Vec<[f32; 2]>,

    /// Affine shape matrices `[[a11, a12], [a21, a22]]`, one per feature.
    pub affine_shapes: Vec<[[f32; 2]; 2]>,

    /// Descriptors, `positions_xy.len() * DESCRIPTOR_DIM` bytes.
    pub descriptors: Vec<u8>,
}
