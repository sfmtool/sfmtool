// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sift` file reading.

use std::io::{Read, Seek};
use std::path::Path;

use ndarray::{Array2, Array3};
use zip::ZipArchive;

use sfmtool_archive_io::{
    check_read_version, read_binary_array, read_json_entry, unsupported_version_message,
    VersionRefusal,
};
use sfmtool_progress::Progress;

use crate::types::*;

/// The entries a whole-file read, write or verify has finished, counted in
/// its `Progress` as `entry` against the number it handles, with a check for
/// cancellation before each.
///
/// The check falls between entries, so a call stops at most one entry after it
/// is asked to; the descriptors are most of a file's bytes, and the longest
/// wait.
pub(crate) struct EntryCount<'p, 'a> {
    progress: &'p Progress<'a>,
    done: u64,
    total: u64,
}

impl<'p, 'a> EntryCount<'p, 'a> {
    pub(crate) fn new(progress: &'p Progress<'a>, total: u64) -> Self {
        Self {
            progress,
            done: 0,
            total,
        }
    }

    /// Check for cancellation, then run `handle`, which reads or writes
    /// `entries` entries, and count them.
    pub(crate) fn step<T>(
        &mut self,
        entries: u64,
        handle: impl FnOnce() -> Result<T, SiftError>,
    ) -> Result<T, SiftError> {
        self.progress.check_cancel()?;
        let value = handle()?;
        self.done += entries;
        self.progress.count(self.done, Some(self.total), "entry");
        Ok(value)
    }
}

/// Open the archive at `path` and run `read` on it. An error of either names
/// the file ([`SiftError::in_file`]).
pub(crate) fn with_archive<T>(
    path: &Path,
    read: impl FnOnce(&mut ZipArchive<std::fs::File>) -> Result<T, SiftError>,
) -> Result<T, SiftError> {
    let file = std::fs::File::open(path).map_err(|e| SiftError::IoPath {
        operation: "Failed to open file",
        path: path.to_path_buf(),
        source: e,
    })?;
    ZipArchive::new(file)
        .map_err(SiftError::from)
        .and_then(|mut archive| read(&mut archive))
        .map_err(|e| e.in_file(path))
}

/// Refuse a `metadata.version` this build does not read: one below
/// [`SIFT_OLDEST_READ_VERSION`] that a release wrote, with
/// [`SiftError::VersionNoLongerRead`], which names `path` and the last
/// release that reads it; and one of 0, which no writer has ever produced, or
/// newer than [`SIFT_FORMAT_VERSION`], whose layout is unknown so reading it
/// with current-version assumptions would misparse silently.
fn check_version(version: u64, path: &Path) -> Result<(), SiftError> {
    check_read_version::<SIFT_OLDEST_READ_VERSION, SIFT_FORMAT_VERSION>(version).map_err(
        |refusal| match refusal {
            VersionRefusal::NoLongerRead { version } => SiftError::VersionNoLongerRead {
                path: path.to_path_buf(),
                version,
            },
            VersionRefusal::Unsupported => SiftError::InvalidFormat(unsupported_version_message(
                ".sift",
                version,
                SIFT_OLDEST_READ_VERSION,
                SIFT_FORMAT_VERSION,
            )),
        },
    )
}

/// Parse `metadata.json` from its JSON value, checking its version with
/// [`check_version`] first, so that a file of a version this build does not
/// read is refused for its version rather than for a key that version lacks.
pub(crate) fn parse_metadata(
    value: serde_json::Value,
    path: &Path,
) -> Result<SiftMetadata, SiftError> {
    if let Some(version) = value.get("version").and_then(serde_json::Value::as_u64) {
        check_version(version, path)?;
    }
    Ok(serde_json::from_value(value)?)
}

/// Read and parse the `metadata.json` and `feature_tool_metadata.json`
/// entries of the archive at `path`, and check them.
///
/// `metadata.json` is parsed first ([`parse_metadata`]), so a file of a
/// version this build does not read is refused for its version. The two are
/// then checked with the rules [`crate::validate_sift_data`] applies to them
/// (`feature_options.image_to_gray` present and valid, the readings finite and
/// not negative where they must not be), so every reader refuses a file that
/// breaks them with [`SiftError::InvalidMetadata`], in the
/// [`SiftError::InFile`] that names the file.
fn read_checked_metadata<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    path: &Path,
) -> Result<(FeatureToolMetadata, SiftMetadata), SiftError> {
    let value: serde_json::Value = read_json_entry(archive, "metadata.json.zst")?;
    let metadata = parse_metadata(value, path)?;
    let feature_tool_metadata: FeatureToolMetadata =
        read_json_entry(archive, "feature_tool_metadata.json.zst")?;
    crate::write::check_content(&feature_tool_metadata, &metadata)?;
    Ok((feature_tool_metadata, metadata))
}

/// [`read_checked_metadata`]'s `metadata.json`, for a reader that returns no
/// feature-tool metadata.
fn read_metadata<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    path: &Path,
) -> Result<SiftMetadata, SiftError> {
    Ok(read_checked_metadata(archive, path)?.1)
}

/// Read a complete `.sift` file into columnar data.
///
/// Counts the archive's seven entries in `progress` as it reads them, and
/// stops between two of them with [`SiftError::Cancelled`] when `progress` is
/// cancelled.
///
/// ```no_run
/// use sfmtool_progress::Progress;
///
/// let data = sfmtool_sift_format::read_sift("image.jpg.sift".as_ref(), &Progress::none())?;
/// println!("{} features", data.metadata.feature_count);
/// # Ok::<(), sfmtool_sift_format::SiftError>(())
/// ```
pub fn read_sift(path: &Path, progress: &Progress<'_>) -> Result<SiftData, SiftError> {
    with_archive(path, |archive| {
        read_sift_from_archive(archive, path, None, progress)
    })
}

/// Read the first `count` features from a `.sift` file.
///
/// If `count` exceeds `feature_count`, returns all features. Each feature
/// entry is decompressed whole before its first `count` rows are kept, so this
/// costs about what [`read_sift`] does, and reports to `progress` and stops
/// when it is cancelled as [`read_sift`] does.
pub fn read_sift_partial(
    path: &Path,
    count: usize,
    progress: &Progress<'_>,
) -> Result<SiftData, SiftError> {
    with_archive(path, |archive| {
        read_sift_from_archive(archive, path, Some(count), progress)
    })
}

/// Read every feature of a `.sift` file, and nothing else.
///
/// The three feature columns and the content hashes that identify the archive
/// they came out of, with the thumbnail left compressed. That is what a consumer indexing a capture's descriptors reads:
/// over a few thousand images the thumbnails alone are hundreds of megabytes to
/// decompress and discard, and the columns come back flat, so the descriptors
/// are one slice to copy out.
///
/// Counts the six entries it reads in `progress`, and stops between two of
/// them with [`SiftError::Cancelled`] when `progress` is cancelled.
pub fn read_sift_features(path: &Path, progress: &Progress<'_>) -> Result<SiftFeatures, SiftError> {
    with_archive(path, |archive| {
        let mut entries = EntryCount::new(progress, 6);

        let metadata = entries.step(2, || read_metadata(archive, path))?;
        let content_hash: SiftContentHash =
            entries.step(1, || Ok(read_json_entry(archive, "content_hash.json.zst")?))?;
        let total = metadata.feature_count as usize;

        let positions_xy: Vec<[f32; 2]> = entries.step(1, || {
            Ok(read_binary_array(
                archive,
                &positions_entry_name(total),
                total,
            )?)
        })?;
        let affine_shapes: Vec<[[f32; 2]; 2]> = entries.step(1, || {
            Ok(read_binary_array(
                archive,
                &affine_shapes_entry_name(total),
                total,
            )?)
        })?;
        let descriptors: Vec<u8> = entries.step(1, || {
            Ok(read_binary_array(
                archive,
                &descriptors_entry_name(total),
                total * DESCRIPTOR_DIM,
            )?)
        })?;

        Ok(SiftFeatures {
            content_hash,
            positions_xy,
            affine_shapes,
            descriptors,
        })
    })
}

/// One image's features as descriptor matching reads them: the centers, one
/// per feature, and the descriptors, [`DESCRIPTOR_DIM`] bytes per feature,
/// row-major, in feature order.
pub type SiftPositionsDescriptors = (Vec<[f32; 2]>, Vec<u8>);

/// Read every feature's position and descriptor from a `.sift` file, and
/// nothing else.
///
/// The columns [`read_sift_features`] reads, less the affine shapes and the
/// content hashes: what a consumer that matches descriptors and measures where
/// the matches are needs, without decompressing a column it would discard.
/// The two columns come back with the same values and the same errors as from
/// [`read_sift_features`]; an error that only the affine shapes entry would
/// raise is not raised, since that entry is not read.
///
/// No `.sift` reader checks the content hashes against the bytes, this one
/// included; that is [`crate::verify_sift`]'s job.
///
/// Counts the four entries it reads in `progress`, and stops between two of
/// them with [`SiftError::Cancelled`] when `progress` is cancelled.
pub fn read_sift_positions_descriptors(
    path: &Path,
    progress: &Progress<'_>,
) -> Result<SiftPositionsDescriptors, SiftError> {
    with_archive(path, |archive| {
        let mut entries = EntryCount::new(progress, 4);

        let metadata = entries.step(2, || read_metadata(archive, path))?;
        let total = metadata.feature_count as usize;

        let positions_xy: Vec<[f32; 2]> = entries.step(1, || {
            Ok(read_binary_array(
                archive,
                &positions_entry_name(total),
                total,
            )?)
        })?;
        let descriptors: Vec<u8> = entries.step(1, || {
            Ok(read_binary_array(
                archive,
                &descriptors_entry_name(total),
                total * DESCRIPTOR_DIM,
            )?)
        })?;
        Ok((positions_xy, descriptors))
    })
}

/// Read only feature positions from a `.sift` file.
///
/// Returns `(N, 2)` positions as `Vec<[f32; 2]>`. Reads only the positions
/// binary entry — skips descriptors, affine shapes, and thumbnail.
/// If `count` exceeds `feature_count`, returns all features.
pub fn read_sift_positions(path: &Path, count: usize) -> Result<Vec<[f32; 2]>, SiftError> {
    with_archive(path, |archive| {
        let metadata = read_metadata(archive, path)?;
        let total = metadata.feature_count as usize;
        let read_count = count.min(total);

        let positions =
            read_partial_f32_array(archive, &positions_entry_name(total), read_count, 2)?;

        let mut result = Vec::with_capacity(read_count);
        for i in 0..positions.nrows() {
            result.push([positions[[i, 0]], positions[[i, 1]]]);
        }
        Ok(result)
    })
}

/// One image's keypoint columns: centers and 2x2 affine shapes, one entry each
/// per feature, in feature order.
pub type SiftKeypoints = (Vec<[f32; 2]>, Vec<[[f32; 2]; 2]>);

/// Read only feature keypoints from a `.sift` file.
///
/// Returns the first `count` features' positions and affine shapes, reading
/// those two binary entries and nothing else. The descriptor payload is far
/// larger than the geometry, so a consumer that wants to know *where* an
/// image's features are, and only afterwards which few of them it needs, never
/// decompresses it. If `count` exceeds `feature_count`, returns all features.
pub fn read_sift_keypoints(path: &Path, count: usize) -> Result<SiftKeypoints, SiftError> {
    with_archive(path, |archive| {
        let metadata = read_metadata(archive, path)?;
        let total = metadata.feature_count as usize;
        let read_count = count.min(total);

        let positions =
            read_partial_f32_array(archive, &positions_entry_name(total), read_count, 2)?;
        let shapes =
            read_partial_f32_array(archive, &affine_shapes_entry_name(total), read_count, 4)?;

        // A truncated entry yields fewer whole rows than asked for. The two columns
        // describe the same features, so the pair stops at the shorter of them
        // rather than pairing row i of one with row i of a longer other.
        let rows = positions.nrows().min(shapes.nrows());
        let mut centers = Vec::with_capacity(rows);
        let mut affine = Vec::with_capacity(rows);
        for i in 0..rows {
            centers.push([positions[[i, 0]], positions[[i, 1]]]);
            affine.push([
                [shapes[[i, 0]], shapes[[i, 1]]],
                [shapes[[i, 2]], shapes[[i, 3]]],
            ]);
        }
        Ok((centers, affine))
    })
}

/// One image's thumbnail, with the metadata and content hashes that say which
/// photograph and which archive it came from.
pub type SiftThumbnail = (SiftMetadata, SiftContentHash, Array3<u8>);

/// Read only the thumbnail of a `.sift` file, with its metadata and stored
/// content hashes.
///
/// Decompresses the three JSON entries and the thumbnail and nothing else, so a
/// consumer that wants every image's picture (a viewer filling in the
/// thumbnails a reconstruction does not carry) never touches the feature
/// columns. The hashes are the ones the archive stores, which is what a caller
/// matches against a reconstruction's record of the file; checking them against
/// the bytes is [`crate::verify_sift`]'s job.
pub fn read_sift_thumbnail(path: &Path) -> Result<SiftThumbnail, SiftError> {
    with_archive(path, |archive| {
        let metadata = read_metadata(archive, path)?;
        let content_hash: SiftContentHash = read_json_entry(archive, "content_hash.json.zst")?;
        let pixels: Vec<u8> = read_binary_array(
            archive,
            &thumbnail_entry_name(),
            THUMBNAIL_SIZE * THUMBNAIL_SIZE * 3,
        )?;
        let thumbnail = Array3::from_shape_vec((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3), pixels)
            .map_err(|e| SiftError::ShapeMismatch(format!("thumbnail_y_x_rgb reshape: {e}")))?;
        Ok((metadata, content_hash, thumbnail))
    })
}

/// Read only metadata from a `.sift` file (fast, no binary data).
pub fn read_sift_metadata(
    path: &Path,
) -> Result<(FeatureToolMetadata, SiftMetadata, SiftContentHash), SiftError> {
    with_archive(path, |archive| {
        let (feature_tool_metadata, metadata) = read_checked_metadata(archive, path)?;
        let content_hash: SiftContentHash = read_json_entry(archive, "content_hash.json.zst")?;

        Ok((feature_tool_metadata, metadata, content_hash))
    })
}

/// Internal: read sift data from an open archive, optionally truncating to
/// `max_count` features, counting its seven entries in `progress`.
fn read_sift_from_archive<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    path: &Path,
    max_count: Option<usize>,
    progress: &Progress<'_>,
) -> Result<SiftData, SiftError> {
    let mut entries = EntryCount::new(progress, 7);

    // Metadata
    let (feature_tool_metadata, metadata) =
        entries.step(2, || read_checked_metadata(archive, path))?;
    let content_hash: SiftContentHash =
        entries.step(1, || Ok(read_json_entry(archive, "content_hash.json.zst")?))?;

    let total = metadata.feature_count as usize;
    let read_count = match max_count {
        Some(c) => c.min(total),
        None => total,
    };

    // Positions: (N, 2) f32
    let positions_xy = entries.step(1, || {
        if read_count == total {
            let pos_vec: Vec<f32> =
                read_binary_array(archive, &positions_entry_name(total), total * 2)?;
            Array2::from_shape_vec((total, 2), pos_vec)
                .map_err(|e| SiftError::ShapeMismatch(format!("positions_xy reshape: {e}")))
        } else {
            read_partial_f32_array(archive, &positions_entry_name(total), read_count, 2)
        }
    })?;

    // Affine shapes: (N, 2, 2) f32
    let affine_shapes = entries.step(1, || {
        if read_count == total {
            let shape_vec: Vec<f32> =
                read_binary_array(archive, &affine_shapes_entry_name(total), total * 4)?;
            Array3::from_shape_vec((total, 2, 2), shape_vec)
                .map_err(|e| SiftError::ShapeMismatch(format!("affine_shapes reshape: {e}")))
        } else {
            let flat =
                read_partial_f32_array(archive, &affine_shapes_entry_name(total), read_count, 4)?;
            flat.into_shape_with_order((read_count, 2, 2))
                .map_err(|e| SiftError::ShapeMismatch(format!("affine_shapes reshape: {e}")))
        }
    })?;

    // Descriptors: (N, DESCRIPTOR_DIM) u8
    let descriptors = entries.step(1, || {
        if read_count == total {
            let desc_vec: Vec<u8> = read_binary_array(
                archive,
                &descriptors_entry_name(total),
                total * DESCRIPTOR_DIM,
            )?;
            Array2::from_shape_vec((total, DESCRIPTOR_DIM), desc_vec)
                .map_err(|e| SiftError::ShapeMismatch(format!("descriptors reshape: {e}")))
        } else {
            read_partial_u8_array(
                archive,
                &descriptors_entry_name(total),
                read_count,
                DESCRIPTOR_DIM,
            )
        }
    })?;

    // Thumbnail: always read in full regardless of max_count
    let thumb_vec: Vec<u8> = entries.step(1, || {
        Ok(read_binary_array(
            archive,
            &thumbnail_entry_name(),
            THUMBNAIL_SIZE * THUMBNAIL_SIZE * 3,
        )?)
    })?;
    let thumbnail_y_x_rgb = Array3::from_shape_vec((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3), thumb_vec)
        .map_err(|e| SiftError::ShapeMismatch(format!("thumbnail_y_x_rgb reshape: {e}")))?;

    Ok(SiftData {
        feature_tool_metadata,
        metadata,
        content_hash,
        positions_xy,
        affine_shapes,
        descriptors,
        thumbnail_y_x_rgb,
    })
}

/// Read the first `count` items from a zst-compressed f32 binary entry.
/// Each item has `cols` f32 values.
fn read_partial_f32_array<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    count: usize,
    cols: usize,
) -> Result<Array2<f32>, SiftError> {
    let bytes = sfmtool_archive_io::read_zst_entry(archive, name)?;
    let f32_size = std::mem::size_of::<f32>();
    let item_bytes = count * cols * f32_size;
    // Clamp to the available bytes and round down to a whole number of items
    // (a truncated/corrupt entry may not end on an item boundary).
    let read_bytes = item_bytes.min(bytes.len());
    let read_bytes = read_bytes - (read_bytes % (cols * f32_size));
    let actual_count = read_bytes / (cols * f32_size);
    let src = &bytes[..read_bytes];
    // Fast path: borrow the buffer when it is already 4-aligned (the common
    // case) and copy once via `to_vec`, exactly as the original code did. Only
    // an unaligned buffer (which used to panic in `cast_slice`) is routed
    // through a freshly aligned `Vec<f32>`.
    let values: Vec<f32> = match bytemuck::try_cast_slice::<u8, f32>(src) {
        Ok(slice) => slice.to_vec(),
        Err(_) => {
            let mut v = vec![0.0f32; actual_count * cols];
            bytemuck::cast_slice_mut::<f32, u8>(&mut v).copy_from_slice(src);
            v
        }
    };
    Array2::from_shape_vec((actual_count, cols), values)
        .map_err(|e| SiftError::ShapeMismatch(format!("partial f32 reshape: {e}")))
}

/// Read the first `count` items from a zst-compressed u8 binary entry.
/// Each item has `cols` u8 values.
fn read_partial_u8_array<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    count: usize,
    cols: usize,
) -> Result<Array2<u8>, SiftError> {
    let bytes = sfmtool_archive_io::read_zst_entry(archive, name)?;
    let item_bytes = count * cols;
    let read_bytes = item_bytes.min(bytes.len());
    let slice = &bytes[..read_bytes];
    let actual_count = slice.len() / cols;
    Array2::from_shape_vec((actual_count, cols), slice.to_vec())
        .map_err(|e| SiftError::ShapeMismatch(format!("partial u8 reshape: {e}")))
}
