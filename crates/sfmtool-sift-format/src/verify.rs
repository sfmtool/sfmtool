// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sift` file integrity verification.

use std::path::Path;

use sfmtool_archive_io::{format_hash, read_zst_entry};
use sfmtool_progress::Progress;

use crate::read::{with_archive, EntryCount};
use crate::types::*;

/// Verify integrity of a `.sift` file using content hashes.
///
/// A `metadata.version` the readers refuse (below [`SIFT_OLDEST_READ_VERSION`],
/// 0 or newer than [`SIFT_FORMAT_VERSION`]) is reported as the one error, with
/// the readers' message, and nothing else is checked. Also reports the rules
/// [`crate::validate_sift_data`] applies to `feature_options.image_to_gray`
/// and the readings' values, and each binary entry whose decompressed length
/// is not the one its name gives (`feature_count` rows of the entry's width,
/// or the [`THUMBNAIL_SIZE`] square), with a reason for each.
///
/// Returns `Ok((true, []))` if every check passes, `Ok((false, errors))` with
/// details if verification fails. Returns `Err` for I/O errors or a malformed
/// archive (one that cannot be opened, or that is missing or cannot decode a
/// required entry, such as a feature entry whose name gives another count),
/// naming the file.
///
/// Counts the archive's seven entries in `progress` as it reads them, and
/// stops between two of them with [`SiftError::Cancelled`] when `progress` is
/// cancelled.
pub fn verify_sift(path: &Path, progress: &Progress<'_>) -> Result<(bool, Vec<String>), SiftError> {
    with_archive(path, |archive| {
        let mut errors = Vec::new();
        let mut entries = EntryCount::new(progress, 7);

        // Read stored hashes
        let content_hash_bytes =
            entries.step(1, || Ok(read_zst_entry(archive, "content_hash.json.zst")?))?;
        let stored: SiftContentHash = serde_json::from_slice(&content_hash_bytes)?;

        // Read metadata for feature_count
        let metadata_raw = entries.step(1, || Ok(read_zst_entry(archive, "metadata.json.zst")?))?;
        let metadata =
            match crate::read::parse_metadata(serde_json::from_slice(&metadata_raw)?, path) {
                Ok(metadata) => metadata,
                Err(e @ (SiftError::VersionNoLongerRead { .. } | SiftError::InvalidFormat(_))) => {
                    return Ok((false, vec![e.to_string()]));
                }
                Err(e) => return Err(e),
            };
        let feature_count = metadata.feature_count as usize;

        // Read feature tool metadata (raw bytes for hashing)
        let feature_tool_raw = entries.step(1, || {
            Ok(read_zst_entry(archive, "feature_tool_metadata.json.zst")?)
        })?;
        let feature_tool: FeatureToolMetadata = serde_json::from_slice(&feature_tool_raw)?;
        if let Err(e) = crate::write::check_content(&feature_tool, &metadata) {
            errors.push(e.to_string());
        }

        // Verify metadata_xxh128
        let metadata_hash = xxhash_rust::xxh3::xxh3_128(&metadata_raw);
        if format_hash(metadata_hash) != stored.metadata_xxh128 {
            errors.push(format!(
                "Metadata hash mismatch: computed {}, stored {}",
                format_hash(metadata_hash),
                stored.metadata_xxh128
            ));
        }

        // Verify feature_tool_xxh128
        let feature_tool_hash = xxhash_rust::xxh3::xxh3_128(&feature_tool_raw);
        if format_hash(feature_tool_hash) != stored.feature_tool_xxh128 {
            errors.push(format!(
                "Feature tool hash mismatch: computed {}, stored {}",
                format_hash(feature_tool_hash),
                stored.feature_tool_xxh128
            ));
        }

        // Recompute content hash from individual digests
        let mut content_hash_digests = sfmtool_archive_io::SectionDigests::new();

        // 1. feature_tool_metadata.json
        content_hash_digests.push_bytes(&feature_tool_raw);

        // 2. metadata.json
        content_hash_digests.push_bytes(&metadata_raw);

        // 3-6. The binary entries, in hash order, each with the byte length its
        // name gives: `feature_count` rows of the entry's width in bytes, or the
        // thumbnail square. In `u64`, where a `u32` count times a row width
        // cannot overflow.
        let rows = u64::from(metadata.feature_count);
        let thumbnail_bytes = (THUMBNAIL_SIZE * THUMBNAIL_SIZE * 3) as u64;
        let binary_entries = [
            (positions_entry_name(feature_count), rows * 2 * 4),
            (affine_shapes_entry_name(feature_count), rows * 4 * 4),
            (
                descriptors_entry_name(feature_count),
                rows * DESCRIPTOR_DIM as u64,
            ),
            (thumbnail_entry_name(), thumbnail_bytes),
        ];
        for (name, expected) in binary_entries {
            let raw = entries.step(1, || Ok(read_zst_entry(archive, &name)?))?;
            if raw.len() as u64 != expected {
                errors.push(format!(
                    "{name} byte length {} != expected {expected}",
                    raw.len()
                ));
            }
            content_hash_digests.push_bytes(&raw);
        }

        let content_hash = content_hash_digests.finish();
        if format_hash(content_hash) != stored.content_xxh128 {
            errors.push(format!(
                "Content hash mismatch: computed {}, stored {}",
                format_hash(content_hash),
                stored.content_xxh128
            ));
        }

        Ok((errors.is_empty(), errors))
    })
}
