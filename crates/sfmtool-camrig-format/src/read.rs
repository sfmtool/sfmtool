// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.camrig` file reading.

use std::fs::File;
use std::path::Path;

use ndarray::Array2;
use zip::ZipArchive;

use crate::types::*;
use sfmtool_archive_io::{
    check_read_version, read_binary_array, read_json_entry, unsupported_version_message,
    with_archive, VersionRefusal,
};

/// Refuse a `metadata.version` this build does not read: one below
/// [`CAMRIG_OLDEST_READ_VERSION`], with [`CamRigError::VersionNoLongerRead`],
/// which names `path` and the last release that reads it; and one of 0, which
/// no writer has ever produced, or newer than [`CAMRIG_FORMAT_VERSION`], whose
/// layout is unknown so reading it with current-version assumptions would
/// misparse silently.
fn check_version(version: u64, path: &Path) -> Result<(), CamRigError> {
    check_read_version::<CAMRIG_OLDEST_READ_VERSION, CAMRIG_FORMAT_VERSION>(version).map_err(
        |refusal| match refusal {
            VersionRefusal::NoLongerRead { version } => CamRigError::VersionNoLongerRead {
                path: path.to_path_buf(),
                version,
            },
            VersionRefusal::Unsupported => CamRigError::InvalidFormat(unsupported_version_message(
                ".camrig",
                version,
                CAMRIG_OLDEST_READ_VERSION,
                CAMRIG_FORMAT_VERSION,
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
) -> Result<CamRigMetadata, CamRigError> {
    if let Some(version) = value.get("version").and_then(serde_json::Value::as_u64) {
        check_version(version, path)?;
    }
    Ok(serde_json::from_value(value)?)
}

/// Read only metadata from a `.camrig` file (fast, no binary data).
///
/// A file of a version this build does not read is refused, as
/// [`read_camrig`] refuses it, and so is one whose metadata breaks a rule
/// [`CamRigMetadata::validate`] checks. The rules that need the sensor and
/// camera tables are checked only by [`read_camrig`].
pub fn read_camrig_metadata(
    path: &Path,
) -> Result<(CamRigMetadata, CamRigContentHash), CamRigError> {
    with_archive(path, |archive| read_metadata(archive, path))
}

/// [`read_camrig_metadata`] over the open archive of the file at `path`.
fn read_metadata(
    archive: &mut ZipArchive<File>,
    path: &Path,
) -> Result<(CamRigMetadata, CamRigContentHash), CamRigError> {
    let metadata = parse_metadata(read_json_entry(archive, "metadata.json.zst")?, path)?;
    metadata.validate()?;
    let content_hash: CamRigContentHash = read_json_entry(archive, "content_hash.json.zst")?;
    Ok((metadata, content_hash))
}

/// Read a complete `.camrig` file into columnar data.
///
/// Enforces the structural constraints from the spec (see
/// [`CamRigData::validate`]) — a file with valid content hashes but
/// inconsistent tables (out-of-range camera index, non-unit quaternion,
/// mismatched counts) is rejected here rather than panicking a downstream
/// consumer.
///
/// A file of a version below [`CAMRIG_OLDEST_READ_VERSION`] is refused with
/// [`CamRigError::VersionNoLongerRead`], and one of version 0 or newer than
/// [`CAMRIG_FORMAT_VERSION`] as unsupported, before anything that depends on
/// the version is parsed. A camera of a file older than
/// [`COLMAP_CAMERA_MODELS_FORMAT_VERSION`] whose stored model name is
/// `EQUIDISTANT_FISHEYE` is returned as `SIMPLE_FISHEYE`, and a full
/// `EQUIRECTANGULAR` panorama without the four parameters such a file gives
/// it; a partial panorama is refused. The returned
/// `metadata.version` and `content_hash` are the file's own.
pub fn read_camrig(path: &Path) -> Result<CamRigData, CamRigError> {
    with_archive(path, |archive| {
        let data = read_unchecked(archive, path)?;
        data.validate()?;
        Ok(data)
    })
}

/// Read the `.camrig` file at `path`, whose archive is open, without enforcing
/// structural constraints.
///
/// Decompresses and parses every member but does not call
/// [`CamRigData::validate`]. Used by [`crate::verify_camrig`] so it can
/// report structural problems as findings rather than as a hard error.
pub(crate) fn read_unchecked(
    archive: &mut ZipArchive<File>,
    path: &Path,
) -> Result<CamRigData, CamRigError> {
    let metadata = parse_metadata(read_json_entry(archive, "metadata.json.zst")?, path)?;
    let content_hash: CamRigContentHash = read_json_entry(archive, "content_hash.json.zst")?;
    let mut cameras: Vec<CamRigCamera> = read_json_entry(archive, "cameras/metadata.json.zst")?;
    if metadata.version < COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        for (index, camera) in cameras.iter_mut().enumerate() {
            sfmtool_archive_io::convert_former_camera(
                index,
                &mut camera.model,
                camera.width,
                camera.height,
                &mut camera.parameters,
            )
            .map_err(CamRigError::InvalidFormat)?;
        }
    }
    let sensor_image_patterns: Vec<String> =
        read_json_entry(archive, "sensors/image_file_patterns.json.zst")?;

    let s = metadata.sensor_count as usize;

    let camera_indexes: Vec<u32> = read_binary_array(
        archive,
        &format!("sensors/camera_indexes.{s}.uint32.zst"),
        s,
    )?;

    let quat_vec: Vec<f64> = read_binary_array(
        archive,
        &format!("sensors/quaternions_wxyz.{s}.4.float64.zst"),
        s * 4,
    )?;
    let quaternions_wxyz = Array2::from_shape_vec((s, 4), quat_vec)
        .map_err(|e| CamRigError::ShapeMismatch(format!("quaternions_wxyz reshape: {e}")))?;

    let trans_vec: Vec<f64> = read_binary_array(
        archive,
        &format!("sensors/translations_xyz.{s}.3.float64.zst"),
        s * 3,
    )?;
    let translations_xyz = Array2::from_shape_vec((s, 3), trans_vec)
        .map_err(|e| CamRigError::ShapeMismatch(format!("translations_xyz reshape: {e}")))?;

    Ok(CamRigData {
        metadata,
        content_hash,
        cameras,
        sensor_image_patterns,
        camera_indexes,
        quaternions_wxyz,
        translations_xyz,
    })
}
