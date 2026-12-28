// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Writing a `.sfmr-patch.json` file.

use std::io::Write;
use std::path::Path;

use crate::types::*;

/// The text a writer writes for `data`: the current version, one key per
/// line and each grid one row per line.
///
/// # Errors
///
/// [`SfmrPatchError::InvalidFormat`] where `data` breaks a rule of the format
/// ([`SfmrPatchData::validate`]).
pub fn sfmr_patch_to_string(data: &SfmrPatchData) -> Result<String, SfmrPatchError> {
    data.validate().map_err(SfmrPatchError::InvalidFormat)?;
    Ok(crate::json::to_text(data))
}

/// Write `data` to `path` as a `.sfmr-patch.json` file, replacing any file
/// there.
///
/// The text goes to a temporary sibling that is renamed over `path` once it
/// is whole, so a write that fails leaves what was there untouched.
///
/// # Errors
///
/// [`SfmrPatchError::InvalidFormat`] where `data` breaks a rule of the format,
/// before anything is written, and [`SfmrPatchError::IoPath`], which names the
/// file, where it cannot be written.
pub fn write_sfmr_patch(path: &Path, data: &SfmrPatchData) -> Result<(), SfmrPatchError> {
    let text = sfmr_patch_to_string(data)?;
    sfmtool_archive_io::write_atomically(path, |file| file.write_all(text.as_bytes())).map_err(
        |source| SfmrPatchError::IoPath {
            operation: "Failed to write file",
            path: path.to_path_buf(),
            source,
        },
    )
}
