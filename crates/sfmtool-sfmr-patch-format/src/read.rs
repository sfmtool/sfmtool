// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading a `.sfmr-patch.json` file.

use std::path::Path;

use crate::types::*;

/// Read the text of the file at `path`.
fn read_text(path: &Path) -> Result<String, SfmrPatchError> {
    std::fs::read_to_string(path).map_err(|source| SfmrPatchError::IoPath {
        operation: "reading",
        path: path.to_path_buf(),
        source,
    })
}

/// Read a `.sfmr-patch.json` file, refusing one that breaks a rule of the
/// format.
///
/// # Errors
///
/// [`SfmrPatchError::IoPath`] where the file cannot be read,
/// [`SfmrPatchError::Json`] where its text is not JSON of the file's shape,
/// and [`SfmrPatchError::InvalidFormat`] where it is another format, another
/// version, or breaks a rule ([`SfmrPatchData::validate`]).
pub fn read_sfmr_patch(path: &Path) -> Result<SfmrPatchData, SfmrPatchError> {
    parse_sfmr_patch(&read_text(path)?)
}

/// [`read_sfmr_patch`] of a file's text.
///
/// # Errors
///
/// As [`read_sfmr_patch`], less the I/O.
pub fn parse_sfmr_patch(text: &str) -> Result<SfmrPatchData, SfmrPatchError> {
    crate::json::parse(text)
}

/// Read a `.sfmr-patch.json` file's metadata: its version, its source, its
/// resolution, what it holds and its image names, without the grids.
///
/// The file is small and is one JSON text, so this reads and checks the whole
/// file as [`read_sfmr_patch`] does.
///
/// # Errors
///
/// As [`read_sfmr_patch`].
pub fn read_sfmr_patch_metadata(path: &Path) -> Result<SfmrPatchMetadata, SfmrPatchError> {
    Ok(read_sfmr_patch(path)?.metadata())
}
