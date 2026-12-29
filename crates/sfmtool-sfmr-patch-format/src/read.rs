// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading a `.sfmr-patch.json` file.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use sfmtool_archive_io::with_file;

use crate::types::*;

/// Read the text of an open file.
pub(crate) fn read_text(mut file: File) -> Result<String, SfmrPatchError> {
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

/// Read a `.sfmr-patch.json` file, refusing one that breaks a rule of the
/// format.
///
/// # Errors
///
/// Every error names the file. It is [`SfmrPatchError::IoPath`] where the file
/// cannot be read, and otherwise an [`SfmrPatchError::InFile`] whose `source`
/// is what [`parse_sfmr_patch`] gives for the file's text.
pub fn read_sfmr_patch(path: &Path) -> Result<SfmrPatchData, SfmrPatchError> {
    with_file(path, |file| parse_sfmr_patch(&read_text(file)?))
}

/// [`read_sfmr_patch`] of a file's text.
///
/// # Errors
///
/// [`SfmrPatchError::Json`] where the text is not JSON of the file's shape,
/// and [`SfmrPatchError::InvalidFormat`] where it is another format, another
/// version, or breaks a rule ([`SfmrPatchData::validate`]). Neither names a
/// file, since there is no path to name.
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
