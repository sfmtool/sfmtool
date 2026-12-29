// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Verifying a `.sfmr-patch.json` file.

use std::path::Path;

use sfmtool_archive_io::with_file;

use crate::read::read_text;
use crate::types::*;

/// Verify a `.sfmr-patch.json` file: that it is JSON of the file's shape, of
/// the current version, and keeps every rule of the format.
///
/// The file has no hashes to check, so this is [`crate::read_sfmr_patch`]
/// with its refusal reported rather than returned.
///
/// Returns `Ok((true, []))` where the file passes, and `Ok((false, errors))`
/// with the reason, which does not name the file, where its text or its data
/// breaks the format.
///
/// # Errors
///
/// [`SfmrPatchError::IoPath`], which names the file, where it cannot be read.
pub fn verify_sfmr_patch(path: &Path) -> Result<(bool, Vec<String>), SfmrPatchError> {
    let text = with_file(path, read_text)?;
    match crate::parse_sfmr_patch(&text) {
        Ok(_) => Ok((true, Vec::new())),
        Err(e @ (SfmrPatchError::Json(_) | SfmrPatchError::InvalidFormat(_))) => {
            Ok((false, vec![e.to_string()]))
        }
        Err(e) => Err(e),
    }
}
