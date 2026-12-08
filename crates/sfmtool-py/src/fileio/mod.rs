// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! File-format I/O bindings: `.sfmr`, `.sfmr-patch.json`, `.sift`, `.matches`,
//! `.camrig`, `.kdf`, the COLMAP binary + SQLite database formats, header-only
//! image inspection, and the data files of a web export.
//!
//! Each child file owns its own `pub fn register`; this module just chains them
//! into the `_sfmtool.fileio` Python submodule wired up by `lib.rs`.

use pyo3::prelude::*;

pub mod camrig;
pub mod colmap_binary;
pub mod colmap_db;
pub mod image;
pub mod kdf;
pub mod matches;
pub mod matches_file;
pub mod sfmr;
pub mod sfmr_patch;
pub mod sift;
pub mod web_export;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    sfmr::register(m)?;
    sfmr_patch::register(m)?;
    image::register(m)?;
    sift::register(m)?;
    kdf::register(m)?;
    matches::register(m)?;
    matches_file::register(m)?;
    camrig::register(m)?;
    colmap_binary::register(m)?;
    colmap_db::register(m)?;
    web_export::register(m)?;
    Ok(())
}
