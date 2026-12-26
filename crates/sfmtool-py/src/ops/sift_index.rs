// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index of a run of an op that reads it, prepared from the index
//! file the caller names: opened and checked against the reconstruction by
//! the rule the viewer checks its own by
//! ([`sift_index_staleness`]), with every image's `.sift` keypoints, or the
//! reason the run has none.

use std::path::Path;

use pyo3::prelude::*;

use sfmtool_core::bench::{
    read_sift_index_keypoints, sift_index_staleness, SiftIndexAbsent, SiftIndexRows,
    SiftIndexSource,
};
use sfmtool_core::features::kdforest::{ImageKeypoints, KdfOpenOptions, LazyKdForestU8};
use sfmtool_core::progress::Progress;
use sfmtool_core::{progress_warn, SfmrReconstruction};
use sfmtool_ops::SiftIndex;

use crate::fileio::kdf::to_py_err;

/// What a run that reads the SIFT index is given.
pub(super) enum Prepared {
    /// The open index, which of its rows is which image, and the keypoints of
    /// every image.
    Present {
        forest: Box<LazyKdForestU8>,
        rows: SiftIndexRows,
        keypoints: Vec<ImageKeypoints>,
    },
    /// Why there is none.
    Absent(SiftIndexAbsent),
}

impl Prepared {
    /// This, as the resource a context holds.
    pub(super) fn resource(&self) -> SiftIndex<'_> {
        match self {
            Prepared::Present {
                forest,
                rows,
                keypoints,
            } => SiftIndex::Present(SiftIndexSource {
                forest,
                rows,
                keypoints,
            }),
            Prepared::Absent(why) => SiftIndex::Absent(*why),
        }
    }
}

/// The SIFT index of `recon` at `path`. With no path, or none that is a
/// file, there is no index file. An index that is not one of `recon` as it
/// stands is stale, and `progress` receives a note that says why.
///
/// Raises what opening a `.kdf` raises for a file that is not one, and what
/// reading a `.sift` file raises for one that cannot be read.
pub(super) fn prepare(
    recon: &SfmrReconstruction,
    path: Option<&Path>,
    progress: &Progress<'_>,
) -> PyResult<Prepared> {
    let Some(path) = path.filter(|path| path.is_file()) else {
        return Ok(Prepared::Absent(SiftIndexAbsent::NoFile));
    };
    let forest = LazyKdForestU8::open(path, KdfOpenOptions::default()).map_err(to_py_err)?;
    if let Some(why) = sift_index_staleness(&forest, recon, path) {
        progress_warn!(progress, "The SIFT index is stale: {why}");
        return Ok(Prepared::Absent(SiftIndexAbsent::Stale));
    }
    let keypoints = read_sift_index_keypoints(recon).map_err(to_py_err)?;
    let names: Vec<&str> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.name.as_str())
        .collect();
    Ok(Prepared::Present {
        rows: SiftIndexRows::new(&forest, &names),
        forest: Box::new(forest),
        keypoints,
    })
}
