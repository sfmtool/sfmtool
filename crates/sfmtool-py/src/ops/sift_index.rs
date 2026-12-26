// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index of a run of an op that reads it: the one the
//! reconstruction's workspace has of its images, found by the rule the viewer
//! finds its own by ([`find_sift_index`]), with every image's `.sift`
//! keypoints, or the reason the run has none.

use pyo3::prelude::*;

use sfmtool_core::bench::{
    find_sift_index, read_sift_index_keypoints, SiftIndexAbsent, SiftIndexRows, SiftIndexSource,
};
use sfmtool_core::features::kdforest::{ImageKeypoints, LazyKdForestU8};
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;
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

/// The SIFT index the workspace of `recon` has of its images.
///
/// Raises what opening a `.kdf` raises for an index that is damaged, and what
/// reading a `.sift` file raises for one that cannot be read.
pub(super) fn prepare(recon: &SfmrReconstruction, progress: &Progress<'_>) -> PyResult<Prepared> {
    let forest = match find_sift_index(recon, progress).map_err(to_py_err)? {
        Ok(index) => index.forest,
        Err(why) => return Ok(Prepared::Absent(why)),
    };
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
