// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The photographs of a run of an op that reads them, prepared from what the
//! op declares ([`PhotographScope`]) and from what the caller gave: decoded
//! photographs, or a photograph cache to read the files through.

use std::sync::Arc;

use pyo3::prelude::*;

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{ReadViews, WorkspaceCache};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::PhotographScope;

use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews, PyramidSet};
use crate::photographs::{workspace_cache_err, PyPhotographCache};

/// How a run's progress is divided between reading the photographs from their
/// files and the op, as weights for [`Progress::split`]. They are even, because
/// either can take longer: the read where every file is decoded, and the op
/// where the cache holds them.
pub(super) const READ_AND_RUN: [f32; 2] = [1.0, 1.0];

/// Where a run's photographs come from.
pub(super) enum Source {
    /// The caller decoded one for every image; they are read at the cameras
    /// and poses beside them.
    Given(PosedViews, PyramidSet),
    /// The files in the reconstruction's workspace.
    Files(WorkspaceCache),
}

/// The source that `images` or `cache` names for a run on `recon`, the files
/// of its workspace where the caller gave neither, read through a photograph
/// cache of the run's own at the default budgets; both together are refused.
/// Decoded images are checked against `recon`'s cameras.
pub(super) fn source(
    recon: &SfmrReconstruction,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<&PyPhotographCache>,
) -> PyResult<Source> {
    let photographs =
        match (images, cache) {
            (Some(_), Some(_)) => return Err(value_err(
                "give images, the decoded photographs, or cache, to read them through, not both",
            )),
            (Some(images), None) => {
                let posed = PosedViews::from_reconstruction(recon);
                let given = resolve_pyramids(&posed, images)?;
                return Ok(Source::Given(posed, given));
            }
            (None, Some(cache)) => Arc::clone(&cache.inner),
            (None, None) => Arc::new(PhotographCache::new(PhotographCacheOptions::default())),
        };
    let cache = WorkspaceCache::new(&recon.workspace_dir, photographs);
    Ok(Source::Files(cache))
}

/// The views of `edited`'s images with the photographs that `scope` names read
/// through `cache`. The file of an image outside `scope` need not exist.
///
/// `progress` receives the phase `decode images`, with the count of `images`,
/// and cancelling it stops the read.
pub(super) fn read(
    edited: &EditedReconstruction,
    scope: PhotographScope,
    cache: &WorkspaceCache,
    progress: &Progress<'_>,
) -> PyResult<ReadViews> {
    let phase = progress.phase("decode images");
    cache
        .read_views(&edited.base, &scope.images(edited), &phase)
        .map_err(workspace_cache_err)
}
