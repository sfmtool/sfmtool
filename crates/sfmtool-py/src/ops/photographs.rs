// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a run of an op that reads the workspace's files gets them: a
//! workspace cache made for the run, over the photograph cache the caller gave,
//! and the decoded photographs where the caller gave those instead.

use std::sync::Arc;

use pyo3::prelude::*;

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{ReadViews, WorkspaceCache, WorkspaceCacheOptions};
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

/// Where a run gets what it reads.
pub(super) struct Source {
    /// The cache of the reconstruction's workspace, made for the run.
    pub(super) cache: WorkspaceCache,
    /// The photographs, where the caller decoded one for every image; they are
    /// read at the cameras and poses beside them.
    pub(super) given: Option<(PosedViews, PyramidSet)>,
}

/// The source that `images` or `cache` names for a run on `recon`, the files
/// of its workspace where the caller gave neither, read through a photograph
/// cache of the run's own at the default budgets; both together are refused.
/// Decoded images are checked against `recon`'s cameras.
///
/// A run whose caller supplies `images` builds no missing `.sift` file and no
/// index: the photographs in the workspace are not what it was given, and may
/// not be there.
pub(super) fn source(
    recon: &SfmrReconstruction,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<&PyPhotographCache>,
) -> PyResult<Source> {
    if images.is_some() && cache.is_some() {
        return Err(value_err(
            "give images, the decoded photographs, or cache, to read them through, not both",
        ));
    }
    let given = match images {
        Some(images) => {
            let posed = PosedViews::from_reconstruction(recon);
            let given = resolve_pyramids(&posed, images)?;
            Some((posed, given))
        }
        None => None,
    };
    let photographs = match cache {
        Some(cache) => Arc::clone(&cache.inner),
        None => Arc::new(PhotographCache::new(PhotographCacheOptions::default())),
    };
    let options = WorkspaceCacheOptions {
        build_missing: given.is_none(),
        ..WorkspaceCacheOptions::default()
    };
    let cache = WorkspaceCache::new(&recon.workspace_dir, photographs, options);
    Ok(Source { cache, given })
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
