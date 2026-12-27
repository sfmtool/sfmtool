// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a run of an op gets what it reads: the workspace cache the caller
//! gave, one made for the run, or one made of the photographs the caller gave
//! instead.

use std::sync::Arc;

use pyo3::prelude::*;

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{ReadViews, WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::PhotographScope;

use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::photographs::workspace_cache_err;
use crate::workspace::PyWorkspaceCache;

/// How a run's progress is divided between reading the photographs from their
/// files and the op, as weights for [`Progress::split`]. They are even, because
/// either can take longer: the read where every file is decoded, and the op
/// where the cache holds them.
pub(super) const READ_AND_RUN: [f32; 2] = [1.0, 1.0];

/// Where a run gets what it reads.
pub(super) struct Source {
    /// The cache the run's context holds.
    pub(super) cache: WorkspaceCache,
    /// Whether the caller gave the photographs, so that reading them decodes
    /// nothing.
    pub(super) given: bool,
}

/// The source that `images` or `cache` names for a run on `recon`, or a cache
/// of its workspace made for the run where the caller gave neither; both
/// together are refused. Decoded images are checked against `recon`'s cameras.
///
/// A run whose caller supplies `images` builds no missing `.sift` file and no
/// index ([`WorkspaceCache::with_photographs`]): the photographs in the
/// workspace are not what it was given, and may not be there.
pub(super) fn source(
    recon: &SfmrReconstruction,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<&PyWorkspaceCache>,
) -> PyResult<Source> {
    let cache =
        match (images, cache) {
            (Some(_), Some(_)) => return Err(value_err(
                "give images, the decoded photographs, or cache, to read them through, not both",
            )),
            (Some(images), None) => {
                let posed = PosedViews::from_reconstruction(recon);
                let given = resolve_pyramids(&posed, images)?.into_vec();
                WorkspaceCache::with_photographs(&recon.workspace_dir, given)
            }
            (None, Some(cache)) => cache.inner.clone(),
            (None, None) => WorkspaceCache::new(
                &recon.workspace_dir,
                Arc::new(PhotographCache::new(PhotographCacheOptions::default())),
                WorkspaceCacheOptions::default(),
            ),
        };
    Ok(Source {
        cache,
        given: images.is_some(),
    })
}

/// The views of `edited`'s images with the photographs that `scope` names, from
/// the cache of `source`. The file of an image outside `scope` need not exist.
///
/// `progress` receives the phase `decode images`, with the count of `images`,
/// where they are read from their files, and cancelling it stops the read.
pub(super) fn read(
    edited: &EditedReconstruction,
    scope: PhotographScope,
    source: &Source,
    progress: &Progress<'_>,
) -> PyResult<ReadViews> {
    let read = |progress: &Progress<'_>| {
        (source.cache)
            .read_views(&edited.base, &scope.images(edited), progress)
            .map_err(workspace_cache_err)
    };
    if source.given {
        read(&progress.silenced())
    } else {
        read(&progress.phase("decode images"))
    }
}
