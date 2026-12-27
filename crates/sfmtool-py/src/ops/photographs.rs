// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a run of an op gets what it reads: the workspace cache the caller
//! gave, one made for the run, or one made of the photographs the caller gave
//! instead.

use std::sync::Arc;

use pyo3::prelude::*;

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::SfmrReconstruction;

use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::workspace::PyWorkspaceCache;

/// The cache that `images` or `cache` names for a run on `recon`, or one of its
/// workspace made for the run where the caller gave neither; both together are
/// refused. Decoded images are checked against `recon`'s cameras.
///
/// A run whose caller supplies `images` builds no missing `.sift` file and no
/// index ([`WorkspaceCache::with_photographs`]): the photographs in the
/// workspace are not what it was given, and may not be there.
pub(super) fn cache_for(
    recon: &SfmrReconstruction,
    images: Option<&Bound<'_, PyAny>>,
    cache: Option<&PyWorkspaceCache>,
) -> PyResult<WorkspaceCache> {
    Ok(match (images, cache) {
        (Some(_), Some(_)) => {
            return Err(value_err(
                "give images, the decoded photographs, or cache, to read them through, not both",
            ))
        }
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
    })
}
