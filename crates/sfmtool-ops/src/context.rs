// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a run reads besides its ports: the workspace's cache, and which images'
//! photographs an op asks it for.

use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::EditedReconstruction;

/// What a run is given besides its ports: the cache of the workspace, which an
/// op that reads a file asks as it runs.
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    /// The cache of the workspace of the reconstruction on the op's port. A
    /// caller that holds the photographs decoded and has no files to read makes
    /// one with [`WorkspaceCache::with_photographs`].
    ///
    /// Every registered op that reads a photograph, the SIFT index or the cluster
    /// patches reads it through this, and builds through it what the workspace is missing, where
    /// the cache may.
    pub cache: &'a WorkspaceCache,
}

impl<'a> OpContext<'a> {
    /// A context with `cache`.
    pub fn new(cache: &'a WorkspaceCache) -> Self {
        Self { cache }
    }
}

/// Which photographs an op reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotographScope {
    /// The images that a live point of the reconstruction observes.
    Observed,
    /// Every image of the reconstruction.
    All,
}

impl PhotographScope {
    /// The images of `reconstruction` whose photographs a run on it reads, by
    /// index, ascending: every image, or those a live point observes.
    pub fn images(self, reconstruction: &EditedReconstruction) -> Vec<usize> {
        let mut read = vec![self == PhotographScope::All; reconstruction.image_count()];
        if self == PhotographScope::Observed {
            for point in reconstruction
                .live_indexes()
                .filter_map(|index| reconstruction.point(index))
            {
                for observation in point.observations() {
                    // An observation of an image the reconstruction does not
                    // hold is the op's to refuse.
                    if let Some(read) = read.get_mut(observation.image_index as usize) {
                        *read = true;
                    }
                }
            }
        }
        (0..read.len()).filter(|&image| read[image]).collect()
    }
}
