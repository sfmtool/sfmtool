// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The index files of a reconstruction: the two files that a bench search
//! reads, and what a step that reads them asks the workspace's cache for.
//!
//! See `specs/gui/index-files.md`. The two are its workspace's: the SIFT index of
//! its images, in `.sfm-sift-indexes/` ([`crate::sift_index`]), and the cluster
//! patches made from that index, in `.sfm-cluster-patches/`
//! ([`crate::cluster_patches`]). The second is made from the first, and each has
//! its own state beside the node. This module holds what belongs to the pair: the
//! state word both use, the look for both, and what the bench steps that read them
//! ask the workspace's cache for ([`IndexFilesRequest`]), which builds what is
//! missing. Nothing else builds them.

use std::sync::Arc;

use sfmtool_core::bench::{MatchesClusters, SiftIndexAbsent};
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{OpenSiftIndex, WorkspaceCache, WorkspaceCacheError};
use sfmtool_core::SfmrReconstruction;

use crate::background::Finished;
use crate::scene::ReconId;
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// Which state one of a node's index files is in.
///
/// `none` is a node whose workspace has no such file of its images, and
/// `current` one whose workspace does. A file is found by a key of what it is
/// made from, so none is ever out of date.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexFileState {
    None,
    Current,
}

impl IndexFileState {
    /// The word the rows and the wire all use.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Current => "current",
        }
    }
}

/// What a bench step asks for the index files it reads, on its worker: the cache
/// of the workspace, and the node's value as it was when the job was made.
///
/// Each request builds what is missing, in phases of its own and within the
/// range it is given, and gives back what is left of the range for the step.
pub(crate) struct IndexFilesRequest {
    cache: WorkspaceCache,
    recon: Arc<SfmrReconstruction>,
    /// Why no run can extract the node's `.sift` files, where no image has one
    /// ([`AppState::sift_files_remedy`]): the end of the sentence of a run that
    /// found none.
    remedy: Option<String>,
}

/// The index files of one run of a step that reads both.
pub(crate) struct IndexFiles {
    /// The SIFT index and every image's keypoints.
    pub(crate) sift_index: OpenSiftIndex,
    /// The clusters, matched to the node's images.
    pub(crate) clusters: MatchesClusters,
}

/// Why a file is missing from a workspace that cannot hold a new one, as the end
/// of a sentence.
const NOT_WRITABLE: &str = "the workspace cannot be written";

/// Why a run has no SIFT index, as the end of a sentence.
fn no_sift_index(absent: SiftIndexAbsent) -> &'static str {
    match absent {
        SiftIndexAbsent::NotBuilt => "it is not built, and this run may not build it",
        SiftIndexAbsent::NoFeatures => "no image has SIFT features to index",
        SiftIndexAbsent::NotWritable => NOT_WRITABLE,
    }
}

/// The end of a run that has no cluster patches though its workspace can have a
/// SIFT index, for the reason `why`.
fn no_cluster_patches(why: &str) -> Box<Finished> {
    Box::new(Finished::Failed(format!(
        "the workspace has no cluster patches of these images: {why}."
    )))
}

impl IndexFilesRequest {
    /// The node's images, as the request asks for them.
    pub(crate) fn recon(&self) -> &SfmrReconstruction {
        &self.recon
    }

    /// The SIFT index and what is left of `progress`, or the end of a run that
    /// cannot have it: cancelled, or failed with why there is none and, where that
    /// is for want of features, what a person can do.
    pub(crate) fn sift_index_and_rest<'p>(
        &self,
        progress: &Progress<'p>,
    ) -> Result<(OpenSiftIndex, Progress<'p>), Box<Finished>> {
        match self.cache.sift_index_and_rest(&self.recon, progress) {
            Ok((Ok(index), rest)) => Ok((index, rest)),
            Ok((Err(absent), _)) => Err(self.absent(absent)),
            Err(error) => Err(self.failed(error)),
        }
    }

    /// Both files and what is left of `progress`, or the end of a run that cannot
    /// have one of them, as [`Self::sift_index_and_rest`] ends one.
    ///
    /// The cluster patches are asked for first, since a build of them makes the
    /// index too and divides the bar between the two.
    pub(crate) fn both_and_rest<'p>(
        &self,
        progress: &Progress<'p>,
    ) -> Result<(IndexFiles, Progress<'p>), Box<Finished>> {
        let (data, rest) = match self.cache.cluster_patches_and_rest(&self.recon, progress) {
            Ok((Ok(data), rest)) => (data, rest),
            Ok((Err(SiftIndexAbsent::NotBuilt), _)) => {
                return Err(no_cluster_patches(
                    "they are not built, and this run may not build them",
                ))
            }
            // There is no index to make them from.
            Ok((Err(absent), _)) => return Err(self.absent(absent)),
            Err(error) => return Err(self.failed(error)),
        };
        // The cache answers cluster patches that it made and could not write, with a
        // warning that names the file.
        let silent = progress.silenced();
        let look = self.cache.look_for_cluster_patches(&self.recon, &silent);
        if matches!(look.found, Ok(Err(_))) {
            return Err(no_cluster_patches(NOT_WRITABLE));
        }
        let clusters = {
            let _phase = progress.phase("index clusters");
            let images = self.recon.image_set.images.iter();
            let names: Vec<&str> = images.map(|image| image.name.as_str()).collect();
            MatchesClusters::new(&data, &names).map_err(|error| {
                Box::new(Finished::Failed(format!(
                    "the workspace's cluster patches cannot be used: {error}"
                )))
            })?
        };
        let (sift_index, rest) = self.sift_index_and_rest(&rest)?;
        let files = IndexFiles {
            sift_index,
            clusters,
        };
        Ok((files, rest))
    }

    /// The end of a run whose workspace has no SIFT index.
    fn absent(&self, absent: SiftIndexAbsent) -> Box<Finished> {
        let remedy = (self.remedy.as_deref()).filter(|_| absent == SiftIndexAbsent::NoFeatures);
        Self::without_index(absent, remedy)
    }

    /// The end of a run whose request met `error`.
    fn failed(&self, error: WorkspaceCacheError) -> Box<Finished> {
        match error {
            WorkspaceCacheError::Cancelled => Box::new(Finished::Cancelled),
            // A node with no images or no workspace says so rather than its tool.
            error @ WorkspaceCacheError::FeaturesOfAnotherTool { .. } => {
                let of_tool = || crate::state::edits::sentence(&error);
                let remedy = self.remedy.clone().unwrap_or_else(of_tool);
                Self::without_index(SiftIndexAbsent::NoFeatures, Some(&remedy))
            }
            error => Box::new(Finished::Failed(crate::state::edits::refusal_sentence(
                error,
            ))),
        }
    }

    /// The failure of a run that has no SIFT index, ending on `remedy`.
    fn without_index(absent: SiftIndexAbsent, remedy: Option<&str>) -> Box<Finished> {
        let why = no_sift_index(absent);
        let mut text = format!("the workspace has no SIFT index of these images: {why}.");
        if let Some(remedy) = remedy {
            text.push(' ');
            text.push_str(remedy);
        }
        Box::new(Finished::Failed(text))
    }
}

impl AppState {
    /// What a step on `id` asks for the index files it reads with. It looks for
    /// neither: the request does, on the worker.
    pub(crate) fn index_files_request(&self, id: ReconId) -> Result<IndexFilesRequest, String> {
        let node = self.node(id).ok_or(crate::state::NOT_LOADED)?;
        let recon = Arc::clone(&node.history.current().base);
        Ok(IndexFilesRequest {
            cache: self.workspace_cache(&recon.workspace_dir),
            recon,
            remedy: (!self.has_sift_sources(id))
                .then(|| self.sift_files_remedy(id))
                .flatten(),
        })
    }

    /// Look for `id`'s index files where a panel's frame can afford to ask
    /// ([`Self::refresh_sift_index`], [`Self::refresh_cluster_patches`]).
    ///
    /// What Track View, the Scene tree and the first item put on a node's bench
    /// call. It builds nothing and says nothing when there is no file.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId) {
        self.refresh_sift_index(id);
        self.refresh_cluster_patches(id);
    }

    /// Look for `id`'s index files as they are on disk now
    /// ([`Self::look_for_sift_index`], [`Self::look_for_cluster_patches`]): what
    /// the Scene tree calls when a tooltip that names one opens, a reply that
    /// reports them, and the end of a task that asked the workspace's cache for one.
    pub(crate) fn look_for_index_files(&mut self, id: ReconId) {
        self.look_for_sift_index(id);
        self.look_for_cluster_patches(id);
    }

    /// Forget both files of a node that has left the scene.
    pub(crate) fn forget_index_files(&mut self, id: ReconId) {
        self.forget_sift_index(id);
        self.forget_cluster_patches(id);
    }
}
