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
use sfmtool_core::progress_warn;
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

/// The index files of one run of a step that reads both, each with why the run
/// goes without it where it does.
pub(crate) struct IndexFiles {
    /// The SIFT index and every image's keypoints.
    pub(crate) sift_index: Result<OpenSiftIndex, String>,
    /// The clusters, matched to the node's images.
    pub(crate) clusters: Result<MatchesClusters, String>,
    /// Why there are no features and what a person can do, where a file is missing
    /// for want of them.
    pub(crate) remedy: Option<String>,
}

impl IndexFiles {
    /// Which files the run went without and why, for the row of one that came to
    /// nothing, or `None` when it had both: a sentence for each, `no_index` or
    /// `no_patches` before the reason, and what makes the `.sift` files where that
    /// is the step missing.
    pub(crate) fn note(&self, no_index: &str, no_patches: &str) -> Option<String> {
        let sentence = |lead: &str, why: &String| format!("{lead}: {why}.");
        let index = self.sift_index.as_ref().err();
        let patches = self.clusters.as_ref().err();
        let sentences: Vec<String> = [
            index.map(|why| sentence(no_index, why)),
            patches.map(|why| sentence(no_patches, why)),
            self.remedy.clone(),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!sentences.is_empty()).then(|| sentences.join(" "))
    }
}

/// Why a run has no SIFT index, as the end of a sentence.
fn no_sift_index(absent: SiftIndexAbsent) -> &'static str {
    match absent {
        SiftIndexAbsent::NotBuilt => "it is not built, and this run may not build it",
        SiftIndexAbsent::NoFeatures => "no image has SIFT features to index",
        SiftIndexAbsent::NotWritable => "the workspace cannot be written",
    }
}

/// Why a run has no cluster patches, as the end of a sentence.
fn no_cluster_patches(absent: SiftIndexAbsent) -> &'static str {
    match absent {
        SiftIndexAbsent::NotBuilt => "they are not built, and this run may not build them",
        SiftIndexAbsent::NoFeatures => "no image has SIFT features to make them from",
        SiftIndexAbsent::NotWritable => "the workspace cannot be written",
    }
}

impl IndexFilesRequest {
    /// The node's images, as the request asks for them.
    pub(crate) fn recon(&self) -> &SfmrReconstruction {
        &self.recon
    }

    /// The SIFT index and what is left of `progress`, for a step that has
    /// nothing else to ask: the sentence it fails with where there is none.
    pub(crate) fn sift_index_and_rest<'p>(
        &self,
        progress: &Progress<'p>,
    ) -> Result<(OpenSiftIndex, Progress<'p>), Box<Finished>> {
        let why = match self.cache.sift_index_and_rest(&self.recon, progress) {
            Ok((Ok(index), rest)) => return Ok((index, rest)),
            Ok((Err(absent), _)) => {
                let why = no_sift_index(absent);
                let mut text = format!("the workspace has no SIFT index of these images: {why}.");
                if let (SiftIndexAbsent::NoFeatures, Some(remedy)) = (absent, &self.remedy) {
                    text.push_str(&format!(" {remedy}"));
                }
                text
            }
            Err(WorkspaceCacheError::Cancelled) => return Err(Box::new(Finished::Cancelled)),
            // A node with no images or no workspace says so rather than its tool.
            Err(error @ WorkspaceCacheError::FeaturesOfAnotherTool { .. }) => format!(
                "the workspace has no SIFT index of these images: {}. {}",
                no_sift_index(SiftIndexAbsent::NoFeatures),
                self.of_another_tool(&error)
            ),
            Err(error) => crate::state::edits::refusal_sentence(error),
        };
        Err(Box::new(Finished::Failed(why)))
    }

    /// What the end of a run says whose request met `error`, the node's record of
    /// another feature tool: that sentence, or [`Self::remedy`] where the node has
    /// nothing any tool could extract from.
    fn of_another_tool(&self, error: &WorkspaceCacheError) -> String {
        (self.remedy.clone()).unwrap_or_else(|| crate::state::edits::sentence(error))
    }

    /// Both files and what is left of `progress`, for a step that can do without
    /// either. Only a cancel ends it: a file that is damaged or whose build fails
    /// is warned of, and is missing for the run, and so are both files of a node
    /// that records another feature tool and has no `.sift` file.
    ///
    /// The cluster patches are asked for first, since a build of them makes the
    /// index too and divides the bar between the two. Where that build came to
    /// nothing to index or a workspace that cannot be written, there is no index
    /// either, and the build is not tried a second time.
    pub(crate) fn both_and_rest<'p>(
        &self,
        progress: &Progress<'p>,
    ) -> Result<(IndexFiles, Progress<'p>), Box<Finished>> {
        let warned = |what: &str, error: WorkspaceCacheError| match error {
            WorkspaceCacheError::Cancelled => Err(Box::new(Finished::Cancelled)),
            error => {
                progress_warn!(progress, "The run has no {what}: {error}");
                Ok(error.to_string())
            }
        };
        let mut rest = *progress;
        let mut no_index = None;
        let mut remedy = self.remedy.clone();
        let clusters = match self.cache.cluster_patches_and_rest(&self.recon, progress) {
            Ok((Ok(data), left)) => {
                rest = left;
                let _phase = progress.phase("index clusters");
                let images = self.recon.image_set.images.iter();
                let names: Vec<&str> = images.map(|image| image.name.as_str()).collect();
                MatchesClusters::new(&data, &names).map_err(|error| {
                    progress_warn!(progress, "The run has no cluster patches: {error}");
                    error.to_string()
                })
            }
            Ok((Err(absent), left)) => {
                rest = left;
                if absent != SiftIndexAbsent::NotBuilt {
                    no_index = Some(absent);
                }
                Err(no_cluster_patches(absent).to_string())
            }
            Err(error @ WorkspaceCacheError::FeaturesOfAnotherTool { .. }) => {
                progress_warn!(progress, "The run has no SIFT features: {error}");
                no_index = Some(SiftIndexAbsent::NoFeatures);
                remedy = Some(self.of_another_tool(&error));
                Err(no_cluster_patches(SiftIndexAbsent::NoFeatures).to_string())
            }
            Err(error) => Err(warned("cluster patches", error)?),
        };
        let sift_index = match no_index {
            Some(absent) => Err(no_sift_index(absent).to_string()),
            None => match self.cache.sift_index_and_rest(&self.recon, &rest) {
                Ok((index, left)) => {
                    rest = left;
                    index.map_err(|absent| no_sift_index(absent).to_string())
                }
                Err(error) => Err(warned("SIFT index", error)?),
            },
        };
        let remedy = remedy.filter(|_| no_index == Some(SiftIndexAbsent::NoFeatures));
        let files = IndexFiles {
            sift_index,
            clusters,
            remedy,
        };
        Ok((files, rest))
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
