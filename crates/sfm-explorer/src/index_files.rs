// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The index files of a reconstruction: the two files that a bench search
//! reads, and the one background operation that builds both.
//!
//! See `specs/gui/index-files.md`. The two are its workspace's: the SIFT index of
//! its images, in `.sfm-sift-indexes/` ([`crate::sift_index`]), and the cluster
//! patches made from that index, in `.sfm-cluster-patches/`
//! ([`crate::cluster_patches`]). The second is made from the first, so they are
//! built by one operation, *Build Index Files*, and each has its own state
//! beside the node. This module holds what belongs to the pair: the state word both
//! use, the refusals of the build, the build's plan and job, and the look for
//! both.

use std::path::PathBuf;
use std::sync::Arc;

use sfmtool_core::bench::FoundSiftIndex;
use sfmtool_core::patch::cluster_refine::MAX_PATCH_ELONGATION;
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheError};
use sfmtool_core::SfmrReconstruction;

use crate::background::{Finished, IndexFilesEnd, Job, Operation};
use crate::scene::ReconId;
use crate::sift_index::normalized;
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

/// What the entry that builds a node's index files is called when the node
/// has neither file, in every menu that offers it and the tests that aim at
/// them.
pub(crate) const BUILD_INDEX_FILES: &str = "Build Index Files";

/// What the same entry is called when the node has either file.
pub(crate) const REBUILD_INDEX_FILES: &str = "Rebuild Index Files";

/// How the build's time divides between the index and the cluster patches,
/// when it builds both.
///
/// On the 17-image seoul_bull capture, 37K descriptors, the index is 0.09 s of
/// a 1.1 s build and the clustering and the refinement are the rest, so the
/// index takes an eighth. An exact binary fraction, so the two shares sum to
/// one in `f32` and a finished bar reaches its end.
const INDEX_SHARE: f32 = 0.125;

/// The share of the build that is the cluster patches.
const CLUSTER_SHARE: f32 = 0.875;

impl AppState {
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
    /// a step that reads them calls as it starts, a panel when a menu or a
    /// tooltip that goes by them opens, and a reply that reports them.
    pub(crate) fn look_for_index_files(&mut self, id: ReconId) {
        self.look_for_sift_index(id);
        self.look_for_cluster_patches(id);
    }

    /// Whether a task running on `id` is the index-files build.
    pub(crate) fn building_index_files(&self, id: ReconId) -> bool {
        self.running_tasks().any(|task| {
            task.node == Some(id) && task.operation.name == Operation::BUILD_INDEX_FILES.name
        })
    }

    /// Why `id` cannot have its index files built, or `None` when it can.
    ///
    /// Asked by the step itself, so the menu entry and the task cannot disagree
    /// about when there is something to build from.
    pub(crate) fn build_index_files_refusal(&self, id: ReconId) -> Option<String> {
        self.busy_refusal(id)
            .or_else(|| self.sift_sources_refusal(id))
    }

    /// What makes `id`'s index files, as the sentence ending a refusal that
    /// wants them, with `made` the words for what the build makes there (`them`,
    /// `both`, `one`).
    ///
    /// Every refusal that names the build as its remedy ends on this, so they
    /// agree. It names the **first** step missing: when no image has a `.sift`
    /// file, *Build SIFT Files* before the build (or why the `.sift` files cannot
    /// be built), and otherwise the build alone, each entry under its present
    /// name. A busy node is not a reason here, as in [`Self::sift_files_remedy`].
    pub(crate) fn index_files_remedy(&self, id: ReconId, made: &str) -> String {
        let build = self.index_files_build_label(id);
        if !self.has_sift_sources(id) {
            let label = self.node(id).map_or("", |node| node.label.as_str());
            return match self.sift_files_lasting_refusal(id) {
                Some(why) => format!("No .sift file of {label} could be found to index. {why}"),
                None => format!(
                    "No .sift file of {label} could be found to index: {} and then {build} \
                     (the Index Files row in the Scene tree) make {made}.",
                    self.sift_files_build_label(id)
                ),
            };
        }
        format!("{build} (the Index Files row in the Scene tree) makes {made}.")
    }

    /// What the build entry is called for `id`: a first build when the node
    /// has neither file, a rebuild when it has either.
    pub(crate) fn index_files_build_label(&self, id: ReconId) -> &'static str {
        let none = self.sift_index_state(id) == IndexFileState::None
            && self.cluster_patches_state(id) == IndexFileState::None;
        match none {
            true => BUILD_INDEX_FILES,
            false => REBUILD_INDEX_FILES,
        }
    }

    /// Build `id`'s index files on a worker thread, through its workspace's
    /// cache: the SIFT index of its images and then the cluster patches made from
    /// that index, each written in the workspace at the path its key names.
    ///
    /// **An index that is there is kept when only the cluster patches are
    /// missing**: the build then makes them from the index that is there. Every
    /// other build writes both, so a node that has its two files builds both
    /// again, each in the place it was.
    pub(crate) fn start_build_index_files(&mut self, id: ReconId) -> Result<Option<u64>, String> {
        self.look_for_index_files(id);
        let outcome = self.build_index_files_job(id).and_then(|job| {
            self.start_background_task(Operation::BUILD_INDEX_FILES, id, job)
                .map(Some)
        });
        if let Err(message) = &outcome {
            self.action_log
                .fail(crate::action_log::Kind::Bench, message.clone());
        }
        outcome
    }

    /// The work a build does, as a closure that owns everything it reads.
    ///
    /// Separated from starting it for the reason every other operation's job is:
    /// the refusals and the plan are the state's to work out, and what crosses
    /// to the worker is one closure holding no reference into the scene.
    pub(crate) fn build_index_files_job(&self, id: ReconId) -> Result<Job, String> {
        if let Some(why) = self.build_index_files_refusal(id) {
            return Err(why);
        }
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let recon = &node.history.current().base;
        let kept = match self.cluster_patches_state(id) {
            IndexFileState::None => self.sift_index(id),
            IndexFileState::Current => None,
        };
        let plan = IndexFilesPlan {
            label: node.label.clone(),
            recon: Arc::clone(recon),
            cache: self.workspace_cache(&recon.workspace_dir),
            kept: kept.map(|index| index.found()),
        };
        Ok(Box::new(move |progress| build(plan, progress)))
    }

    /// Look for what an index-files build produced: the index it wrote, if it
    /// wrote one, and the cluster patches, if it wrote those.
    ///
    /// Neither is taken as the node's because the build just made it: each is
    /// looked for, so it is held only if the node's images and `.sift` files are
    /// still the ones it was built from. The other nodes of the workspace find
    /// them by looking, on the next frame that shows them or the next step that
    /// reads them.
    pub(crate) fn install_index_files(
        &mut self,
        id: ReconId,
        index: Option<PathBuf>,
        cluster_patches: Option<PathBuf>,
    ) {
        if let Some(index) = index {
            self.look_for_written_sift_index(id, &index);
        }
        if let Some(path) = cluster_patches {
            self.look_for_written_cluster_patches(id, &path);
        }
    }

    /// Forget both files of a node that has left the scene.
    pub(crate) fn forget_index_files(&mut self, id: ReconId) {
        self.forget_sift_index(id);
        self.forget_cluster_patches(id);
    }
}

/// Everything the build needs, owned.
struct IndexFilesPlan {
    /// The node's label, for the sentences.
    label: String,
    /// The images to index.
    recon: Arc<SfmrReconstruction>,
    /// The cache of their workspace, which writes both files.
    cache: WorkspaceCache,
    /// The index that is there already, when it is kept.
    kept: Option<FoundSiftIndex>,
}

/// The build: the index when none is kept, then the cluster patches from it.
///
/// A build that wrote its index and then stopped or failed in the cluster
/// patches still hands the index back, so the node holds the file that is now
/// on disk rather than the one it replaced.
fn build(plan: IndexFilesPlan, progress: &Progress<'_>) -> Finished {
    let IndexFilesPlan {
        label,
        recon,
        cache,
        kept,
    } = plan;
    let (written, index, cluster_share) = match kept {
        Some(index) => (None, index, *progress),
        None => {
            let [index_share, cluster_share] = progress.split([INDEX_SHARE, CLUSTER_SHARE]);
            let built = match cache.build_sift_index(&recon, &index_share) {
                Ok(built) => built,
                Err(WorkspaceCacheError::Cancelled) => return Finished::Cancelled,
                Err(why) => return Finished::Failed(why.to_string()),
            };
            let path = normalized(&built.path);
            let text = format!(
                "the SIFT index {} with {} descriptors of {} images",
                path.display(),
                built.forest.len(),
                built.forest.image_count().unwrap_or(0)
            );
            (Some((path, text)), built, cluster_share)
        }
    };
    let made = cache.build_cluster_patches(&recon, &index, &cluster_share);
    let (index_path, index_text) = written.unzip();
    match made {
        Ok(built) => {
            let path = normalized(&built.file.path);
            let patches = format!(
                "the cluster patches {} with {} clusters of {} members, {} not evaluated \
                 ({} of them with an affine shape elongated past {})",
                path.display(),
                built.file.clusters,
                built.file.members,
                built.not_evaluated,
                built.elongated,
                MAX_PATCH_ELONGATION
            );
            let text = match &index_text {
                Some(index_text) => {
                    format!("Built the index files of {label}: {index_text}, and {patches}")
                }
                None => format!(
                    "Built the index files of {label}: {patches}, from the SIFT index {} \
                     that was already there",
                    index.path.display()
                ),
            };
            Finished::IndexFiles {
                index: index_path,
                cluster_patches: Some(path),
                end: IndexFilesEnd::Built(text),
            }
        }
        Err(WorkspaceCacheError::Cancelled) => Finished::IndexFiles {
            index: index_path,
            cluster_patches: None,
            end: IndexFilesEnd::Cancelled,
        },
        Err(why) => Finished::IndexFiles {
            end: IndexFilesEnd::Failed(match &index_text {
                Some(index_text) => {
                    format!("Built {index_text}, and could not build the cluster patches: {why}")
                }
                None => format!("Could not build the cluster patches: {why}"),
            }),
            index: index_path,
            cluster_patches: None,
        },
    }
}
