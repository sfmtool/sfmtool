// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The index files of a reconstruction: the two files that a bench search
//! reads, and the one background operation that builds both.
//!
//! See `specs/gui/index-files.md`. The two are the SIFT index its workspace has
//! of its images, in `.sfm-sift-indexes/` ([`crate::sift_index`]), and its
//! cluster-patches file, `<stem>-cluster-patches.matches` beside its `.sfmr`
//! ([`crate::cluster_patches`]). The second is made from the first, so they are
//! built by one operation, *Build Index Files*, and each has its own state
//! beside the node. This module holds what belongs to the pair: the state word both
//! use, the refusals of the build, the build's plan and job, and the look for
//! both.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sfmtool_core::bench::{build_sift_index, BuildSiftIndexError, BuiltSiftIndex};
use sfmtool_core::features::kdforest::LazyKdForestU8;
use sfmtool_core::patch::cluster_refine::MAX_PATCH_ELONGATION;
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;

use crate::background::{Finished, IndexFilesEnd, Job, Operation};
use crate::cluster_patches::{self, ClusterPlan};
use crate::scene::{ReconId, SceneNode};
use crate::sift_index::{normalized, sift_files_digest, SiftIndexSlot};
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// Which state one of a node's index files is in.
///
/// `none` is a node with no file; `current` is a file that answers for the
/// node as it stands; a cluster-patches file that does not is `stale`
/// ([`crate::cluster_patches`]). A SIFT index is `none` or `current`
/// ([`crate::sift_index`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexFileState {
    None,
    Current,
    Stale,
}

impl IndexFileState {
    /// The word the rows and the wire all use.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Current => "current",
            Self::Stale => "stale",
        }
    }
}

/// Why a stage of the build handed back nothing, which is the two ways it can
/// end without its file.
pub(crate) enum Stopped {
    Cancelled,
    Failed(String),
}

/// What a node with no path on disk is told when it is asked for its index
/// files. The cluster patches are what needs the `.sfmr` file; the SIFT index
/// goes in the workspace.
pub(crate) fn unsaved_refusal(node: &SceneNode) -> String {
    format!(
        "Save {} first: the cluster patches are written beside the .sfmr file.",
        node.label
    )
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
    /// ([`Self::refresh_sift_index`]), and re-derive the state of the cluster
    /// patches when the node's image set, or the index they are judged against,
    /// has moved.
    ///
    /// What Track View, the Scene tree and the first item put on a node's bench
    /// call. It builds nothing and says nothing when there is no file.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId) {
        self.refresh_sift_index(id);
        self.refresh_cluster_patches(id);
    }

    /// Look for `id`'s index files as they are on disk now
    /// ([`Self::look_for_sift_index`]): what a step that reads them calls as it
    /// starts, a panel when a menu or a tooltip that goes by them opens, and a
    /// reply that reports them.
    pub(crate) fn look_for_index_files(&mut self, id: ReconId) {
        self.look_for_sift_index(id);
        self.refresh_cluster_patches(id);
    }

    /// Whether a task running on `id` is the index-files build.
    pub(crate) fn building_index_files(&self, id: ReconId) -> bool {
        self.running_tasks().any(|task| {
            task.node == Some(id) && task.operation.name == Operation::BUILD_INDEX_FILES.name
        })
    }

    /// Why there is nowhere to put what a build of `id`'s index files writes,
    /// or `None` when there is.
    pub(crate) fn index_files_home_refusal(&self, id: ReconId) -> Option<String> {
        let node = self.node(id)?;
        node.path.is_none().then(|| unsaved_refusal(node))
    }

    /// Why `id` cannot have its index files built, or `None` when it can.
    ///
    /// Asked by the step itself, so the menu entry and the task cannot disagree
    /// about when there is something to build from.
    pub(crate) fn build_index_files_refusal(&self, id: ReconId) -> Option<String> {
        self.busy_refusal(id)
            .or_else(|| self.index_files_home_refusal(id))
            .or_else(|| self.sift_sources_refusal(id))
    }

    /// What makes `id`'s index files, as the sentence ending a refusal that
    /// wants them, with `made` the words for what the build makes there (`it`,
    /// `both`, `one`).
    ///
    /// Every refusal that names the build as its remedy ends on this, so they
    /// agree. It names the **first** step missing: saving the node when it has
    /// no path, then, when no image has a `.sift` file, *Build SIFT Files*
    /// before the build (or why the `.sift` files cannot be built), and
    /// otherwise the build alone, each entry under its present name. A busy node
    /// is not a reason here, as in [`Self::sift_files_remedy`].
    pub(crate) fn index_files_remedy(&self, id: ReconId, made: &str) -> String {
        if let Some(why) = self.index_files_home_refusal(id) {
            return why;
        }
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

    /// The directory the Cluster Patches row's *Open...* dialog for `id` opens
    /// in: that of the `.matches` open beside the node, else that of the
    /// node's own file, where a build writes the cluster patches.
    ///
    /// Absolute because a path the session was handed can be relative, and
    /// the Windows native dialog does not open in a relative directory
    /// ([`SceneNode::file_directory`]). `None`, leaving the platform's dialog
    /// where it last was, for a node with neither, which only a test makes.
    pub(crate) fn cluster_patches_dialog_directory(&self, id: ReconId) -> Option<PathBuf> {
        let beside = self
            .cluster_patches(id)
            .and_then(|file| std::path::absolute(&file.path).ok())
            .and_then(|path| path.parent().map(Path::to_path_buf));
        beside.or_else(|| self.node(id).and_then(SceneNode::file_directory))
    }

    /// Build `id`'s index files on a worker thread: the SIFT index of its
    /// images, written in its workspace at the path its key names, then its
    /// cluster-patches file from that index, written beside the `.sfmr`; and
    /// read both back.
    ///
    /// **An index that is there is kept when only the cluster patches are not
    /// current.** When the workspace has the index of the node's images and the
    /// cluster-patches file is not current, the build skips the index and makes
    /// the cluster patches from the one that is there. Every other build writes
    /// both, so a node whose two files are current rebuilds both, each in the
    /// place it was.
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
        let keep = self.cluster_patches_state(id) != IndexFileState::Current;
        let index = match self.sift_index(id) {
            Some(index) if keep => IndexSource::Keep {
                path: index.path.clone(),
                forest: Arc::clone(&index.forest),
            },
            _ => IndexSource::Build(Arc::clone(recon)),
        };
        let plan = IndexFilesPlan {
            label: node.label.clone(),
            index,
            cluster: ClusterPlan::of(node, &self.photographs)?,
        };
        Ok(Box::new(move |progress| build(plan, progress)))
    }

    /// Install what an index-files build produced: the index it wrote, if it
    /// wrote one, and the cluster-patches file, if it wrote that.
    ///
    /// Neither is taken as the node's because the build just made it: the index
    /// is held only if the node's images and `.sift` files are still the ones it
    /// was built from, and the cluster patches are judged as an opened file is.
    pub(crate) fn install_index_files(
        &mut self,
        id: ReconId,
        index: Option<WrittenIndex>,
        cluster_patches: Option<PathBuf>,
    ) {
        if let Some(index) = index {
            self.install_sift_index(id, index.slot);
        }
        if let Some(path) = cluster_patches {
            self.install_cluster_patches(id, path);
        }
    }

    /// Forget both files of a node that has left the scene.
    pub(crate) fn forget_index_files(&mut self, id: ReconId) {
        self.forget_sift_index(id);
        self.forget_cluster_patches(id);
    }
}

/// A SIFT index a build wrote, as the frame installs it.
pub(crate) struct WrittenIndex {
    pub(crate) path: PathBuf,
    /// The index as a look would have found it.
    pub(crate) slot: SiftIndexSlot,
}

/// Where the index the cluster patches are made from comes from.
enum IndexSource {
    /// Built by this job, of this value's images.
    Build(Arc<SfmrReconstruction>),
    /// The index that is there already.
    Keep {
        path: PathBuf,
        forest: Arc<LazyKdForestU8>,
    },
}

/// Everything the build needs, owned.
struct IndexFilesPlan {
    /// The node's label, for the sentences.
    label: String,
    index: IndexSource,
    cluster: ClusterPlan,
}

/// The build: the index when it is not kept, then the cluster patches from it.
///
/// A build that wrote its index and then stopped or failed in the cluster
/// patches still hands the index back, so the node holds the file that is now
/// on disk rather than the one it replaced.
fn build(plan: IndexFilesPlan, progress: &Progress<'_>) -> Finished {
    let IndexFilesPlan {
        label,
        index,
        cluster,
    } = plan;
    let (written, index_path, forest, cluster_share) = match index {
        IndexSource::Keep { path, forest } => (None, path, forest, *progress),
        IndexSource::Build(recon) => {
            let [index_share, cluster_share] = progress.split([INDEX_SHARE, CLUSTER_SHARE]);
            // Before the build reads them, so that a file written meanwhile is
            // seen when the index is installed.
            let sift_files = sift_files_digest(&recon);
            let built = match build_sift_index(&recon, &index_share) {
                Ok(built) => built,
                Err(BuildSiftIndexError::Cancelled) => return Finished::Cancelled,
                Err(why) => return Finished::Failed(why.to_string()),
            };
            let BuiltSiftIndex {
                path,
                key,
                forest,
                descriptors,
                images,
            } = built;
            let path = normalized(&path);
            let text = format!(
                "the SIFT index {} with {descriptors} descriptors of {images} images",
                path.display()
            );
            let forest = Arc::new(forest);
            let index = WrittenIndex {
                slot: SiftIndexSlot::built(&recon, sift_files, &path, key, Arc::clone(&forest)),
                path: path.clone(),
            };
            (Some((index, text)), path, forest, cluster_share)
        }
    };
    let made = cluster_patches::build(cluster, &forest, &index_path, &cluster_share);
    let (index, index_text) = written.unzip();
    match made {
        Ok(summary) => {
            let patches = format!(
                "the cluster patches {} with {} clusters of {} members, {} not evaluated \
                 ({} of them with an affine shape elongated past {})",
                summary.path.display(),
                summary.clusters,
                summary.members,
                summary.not_evaluated,
                summary.elongated,
                MAX_PATCH_ELONGATION
            );
            let text = match &index_text {
                Some(index_text) => {
                    format!("Built the index files of {label}: {index_text}, and {patches}")
                }
                None => format!(
                    "Built the index files of {label}: {patches}, from the SIFT index {} \
                     that was already there",
                    index_path.display()
                ),
            };
            Finished::IndexFiles {
                index,
                cluster_patches: Some(summary.path),
                end: IndexFilesEnd::Built(text),
            }
        }
        Err(Stopped::Cancelled) => Finished::IndexFiles {
            index,
            cluster_patches: None,
            end: IndexFilesEnd::Cancelled,
        },
        Err(Stopped::Failed(why)) => Finished::IndexFiles {
            end: IndexFilesEnd::Failed(match &index_text {
                Some(index_text) => {
                    format!("Built {index_text}, and could not build the cluster patches: {why}")
                }
                None => format!("Could not build the cluster patches: {why}"),
            }),
            index,
            cluster_patches: None,
        },
    }
}
