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
//! use, the refusals of the build, the build's plan and job, and the look that
//! opens both on sight.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sfmtool_core::bench::{build_sift_index, BuildSiftIndexError, BuiltSiftIndex, SiftIndexKey};
use sfmtool_core::features::kdforest::LazyKdForestU8;
use sfmtool_core::patch::cluster_refine::MAX_PATCH_ELONGATION;
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;

use crate::background::{Finished, IndexFilesEnd, Job, Operation};
use crate::cluster_patches::{self, ClusterPlan};
use crate::scene::{ReconId, SceneNode};
use crate::sift_index::normalized;
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// Which state one of a node's index files is in.
///
/// `none` is a node with no file open; `current` is a file that answers for the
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
    /// Look for `id`'s index files if nothing has yet, and re-derive their
    /// states when the node's image set, or the index the cluster patches
    /// are judged against, has moved.
    ///
    /// What Track View, the Scene tree and the first item put on a node's bench
    /// call. It builds nothing and says nothing when there is no file.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId) {
        self.refresh_sift_index(id);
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

    /// The directory the SIFT Index row's *Open...* dialog for `id` opens in:
    /// that of the `.kdf` the node holds open, else the workspace's index
    /// directory where there is one, else that of the node's own file.
    ///
    /// `None`, leaving the platform's dialog where it last was, for a node
    /// with none of these, which only a test makes.
    pub(crate) fn sift_index_dialog_directory(&self, id: ReconId) -> Option<PathBuf> {
        if let Some(index) = self.sift_index(id) {
            return self.index_file_dialog_directory(id, Some(&index.path));
        }
        let indexes = crate::sift_index::index_directory(self.node(id)?);
        match indexes.is_dir() {
            true => std::path::absolute(indexes).ok(),
            false => self.index_file_dialog_directory(id, None),
        }
    }

    /// The directory the Cluster Patches row's *Open...* dialog for `id` opens
    /// in: that of the `.matches` open beside the node, else that of the
    /// node's own file, where a build writes the cluster patches.
    ///
    /// `None` as [`Self::sift_index_dialog_directory`] is.
    pub(crate) fn cluster_patches_dialog_directory(&self, id: ReconId) -> Option<PathBuf> {
        let open = self.cluster_patches(id).map(|file| file.path.as_path());
        self.index_file_dialog_directory(id, open)
    }

    /// The directory of `open`, made absolute, else the node's file
    /// directory.
    ///
    /// Absolute because a path the session was handed can be relative, and
    /// the Windows native dialog does not open in a relative directory
    /// ([`SceneNode::file_directory`]).
    fn index_file_dialog_directory(&self, id: ReconId, open: Option<&Path>) -> Option<PathBuf> {
        let beside = open
            .and_then(|path| std::path::absolute(path).ok())
            .and_then(|path| path.parent().map(Path::to_path_buf));
        beside.or_else(|| self.node(id).and_then(SceneNode::file_directory))
    }

    /// Build `id`'s index files on a worker thread: the SIFT index of its
    /// images, written in its workspace at the path its key names, then its
    /// cluster-patches file from that index, written beside the `.sfmr`; and
    /// open both.
    ///
    /// **An open index is kept when only the cluster patches are not current.**
    /// When the node holds the workspace's index of its images and the
    /// cluster-patches file is not current, the build skips the index and makes
    /// the cluster patches from the one that is open. Every other build writes
    /// both, so a node whose two files are current rebuilds both, each in the
    /// place it was.
    pub(crate) fn start_build_index_files(&mut self, id: ReconId) -> Result<Option<u64>, String> {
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
            Some(open)
                if keep && open.path == normalized(&open.key.index_path(&recon.workspace_dir)) =>
            {
                IndexSource::Keep {
                    path: open.path.clone(),
                    forest: Arc::clone(&open.forest),
                }
            }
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
    /// Each is judged by the rule an opened file is, rather than taken as the
    /// node's because the build just made it.
    pub(crate) fn install_index_files(
        &mut self,
        id: ReconId,
        index: Option<WrittenIndex>,
        cluster_patches: Option<PathBuf>,
    ) {
        if let Some(index) = index {
            self.install_sift_index(id, &index.path, index.key, index.forest);
        }
        if let Some(path) = cluster_patches {
            self.install_cluster_patches(id, path);
        }
    }

    /// Open `id`'s index files: the named files, or, where a path is not named,
    /// the workspace's SIFT index of the node's images and the cluster patches
    /// beside its `.sfmr`.
    ///
    /// A named file has to open, and a named index has to be one of the node's
    /// images, and the step is refused naming it when it does not. A file that
    /// is not named is opened when it is there, and reads `none` when it is
    /// not. Opening again is how a person asks about files that changed on disk
    /// under a running viewer, since the viewer does not watch them. Refused
    /// when neither file is there.
    pub(crate) fn open_index_files(
        &mut self,
        id: ReconId,
        sift_index: Option<PathBuf>,
        cluster_patches: Option<PathBuf>,
    ) -> Result<(), String> {
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let label = node.label.clone();
        let named_patches = cluster_patches.is_some();
        let patches = cluster_patches
            .or_else(|| cluster_patches::cluster_patches_path(node).filter(|p| p.is_file()));
        // The index first: the cluster patches are judged against it.
        if let Some(path) = sift_index {
            self.open_sift_index(id, path)?;
        } else if let Some(looked) = self.looked_for_sift_index(id) {
            if matches!(looked.index, Ok(None)) && patches.is_none() {
                return Err(match self.index_files_home_refusal(id) {
                    Some(why) => why,
                    None => format!("No index file of {label} is there to open."),
                });
            }
            self.hold_looked(id, looked);
        }
        match patches {
            Some(path) => {
                if let Err(why) = self.open_cluster_patches(id, path) {
                    if named_patches {
                        return Err(why);
                    }
                    self.cluster_patches.insert(id, None);
                    self.action_log.fail(crate::action_log::Kind::Bench, why);
                }
            }
            None => {
                self.cluster_patches.insert(id, None);
            }
        }
        Ok(())
    }

    /// Let go of both of `id`'s index files, leaving the files where they
    /// are.
    ///
    /// Remembered, so the next frame that draws the rows does not open them
    /// again; they are opened again by a build or by opening. Refused when
    /// neither is open.
    pub(crate) fn close_index_files(&mut self, id: ReconId) -> Result<(), String> {
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let label = node.label.clone();
        let paths: Vec<String> = [
            self.sift_index(id)
                .map(|index| index.path.display().to_string()),
            self.cluster_patches(id)
                .map(|file| file.path.display().to_string()),
        ]
        .into_iter()
        .flatten()
        .collect();
        if paths.is_empty() {
            return Err(format!("No index file is open beside {label}."));
        }
        self.close_sift_index(id);
        self.cluster_patches.insert(id, None);
        self.action_log.record(
            crate::action_log::Kind::Bench,
            format!("Closed the index files of {label}: {}", paths.join(", ")),
        );
        Ok(())
    }

    /// Forget both files of a node that has left the scene.
    pub(crate) fn forget_index_files(&mut self, id: ReconId) {
        self.forget_sift_index(id);
        self.forget_cluster_patches(id);
    }
}

/// A SIFT index a build wrote, open, as the frame installs it.
pub(crate) struct WrittenIndex {
    pub(crate) path: PathBuf,
    pub(crate) key: SiftIndexKey,
    pub(crate) forest: Arc<LazyKdForestU8>,
}

/// Where the index the cluster patches are made from comes from.
enum IndexSource {
    /// Built by this job, of this value's images, and then opened.
    Build(Arc<SfmrReconstruction>),
    /// The index the node already holds open.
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
/// patches still hands the index back, so the node opens the file that is now
/// on disk rather than going on showing the one it replaced.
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
                path: path.clone(),
                key,
                forest: Arc::clone(&forest),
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
