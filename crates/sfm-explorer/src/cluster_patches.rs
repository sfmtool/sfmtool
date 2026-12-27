// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches of a reconstruction: the `.matches` of its workspace that
//! holds its SIFT index's features clustered into tracks and each cluster refined
//! into a patch, how the viewer finds it, and what it holds of it per node.
//!
//! See `specs/gui/index-files.md`. The file is named by a key of the SIFT index
//! of the node's images and of the build's settings
//! ([`ClusterPatchesKey`](sfmtool_core::bench::ClusterPatchesKey)), so the file
//! of a node is there or it is not, and one that is there is of the node as it
//! stands. As with the index ([`crate::sift_index`]), nobody opens or closes one:
//! what needs it looks for it in the workspace.
//!
//! A look reads what the file says of itself and none of its clusters. A step
//! that reads the clusters gets them from the workspace cache
//! ([`WorkspaceCache::cluster_patches`]), which keeps the last file in memory.
//! Neither builds one; the index-files build does ([`crate::index_files`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sfmtool_core::bench::CLUSTER_PATCHES_DIR_NAME;
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{ClusterPatchesLook, WorkspaceCache, WorkspaceCacheError};
use sfmtool_core::SfmrReconstruction;
use sfmtool_matches_format::MatchesData;

use crate::index_files::IndexFileState;
use crate::scene::{ReconId, SceneNode};
use crate::sift_index::{image_set_digest, normalized, on_look_threads, with_warnings};
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// One node's cluster-patches file, as a look found it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ClusterPatches {
    /// The `.matches`, as the tree and the wire name it.
    pub(crate) path: PathBuf,
    /// How many images it is over: those with a `.sift` file.
    pub(crate) images: usize,
    /// How many clusters it holds.
    pub(crate) clusters: usize,
    /// How many cluster members it holds.
    pub(crate) members: usize,
}

/// What the last look for one node's cluster patches came to, and what says
/// whether another look would come to something else.
pub(crate) struct ClusterPatchesSlot {
    /// The file, `None` where there is none, or the text of the error that kept
    /// the look from telling.
    found: Result<Option<ClusterPatches>, String>,
    /// The look, which knows the file it went by.
    look: ClusterPatchesLook,
    /// The node's images and where their `.sift` files are, as the look had them
    /// ([`image_set_digest`]).
    image_set: u64,
    /// The version the slot was last asked about, so a frame that pushed nothing
    /// costs a `u64` comparison and the stat of one path.
    checked_at: u64,
}

impl ClusterPatchesSlot {
    fn new(recon: &SfmrReconstruction, serial: u64, look: ClusterPatchesLook) -> Self {
        let found = match &look.found {
            Ok(found) => Ok(found.as_ref().ok().map(|file| ClusterPatches {
                path: normalized(&file.path),
                images: file.images,
                clusters: file.clusters,
                members: file.members,
            })),
            Err(error) => Err(error.to_string()),
        };
        Self {
            found,
            look,
            image_set: image_set_digest(recon),
            checked_at: serial,
        }
    }
}

/// The directory of `node`'s workspace that its cluster patches are in, where a
/// build writes them, spelled as [`crate::sift_index::index_directory`] is.
pub(crate) fn cluster_patches_directory(node: &SceneNode) -> PathBuf {
    normalized(&node.recon().workspace_dir.join(CLUSTER_PATCHES_DIR_NAME))
}

/// The cluster patches a job reads on its worker: the workspace's of the images
/// of a node as it was when the job was made.
pub(crate) struct ClusterPatchesHandle {
    cache: WorkspaceCache,
    recon: Arc<SfmrReconstruction>,
}

impl ClusterPatchesHandle {
    /// The clusters, or why they cannot be read, which includes that the file
    /// has gone since the job was made.
    pub(crate) fn read(&self, progress: &Progress<'_>) -> Result<Arc<MatchesData>, String> {
        match self.cache.cluster_patches(&self.recon, progress) {
            Ok(Ok(data)) => Ok(data),
            Ok(Err(_)) => Err("the workspace has none of these images any more".to_string()),
            Err(WorkspaceCacheError::Cancelled) => Err("cancelled".to_string()),
            Err(error) => Err(error.to_string()),
        }
    }
}

impl AppState {
    /// The cluster-patches file the last look for `id`'s found, or `None` when
    /// it found none.
    pub(crate) fn cluster_patches(&self, id: ReconId) -> Option<&ClusterPatches> {
        let found = &self.cluster_patches.get(&id)?.found;
        found.as_ref().ok()?.as_ref()
    }

    /// Which state `id`'s cluster patches are in: none, or current. They are
    /// never out of date, since the key they are found by is of the node's own
    /// images.
    pub(crate) fn cluster_patches_state(&self, id: ReconId) -> IndexFileState {
        match self.cluster_patches(id) {
            None => IndexFileState::None,
            Some(_) => IndexFileState::Current,
        }
    }

    /// Why the last look could not tell which cluster patches are `id`'s, or
    /// `None` when it could.
    pub(crate) fn cluster_patches_look_error(&self, id: ReconId) -> Option<String> {
        let node = self.node(id)?;
        let why = self.cluster_patches.get(&id)?.found.as_ref().err()?;
        Some(format!(
            "Cannot look for the cluster patches of {}: {why}",
            node.label
        ))
    }

    /// `id`'s cluster patches for a job to read, or `None` when the last look
    /// found none.
    pub(crate) fn cluster_patches_handle(&self, id: ReconId) -> Option<ClusterPatchesHandle> {
        self.cluster_patches(id)?;
        let recon = &self.node(id)?.history.current().base;
        Some(ClusterPatchesHandle {
            cache: self.workspace_cache(&recon.workspace_dir),
            recon: Arc::clone(recon),
        })
    }

    /// Look for `id`'s cluster patches where a panel's frame can afford to ask,
    /// by the rule of [`Self::refresh_sift_index`]: if nothing has yet, when the
    /// node's images or the directory its `.sift` files are in have moved, and
    /// when the file has appeared, gone or been written again.
    ///
    /// Called through [`Self::refresh_index_files`]. A frame in which nothing
    /// moved costs one stat for each node.
    pub(crate) fn refresh_cluster_patches(&mut self, id: ReconId) {
        let Some(node) = self.scene.iter().find(|node| node.id == id) else {
            return;
        };
        let serial = node.history.current_version().serial.as_u64();
        if let Some(slot) = self.cluster_patches.get_mut(&id) {
            if !slot.look.file_moved() {
                if slot.checked_at == serial {
                    return;
                }
                if slot.image_set == image_set_digest(node.recon()) {
                    slot.checked_at = serial;
                    return;
                }
            }
        }
        self.look_for_cluster_patches(id);
    }

    /// Look for `id`'s cluster patches again and hold what is there: what a step
    /// that reads them and a reply that reports them call first. It builds
    /// nothing, and says nothing when there is no file.
    pub(crate) fn look_for_cluster_patches(&mut self, id: ReconId) {
        self.look_and_hold_cluster_patches(id, None);
    }

    /// [`Self::look_for_cluster_patches`] after a task whose own row says that it
    /// wrote the file at `written`: that one gets no row that says it was found.
    pub(crate) fn look_for_written_cluster_patches(&mut self, id: ReconId, written: &Path) {
        self.look_and_hold_cluster_patches(id, Some(written));
    }

    /// The look runs on the threads of [`on_look_threads`], so the GUI thread can
    /// make it while a task keeps the global rayon pool busy.
    fn look_and_hold_cluster_patches(&mut self, id: ReconId, written: Option<&Path>) {
        let Some(node) = self.node(id) else {
            return;
        };
        let recon = node.recon();
        let cache = self.workspace_cache(&recon.workspace_dir);
        let (look, warned) = with_warnings(|progress| {
            on_look_threads(|| cache.look_for_cluster_patches(recon, progress))
        });
        let serial = node.history.current_version().serial.as_u64();
        let slot = ClusterPatchesSlot::new(recon, serial, look);
        let last = self.cluster_patches.get(&id);
        let held = last.and_then(|last| last.found.as_ref().ok()?.as_ref());
        let found = (slot.found.as_ref().ok())
            .and_then(Option::as_ref)
            .filter(|file| held != Some(*file) && written != Some(file.path.as_path()))
            .map(|file| {
                format!(
                    "Found the cluster patches of {}: {} with {} clusters",
                    node.label,
                    file.path.display(),
                    file.clusters
                )
            });
        let failed_anew = slot.found.as_ref().err() != last.and_then(|l| l.found.as_ref().err());
        self.cluster_patches.insert(id, slot);
        let failed = self.cluster_patches_look_error(id).filter(|_| failed_anew);
        self.log_look(warned, found, failed);
    }

    /// Read `id`'s cluster patches whole, on the calling thread's behalf, or say
    /// why they cannot be read. For *Resect Image*, which runs on the GUI thread:
    /// the parallel part, the look, runs on the threads of [`on_look_threads`].
    pub(crate) fn read_cluster_patches(&self, id: ReconId) -> Result<Arc<MatchesData>, String> {
        let handle = self
            .cluster_patches_handle(id)
            .ok_or("the workspace has none of these images")?;
        on_look_threads(|| handle.read(&Progress::none()))
    }

    /// Forget the cluster patches of a node that has left the scene.
    pub(crate) fn forget_cluster_patches(&mut self, id: ReconId) {
        self.cluster_patches.remove(&id);
    }
}
