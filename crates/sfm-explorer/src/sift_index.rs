// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index of a reconstruction: the `.kdf` of its workspace that a bench
//! search queries, how the viewer finds it, and what it holds of it per node.
//!
//! See `specs/gui/sift-index.md`. The index is named by a key of the node's
//! images and their `.sift` files ([`SiftIndexKey`]), so the file of a node is
//! there or it is not, and one that is there is an index of the node as it
//! stands. What is held here is one open forest per loaded node, since a bench
//! search is a step on that node's bench and every track on it queries the same
//! forest.
//!
//! The viewer never builds one behind the person's back. Opening is cheap --
//! a `.kdf` is opened without decoding a tree or a descriptor block
//! (`specs/core/features/lazy-kdforest-query.md`) -- so the node's index is
//! opened on sight when the file is there; building one reads every `.sift` of
//! the capture and is the first half of the background task that builds the
//! node's index files ([`crate::index_files`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use sfmtool_core::bench::{
    find_sift_index, SiftIndexKey, SiftIndexRows, SiftIndexSource, SIFT_INDEX_DIR_NAME,
};
use sfmtool_core::features::kdforest::{ImageKeypoints, KdfOpenOptions, LazyKdForestU8};
use sfmtool_core::progress::{Event, Level, Progress};
use sfmtool_core::SfmrReconstruction;

use crate::action_log::{Actor, Kind};
use crate::index_files::IndexFileState;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// One node's open SIFT index.
#[derive(Clone)]
pub(crate) struct SiftIndex {
    /// The `.kdf` it was opened from, as the tree and the wire name it.
    pub(crate) path: PathBuf,
    /// The key of the images and the features it is of, which were the node's
    /// when it was opened.
    pub(crate) key: SiftIndexKey,
    /// The forest itself.
    ///
    /// Behind an [`Arc`] because a search runs on a **worker**: the forest owns
    /// a query thread pool and a bounded decoded-block cache, so a task takes a
    /// clone of the handle rather than opening the file a second time and
    /// paying for a second cache.
    pub(crate) forest: Arc<LazyKdForestU8>,
    /// Which of the forest's rows is which of the node's images, by name. Made
    /// when the file is opened or built, and again when a version lands whose
    /// images are in another order.
    pub(crate) rows: Arc<SiftIndexRows>,
    /// How many images the index has a row for: those with a `.sift` file.
    pub(crate) images: usize,
}

impl SiftIndex {
    fn new(
        path: &Path,
        key: SiftIndexKey,
        forest: Arc<LazyKdForestU8>,
        recon: &SfmrReconstruction,
    ) -> Self {
        Self {
            path: normalized(path),
            key,
            rows: index_rows(&forest, recon),
            images: forest.image_count().unwrap_or(0),
            forest,
        }
    }

    /// How many descriptors the corpus holds.
    pub(crate) fn feature_count(&self) -> usize {
        self.forest.len()
    }

    /// The index as a job takes it to a worker.
    pub(crate) fn handle(&self) -> SiftIndexHandle {
        SiftIndexHandle {
            forest: Arc::clone(&self.forest),
            rows: Arc::clone(&self.rows),
        }
    }
}

/// What the last look for one node's index came to, and what says that it has
/// to be asked again.
#[derive(Clone)]
pub(crate) struct SiftIndexSlot {
    /// The index, or `None` where the look found none, which is remembered so
    /// that a panel's every frame is not a look on disk.
    index: Option<SiftIndex>,
    /// Whether a person closed the index, so that nothing looks for one until
    /// they open or build one.
    closed: bool,
    /// The node's images and where their `.sift` files are, in any order, as
    /// the look had them ([`image_set_digest`]).
    image_set: u64,
    /// The same in the node's order ([`image_fingerprint`]), which is what
    /// [`SiftIndex::rows`] is for.
    node_images: u64,
    /// The version the slot was last asked about, so a frame that pushed
    /// nothing costs a `u64` comparison.
    checked_at: u64,
}

impl SiftIndexSlot {
    fn new(index: Option<SiftIndex>, node: &SceneNode) -> Self {
        Self {
            index,
            closed: false,
            image_set: image_set_digest(node.recon()),
            node_images: image_fingerprint(node.recon()),
            checked_at: node.history.current_version().serial.as_u64(),
        }
    }
}

/// An open SIFT index and which of its rows is which of the node's images, as
/// a job that queries it holds them on its worker.
pub(crate) struct SiftIndexHandle {
    pub(crate) forest: Arc<LazyKdForestU8>,
    pub(crate) rows: Arc<SiftIndexRows>,
}

impl SiftIndexHandle {
    /// The form core's queries take, with every image's keypoints.
    pub(crate) fn source<'a>(&'a self, keypoints: &'a [ImageKeypoints]) -> SiftIndexSource<'a> {
        SiftIndexSource {
            forest: &self.forest,
            rows: &self.rows,
            keypoints,
        }
    }
}

/// Which row of `forest` is which image of `recon`, by name.
fn index_rows(forest: &LazyKdForestU8, recon: &SfmrReconstruction) -> Arc<SiftIndexRows> {
    Arc::new(SiftIndexRows::new(forest, &image_names(recon)))
}

/// The directory of `node`'s workspace that its index is in, where a build
/// writes it.
///
/// **The separators are this platform's, all of them.** A path the session was
/// handed can be spelled either way, and a path joined onto it reads in a hover
/// text, a reply and a log row as two conventions arguing. Rebuilding the path
/// from its components is what settles it: `Path::components` splits on both
/// separators and `PathBuf` re-joins with the platform's own.
pub(crate) fn index_directory(node: &SceneNode) -> PathBuf {
    normalized(&node.recon().workspace_dir.join(SIFT_INDEX_DIR_NAME))
}

/// `path` spelled with this platform's separator throughout.
///
/// Every path a node keeps goes through it: the node's own `.sfmr` path, set
/// where a node is made from a file and where a Save As re-points it, the
/// index-file paths it shows, and the paths a caller names to open,
/// which a native dialog or a wire caller can spell with either separator.
pub(crate) fn normalized(path: &Path) -> PathBuf {
    path.components().collect()
}

/// What looking on disk for a node's index came to.
pub(crate) struct Looked {
    /// The index, `None` where the workspace has none of the node's images, or
    /// why there is no telling, as a `.sift` file that cannot be read.
    pub(crate) index: Result<Option<SiftIndex>, String>,
    /// What the look warned of, as an index file under another's name.
    warnings: Vec<String>,
}

impl AppState {
    /// The SIFT index `id` holds open, or `None` when it holds none.
    pub(crate) fn sift_index(&self, id: ReconId) -> Option<&SiftIndex> {
        self.sift_indexes.get(&id)?.index.as_ref()
    }

    /// Which state `id`'s index is in: none, or current. An index is never
    /// stale, since the key it is found by is of the node's own images.
    pub(crate) fn sift_index_state(&self, id: ReconId) -> IndexFileState {
        match self.sift_index(id) {
            None => IndexFileState::None,
            Some(_) => IndexFileState::Current,
        }
    }

    /// Look for `id`'s index if nothing has yet, and again when the node's
    /// images, or the directory its `.sift` files are in, have moved since.
    ///
    /// Called through [`Self::refresh_index_files`], which is what Track View,
    /// the Scene tree and the first item put on a node's bench call, and which
    /// asks the same of the cluster-patches file after it. A look reads the
    /// metadata of each `.sift` file and opens a `.kdf` without decoding a tree
    /// or a descriptor block. It **builds nothing** and says nothing when there
    /// is no file: an index that is not there is the normal state of a
    /// workspace, not a refusal.
    ///
    /// The version serial is the cheap question and the image names and the
    /// `feature_prefix_dir` are the real one: a version that edits geometry
    /// leaves the node with the index it had, and so does one that puts the
    /// images in another order, which only changes which row is which image.
    /// One that adds, removes or renames an image, or moves where its `.sift`
    /// files are, gives the node another key, and undoing it gives the first
    /// one back with the file it names. The `.sift` files on disk are **not**
    /// read again outside this; a build and opening again are the two ways to
    /// ask about them.
    pub(crate) fn refresh_sift_index(&mut self, id: ReconId) {
        let Some(node) = self.scene.iter().find(|node| node.id == id) else {
            return;
        };
        let serial = node.history.current_version().serial.as_u64();
        let look = match self.sift_indexes.get_mut(&id) {
            None => true,
            Some(slot) if slot.checked_at == serial => return,
            Some(slot) => {
                slot.checked_at = serial;
                let recon = node.recon();
                let node_images = image_fingerprint(recon);
                if node_images == slot.node_images {
                    return;
                }
                slot.node_images = node_images;
                let image_set = image_set_digest(recon);
                if image_set == slot.image_set {
                    if let Some(index) = &mut slot.index {
                        index.rows = index_rows(&index.forest, recon);
                    }
                    false
                } else {
                    slot.image_set = image_set;
                    !slot.closed
                }
            }
        };
        if look {
            self.look_for_sift_index(id);
        } else {
            self.recheck_cluster_patches(id);
        }
    }

    /// Look on disk for `id`'s index and hold what is there.
    ///
    /// **The rows this writes are the viewer's.** Nobody asked for it: the look
    /// happens because something was put on the bench or because the tree
    /// drew a row, in the middle of the step that did it. Attributed to
    /// whoever was acting, it would be the last row that step wrote, and a
    /// wire reply that reports the step's own sentence would report this one
    /// instead.
    pub(crate) fn look_for_sift_index(&mut self, id: ReconId) {
        let Some(looked) = self.looked_for_sift_index(id) else {
            return;
        };
        let standing = self.action_log.actor();
        self.action_log.set_actor(Actor::Viewer);
        self.hold_looked(id, looked);
        self.action_log.set_actor(standing);
    }

    /// What is on disk for `id`'s index, holding nothing of it yet. `None` when
    /// the node is not loaded.
    pub(crate) fn looked_for_sift_index(&self, id: ReconId) -> Option<Looked> {
        let node = self.node(id)?;
        let recon = node.recon();
        let warnings = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Message {
                level: Level::Warn,
                text,
                ..
            } = event
            {
                let mut warnings = warnings.lock().unwrap_or_else(PoisonError::into_inner);
                warnings.push(text.to_string());
            }
        };
        let index = match find_sift_index(recon, &Progress::to(&sink)) {
            Ok(Ok(found)) => {
                let forest = Arc::new(found.forest);
                Ok(Some(SiftIndex::new(&found.path, found.key, forest, recon)))
            }
            Ok(Err(_)) => Ok(None),
            Err(e) => Err(format!("Cannot open the SIFT index of {}: {e}", node.label)),
        };
        let warnings = warnings
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        Some(Looked { index, warnings })
    }

    /// Hold what a look came to, and say in the Action Log what it opened,
    /// what it warned of and why it failed. A look that found nothing is
    /// remembered as one, so the rows' every frame is not another.
    pub(crate) fn hold_looked(&mut self, id: ReconId, looked: Looked) {
        for warning in looked.warnings {
            self.action_log.fail(Kind::Bench, warning);
        }
        match looked.index {
            Ok(Some(index)) => self.hold_opened(id, index),
            Ok(None) => self.hold_sift_index(id, None),
            Err(why) => {
                self.hold_sift_index(id, None);
                self.action_log.fail(Kind::Bench, why);
            }
        }
    }

    /// Hold `index` as `id`'s, which a person or a look opened, and say so.
    fn hold_opened(&mut self, id: ReconId, index: SiftIndex) {
        let label = self.node(id).map_or("", |node| node.label.as_str());
        let text = format!(
            "Opened the SIFT index of {label}: {} with {} descriptors",
            index.path.display(),
            index.feature_count()
        );
        self.hold_sift_index(id, Some(index));
        self.action_log.record(Kind::Bench, text);
    }

    /// Hold `index` as `id`'s, or that it has none. The cluster-patches file is
    /// judged against the index that is open, so it is judged again.
    pub(crate) fn hold_sift_index(&mut self, id: ReconId, index: Option<SiftIndex>) {
        let Some(node) = self.node(id) else {
            return;
        };
        let slot = SiftIndexSlot::new(index, node);
        self.sift_indexes.insert(id, slot);
        self.recheck_cluster_patches(id);
    }

    /// Let go of `id`'s index, and look for none until one is opened or built.
    pub(crate) fn close_sift_index(&mut self, id: ReconId) {
        self.hold_sift_index(id, None);
        if let Some(slot) = self.sift_indexes.get_mut(&id) {
            slot.closed = true;
        }
    }

    /// Open the `.kdf` at `path` as `id`'s SIFT index, wherever it is, kept
    /// spelled with this platform's separator whichever way the caller spelled
    /// it.
    ///
    /// **A file that is not an index of the node is refused**, by the key its
    /// own contents give ([`SiftIndexKey::of_index`]): one over other images,
    /// or over features extracted since, would answer a search about them.
    pub(crate) fn open_sift_index(&mut self, id: ReconId, path: PathBuf) -> Result<(), String> {
        let path = normalized(&path);
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let recon = node.recon();
        let forest = LazyKdForestU8::open(&path, KdfOpenOptions::default())
            .map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let key = SiftIndexKey::of(recon, &Progress::none())
            .map_err(|e| format!("Cannot tell which SIFT index is {}'s: {e}", node.label))?;
        let Some(key) = key.filter(|key| SiftIndexKey::of_index(&forest) == Some(*key)) else {
            return Err(format!(
                "{} is not a SIFT index of the images of {} as their .sift files are now.",
                path.display(),
                node.label
            ));
        };
        let index = SiftIndex::new(&path, key, Arc::new(forest), recon);
        self.hold_opened(id, index);
        Ok(())
    }

    /// Why there is nothing to index beside `id`, or `None` when there is.
    ///
    /// **Stats `.sift` paths** until it finds one, so a capture with features
    /// costs a single stat and one without costs one per image. Cheap enough to
    /// ask from a menu that is open, which is where the greying happens.
    ///
    /// Ends naming what makes the `.sift` files
    /// ([`Self::sift_files_remedy`]), since that is the step missing.
    pub(crate) fn sift_sources_refusal(&self, id: ReconId) -> Option<String> {
        let node = self.node(id)?;
        (!self.has_sift_sources(id)).then(|| {
            format!(
                "No .sift file of {} could be found, so there are no descriptors to index. {}",
                node.label,
                self.sift_files_remedy(id)
            )
        })
    }

    /// Whether any image of `id` has a `.sift` file where the node looks for
    /// it, `true` when it is not loaded. Stats as [`Self::sift_sources_refusal`]
    /// says.
    pub(crate) fn has_sift_sources(&self, id: ReconId) -> bool {
        let Some(node) = self.node(id) else {
            return true;
        };
        let recon = node.recon();
        (0..recon.image_set.images.len()).any(|image| recon.sift_path_for_image(image).is_file())
    }

    /// Why a search cannot query `id`'s index, or `None` when it can.
    ///
    /// The one place the state turns into a yes or a no for the search, so the
    /// greyed entry, the step and the wire all say it the same way.
    pub(crate) fn sift_index_search_refusal(&self, id: ReconId) -> Option<String> {
        self.sift_index(id).is_none().then(|| {
            format!(
                "No SIFT index is open. {}",
                self.index_files_remedy(id, "one")
            )
        })
    }

    /// Install an index a background build wrote for `id`.
    ///
    /// Asked for by its key, as a look on disk is, rather than taken as the
    /// node's because the build just made it: a build that raced an edit
    /// leaves the node with the index its images have now, if there is one.
    ///
    /// The other nodes of the workspace that a look found no index for look
    /// again, since the one that was built can be theirs.
    pub(crate) fn install_sift_index(
        &mut self,
        id: ReconId,
        path: &Path,
        key: SiftIndexKey,
        forest: Arc<LazyKdForestU8>,
    ) {
        let Some(node) = self.node(id) else {
            return;
        };
        let recon = node.recon();
        let directory = index_directory(node);
        match SiftIndexKey::of(recon, &Progress::none()) {
            Ok(Some(own)) if own == key => {
                let index = SiftIndex::new(path, key, forest, recon);
                self.hold_sift_index(id, Some(index));
            }
            _ => self.look_for_sift_index(id),
        }
        for node in &self.scene {
            if node.id != id && index_directory(node) == directory {
                let missed = |slot: &SiftIndexSlot| slot.index.is_none() && !slot.closed;
                if self.sift_indexes.get(&node.id).is_some_and(missed) {
                    self.sift_indexes.remove(&node.id);
                }
            }
        }
    }

    /// Look again for `id`'s index after a build wrote `.sift` files, which
    /// can give the node another key. A closed index stays closed.
    pub(crate) fn sift_index_sources_built(&mut self, id: ReconId) {
        if self.sift_indexes.get(&id).is_some_and(|slot| !slot.closed) {
            self.look_for_sift_index(id);
        }
    }

    /// Forget the index of a node that has left the scene.
    pub(crate) fn forget_sift_index(&mut self, id: ReconId) {
        self.sift_indexes.remove(&id);
    }
}

/// A digest of a reconstruction's image names, in its order, and of where its
/// `.sift` files are.
///
/// Touches no file, so a version that lands on a node costs this and nothing
/// else: only an image set that has gained, lost, renamed or reordered an
/// image, or a version that moved the workspace definition's
/// `feature_prefix_dir` (the switch *Build SIFT Files* makes, and its undo),
/// moves this value.
pub(crate) fn image_fingerprint(recon: &SfmrReconstruction) -> u64 {
    digest(recon, image_names(recon))
}

/// [`image_fingerprint`] with the names in one order whatever the
/// reconstruction's, so it moves with the images the index is of.
fn image_set_digest(recon: &SfmrReconstruction) -> u64 {
    let mut names = image_names(recon);
    names.sort_unstable();
    digest(recon, names)
}

fn image_names(recon: &SfmrReconstruction) -> Vec<&str> {
    let images = &recon.image_set.images;
    images.iter().map(|image| image.name.as_str()).collect()
}

fn digest(recon: &SfmrReconstruction, names: Vec<&str>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let contents = &recon.metadata.workspace.contents;
    contents.feature_prefix_dir.hash(&mut hasher);
    names.hash(&mut hasher);
    hasher.finish()
}
