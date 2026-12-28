// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index of a reconstruction: the `.kdf` of its workspace that a bench
//! search queries, how the viewer finds it, and what it holds of it per node.
//!
//! See `specs/gui/sift-index.md`. The index is named by a key of the node's
//! images and their `.sift` files ([`SiftIndexKey`]), so the file of a node is
//! there or it is not, and one that is there is an index of the node as it
//! stands. Nobody opens or closes one: whatever needs the index looks for it in
//! the workspace, as a run of an op from Python or `sfm xform` does, and finds
//! the same file they do.
//!
//! The open index is the workspace cache's ([`AppState::workspace_cache`]), one
//! for every node and run that has the same images. What is held here per loaded
//! node is the outcome of the last look ([`SiftIndexSlot`]), for the panels to
//! show. The rule for when it is looked for again is on
//! [`AppState::refresh_sift_index`] and [`AppState::look_for_sift_index`].
//!
//! A look builds nothing. An index that is missing is built by a run of an op
//! that reads it (`crate::state::edits::run_op`) and by a bench step that does
//! ([`crate::index_files::IndexFilesRequest`]), through the same cache, and by the
//! background task that builds the node's index files ([`crate::index_files`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use sfmtool_core::bench::{FoundSiftIndex, SiftIndexAbsent, SiftIndexKey, SIFT_INDEX_DIR_NAME};
use sfmtool_core::features::kdforest::LazyKdForestU8;
use sfmtool_core::progress::{Event, Level, Progress};
use sfmtool_core::workspace::cache::{SiftIndexLook, WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::SfmrReconstruction;

use crate::action_log::{Actor, Kind};
use crate::index_files::IndexFileState;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// One node's SIFT index, as a look found it.
#[derive(Clone)]
pub(crate) struct SiftIndex {
    /// The `.kdf` it was read from, as the tree and the wire name it.
    pub(crate) path: PathBuf,
    /// The key it was found by, which names the cluster patches made from it.
    pub(crate) key: SiftIndexKey,
    /// The forest itself, shared with the workspace cache, the other nodes with
    /// the same images and the runs that query it: it owns a query thread pool
    /// and a bounded decoded-block cache, so nothing opens the file a second
    /// time.
    pub(crate) forest: Arc<LazyKdForestU8>,
    /// How many images the index has a row for: those with a `.sift` file.
    pub(crate) images: usize,
}

impl SiftIndex {
    fn new(found: &FoundSiftIndex) -> Self {
        let forest = Arc::clone(&found.forest);
        Self {
            path: normalized(&found.path),
            key: found.key,
            images: forest.image_count().unwrap_or(0),
            forest,
        }
    }

    /// How many descriptors the corpus holds.
    pub(crate) fn feature_count(&self) -> usize {
        self.forest.len()
    }

    /// The file and the open forest, as the workspace cache takes them.
    pub(crate) fn found(&self) -> FoundSiftIndex {
        FoundSiftIndex {
            path: self.path.clone(),
            key: self.key,
            forest: Arc::clone(&self.forest),
        }
    }
}

/// What a look for an index found, or the text of the error that kept it from
/// telling, such as a `.sift` file that cannot be read.
type Found = Result<Result<SiftIndex, SiftIndexAbsent>, String>;

/// What the last look for one node's index came to, and what says whether
/// another look would come to something else.
///
/// The workspace cache keeps what makes the next look cheap, the key of the
/// `.sift` files as they were and the open forest
/// ([`WorkspaceCache::look_for_sift_index`]); this is what a panel shows between
/// two looks.
pub(crate) struct SiftIndexSlot {
    found: Found,
    /// The look, which knows the file it went by.
    look: SiftIndexLook,
    /// The node's images and where their `.sift` files are, in any order, as
    /// the look had them ([`image_set_digest`]).
    image_set: u64,
    /// The version the slot was last asked about, so a frame that pushed
    /// nothing costs a `u64` comparison and the stat of one path.
    checked_at: Option<u64>,
}

impl SiftIndexSlot {
    fn new(recon: &SfmrReconstruction, look: SiftIndexLook) -> Self {
        let found = match &look.found {
            Ok(Ok(found)) => Ok(Ok(SiftIndex::new(found))),
            Ok(Err(absent)) => Ok(Err(*absent)),
            Err(error) => Err(error.to_string()),
        };
        Self {
            found,
            look,
            image_set: image_set_digest(recon),
            checked_at: None,
        }
    }

    fn index(&self) -> Option<&SiftIndex> {
        self.found.as_ref().ok()?.as_ref().ok()
    }
}

/// How many threads a look reads files on.
const LOOK_THREADS: usize = 8;

/// Run `work`, whose parallel loops then run on threads that only looks use.
///
/// A look is made on the GUI thread too, and a loop of the global rayon pool
/// waits there until one of the pool's threads is free, which can be as long as
/// a run on the pool lasts. These threads do nothing but look, so a look waits
/// at most for another one.
pub(crate) fn on_look_threads<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static THREADS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let threads = THREADS.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(LOOK_THREADS)
            .thread_name(|i| format!("sift-index-look-{i}"))
            .build()
            .ok()
    });
    match threads {
        Some(threads) => threads.install(work),
        // The system gave no thread: the global pool's have to do.
        None => work(),
    }
}

/// Look in its workspace for the SIFT index of the images of `recon` through
/// `cache`, which reads again only what has changed since its last look and
/// builds nothing ([`WorkspaceCache::look_for_sift_index`]).
///
/// All of it runs on the threads of [`on_look_threads`], core's read of the
/// `.sift` files for the key included, so the GUI thread can call it while a
/// task keeps the global rayon pool busy.
fn look(
    cache: &WorkspaceCache,
    recon: &SfmrReconstruction,
    progress: &Progress<'_>,
) -> SiftIndexLook {
    on_look_threads(|| cache.look_for_sift_index(recon, progress))
}

/// What `work` gives, and the warnings it reported.
pub(crate) fn with_warnings<T>(work: impl FnOnce(&Progress<'_>) -> T) -> (T, Vec<String>) {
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
    let done = work(&Progress::to(&sink));
    let warnings = warnings.into_inner();
    (done, warnings.unwrap_or_else(PoisonError::into_inner))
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
/// index-file paths it shows.
pub(crate) fn normalized(path: &Path) -> PathBuf {
    path.components().collect()
}

impl AppState {
    /// The SIFT index the last look for `id`'s found, or `None` when it found
    /// none.
    pub(crate) fn sift_index(&self, id: ReconId) -> Option<&SiftIndex> {
        self.sift_indexes.get(&id)?.index()
    }

    /// Which state `id`'s index is in: none, or current. An index is never
    /// stale, since the key it is found by is of the node's own images.
    pub(crate) fn sift_index_state(&self, id: ReconId) -> IndexFileState {
        match self.sift_index(id) {
            None => IndexFileState::None,
            Some(_) => IndexFileState::Current,
        }
    }

    /// Why the last look could not tell which index is `id`'s, or `None` when
    /// it could.
    pub(crate) fn sift_index_look_error(&self, id: ReconId) -> Option<String> {
        let node = self.node(id)?;
        let why = self.sift_indexes.get(&id)?.found.as_ref().err()?;
        Some(format!(
            "Cannot look for the SIFT index of {}: {why}",
            node.label
        ))
    }

    /// Look for `id`'s index where a panel's frame can afford to ask: if
    /// nothing has yet, when the node's images or the directory its `.sift`
    /// files are in have moved, and when the index file has appeared, gone or
    /// been written again.
    ///
    /// Called through [`Self::refresh_index_files`], by every frame that shows
    /// something of the index and by the first item put on a node's bench. A
    /// frame in which nothing moved costs one stat for each node. The `.sift`
    /// files are not asked about here, since that is a stat for each image; a
    /// menu or a tooltip that goes by the index, as it opens, a wire reply that
    /// reports it and the end of a task that asked for it ask with
    /// [`Self::look_for_sift_index`].
    ///
    /// A version that edits geometry leaves the node with the index it had, and
    /// so does one that puts the images in another order. One that adds, removes
    /// or renames an image, or moves where its `.sift` files are, gives the node
    /// another key, and undoing it gives the first one back with the file it names.
    pub(crate) fn refresh_sift_index(&mut self, id: ReconId) {
        let Some(node) = self.scene.iter().find(|node| node.id == id) else {
            return;
        };
        let serial = Some(node.history.current_version().serial.as_u64());
        let look = match self.sift_indexes.get(&id) {
            None => true,
            Some(slot) if slot.look.index_moved() => true,
            Some(slot) if slot.checked_at == serial => return,
            Some(slot) => slot.image_set != image_set_digest(node.recon()),
        };
        if look {
            self.look_for_sift_index(id);
            return;
        }
        if let Some(slot) = self.sift_indexes.get_mut(&id) {
            slot.checked_at = serial;
        }
    }

    /// Look for `id`'s index again and hold what is there ([`look`],
    /// [`Self::look_for_index_files`]): what a run from Python would find.
    ///
    /// It stats each `.sift` file and reads one only when some have changed. It
    /// **builds nothing** and says nothing when there is no file: an index that
    /// is not there is the normal state of a workspace, not a refusal.
    pub(crate) fn look_for_sift_index(&mut self, id: ReconId) {
        self.look_and_hold(id, None);
    }

    /// [`Self::look_for_sift_index`] after a task whose own row says that it
    /// wrote the index at `written`: that one gets no row that says it was found.
    pub(crate) fn look_for_written_sift_index(&mut self, id: ReconId, written: &Path) {
        self.look_and_hold(id, Some(written));
    }

    fn look_and_hold(&mut self, id: ReconId, written: Option<&Path>) {
        let Some(node) = self.node(id) else {
            return;
        };
        let recon = node.recon();
        let cache = self.workspace_cache(&recon.workspace_dir);
        let (look, warnings) = with_warnings(|progress| look(&cache, recon, progress));
        let slot = SiftIndexSlot::new(recon, look);
        self.hold_looked(id, slot, warnings, written);
    }

    /// Hold what a look came to, and say in the Action Log what is new in it:
    /// an index that was not held and is not the one at `written`, what the look
    /// `warned` of and why it failed.
    fn hold_looked(
        &mut self,
        id: ReconId,
        slot: SiftIndexSlot,
        warned: Vec<String>,
        written: Option<&Path>,
    ) {
        let Some(node) = self.node(id) else {
            return;
        };
        let last = self.sift_indexes.get(&id);
        let new_index = slot.index().filter(|index| {
            let held = last.and_then(SiftIndexSlot::index);
            !held.is_some_and(|held| Arc::ptr_eq(&held.forest, &index.forest))
                && written != Some(index.path.as_path())
        });
        let found = new_index.map(|index| {
            format!(
                "Found the SIFT index of {}: {} with {} descriptors",
                node.label,
                index.path.display(),
                index.feature_count()
            )
        });
        let failed_anew = slot.found.as_ref().err() != last.and_then(|l| l.found.as_ref().err());
        self.hold_sift_index(id, slot);
        let failed = self.sift_index_look_error(id).filter(|_| failed_anew);
        self.log_look(warned, found, failed);
    }

    /// Say in the Action Log what is new in a look for an index file: what it
    /// `warned` of, the file it `found` and why it `failed`.
    ///
    /// **The rows this writes are the viewer's.** Nobody asked for the look: it
    /// happens in the middle of a step or a frame. Attributed to whoever was
    /// acting, it would be the last row that step wrote, and a wire reply that
    /// reports the step's own sentence would report this one instead.
    pub(crate) fn log_look(
        &mut self,
        warned: Vec<String>,
        found: Option<String>,
        failed: Option<String>,
    ) {
        let standing = self.action_log.actor();
        self.action_log.set_actor(Actor::Viewer);
        for warning in warned {
            self.action_log.fail(Kind::Bench, warning);
        }
        if let Some(text) = found {
            self.action_log.record(Kind::Bench, text);
        }
        if let Some(why) = failed {
            self.action_log.fail(Kind::Bench, why);
        }
        self.action_log.set_actor(standing);
    }

    /// Hold `slot` as what is known of `id`'s index.
    fn hold_sift_index(&mut self, id: ReconId, mut slot: SiftIndexSlot) {
        let Some(node) = self.node(id) else {
            return;
        };
        slot.checked_at = Some(node.history.current_version().serial.as_u64());
        self.sift_indexes.insert(id, slot);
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

    /// Forget the index of a node that has left the scene, and the workspace
    /// caches that no other node of the scene uses, with the files they hold
    /// open.
    pub(crate) fn forget_sift_index(&mut self, id: ReconId) {
        self.sift_indexes.remove(&id);
        let others = self.scene.iter().filter(|node| node.id != id);
        let used: Vec<&Path> = others
            .map(|node| node.recon().workspace_dir.as_path())
            .collect();
        (self.workspace_caches.get_mut()).retain(|cache| used.iter().any(|dir| cache.is_of(dir)));
    }

    /// The cache of the workspace at `workspace_dir`, one for all the nodes of
    /// it, so that they share an open SIFT index. Its photographs are
    /// [`AppState::photographs`].
    pub(crate) fn workspace_cache(&self, workspace_dir: &Path) -> WorkspaceCache {
        let mut caches = self.workspace_caches.borrow_mut();
        let of_it = |cache: &&WorkspaceCache| {
            Arc::ptr_eq(cache.photographs(), &self.photographs) && cache.is_of(workspace_dir)
        };
        if let Some(cache) = caches.iter().find(of_it) {
            return cache.clone();
        }
        let photographs = Arc::clone(&self.photographs);
        let options = WorkspaceCacheOptions::default();
        let cache = WorkspaceCache::new(workspace_dir, photographs, options);
        caches.push(cache.clone());
        cache
    }
}

/// A digest of a reconstruction's image names, whatever their order, and of where
/// its `.sift` files are.
///
/// Touches no file, so a version that lands on a node costs this and nothing
/// else: only an image set that has gained, lost or renamed an image, or a version
/// that moved the workspace definition's `feature_prefix_dir` (the switch *Build
/// SIFT Files* makes, and its undo), moves this value.
pub(crate) fn image_set_digest(recon: &SfmrReconstruction) -> u64 {
    use std::hash::{Hash, Hasher};
    let images = recon.image_set.images.iter();
    let mut names: Vec<&str> = images.map(|image| image.name.as_str()).collect();
    names.sort_unstable();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let contents = &recon.metadata.workspace.contents;
    contents.feature_prefix_dir.hash(&mut hasher);
    names.hash(&mut hasher);
    hasher.finish()
}
