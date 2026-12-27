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
//! What is held here per loaded node is the outcome of the last look
//! ([`SiftIndexSlot`]), with the open forest, so that the next look reads
//! nothing again that has not changed. The rule for when it is looked for again
//! is on [`AppState::refresh_sift_index`] and [`AppState::look_for_sift_index`].
//!
//! The viewer never builds one behind the person's back. A look is cheap beside
//! a build, which reads every `.sift` of the capture and is the first half of
//! the background task that builds the node's index files
//! ([`crate::index_files`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::SystemTime;

use rayon::prelude::*;
use sfmtool_core::bench::{
    SiftIndexAbsent, SiftIndexKey, SiftIndexRows, SiftIndexSource, SIFT_INDEX_DIR_NAME,
};
use sfmtool_core::features::kdforest::{ImageKeypoints, LazyKdForestU8};
use sfmtool_core::progress::{Event, Level, Progress};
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
    /// The forest itself.
    ///
    /// Behind an [`Arc`] because a search runs on a **worker**: the forest owns
    /// a query thread pool and a bounded decoded-block cache, so a task takes a
    /// clone of the handle rather than opening the file a second time and
    /// paying for a second cache.
    pub(crate) forest: Arc<LazyKdForestU8>,
    /// Which of the forest's rows is which of the node's images, by name. Made
    /// when the file is found or built, and again when a version lands whose
    /// images are in another order.
    pub(crate) rows: Arc<SiftIndexRows>,
    /// How many images the index has a row for: those with a `.sift` file.
    pub(crate) images: usize,
}

impl SiftIndex {
    fn new(path: &Path, forest: Arc<LazyKdForestU8>, recon: &SfmrReconstruction) -> Self {
        Self {
            path: normalized(path),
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

/// What a look for an index found, or the text of the error that kept it from
/// telling, such as a `.sift` file that cannot be read.
type Found = Result<Result<SiftIndex, SiftIndexAbsent>, String>;

/// What the last look for one node's index came to, and what it saw on disk,
/// which says whether another look would come to something else.
#[derive(Clone)]
pub(crate) struct SiftIndexSlot {
    found: Found,
    /// The key it looked by. `None` where there was none to look by: no image
    /// had a `.sift` file, the workspace had no index directory, or a `.sift`
    /// file could not be read.
    key: Option<SiftIndexKey>,
    /// Every image's `.sift` file as it was ([`sift_files_digest`]).
    sift_files: u64,
    /// The file the key names, whether or not it is there, or without a key the
    /// workspace's index directory.
    watched: Watched,
    /// The node's images and where their `.sift` files are, in any order, as
    /// the look had them ([`image_set_digest`]).
    image_set: u64,
    /// The same in the node's order ([`image_fingerprint`]), which is what
    /// [`SiftIndex::rows`] is for.
    node_images: u64,
    /// The version the slot was last asked about, so a frame that pushed
    /// nothing costs a `u64` comparison and the stat of one path.
    checked_at: Option<u64>,
}

impl SiftIndexSlot {
    fn index(&self) -> Option<&SiftIndex> {
        self.found.as_ref().ok()?.as_ref().ok()
    }

    /// The outcome of the look, as a run that queries the index takes it.
    pub(crate) fn into_found(self) -> Found {
        self.found
    }

    /// The same outcome for `recon`, whose images are the ones that were looked
    /// for, matching the index's rows to them again where they are in another
    /// order.
    fn matched_to(mut self, recon: &SfmrReconstruction) -> Self {
        let node_images = image_fingerprint(recon);
        if node_images != self.node_images {
            self.node_images = node_images;
            if let Ok(Ok(index)) = &mut self.found {
                index.rows = index_rows(&index.forest, recon);
            }
        }
        self
    }

    /// An index a build has just written of the images of `recon`, whose
    /// `.sift` files were as `sift_files` says when the build began to read
    /// them.
    pub(crate) fn built(
        recon: &SfmrReconstruction,
        sift_files: u64,
        path: &Path,
        key: SiftIndexKey,
        forest: Arc<LazyKdForestU8>,
    ) -> Self {
        Self {
            found: Ok(Ok(SiftIndex::new(path, forest, recon))),
            key: Some(key),
            sift_files,
            watched: Watched::at(path.to_path_buf()),
            image_set: image_set_digest(recon),
            node_images: image_fingerprint(recon),
            checked_at: None,
        }
    }
}

/// What the file system says of a path without opening it: when it was last
/// written and its length, or `None` where nothing is there.
type Stamp = Option<(Option<SystemTime>, u64)>;

fn stamp(path: &Path) -> Stamp {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.modified().ok(), metadata.len()))
}

/// A path and what was there at a look.
#[derive(Clone, PartialEq, Eq)]
struct Watched {
    path: PathBuf,
    seen: Stamp,
}

impl Watched {
    fn at(path: PathBuf) -> Self {
        let seen = stamp(&path);
        Self { path, seen }
    }

    /// Whether what is there now is something else.
    fn moved(&self) -> bool {
        stamp(&self.path) != self.seen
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
fn on_look_threads<T: Send>(work: impl FnOnce() -> T + Send) -> T {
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

/// A digest of where every `.sift` file of `recon` is, when each was last
/// written and its length, whatever the order of the images.
///
/// It opens no file. A file written again with the same length within one tick
/// of the file system's clock is the change it does not see. It runs on the
/// threads of [`on_look_threads`].
pub(crate) fn sift_files_digest(recon: &SfmrReconstruction) -> u64 {
    use std::hash::{Hash, Hasher};
    let of_image = |image| {
        let path = recon.sift_path_for_image(image);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        stamp(&path).hash(&mut hasher);
        path.hash(&mut hasher);
        hasher.finish()
    };
    on_look_threads(|| {
        (0..recon.image_set.images.len())
            .into_par_iter()
            .map(of_image)
            .reduce(|| 0, u64::wrapping_add)
    })
}

/// Look in its workspace for the SIFT index of the images of `recon`, as
/// [`sfmtool_core::bench::find_sift_index`] does, reading again only what has
/// changed since `last`, what an earlier look for a node's index came to.
///
/// It always stats every `.sift` file and the file the key names. With both as
/// they were it reads nothing. With the `.sift` files as they were, the key is
/// the one `last` had and only the index file is opened. Otherwise the key is
/// computed again, from the metadata of every `.sift` file, which `progress`
/// counts; an index of the same key stays open. A look that failed is repeated
/// in full.
///
/// The states are read before what they are the states of, so a file that
/// changes during the look is seen by the next one.
///
/// A cancelled `progress` can come out as a failed look.
///
/// All of it runs on the threads of [`on_look_threads`], core's read of the
/// `.sift` files for the key included, so the GUI thread can call it while a
/// task keeps the global rayon pool busy.
pub(crate) fn look(
    recon: &SfmrReconstruction,
    last: Option<&SiftIndexSlot>,
    progress: &Progress<'_>,
) -> SiftIndexSlot {
    on_look_threads(|| look_here(recon, last, progress))
}

/// [`look`], on the calling thread and its pool.
fn look_here(
    recon: &SfmrReconstruction,
    last: Option<&SiftIndexSlot>,
    progress: &Progress<'_>,
) -> SiftIndexSlot {
    let sift_files = sift_files_digest(recon);
    let last = last.filter(|last| last.found.is_ok());
    let unchanged = last.filter(|last| last.sift_files == sift_files);
    if let Some(last) = unchanged.filter(|last| !last.watched.moved()) {
        return last.clone().matched_to(recon);
    }
    let directory = Watched::at(recon.workspace_dir.join(SIFT_INDEX_DIR_NAME));
    let key = match unchanged.and_then(|last| last.key) {
        Some(key) => Ok(Ok(key)),
        None => SiftIndexKey::to_look_for(recon, progress),
    };
    let slot = |found, key, watched| SiftIndexSlot {
        found,
        key,
        sift_files,
        watched,
        image_set: image_set_digest(recon),
        node_images: image_fingerprint(recon),
        checked_at: None,
    };
    let key = match key {
        Ok(Ok(key)) => key,
        Ok(Err(absent)) => return slot(Ok(Err(absent)), None, directory),
        Err(e) => return slot(Err(e.to_string()), None, directory),
    };
    let watched = Watched::at(key.index_path(&recon.workspace_dir));
    let held = last.filter(|last| last.key == Some(key) && last.watched == watched);
    let found = match held.and_then(SiftIndexSlot::index) {
        Some(index) => Ok(Ok(SiftIndex {
            rows: index_rows(&index.forest, recon),
            ..index.clone()
        })),
        None => match key.open_index(&recon.workspace_dir, progress) {
            Ok(Some(found)) => {
                let forest = Arc::new(found.forest);
                Ok(Ok(SiftIndex::new(&found.path, forest, recon)))
            }
            Ok(None) => Ok(Err(SiftIndexAbsent::NotBuilt)),
            Err(e) => Err(e.to_string()),
        },
    };
    slot(found, Some(key), watched)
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
/// index-file paths it shows, and the cluster-patches path a caller names to
/// open, which a native dialog or a wire caller can spell with either separator.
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
    /// step that reads the index, a menu or a tooltip that goes by it, as it
    /// opens, and a wire reply that reports it ask with
    /// [`Self::look_for_sift_index`].
    ///
    /// A version that edits geometry leaves the node with the index it had, and
    /// so does one that puts the images in another order, which only changes
    /// which row is which image. One that adds, removes or renames an image, or
    /// moves where its `.sift` files are, gives the node another key, and
    /// undoing it gives the first one back with the file it names.
    pub(crate) fn refresh_sift_index(&mut self, id: ReconId) {
        let Some(node) = self.scene.iter().find(|node| node.id == id) else {
            return;
        };
        let serial = Some(node.history.current_version().serial.as_u64());
        let look = match self.sift_indexes.get(&id) {
            None => true,
            Some(slot) if slot.watched.moved() => true,
            Some(slot) if slot.checked_at == serial => return,
            Some(slot) => {
                let recon = node.recon();
                slot.node_images != image_fingerprint(recon)
                    && slot.image_set != image_set_digest(recon)
            }
        };
        if look {
            self.look_for_sift_index(id);
            return;
        }
        if let Some(slot) = self.sift_indexes.remove(&id) {
            let mut slot = slot.matched_to(node.recon());
            slot.checked_at = serial;
            self.sift_indexes.insert(id, slot);
        }
        self.recheck_cluster_patches(id);
    }

    /// Look for `id`'s index again and hold what is there ([`look`]): what a
    /// step that reads the index and a reply that reports it call first, so
    /// that what they go by is what a run from Python would find.
    ///
    /// It stats each `.sift` file and reads one only when some have changed. It
    /// **builds nothing** and says nothing when there is no file: an index that
    /// is not there is the normal state of a workspace, not a refusal.
    pub(crate) fn look_for_sift_index(&mut self, id: ReconId) {
        let Some(node) = self.node(id) else {
            return;
        };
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
        let last = self.sift_indexes.get(&id);
        let slot = look(node.recon(), last, &Progress::to(&sink));
        let warnings = warnings
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        self.hold_looked(id, slot, warnings);
    }

    /// Hold what a look came to, and say in the Action Log what is new in it:
    /// an index that was not held, what the look `warned` of and why it failed.
    ///
    /// **The rows this writes are the viewer's.** Nobody asked for the look: it
    /// happens in the middle of a step or a frame. Attributed to whoever was
    /// acting, it would be the last row that step wrote, and a wire reply that
    /// reports the step's own sentence would report this one instead.
    fn hold_looked(&mut self, id: ReconId, slot: SiftIndexSlot, warned: Vec<String>) {
        let Some(node) = self.node(id) else {
            return;
        };
        let last = self.sift_indexes.get(&id);
        let new_index = slot.index().filter(|index| {
            let held = last.and_then(SiftIndexSlot::index);
            !held.is_some_and(|held| Arc::ptr_eq(&held.forest, &index.forest))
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

        let standing = self.action_log.actor();
        self.action_log.set_actor(Actor::Viewer);
        for warning in warned {
            self.action_log.fail(Kind::Bench, warning);
        }
        if let Some(text) = found {
            self.action_log.record(Kind::Bench, text);
        }
        if let Some(why) = self.sift_index_look_error(id).filter(|_| failed_anew) {
            self.action_log.fail(Kind::Bench, why);
        }
        self.action_log.set_actor(standing);
    }

    /// Hold `slot` as what is known of `id`'s index. The cluster-patches file
    /// is judged against the index, so it is judged again.
    fn hold_sift_index(&mut self, id: ReconId, mut slot: SiftIndexSlot) {
        let Some(node) = self.node(id) else {
            return;
        };
        slot.checked_at = Some(node.history.current_version().serial.as_u64());
        self.sift_indexes.insert(id, slot);
        self.recheck_cluster_patches(id);
    }

    /// What a run on a worker looks for `id`'s index with ([`look`]): a clone
    /// of what is held, for [`look`]'s `last`.
    pub(crate) fn held_sift_index(&self, id: ReconId) -> Option<SiftIndexSlot> {
        self.sift_indexes.get(&id).cloned()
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
        if self.sift_index(id).is_some() {
            return None;
        }
        Some(self.sift_index_look_error(id).unwrap_or_else(|| {
            let label = self.node(id).map_or("", |node| node.label.as_str());
            format!(
                "The workspace has no SIFT index of the images of {label}. {}",
                self.index_files_remedy(id, "one")
            )
        }))
    }

    /// Hold the index a background build wrote for `id`, or look for the one
    /// the node has now where its images or their `.sift` files are no longer
    /// the ones the build read.
    ///
    /// The other nodes of the workspace find it by looking, on the next frame
    /// that shows them or the next step that reads it.
    pub(crate) fn install_sift_index(&mut self, id: ReconId, built: SiftIndexSlot) {
        let Some(node) = self.node(id) else {
            return;
        };
        if sift_files_digest(node.recon()) == built.sift_files {
            let slot = built.matched_to(node.recon());
            self.hold_sift_index(id, slot);
        } else {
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
