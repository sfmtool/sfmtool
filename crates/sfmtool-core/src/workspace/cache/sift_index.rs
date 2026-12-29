// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index in the workspace cache: the look for the one of a
//! reconstruction's images, which reads again only what has changed; the open
//! forests and keypoints that looks share; and the build of what is missing.

use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, SystemTime};

use rayon::prelude::*;

use super::{WorkspaceCache, WorkspaceCacheError};
use crate::bench::{
    build_sift_index_with, read_sift_index_keypoints, BuildSiftIndexError, FoundSiftIndex,
    SiftIndexAbsent, SiftIndexKey, SiftIndexRows, SiftIndexSource, SIFT_INDEX_DIR_NAME,
};
use crate::features::kdforest::{ImageKeypoints, KdfError, LazyKdForestU8};
use crate::features::sift::{
    build_sift_files, BuildSiftFilesError, BuildSiftFilesOptions, SiftParams, SFMTOOL_FEATURE_TOOL,
};
use crate::progress::{Cancelled, Progress};
use crate::workspace::{has_image_to_gray, COLMAP_TOOL, OPENCV_TOOL};
use crate::{progress_status, progress_warn, ObservationSource, SfmrReconstruction};

/// The phase of [`WorkspaceCache::sift_index`] that extracts the `.sift` files
/// that are not there. It is open only while that is done, so a surface can
/// name the cache that a run is building by it.
pub const BUILD_SIFT_FEATURES_PHASE: &str = "build SIFT features";

/// The phase of [`WorkspaceCache::sift_index`] that builds an index that is not
/// there, open only while that is done.
pub const BUILD_SIFT_INDEX_PHASE: &str = "build SIFT index";

/// The phase of [`WorkspaceCache::sift_index`] that looks for the index, which
/// every request opens.
pub const FIND_SIFT_INDEX_PHASE: &str = "find the SIFT index";

/// The part of the bar that [`WorkspaceCache::sift_index_and_rest`] and
/// [`WorkspaceCache::cluster_patches_and_rest`] give a build. No run has been
/// timed for it: extracting the features of a capture takes longer than most runs
/// over them.
pub(super) const BUILD_SHARE: f32 = 0.75;

/// How a build that extracts features too divides its part of the bar between
/// them and the index. On 17 images of 270 x 480 the index is about a tenth of
/// the two. Exact in `f32`, so that a finished bar reaches its end.
const FEATURES_AND_INDEX: [f32; 2] = [0.875, 0.125];

/// How many keys are kept for the states of `.sift` files they were computed
/// from. One is a hash and a key, so this bounds only what a workspace whose
/// files keep changing would add up to.
const KEPT_KEYS: usize = 64;

/// How often a request that waits for another build looks whether its own caller
/// has cancelled it.
const WAIT_POLL: Duration = Duration::from_millis(50);

/// A [`KdfError`] met reading an index or a `.sift` file, which is not
/// copyable, shared so that a [`WorkspaceCacheError`] is. Two are equal when
/// they say the same.
#[derive(Clone, Debug)]
pub struct SiftIndexError(Arc<KdfError>);

impl SiftIndexError {
    /// The error.
    pub fn error(&self) -> &KdfError {
        &self.0
    }
}

impl PartialEq for SiftIndexError {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_string() == other.0.to_string()
    }
}

impl Eq for SiftIndexError {}

impl fmt::Display for SiftIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl From<KdfError> for WorkspaceCacheError {
    fn from(error: KdfError) -> Self {
        match error {
            KdfError::Cancelled(_) => Self::Cancelled,
            error => Self::SiftIndex(SiftIndexError(Arc::new(error))),
        }
    }
}

impl From<BuildSiftFilesError> for WorkspaceCacheError {
    fn from(error: BuildSiftFilesError) -> Self {
        match error {
            BuildSiftFilesError::Cancelled => Self::Cancelled,
            error => Self::SiftFiles(error),
        }
    }
}

impl From<BuildSiftIndexError> for WorkspaceCacheError {
    fn from(error: BuildSiftIndexError) -> Self {
        match error {
            BuildSiftIndexError::Cancelled => Self::Cancelled,
            error => Self::BuildSiftIndex(error),
        }
    }
}

/// What the file system says of a path without opening it: when it was last
/// written and its length, or `None` where nothing is there.
pub(super) type Stamp = Option<(Option<SystemTime>, u64)>;

pub(super) fn stamp(path: &Path) -> Stamp {
    let metadata = std::fs::metadata(path).ok()?;
    Some((metadata.modified().ok(), metadata.len()))
}

/// What [`WorkspaceCache::look_for_sift_index`] came to.
#[derive(Clone)]
pub struct SiftIndexLook {
    /// The index, or why there is none, or what kept the look from telling, such
    /// as a `.sift` file that cannot be read.
    pub found: Result<Result<FoundSiftIndex, SiftIndexAbsent>, WorkspaceCacheError>,
    /// The file that the images' key names, or the workspace's index directory
    /// where there is no key to look by.
    watched: PathBuf,
    /// What was there.
    seen: Stamp,
}

impl SiftIndexLook {
    /// Whether the index file this look went by has appeared, gone or been
    /// written again since, at the cost of one stat. A change of a `.sift` file
    /// is not seen, which takes another look.
    pub fn index_moved(&self) -> bool {
        stamp(&self.watched) != self.seen
    }
}

/// A SIFT index and what a search of it needs, for the reconstruction it was
/// asked for. The forest and the keypoints are shared with every other holder.
#[derive(Clone)]
pub struct OpenSiftIndex {
    index: FoundSiftIndex,
    rows: SiftIndexRows,
    keypoints: Arc<Vec<ImageKeypoints>>,
}

impl OpenSiftIndex {
    /// The form core's descriptor searches take.
    pub fn source(&self) -> SiftIndexSource<'_> {
        SiftIndexSource {
            forest: &self.index.forest,
            rows: &self.rows,
            keypoints: &self.keypoints,
        }
    }

    /// The file, its key and the open forest.
    pub fn index(&self) -> &FoundSiftIndex {
        &self.index
    }
}

/// What a [`WorkspaceCache`] keeps of the workspace's SIFT indexes.
#[derive(Default)]
pub(super) struct SiftIndexes {
    kept: Mutex<Kept>,
    /// Whether a build is under way.
    building: Mutex<bool>,
    built: Condvar,
}

impl fmt::Debug for SiftIndexes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SiftIndexes")
            .field("open", &self.open_count())
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Kept {
    /// The key of each state of `.sift` files ([`sift_files_digest`]), the
    /// newest last.
    keys: Vec<(u64, SiftIndexKey)>,
    /// The most recently asked for last.
    open: Vec<OpenForest>,
    /// Files whose contents are not what their name says, as they were, so that
    /// each is opened and warned of once.
    misnamed: Vec<(SiftIndexKey, Stamp)>,
}

/// One open index.
struct OpenForest {
    key: SiftIndexKey,
    /// The file as it was when it was opened.
    seen: Stamp,
    /// The forest, also after [`Self::kept`] has dropped it, so that an index
    /// that someone still holds is not opened a second time.
    forest: Weak<LazyKdForestU8>,
    /// The cache's own hold of it, for the most recently asked for.
    kept: Option<Arc<LazyKdForestU8>>,
    /// Every image's keypoints, and the images and files they were read for
    /// ([`keypoints_digest`]).
    keypoints: Option<(u64, Arc<Vec<ImageKeypoints>>)>,
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl SiftIndexes {
    fn key(&self, sift_files: u64) -> Option<SiftIndexKey> {
        let kept = lock(&self.kept);
        let (_, key) = kept.keys.iter().find(|(state, _)| *state == sift_files)?;
        Some(*key)
    }

    fn keep_key(&self, sift_files: u64, key: SiftIndexKey) {
        let mut kept = lock(&self.kept);
        kept.keys.retain(|(state, _)| *state != sift_files);
        kept.keys.push((sift_files, key));
        let over = kept.keys.len().saturating_sub(KEPT_KEYS);
        kept.keys.drain(..over);
    }

    fn is_misnamed(&self, key: SiftIndexKey, seen: &Stamp) -> bool {
        lock(&self.kept).misnamed.contains(&(key, *seen))
    }

    fn keep_misnamed(&self, key: SiftIndexKey, seen: Stamp) {
        let mut kept = lock(&self.kept);
        kept.misnamed.retain(|(other, _)| *other != key);
        kept.misnamed.push((key, seen));
    }

    /// The open forest of `key`, when the file is still as it was when it was
    /// opened. It becomes the most recently asked for of the `limit` kept.
    fn forest(&self, key: SiftIndexKey, seen: &Stamp, limit: usize) -> Option<Arc<LazyKdForestU8>> {
        let mut kept = lock(&self.kept);
        let at = (kept.open.iter()).position(|open| open.key == key && open.seen == *seen)?;
        let forest = kept.open[at].forest.upgrade()?;
        let mut open = kept.open.remove(at);
        open.kept = Some(Arc::clone(&forest));
        kept.open.push(open);
        keep_newest(&mut kept.open, limit);
        Some(forest)
    }

    /// Keep `forest`, just opened from the file `seen`, and answer it, or the
    /// one that another thread opened from the same file meanwhile.
    fn keep_forest(
        &self,
        key: SiftIndexKey,
        seen: Stamp,
        forest: Arc<LazyKdForestU8>,
        limit: usize,
    ) -> Arc<LazyKdForestU8> {
        if let Some(open) = self.forest(key, &seen, limit) {
            return open;
        }
        let mut kept = lock(&self.kept);
        kept.open.retain(|open| open.key != key);
        kept.open.push(OpenForest {
            key,
            seen,
            forest: Arc::downgrade(&forest),
            kept: Some(Arc::clone(&forest)),
            keypoints: None,
        });
        keep_newest(&mut kept.open, limit);
        forest
    }

    fn keypoints(&self, key: SiftIndexKey, of: u64) -> Option<Arc<Vec<ImageKeypoints>>> {
        let kept = lock(&self.kept);
        let open = kept.open.iter().find(|open| open.key == key)?;
        let (held, keypoints) = open.keypoints.as_ref()?;
        (*held == of).then(|| Arc::clone(keypoints))
    }

    fn keep_keypoints(&self, key: SiftIndexKey, of: u64, keypoints: &Arc<Vec<ImageKeypoints>>) {
        let mut kept = lock(&self.kept);
        let open = kept.open.iter_mut().find(|open| open.key == key);
        if let Some(open) = open.filter(|open| open.kept.is_some()) {
            open.keypoints = Some((of, Arc::clone(keypoints)));
        }
    }

    /// How many indexes the cache itself keeps open.
    pub(super) fn open_count(&self) -> usize {
        let kept = lock(&self.kept);
        kept.open.iter().filter(|open| open.kept.is_some()).count()
    }

    /// Wait until no other request builds, and have the next one wait for this.
    pub(super) fn start_building(
        &self,
        progress: &Progress<'_>,
    ) -> Result<Building<'_>, Cancelled> {
        let mut building = lock(&self.building);
        if *building {
            progress_status!(progress, "Waiting for another build of index files");
        }
        while *building {
            progress.check_cancel()?;
            (building, _) = (self.built.wait_timeout(building, WAIT_POLL))
                .unwrap_or_else(PoisonError::into_inner);
        }
        progress.check_cancel()?;
        *building = true;
        Ok(Building(self))
    }
}

/// Let go of the forests and the keypoints beyond the `limit` most recently
/// asked for, and forget those that nobody holds.
fn keep_newest(open: &mut Vec<OpenForest>, limit: usize) {
    let over = open.len().saturating_sub(limit);
    for old in &mut open[..over] {
        old.kept = None;
        old.keypoints = None;
    }
    open.retain(|open| open.forest.strong_count() > 0);
}

/// The one build under way, over when this is dropped, however it ended.
pub(super) struct Building<'a>(&'a SiftIndexes);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        *lock(&self.0.building) = false;
        self.0.built.notify_all();
    }
}

impl WorkspaceCache {
    /// The workspace's SIFT index of the images of `recon` that have a `.sift`
    /// file, with the keypoints it is searched with, or why there is none.
    ///
    /// Where [`WorkspaceCacheOptions::build_missing`](super::WorkspaceCacheOptions::build_missing)
    /// is on, what is missing is built first: the `.sift` file of each image that
    /// has none, with the settings the reconstruction records, and then the
    /// index. A `.sift` file that is there is left as it is, also one older than
    /// its photograph. Where the reconstruction records another feature tool than
    /// `sfmtool`, nothing is extracted: the files of that tool that are there are
    /// used, and where no image has one the request fails. The images without a
    /// file are left out, with a warning through `progress`, where others have one
    /// and where the reconstruction records settings that no `.sift` file is
    /// written from.
    ///
    /// One request of a cache builds at a time. Another one that has to build
    /// waits, and then finds what the first one built, or builds it where the
    /// first was cancelled. A request that finds its index does not wait. Both
    /// builds use the rayon pool, so this is not for a call from inside a
    /// parallel loop.
    ///
    /// `progress` gets the phase `find the SIFT index`, and
    /// [`BUILD_SIFT_FEATURES_PHASE`] and [`BUILD_SIFT_INDEX_PHASE`] for what is
    /// built. A cancelled request keeps the `.sift` files it wrote and leaves no
    /// partial file, so the next one does the rest.
    ///
    /// # Errors
    ///
    /// [`WorkspaceCacheError::FeaturesOfAnotherTool`]; the photograph of an image
    /// without a `.sift` file that cannot be read, before anything is extracted
    /// where the photograph is not there; a `.sift` file or
    /// an index that is damaged; another workspace's reconstruction; and
    /// [`WorkspaceCacheError::Cancelled`]. A workspace that cannot be written is
    /// no error: the answer is [`SiftIndexAbsent::NotWritable`], with a warning
    /// that names the file.
    pub fn sift_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<OpenSiftIndex, SiftIndexAbsent>, WorkspaceCacheError> {
        Ok(self.request(recon, progress, 1.0)?.0)
    }

    /// [`Self::sift_index`], and what is left of `progress`'s range for the work
    /// that follows: the last quarter where something was built, and all of it
    /// where nothing was. Whether a request builds is known only once it has
    /// looked, so a caller cannot divide the range before it.
    ///
    /// # Errors
    ///
    /// Those of [`Self::sift_index`].
    #[allow(clippy::type_complexity)]
    pub fn sift_index_and_rest<'p>(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'p>,
    ) -> Result<(Result<OpenSiftIndex, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError> {
        self.request(recon, progress, BUILD_SHARE)
    }

    /// Whether [`Self::sift_index`] would build something for `recon` as the
    /// workspace is now, for a caller that decides where to run the request. It
    /// costs a [`Self::look_for_sift_index`] and one stat for each image. An error
    /// of the look is none of this answer's: the request meets it at once.
    pub fn would_build_sift_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> bool {
        self.shared.options.build_missing
            && (needs_extraction(recon, &Progress::none())
                || matches!(
                    self.look_for_sift_index(recon, progress).found,
                    Ok(Err(SiftIndexAbsent::NotBuilt))
                ))
    }

    /// [`Self::sift_index_and_rest`], with `share` of the range for a build.
    #[allow(clippy::type_complexity)]
    fn request<'p>(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'p>,
        share: f32,
    ) -> Result<(Result<OpenSiftIndex, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError> {
        let mut found = {
            // The look counts files, which must not move the bar.
            let [finding, _] = progress.split([0.0, 1.0]);
            let phase = finding.phase(FIND_SIFT_INDEX_PHASE);
            self.look_for_sift_index(recon, &phase).found?
        };
        let mut rest = *progress;
        self.check_feature_tool(recon)?;
        let builds = self.shared.options.build_missing
            && (needs_extraction(recon, progress)
                || matches!(found, Err(SiftIndexAbsent::NotBuilt)));
        if builds {
            let [building, left] = progress.split([share, 1.0 - share]);
            found = self.build_missing(recon, &building)?;
            rest = left;
        }
        let index = match found {
            Ok(index) => index,
            Err(absent) => return Ok((Err(absent), rest)),
        };
        let names: Vec<&str> = image_names(recon).collect();
        let open = OpenSiftIndex {
            rows: SiftIndexRows::new(&index.forest, &names),
            keypoints: self.keypoints(recon, index.key, progress)?,
            index,
        };
        Ok((Ok(open), rest))
    }

    /// Refuse a request that would have to extract the features of another tool
    /// than `sfmtool`: one that builds what is missing, for a `recon` that records
    /// such a tool and has no `.sift` file.
    pub(super) fn check_feature_tool(
        &self,
        recon: &SfmrReconstruction,
    ) -> Result<(), WorkspaceCacheError> {
        let tool = &recon.metadata.workspace.contents.feature_tool;
        let images = recon.image_set.images.len();
        if !self.shared.options.build_missing
            || tool.eq_ignore_ascii_case(SFMTOOL_FEATURE_TOOL)
            || images == 0
            || images_without_features(recon).len() < images
        {
            return Ok(());
        }
        Err(WorkspaceCacheError::FeaturesOfAnotherTool {
            tool: tool.clone(),
            observations_index_them: matches!(
                recon.point_set.observations,
                ObservationSource::SiftFiles { .. }
            ),
        })
    }

    /// Look for the workspace's SIFT index of the images of `recon`, building
    /// nothing and waiting for no build, for a caller that shows whether there
    /// is one.
    ///
    /// It stats every `.sift` file and the index. The metadata of the `.sift`
    /// files is read only where some have changed since a look of this cache, and
    /// `progress` then counts them, and an index is opened only where it is not
    /// open already. So every look at an index that has not changed answers the
    /// same forest. The states are read before what they are the states of, so a
    /// file that changes during the look is seen by the next one. A file with a
    /// renamed index's name is reported as
    /// [`SiftIndexKey::open_index`] says, once.
    pub fn look_for_sift_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> SiftIndexLook {
        let watched = recon.workspace_dir.join(SIFT_INDEX_DIR_NAME);
        let mut look = SiftIndexLook {
            seen: stamp(&watched),
            watched,
            found: Ok(Err(SiftIndexAbsent::NotBuilt)),
        };
        look.found = self.look(recon, progress, &mut look.watched, &mut look.seen);
        look
    }

    /// [`Self::look_for_sift_index`], setting the file it goes by once it knows
    /// the key.
    fn look(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
        watched: &mut PathBuf,
        seen: &mut Stamp,
    ) -> Result<Result<FoundSiftIndex, SiftIndexAbsent>, WorkspaceCacheError> {
        self.check_workspace(recon)?;
        let indexes = &self.shared.sift_indexes;
        let sift_files = sift_files_digest(recon);
        let key = match indexes.key(sift_files) {
            Some(key) => key,
            None => match SiftIndexKey::to_look_for(recon, progress)? {
                Ok(key) => {
                    indexes.keep_key(sift_files, key);
                    key
                }
                Err(absent) => return Ok(Err(absent)),
            },
        };
        *watched = key.index_path(&recon.workspace_dir);
        *seen = stamp(watched);
        if seen.is_none() || indexes.is_misnamed(key, seen) {
            return Ok(Err(SiftIndexAbsent::NotBuilt));
        }
        let limit = self.shared.options.open_sift_indexes;
        if let Some(forest) = indexes.forest(key, seen, limit) {
            let path = watched.clone();
            return Ok(Ok(FoundSiftIndex { path, key, forest }));
        }
        let options = self.shared.options.sift_index.clone();
        let Some(mut index) = key.open_index(&recon.workspace_dir, options, progress)? else {
            indexes.keep_misnamed(key, *seen);
            return Ok(Err(SiftIndexAbsent::NotBuilt));
        };
        index.forest = indexes.keep_forest(key, *seen, index.forest, limit);
        Ok(Ok(index))
    }

    /// The key of the SIFT index of the images of `recon`, kept for the state of
    /// their `.sift` files, or `None` where no image has one. It looks for no
    /// index.
    pub(super) fn sift_index_key(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Option<SiftIndexKey>, WorkspaceCacheError> {
        let indexes = &self.shared.sift_indexes;
        let sift_files = sift_files_digest(recon);
        if let Some(key) = indexes.key(sift_files) {
            return Ok(Some(key));
        }
        let key = SiftIndexKey::of(recon, progress)?;
        if let Some(key) = key {
            indexes.keep_key(sift_files, key);
        }
        Ok(key)
    }

    /// The build itself, for the holder of [`Building`].
    fn build_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<FoundSiftIndex, BuildSiftIndexError> {
        let options = &self.shared.options;
        let sift_files = sift_files_digest(recon);
        let built = build_sift_index_with(recon, options.sift_index.clone(), progress)?;
        let indexes = &self.shared.sift_indexes;
        indexes.keep_key(sift_files, built.key);
        let (seen, limit) = (stamp(&built.path), options.open_sift_indexes);
        Ok(FoundSiftIndex {
            forest: indexes.keep_forest(built.key, seen, Arc::new(built.forest), limit),
            path: built.path,
            key: built.key,
        })
    }

    /// Extract the `.sift` files that are not there and build the index of what
    /// there is then, unless another request has meanwhile.
    fn build_missing(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<FoundSiftIndex, SiftIndexAbsent>, WorkspaceCacheError> {
        let building = self.shared.sift_indexes.start_building(progress)?;
        self.build_missing_index(recon, progress, &building)
    }

    /// [`Self::build_missing`], for the holder of [`Building`].
    pub(super) fn build_missing_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
        _building: &Building<'_>,
    ) -> Result<Result<FoundSiftIndex, SiftIndexAbsent>, WorkspaceCacheError> {
        let mut unwritable = None;
        let mut for_index = *progress;
        if let Ok(options) = extraction_of(recon) {
            let missing = images_without_features(recon);
            if !missing.is_empty() {
                let [features, index] = progress.split(FEATURES_AND_INDEX);
                for_index = index;
                self.check_photographs(recon, &missing, &progress.silenced())?;
                let paths = super::photograph_paths(recon, &missing);
                let phase = features.phase(BUILD_SIFT_FEATURES_PHASE);
                match build_sift_files(&paths, &options, &phase) {
                    Ok(_) => {}
                    // The files that are there still give an index.
                    Err(error @ BuildSiftFilesError::Write { .. }) => {
                        progress_warn!(progress, "SIFT features are missing: {error}");
                        unwritable = Some(SiftIndexAbsent::NotWritable);
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
        let look = self.look_for_sift_index(recon, &for_index.silenced());
        let found = match look.found? {
            Err(SiftIndexAbsent::NotBuilt) => {
                let phase = for_index.phase(BUILD_SIFT_INDEX_PHASE);
                let images = recon.image_set.images.len() - images_without_features(recon).len();
                let s = if images == 1 { "" } else { "s" };
                progress_status!(phase, "Building the SIFT index of {images} image{s}");
                match self.build_index(recon, &phase) {
                    Ok(index) => Ok(index),
                    Err(BuildSiftIndexError::NoSiftFiles | BuildSiftIndexError::NoFeatures) => {
                        Err(SiftIndexAbsent::NoFeatures)
                    }
                    Err(error @ BuildSiftIndexError::Write { .. }) => {
                        progress_warn!(progress, "The run has no SIFT index: {error}");
                        Err(SiftIndexAbsent::NotWritable)
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            Err(absent) => Err(unwritable.unwrap_or(absent)),
            Ok(index) => Ok(index),
        };
        // Nothing of the build's says what the run does next.
        progress_status!(progress, "");
        Ok(found)
    }

    /// Every image's keypoints, in the order of `recon`, read once for as long
    /// as the index is kept and the images and their files stay as they are.
    fn keypoints(
        &self,
        recon: &SfmrReconstruction,
        key: SiftIndexKey,
        progress: &Progress<'_>,
    ) -> Result<Arc<Vec<ImageKeypoints>>, WorkspaceCacheError> {
        let indexes = &self.shared.sift_indexes;
        let of = keypoints_digest(recon);
        if let Some(keypoints) = indexes.keypoints(key, of) {
            return Ok(keypoints);
        }
        let keypoints = Arc::new(read_sift_index_keypoints(recon, progress)?);
        indexes.keep_keypoints(key, of, &keypoints);
        Ok(keypoints)
    }
}

fn image_names(recon: &SfmrReconstruction) -> impl Iterator<Item = &str> {
    (recon.image_set.images.iter()).map(|image| image.name.as_str())
}

/// Whether a request extracts `.sift` files of `recon` before anything else: an
/// image has none, and they can be extracted here. Where they cannot, `progress`
/// gets the warning that says so.
pub(super) fn needs_extraction(recon: &SfmrReconstruction, progress: &Progress<'_>) -> bool {
    match extraction_of(recon) {
        Ok(_) => !images_without_features(recon).is_empty(),
        Err(why) => {
            warn_of_images_left_out(recon, &why, progress);
            false
        }
    }
}

/// The images of `recon` that have no `.sift` file, at one stat for each image.
pub(super) fn images_without_features(recon: &SfmrReconstruction) -> Vec<usize> {
    (recon.image_set.images.iter().enumerate())
        .filter(|(_, image)| !recon.sift_path_for_image_name(&image.name).is_file())
        .map(|(index, _)| index)
        .collect()
}

/// Whether `sfm sift --extract` extracts the features of `tool`, a feature tool
/// other than `sfmtool`. It does not for `sfmtool-undistort`, whose files only
/// `sfm undistort` writes, nor for `none`.
pub(super) fn extracted_by_command(tool: &str) -> bool {
    [COLMAP_TOOL, OPENCV_TOOL]
        .iter()
        .any(|other| tool.eq_ignore_ascii_case(other))
}

/// How the `.sift` files of `recon` are extracted, by what it records, or why
/// they cannot be here.
fn extraction_of(recon: &SfmrReconstruction) -> Result<BuildSiftFilesOptions, String> {
    let contents = &recon.metadata.workspace.contents;
    let tool = &contents.feature_tool;
    if !tool.eq_ignore_ascii_case(SFMTOOL_FEATURE_TOOL) {
        let mut why = format!("the reconstruction records the feature tool '{tool}'");
        if extracted_by_command(tool) {
            why.push_str("; `sfm sift --extract` extracts with the workspace's settings");
        }
        return Err(why);
    }
    if !has_image_to_gray(&contents.feature_options) {
        return Err(BuildSiftFilesError::Version1Settings.to_string());
    }
    SiftParams::from_feature_options(&contents.feature_options)
        .map_err(|error| BuildSiftFilesError::from(error).to_string())?;
    Ok(BuildSiftFilesOptions {
        feature_options: contents.feature_options.clone(),
        feature_prefix_dir: PathBuf::from(&contents.feature_prefix_dir),
        concurrent_images: None,
    })
}

/// Say that the images of `recon` without a `.sift` file are left out of the
/// index, where there are any.
fn warn_of_images_left_out(recon: &SfmrReconstruction, why: &str, progress: &Progress<'_>) {
    let (missing, images) = (
        images_without_features(recon).len(),
        recon.image_set.images.len(),
    );
    if missing > 0 {
        progress_warn!(
            progress,
            "No SIFT features are extracted for the {missing} of {images} images that have no \
             .sift file: {why}"
        );
    }
}

/// A digest of the `.sift` files the key of `recon`'s index is computed from:
/// the name of each image that has one, when the file was last written and its
/// length, whatever the order of the images.
///
/// It opens no file. A file written again with the same length within one tick
/// of the file system's clock is the change it does not see.
fn sift_files_digest(recon: &SfmrReconstruction) -> u64 {
    let of_image = |name: &str| {
        let Some(seen) = stamp(&recon.sift_path_for_image_name(name)) else {
            return 0;
        };
        let mut hasher = DefaultHasher::new();
        name.hash(&mut hasher);
        seen.hash(&mut hasher);
        hasher.finish()
    };
    let files = (recon.image_set.images.par_iter())
        .map(|image| of_image(&image.name))
        .reduce(|| 0, u64::wrapping_add);
    let mut hasher = DefaultHasher::new();
    let contents = &recon.metadata.workspace.contents;
    contents.feature_prefix_dir.hash(&mut hasher);
    files.hash(&mut hasher);
    hasher.finish()
}

/// [`sift_files_digest`] with every image's name, in order: what the keypoints of
/// `recon`'s images depend on.
fn keypoints_digest(recon: &SfmrReconstruction) -> u64 {
    let mut hasher = DefaultHasher::new();
    sift_files_digest(recon).hash(&mut hasher);
    for name in image_names(recon) {
        name.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests;
