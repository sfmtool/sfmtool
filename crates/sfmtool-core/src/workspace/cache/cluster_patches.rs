// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches in the workspace cache: the look for the file of a
//! reconstruction's images, which reads again only what has changed; the loaded
//! files that requests share; the build of one from the SIFT index; and the
//! request that builds what is missing.

use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use sfmtool_matches_format::MatchesData;

use super::sift_index::{
    images_without_features, lock, needs_extraction, stamp, Stamp, BUILD_SHARE,
};
use super::{WorkspaceCache, WorkspaceCacheError};
use crate::bench::{
    build_cluster_patches, make_and_write_cluster_patches, BuildClusterPatchesError,
    BuiltClusterPatches, ClusterPatchesKey, FoundClusterPatches, FoundSiftIndex, SiftIndexAbsent,
    CLUSTER_PATCHES_DIR_NAME,
};
use crate::progress::Progress;
use crate::{progress_status, progress_warn, SfmrReconstruction};

/// The phase of [`WorkspaceCache::cluster_patches`] that builds the file of the
/// cluster patches that is not there, open only while that is done.
pub const BUILD_CLUSTER_PATCHES_PHASE: &str = "build cluster patches";

/// The phase of [`WorkspaceCache::cluster_patches`] that looks for the file and
/// reads it, which every request opens.
pub const FIND_CLUSTER_PATCHES_PHASE: &str = "find the cluster patches";

/// How a build that makes the SIFT index too divides its part of the bar between
/// the index and the cluster patches. On 17 images of 270 x 480 the index is about
/// a tenth of the two. Exact in `f32`, so that a finished bar reaches its end.
const INDEX_AND_PATCHES: [f32; 2] = [0.125, 0.875];

/// The same where the build extracts features first, which take about seven times
/// as long as the index, as the cluster patches do.
const FEATURES_AND_PATCHES: [f32; 2] = [0.5, 0.5];

/// How many files' metadata are remembered. One is a path and a few numbers, so
/// this bounds only what a workspace whose files keep changing would add up to.
const REMEMBERED_FILES: usize = 64;

impl From<BuildClusterPatchesError> for WorkspaceCacheError {
    fn from(error: BuildClusterPatchesError) -> Self {
        match error {
            BuildClusterPatchesError::Cancelled => Self::Cancelled,
            error => Self::BuildClusterPatches(error),
        }
    }
}

/// What [`WorkspaceCache::look_for_cluster_patches`] came to.
#[derive(Clone, Debug)]
pub struct ClusterPatchesLook {
    /// The file, or why there is none, or what kept the look from telling, such
    /// as a `.sift` file that cannot be read.
    pub found: Result<Result<FoundClusterPatches, SiftIndexAbsent>, WorkspaceCacheError>,
    /// The file that the images' key names, or the workspace's directory of
    /// cluster patches where there is no key to look by.
    watched: PathBuf,
    /// What was there.
    seen: Stamp,
}

impl ClusterPatchesLook {
    /// Whether the file this look went by has appeared, gone or been written
    /// again since, at the cost of one stat. A change of a `.sift` file or of the
    /// workspace's `mipmap_options` is not seen, which takes another look.
    pub fn file_moved(&self) -> bool {
        stamp(&self.watched) != self.seen
    }
}

/// What a [`WorkspaceCache`] keeps of the workspace's cluster-patches files.
#[derive(Default)]
pub(super) struct ClusterPatchesFiles(Mutex<Kept>);

impl fmt::Debug for ClusterPatchesFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusterPatchesFiles")
            .field("loaded", &self.loaded_count())
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct Kept {
    /// What the metadata of each file said, as the file was, and `None` for one
    /// whose contents are not what its name says, so that each is read and
    /// warned of once. The newest last.
    looked: Vec<(ClusterPatchesKey, Stamp, Option<FoundClusterPatches>)>,
    /// The files that were read whole, as they were. The most recently asked for
    /// last.
    loaded: Vec<(ClusterPatchesKey, Stamp, Arc<MatchesData>)>,
}

impl ClusterPatchesFiles {
    fn looked(&self, key: ClusterPatchesKey, seen: &Stamp) -> Option<Option<FoundClusterPatches>> {
        let kept = lock(&self.0);
        let (_, _, found) =
            (kept.looked.iter()).find(|(held, state, _)| *held == key && state == seen)?;
        Some(found.clone())
    }

    fn keep_looked(&self, key: ClusterPatchesKey, seen: Stamp, found: Option<FoundClusterPatches>) {
        let mut kept = lock(&self.0);
        kept.looked.retain(|(held, ..)| *held != key);
        kept.looked.push((key, seen, found));
        let over = kept.looked.len().saturating_sub(REMEMBERED_FILES);
        kept.looked.drain(..over);
    }

    /// The loaded file of `key`, when it is still as it was when it was read. It
    /// becomes the most recently asked for.
    fn loaded(&self, key: ClusterPatchesKey, seen: &Stamp) -> Option<Arc<MatchesData>> {
        let mut kept = lock(&self.0);
        let at = (kept.loaded.iter()).position(|(held, state, _)| *held == key && state == seen)?;
        let file = kept.loaded.remove(at);
        let data = Arc::clone(&file.2);
        kept.loaded.push(file);
        Some(data)
    }

    fn keep_loaded(
        &self,
        key: ClusterPatchesKey,
        seen: Stamp,
        data: &Arc<MatchesData>,
        limit: usize,
    ) {
        let mut kept = lock(&self.0);
        kept.loaded.retain(|(held, ..)| *held != key);
        kept.loaded.push((key, seen, Arc::clone(data)));
        let over = kept.loaded.len().saturating_sub(limit);
        kept.loaded.drain(..over);
    }

    /// How many files the cache keeps in memory.
    pub(super) fn loaded_count(&self) -> usize {
        lock(&self.0).loaded.len()
    }
}

impl WorkspaceCache {
    /// The workspace's cluster patches of the images of `recon` that have a
    /// `.sift` file, read whole, or why there are none. The file is the one that
    /// [`Self::look_for_cluster_patches`] finds.
    ///
    /// Where [`WorkspaceCacheOptions::build_missing`](super::WorkspaceCacheOptions::build_missing)
    /// is on, what is missing is built first: the `.sift` files as
    /// [`Self::sift_index`] extracts them, then the SIFT index, then the cluster
    /// patches made from it. Where the file is there and every image that can have a
    /// `.sift` file has one, nothing is built, also where the index is gone. One
    /// request of a cache builds at a time, as [`Self::sift_index`] says.
    ///
    /// The answer is shared with every other holder, and is read again only once the
    /// file has changed or
    /// [`WorkspaceCacheOptions::loaded_cluster_patches`](super::WorkspaceCacheOptions::loaded_cluster_patches)
    /// others have been asked for since. Its image table is the SIFT index's and
    /// not `recon`'s, so a reader matches its images by name.
    ///
    /// `progress` gets [`FIND_CLUSTER_PATCHES_PHASE`], and
    /// [`BUILD_SIFT_FEATURES_PHASE`](super::BUILD_SIFT_FEATURES_PHASE),
    /// [`BUILD_SIFT_INDEX_PHASE`](super::BUILD_SIFT_INDEX_PHASE) and
    /// [`BUILD_CLUSTER_PATCHES_PHASE`] for what is built. A cancelled request keeps
    /// the files that it finished and leaves no partial one. The read of the file
    /// does not report and cannot be cancelled.
    ///
    /// ```no_run
    /// # use sfmtool_core::progress::Progress;
    /// # use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheError};
    /// # fn run(
    /// #     cache: &WorkspaceCache,
    /// #     recon: &sfmtool_core::SfmrReconstruction,
    /// # ) -> Result<(), WorkspaceCacheError> {
    /// match cache.cluster_patches(recon, &Progress::none())? {
    ///     Ok(data) => println!("{:?} clusters", data.metadata.cluster_count),
    ///     Err(absent) => println!("no cluster patches: {absent:?}"),
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Self::read_cluster_patches`], and of the builds: those of
    /// [`Self::sift_index`] and [`WorkspaceCacheError::BuildClusterPatches`], which
    /// a photograph that cannot be read is. A workspace that cannot be written is no
    /// error. Without the index the answer is [`SiftIndexAbsent::NotWritable`]; where
    /// only the file of the cluster patches cannot be written, it is the cluster
    /// patches just made, which are not kept. Either comes with a warning that names
    /// the file.
    pub fn cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError> {
        Ok(self.request_cluster_patches(recon, progress, 1.0)?.0)
    }

    /// [`Self::cluster_patches`], and what is left of `progress`'s range for the
    /// work that follows, as [`Self::sift_index_and_rest`] gives it.
    ///
    /// # Errors
    ///
    /// Those of [`Self::cluster_patches`].
    #[allow(clippy::type_complexity)]
    pub fn cluster_patches_and_rest<'p>(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'p>,
    ) -> Result<(Result<Arc<MatchesData>, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError>
    {
        self.request_cluster_patches(recon, progress, BUILD_SHARE)
    }

    /// [`Self::cluster_patches_and_rest`], with `share` of the range for a build.
    #[allow(clippy::type_complexity)]
    fn request_cluster_patches<'p>(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'p>,
        share: f32,
    ) -> Result<(Result<Arc<MatchesData>, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError>
    {
        let found = {
            // The look counts files, which must not move the bar.
            let [finding, _] = progress.split([0.0, 1.0]);
            let phase = finding.phase(FIND_CLUSTER_PATCHES_PHASE);
            self.read_found(self.look_for_cluster_patches(recon, &phase), &phase)?
        };
        let builds = self.shared.options.build_missing
            && (needs_extraction(recon, progress)
                || matches!(found, Err(SiftIndexAbsent::NotBuilt)));
        if !builds {
            return Ok((found, *progress));
        }
        let [building, rest] = progress.split([share, 1.0 - share]);
        let made = self.build_missing_cluster_patches(recon, &building)?;
        // Nothing of the build's says what the run does next.
        progress_status!(building, "");
        Ok((made, rest))
    }

    /// Whether [`Self::cluster_patches`] would build something for `recon` as the
    /// workspace is now, for a caller that decides where to run the request. It
    /// costs a [`Self::look_for_cluster_patches`] and one stat for each image. An
    /// error of the look is none of this answer's: the request meets it at once.
    pub fn would_build_cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> bool {
        // A look in a workspace with no directory of cluster patches does not ask
        // whether there are features to make them from.
        let has_features = || images_without_features(recon).len() < recon.image_set.images.len();
        self.shared.options.build_missing
            && (needs_extraction(recon, &Progress::none())
                || has_features()
                    && matches!(
                        self.look_for_cluster_patches(recon, progress).found,
                        Ok(Err(SiftIndexAbsent::NotBuilt))
                    ))
    }

    /// The `.sift` files, the index and the cluster patches of `recon` that are not
    /// there, built in that order unless another request has meanwhile.
    fn build_missing_cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError> {
        let silent = progress.silenced();
        let guard = self.shared.sift_indexes.start_building(progress)?;
        let extracts = needs_extraction(recon, &silent);
        if !extracts {
            if let Ok(data) = self.read_cluster_patches(recon, &silent)? {
                return Ok(Ok(data));
            }
        }
        let shares = if extracts {
            FEATURES_AND_PATCHES
        } else if matches!(self.look_for_sift_index(recon, &silent).found, Ok(Ok(_))) {
            [0.0, 1.0]
        } else {
            INDEX_AND_PATCHES
        };
        let [p_index, p_patches] = progress.split(shares);
        let index = match self.build_missing_index(recon, &p_index, &guard)? {
            Ok(index) => index,
            Err(absent) => return Ok(Err(absent)),
        };
        if extracts {
            // The new `.sift` files changed the key, and a file may have it.
            if let Ok(data) = self.read_cluster_patches(recon, &silent)? {
                return Ok(Ok(data));
            }
        }
        let phase = p_patches.phase(BUILD_CLUSTER_PATCHES_PHASE);
        let images = recon.image_set.images.len() - images_without_features(recon).len();
        let s = if images == 1 { "" } else { "s" };
        progress_status!(phase, "Building the cluster patches of {images} image{s}");
        let (_, data, written) =
            make_and_write_cluster_patches(recon, &index, &self.shared.photographs, &phase)?;
        match written {
            Ok(()) => self.read_cluster_patches(recon, &silent),
            Err(error) => {
                progress_warn!(progress, "The cluster patches are not kept: {error}");
                Ok(Ok(Arc::new(data)))
            }
        }
    }

    /// [`Self::cluster_patches`] of what is there, building nothing and waiting for
    /// no build, whatever
    /// [`WorkspaceCacheOptions::build_missing`](super::WorkspaceCacheOptions::build_missing)
    /// says. `progress` is polled for cancellation before the file is read.
    ///
    /// # Errors
    ///
    /// Those of [`Self::look_for_cluster_patches`], a file that is damaged, and
    /// [`WorkspaceCacheError::Cancelled`].
    pub fn read_cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError> {
        let look = self.look_for_cluster_patches(recon, &progress.silenced());
        self.read_found(look, progress)
    }

    /// The file `look` found, read whole.
    fn read_found(
        &self,
        look: ClusterPatchesLook,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError> {
        let file = match look.found? {
            Ok(file) => file,
            Err(absent) => return Ok(Err(absent)),
        };
        let files = &self.shared.cluster_patches;
        if let Some(data) = files.loaded(file.key, &look.seen) {
            return Ok(Ok(data));
        }
        progress.check_cancel()?;
        let data = sfmtool_matches_format::read_matches(&file.path).map_err(|e| {
            WorkspaceCacheError::ClusterPatches {
                path: file.path.clone(),
                problem: e.to_string(),
            }
        })?;
        let data = Arc::new(data);
        let limit = self.shared.options.loaded_cluster_patches;
        files.keep_loaded(file.key, look.seen, &data, limit);
        Ok(Ok(data))
    }

    /// Look for the workspace's cluster patches of the images of `recon`,
    /// building nothing and waiting for no build, for a caller that shows whether
    /// there are any.
    ///
    /// Where the workspace has no [`CLUSTER_PATCHES_DIR_NAME`] directory it costs
    /// one stat. Otherwise it stats every `.sift` file, the workspace file and the
    /// cluster-patches file. The metadata of the `.sift` files is read only where
    /// some have changed since a look of this cache, and `progress` then counts
    /// them; the metadata of the cluster-patches file is read once for each state
    /// of the file, and no cluster is read. The states are read before what they
    /// are the states of, so a file that changes during the look is seen by the
    /// next one.
    pub fn look_for_cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> ClusterPatchesLook {
        let watched = recon.workspace_dir.join(CLUSTER_PATCHES_DIR_NAME);
        let mut look = ClusterPatchesLook {
            seen: stamp(&watched),
            watched,
            found: Ok(Err(SiftIndexAbsent::NotBuilt)),
        };
        look.found = self.look_for_patches(recon, progress, &mut look.watched, &mut look.seen);
        look
    }

    /// [`Self::look_for_cluster_patches`], setting the file it goes by once it
    /// knows the key.
    fn look_for_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
        watched: &mut PathBuf,
        seen: &mut Stamp,
    ) -> Result<Result<FoundClusterPatches, SiftIndexAbsent>, WorkspaceCacheError> {
        self.check_workspace(recon)?;
        if !watched.is_dir() {
            return Ok(Err(SiftIndexAbsent::NotBuilt));
        }
        let Some(index) = self.sift_index_key(recon, progress)? else {
            return Ok(Err(SiftIndexAbsent::NoFeatures));
        };
        let options = (self.shared.photographs)
            .mipmap_options_of(&recon.workspace_dir)
            .map_err(WorkspaceCacheError::MipmapOptions)?;
        let key = ClusterPatchesKey::of(index, options.as_ref());
        *watched = key.file_path(&recon.workspace_dir);
        *seen = stamp(watched);
        if seen.is_none() {
            return Ok(Err(SiftIndexAbsent::NotBuilt));
        }
        let files = &self.shared.cluster_patches;
        let found = match files.looked(key, seen) {
            Some(found) => found,
            None => {
                let found = key.open_file(&recon.workspace_dir, progress).map_err(|e| {
                    WorkspaceCacheError::ClusterPatches {
                        path: watched.clone(),
                        problem: e.to_string(),
                    }
                })?;
                files.keep_looked(key, *seen, found.clone());
                found
            }
        };
        Ok(found.ok_or(SiftIndexAbsent::NotBuilt))
    }

    /// Build the workspace's cluster patches of the images of `recon` from
    /// `index`, the SIFT index of those images, also where they are there
    /// already. It waits for another build of this cache as
    /// [`Self::sift_index`] does. `progress` gets the phases of
    /// [`build_cluster_patches`].
    ///
    /// # Errors
    ///
    /// [`WorkspaceCacheError::BuildClusterPatches`], another workspace's
    /// reconstruction, [`WorkspaceCacheError::BuildsNothing`] for a cache that was
    /// given its photographs, and [`WorkspaceCacheError::Cancelled`].
    pub fn build_cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        index: &FoundSiftIndex,
        progress: &Progress<'_>,
    ) -> Result<BuiltClusterPatches, WorkspaceCacheError> {
        self.check_workspace(recon)?;
        if self.shared.supplied.is_some() {
            return Err(WorkspaceCacheError::BuildsNothing);
        }
        let _building = self.shared.sift_indexes.start_building(progress)?;
        let built = build_cluster_patches(recon, index, &self.shared.photographs, progress)?;
        Ok(built)
    }
}

#[cfg(test)]
mod tests;
