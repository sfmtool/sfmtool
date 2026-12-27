// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches in the workspace cache: the look for the file of a
//! reconstruction's images, which reads again only what has changed; the loaded
//! files that requests share; and the build of one from the SIFT index.

use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use sfmtool_matches_format::MatchesData;

use super::sift_index::{lock, stamp, Stamp};
use super::{WorkspaceCache, WorkspaceCacheError};
use crate::bench::{
    build_cluster_patches, BuildClusterPatchesError, BuiltClusterPatches, ClusterPatchesKey,
    FoundClusterPatches, FoundSiftIndex, SiftIndexAbsent, CLUSTER_PATCHES_DIR_NAME,
};
use crate::progress::Progress;
use crate::SfmrReconstruction;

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
    /// It builds nothing, whatever
    /// [`WorkspaceCacheOptions::build_missing`](super::WorkspaceCacheOptions::build_missing)
    /// says; [`Self::build_cluster_patches`] does. The answer is shared with every
    /// other holder, and is read again only once the file has changed or
    /// [`WorkspaceCacheOptions::loaded_cluster_patches`](super::WorkspaceCacheOptions::loaded_cluster_patches)
    /// others have been asked for since. Its image table is the SIFT index's and
    /// not `recon`'s, so a reader matches its images by name.
    ///
    /// `progress` is polled for cancellation before the file is read. The read
    /// itself does not report and cannot be cancelled.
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
    /// Those of [`Self::look_for_cluster_patches`], a file that is damaged, and
    /// [`WorkspaceCacheError::Cancelled`].
    pub fn cluster_patches(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError> {
        let look = self.look_for_cluster_patches(recon, &progress.silenced());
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
    /// [`build_cluster_patches`](crate::bench::build_cluster_patches).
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
