// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The key of a cluster-patches file: which SIFT index it is made from, and
//! with which settings.

use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sfmtool_archive_io::{canonical_json_bytes, format_hash};
use sfmtool_matches_format::{MatchesError, MatchesMetadata, MATCHES_FORMAT_VERSION};
use sfmtool_params::Params;
use xxhash_rust::xxh3::xxh3_128;

use super::{
    refine_params, CLUSTER_ALPHA, CLUSTER_D, CLUSTER_MAX_LEAF_CHECKS, CLUSTER_MIN_SIZE,
    CLUSTER_PATCHES_DIR_NAME,
};
use crate::bench::SiftIndexKey;
use crate::camera::mipmap::MipmapOptions;
use crate::progress::Progress;
use crate::workspace::mipmap_options_json;

/// The entry of a cluster-patches file's `matching_options` that holds the
/// record its key is the hash of ([`ClusterPatchesKey::record`]).
pub const CLUSTER_PATCHES_KEY_OPTION: &str = "cluster_patches_key";

/// Names one cluster-patches file of a workspace, by the SIFT index it is made
/// from, the settings it is made with and the `.matches` format version.
///
/// It is the XXH3-128 of the compact JSON, with sorted keys, of
/// [`Self::record`]. A file is found by its key, so there is one for exactly the
/// features a reconstruction has or there is none, and none is out of date. The
/// poses, points and tracks are not in the key, since the build does not read
/// them.
///
/// It displays as 32 hexadecimal digits, the stem of the file's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClusterPatchesKey(u128);

/// A cluster-patches file that was looked for and is there: what its metadata
/// says, with no cluster read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundClusterPatches {
    /// The file.
    pub path: PathBuf,
    /// The key it was found by.
    pub key: ClusterPatchesKey,
    /// How many images its image table has.
    pub images: usize,
    /// How many clusters it holds.
    pub clusters: usize,
    /// How many cluster members it holds.
    pub members: usize,
}

impl ClusterPatchesKey {
    /// The key of the file made from the index `index` with the build's fixed
    /// settings, in a workspace with these `mipmap_options`. It needs no index
    /// file, so a cluster-patches file is found also where the index it was made
    /// from has been deleted.
    pub fn of(index: SiftIndexKey, mipmap_options: Option<&MipmapOptions>) -> Self {
        Self::of_record(&Self::record(index, mipmap_options))
    }

    /// What the key is the hash of:
    ///
    /// ```json
    /// {"clustering":{"alpha":0.8,"d":10,"max_leaf_checks":128,"min_size":2},
    ///  "matches_version":10,
    ///  "mipmap_options":{"full_resolution_jpeg_quality":95,"gamma":"sRGB","jpeg_quality":95},
    ///  "refinement":{"radius":6.0,"resolution":25,"...":"every other setting"},
    ///  "sift_index":"<key of the index>"}
    /// ```
    ///
    /// `refinement` holds every field of
    /// [`ClusterRefineParams`](crate::patch::cluster_refine::ClusterRefineParams).
    /// `mipmap_options` are the workspace's, because the refinement reads reduced
    /// levels, which depend on them, and `null` where the photographs are in no
    /// workspace. A build writes the record into the file, under
    /// [`CLUSTER_PATCHES_KEY_OPTION`].
    pub fn record(index: SiftIndexKey, mipmap_options: Option<&MipmapOptions>) -> Value {
        json!({
            "clustering": {
                "alpha": CLUSTER_ALPHA,
                "d": CLUSTER_D,
                "max_leaf_checks": CLUSTER_MAX_LEAF_CHECKS,
                "min_size": CLUSTER_MIN_SIZE,
            },
            "matches_version": MATCHES_FORMAT_VERSION,
            "mipmap_options": mipmap_options.map(mipmap_options_json),
            "refinement": refine_params().to_value(),
            "sift_index": index.to_string(),
        })
    }

    pub(super) fn of_record(record: &Value) -> Self {
        let json = canonical_json_bytes(record).expect("a JSON value serializes");
        Self(xxh3_128(&json))
    }

    /// The key a file has by its own contents, or `None` for one that states no
    /// record or holds no cluster patches.
    fn of_metadata(metadata: &MatchesMetadata) -> Option<Self> {
        let record = metadata.matching_options.get(CLUSTER_PATCHES_KEY_OPTION)?;
        (metadata.has_clusters && metadata.has_cluster_patches).then(|| Self::of_record(record))
    }

    /// Where the file with this key is in the workspace at `workspace_dir`:
    /// `<workspace_dir>/.sfm-cluster-patches/<key>.matches`.
    pub fn file_path(&self, workspace_dir: &Path) -> PathBuf {
        workspace_dir
            .join(CLUSTER_PATCHES_DIR_NAME)
            .join(format!("{self}.matches"))
    }

    /// The file with this key in the workspace at `workspace_dir`, or `None`
    /// where it has none. It reads the file's metadata and no cluster.
    ///
    /// A file whose own contents give another key than its name, such as a
    /// renamed one, is taken as missing, with a warning through `progress`.
    ///
    /// # Errors
    ///
    /// A file with this key's name that cannot be read.
    pub fn open_file(
        &self,
        workspace_dir: &Path,
        progress: &Progress<'_>,
    ) -> Result<Option<FoundClusterPatches>, MatchesError> {
        let path = self.file_path(workspace_dir);
        if !path.is_file() {
            return Ok(None);
        }
        let metadata = sfmtool_matches_format::read_matches_metadata(&path)?;
        if Self::of_metadata(&metadata) != Some(*self) {
            crate::progress_warn!(
                progress,
                "{} does not hold the cluster patches its name says, so it is not used. A build \
                 replaces it.",
                path.display()
            );
            return Ok(None);
        }
        Ok(Some(FoundClusterPatches {
            path,
            key: *self,
            images: metadata.image_count as usize,
            clusters: metadata.cluster_count.unwrap_or(0) as usize,
            members: metadata.cluster_member_count.unwrap_or(0) as usize,
        }))
    }
}

impl fmt::Display for ClusterPatchesKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format_hash(self.0))
    }
}
