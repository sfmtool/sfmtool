// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches of a workspace: the features of a SIFT index clustered
//! into tracks, each cluster refined into a patch, in a `.matches` file. How
//! one is named ([`ClusterPatchesKey`]), found
//! ([`ClusterPatchesKey::open_file`]) and built ([`build_cluster_patches`]).
//!
//! `specs/gui/index-files.md` is the design. The build is `sfm match
//! --cluster`'s background-floor clustering, run over the index, and then `sfm
//! cluster-patches`' refinement, both with the defaults of the command.
//!
//! [`WorkspaceCache`](crate::workspace::cache::WorkspaceCache) is what a caller
//! finds, loads and builds one through.

mod build;
mod key;

pub(crate) use build::make_and_write_cluster_patches;
pub use build::{build_cluster_patches, BuildClusterPatchesError, BuiltClusterPatches};
pub use key::{ClusterPatchesKey, FoundClusterPatches, CLUSTER_PATCHES_KEY_OPTION};

/// The directory at a workspace's root that holds its cluster-patches files,
/// each named by its [`ClusterPatchesKey`]. It is a cache directory: deleting
/// it, or any file in it, costs a build.
pub const CLUSTER_PATCHES_DIR_NAME: &str = ".sfm-cluster-patches";

/// `sfm match --cluster`'s background rank, `--cluster-d`.
const CLUSTER_D: usize = 10;
/// `sfm match --cluster`'s radius multiplier, `--cluster-alpha`. Held as the
/// `f64` the command records, and narrowed where the kernel takes an `f32`.
const CLUSTER_ALPHA: f64 = 0.8;
/// The fewest images a cluster spans to be kept, as `sfm match --cluster`
/// keeps them.
const CLUSTER_MIN_SIZE: usize = 2;
/// The per-query budget of the self-join over a `.kdf`, which is the
/// `background_floor_clusters_kdf` binding's default: a `.kdf` stores no
/// build-time default, so the caller always states one.
const CLUSTER_MAX_LEAF_CHECKS: usize = 128;
/// `sfm cluster-patches --patch-size`: the full template edge in keypoint-frame
/// units. The kernel takes half of it.
const PATCH_SIZE: f64 = 12.0;

/// The settings of the refinement: `sfm cluster-patches`' defaults.
fn refine_params() -> crate::patch::cluster_refine::ClusterRefineParams {
    crate::patch::cluster_refine::ClusterRefineParams {
        radius: PATCH_SIZE / 2.0,
        ..Default::default()
    }
}

#[cfg(test)]
pub(crate) mod tests;
