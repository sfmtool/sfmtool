// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The build of a workspace's cluster patches: cluster the features of a SIFT
//! index, refine each cluster's members against the photographs, and write the
//! file at its key's path.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::{Array1, Array2, Array3, ArrayView2, ArrayView3};
use rayon::prelude::*;
use sfmtool_matches_format::{
    ClusterPatchData, ClustersData, MatchesContentHash, MatchesData, MatchesMetadata,
    WorkspaceMetadata,
};

use super::{
    refine_params, ClusterPatchesKey, FoundClusterPatches, CLUSTER_ALPHA, CLUSTER_D,
    CLUSTER_MAX_LEAF_CHECKS, CLUSTER_MIN_SIZE, CLUSTER_PATCHES_KEY_OPTION, PATCH_SIZE,
};
use crate::bench::sift_index::{settle, Tally};
use crate::bench::{FoundSiftIndex, SiftIndexRows};
use crate::camera::mipmap::write_cachedir_tag;
use crate::camera::sampler::RegionPool;
use crate::camera::{GetError, PhotographCache, PhotographReadError, TiledPhotograph};
use crate::features::cluster_match::{
    background_floor_clusters_lazy, BackgroundFloorParams, Clusters, LazyClusterError,
};
use crate::features::kdforest::{KdForestParams, KdfError, LazyKdForestU8};
use crate::patch::cluster_refine::{
    refine_cluster_patches_borrowed, warp_consistency_residuals, FeatureGeometry, MemberStatus,
};
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::data::SfmrReconstruction;
use crate::workspace::WorkspaceConfigError;

/// The entry of `matching_options` that records the content hash of the `.kdf`
/// the clusters were made from. It is a record, and nothing is found by it: the
/// hash covers the workspace's recorded path, so an index built again after the
/// workspace was moved has the same key and another hash.
pub(super) const INDEX_HASH_OPTION: &str = "index_content_xxh128";

/// The zstd level the other `.matches` writers use.
const ZSTD_LEVEL: i32 = 3;

/// What [`build_cluster_patches`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltClusterPatches {
    /// The file, its key and its counts.
    pub file: FoundClusterPatches,
    /// The members the refinement did not evaluate.
    pub not_evaluated: usize,
    /// Of those, the members refused because their detected affine shape is
    /// elongated past
    /// [`MAX_PATCH_ELONGATION`](crate::patch::cluster_refine::MAX_PATCH_ELONGATION).
    pub elongated: usize,
}

/// Why [`build_cluster_patches`] wrote no file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildClusterPatchesError {
    /// The workspace's `mipmap_options`, which the key holds, cannot be read.
    MipmapOptions(WorkspaceConfigError),
    /// A `.sift` file cannot be read. When several cannot, this is the first
    /// in the order of the index's rows.
    SiftFile {
        /// The file.
        path: PathBuf,
        /// The reader's message, which names the file.
        problem: String,
    },
    /// The features of the index cannot be clustered, as those of an index that
    /// is not of the reconstruction's `.sift` files.
    Index {
        /// The index file.
        path: PathBuf,
        /// What is wrong with it.
        problem: String,
    },
    /// A photograph cannot be read, by name. When several cannot, this is the
    /// first in the order of the index's rows. Never [`GetError::Cancelled`].
    Photograph(GetError),
    /// The clusters cannot be refined.
    Refine(String),
    /// The file, or the directory it goes in, cannot be written, as in a
    /// read-only workspace.
    Write {
        /// The file or the directory.
        path: PathBuf,
        /// What went wrong.
        problem: String,
    },
    /// The caller asked the build to stop. A file that was there before it is
    /// still there, whole.
    Cancelled,
}

impl fmt::Display for BuildClusterPatchesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MipmapOptions(e) => write!(f, "{e}"),
            Self::SiftFile { problem, .. } => write!(f, "{problem}"),
            Self::Index { path, problem } => write!(
                f,
                "Cannot cluster the features of {}: {problem}",
                path.display()
            ),
            Self::Photograph(e) => write!(f, "Cannot read a photograph: {e}"),
            Self::Refine(e) => write!(f, "Cannot refine the cluster patches: {e}"),
            Self::Write { path, problem } => {
                write!(f, "Cannot write {}: {problem}", path.display())
            }
            Self::Cancelled => write!(f, "{Cancelled}"),
        }
    }
}

impl std::error::Error for BuildClusterPatchesError {}

impl From<Cancelled> for BuildClusterPatchesError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// What one image's `.sift` file says of it, as the file records it.
struct ImageFacts {
    features: u32,
    dims: [u32; 2],
}

/// Make the cluster patches of the images of `recon` from `index`, the SIFT
/// index of those images, and write them in the workspace at their key's path
/// ([`ClusterPatchesKey::file_path`]). The photographs are read through
/// `photographs`.
///
/// It is the two CLI steps in one: the background-floor clustering of `sfm match
/// --cluster`, run over the index with that command's defaults, and the
/// refinement of `sfm cluster-patches` with its defaults, so the file holds what
/// those two steps write from the same index. Its image table is the index's: the
/// images with a `.sift` file, in the image name order. It is built and written
/// again where a file with this key is there already.
///
/// `progress` gets the phases `count features`, `cluster features`, `read
/// photographs`, `refine patches` and `write cluster patches`. It uses the rayon
/// pool, so it is not for a call from inside a parallel loop.
///
/// ```no_run
/// use sfmtool_core::bench::{build_cluster_patches, build_sift_index, find_sift_index};
/// use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let progress = Progress::none();
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &progress)?;
/// let photographs = PhotographCache::new(PhotographCacheOptions::default());
/// build_sift_index(&recon, &progress)?;
/// if let Ok(index) = find_sift_index(&recon, &progress)? {
///     let built = build_cluster_patches(&recon, &index, &photographs, &progress)?;
///     println!("{} clusters in {}", built.file.clusters, built.file.path.display());
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`BuildClusterPatchesError`] says. A build that fails or is cancelled
/// leaves no partial file, and a file that was there stays as it was: the writer
/// streams into a temporary sibling and renames it over the file at the end.
pub fn build_cluster_patches(
    recon: &SfmrReconstruction,
    index: &FoundSiftIndex,
    photographs: &PhotographCache,
    progress: &Progress<'_>,
) -> Result<BuiltClusterPatches, BuildClusterPatchesError> {
    let (built, _, written) = make_and_write_cluster_patches(recon, index, photographs, progress)?;
    written?;
    Ok(built)
}

/// [`build_cluster_patches`], with the cluster patches themselves and what came of
/// writing them, for a caller that uses them also where their file cannot be
/// written. Their content hashes are empty: the writer computes those of the file.
#[allow(clippy::type_complexity)]
pub(crate) fn make_and_write_cluster_patches(
    recon: &SfmrReconstruction,
    index: &FoundSiftIndex,
    photographs: &PhotographCache,
    progress: &Progress<'_>,
) -> Result<
    (
        BuiltClusterPatches,
        MatchesData,
        Result<(), BuildClusterPatchesError>,
    ),
    BuildClusterPatchesError,
> {
    // On the 17-image seoul_bull capture the self-join and clustering are
    // 0.58 s of the 0.96 s, the refinement 0.36 s, and the metadata reads,
    // the decode and the write a few hundredths between them. The shares are
    // sixty-fourths near those, so they sum to one exactly.
    let [counting, clustering, reading, refining, writing] =
        progress.split([1.0 / 64.0, 32.0 / 64.0, 4.0 / 64.0, 24.0 / 64.0, 3.0 / 64.0]);
    let mipmap_options = photographs
        .mipmap_options_of(&recon.workspace_dir)
        .map_err(BuildClusterPatchesError::MipmapOptions)?;
    let record = ClusterPatchesKey::record(index.key, mipmap_options.as_ref());
    let key = ClusterPatchesKey::of_record(&record);

    let images = images_of_rows(recon, index)?;
    let facts = image_facts(recon, index, &images, &counting)?;
    let row_starts = row_starts(&facts, index)?;
    let clusters = cluster(index, &row_starts, &clustering)?;
    let (detected_positions, detected_shapes) = member_detections(index, &clusters, &row_starts)?;
    let pictures = read_photographs(recon, &images, photographs, &reading)?;
    let refined = refine(
        &pictures,
        &facts,
        &clusters,
        &detected_positions,
        &detected_shapes,
        &refining,
    )?;
    drop(pictures);
    let not_evaluated = refined
        .member_status
        .iter()
        .filter(|&&status| status == MemberStatus::NotEvaluated)
        .count();
    let elongated = refined.elongated_members;
    let data = matches_data(
        recon,
        index,
        record,
        &facts,
        clusters,
        detected_positions,
        detected_shapes,
        refined,
    );
    let file = FoundClusterPatches {
        path: key.file_path(&recon.workspace_dir),
        key,
        images: facts.len(),
        clusters: data.metadata.cluster_count.unwrap_or(0) as usize,
        members: data.metadata.cluster_member_count.unwrap_or(0) as usize,
    };
    progress.check_cancel()?;
    let written = write(&file.path, &data, &writing);
    let built = BuiltClusterPatches {
        file,
        not_evaluated,
        elongated,
    };
    Ok((built, data, written))
}

/// Write `data` at `path`, making the cache directory it is in where there is
/// none.
fn write(
    path: &Path,
    data: &MatchesData,
    progress: &Progress<'_>,
) -> Result<(), BuildClusterPatchesError> {
    let failed = |path: &Path, problem: String| BuildClusterPatchesError::Write {
        path: path.to_path_buf(),
        problem,
    };
    let _phase = progress.phase("write cluster patches");
    let directory = path.parent().expect("the cluster patches' directory");
    // Not `create_dir_all`: the workspace is there, since the `.sift` files
    // were read from it.
    if let Err(e) = std::fs::create_dir(directory) {
        if !directory.is_dir() {
            return Err(failed(directory, e.to_string()));
        }
    }
    write_cachedir_tag(directory).map_err(|e| failed(directory, e))?;
    sfmtool_matches_format::write_matches(path, data, ZSTD_LEVEL)
        .map_err(|e| failed(path, e.to_string()))?;
    // The writer reports nothing of its own, so its share of the bar is
    // filled once the file is whole.
    progress.set_fraction(1.0);
    Ok(())
}

fn index_error(index: &FoundSiftIndex, problem: impl fmt::Display) -> BuildClusterPatchesError {
    BuildClusterPatchesError::Index {
        path: index.path.clone(),
        problem: problem.to_string(),
    }
}

/// The [`index_error`] of a failed read of `index`. The reader's message names
/// the file, which an `Index` error's does too, so only what is wrong is kept.
pub(super) fn index_read_error(
    index: &FoundSiftIndex,
    error: KdfError,
) -> BuildClusterPatchesError {
    match error {
        KdfError::InFile { source, .. } => index_error(index, source),
        KdfError::IoPath { source, .. } => index_error(index, source),
        error => index_error(index, error),
    }
}

/// The image of `recon` that each row of `index` is.
fn images_of_rows(
    recon: &SfmrReconstruction,
    index: &FoundSiftIndex,
) -> Result<Vec<usize>, BuildClusterPatchesError> {
    let names: Vec<&str> = (recon.image_set.images.iter())
        .map(|image| image.name.as_str())
        .collect();
    let rows = SiftIndexRows::new(&index.forest, &names);
    (0..index.forest.image_count().unwrap_or(0) as u32)
        .map(|row| match rows.image(row) {
            Some(image) => Ok(image as usize),
            None => Err(index_error(
                index,
                "it holds an image that the reconstruction does not have",
            )),
        })
        .collect()
}

/// The feature count and the dimensions of the image of each row, off its
/// `.sift` metadata, which is where `sfm match --cluster` reads them.
///
/// Each file's content hash is compared with the one the index records, so an
/// index over other features than the `.sift` files hold now is refused rather
/// than clustered under the wrong ones.
fn image_facts(
    recon: &SfmrReconstruction,
    index: &FoundSiftIndex,
    images: &[usize],
    progress: &Progress<'_>,
) -> Result<Vec<ImageFacts>, BuildClusterPatchesError> {
    let phase = progress.phase("count features");
    let hashes = (index.forest.image_table()).map_or(&[][..], |table| &table.sift_content_hashes);
    let tally = Tally::new(&phase, images.len());
    let read: Vec<Result<Option<ImageFacts>, BuildClusterPatchesError>> = images
        .par_iter()
        .zip(hashes)
        .map(|(&image, indexed)| {
            if phase.is_cancelled() {
                return Ok(None);
            }
            let path = recon.sift_path_for_image_name(&recon.image_set.images[image].name);
            let (_, metadata, hashes) =
                sfmtool_sift_format::read_sift_metadata(&path).map_err(|e| {
                    BuildClusterPatchesError::SiftFile {
                        path: path.clone(),
                        problem: e.to_string(),
                    }
                })?;
            if sfmtool_archive_io::parse_hash_bytes(&hashes.content_xxh128).ok() != Some(*indexed) {
                return Err(index_error(
                    index,
                    format!("it is not an index of the features in {}", path.display()),
                ));
            }
            tally.one();
            Ok(Some(ImageFacts {
                features: metadata.feature_count,
                dims: [metadata.image_width, metadata.image_height],
            }))
        })
        .collect();
    settle(read, &phase)
}

/// The CSR offsets of the features of each row of the index's image table. The
/// index holds its features row by row, each row's in the order of its image's
/// `.sift` file. Checked against the index's own length.
fn row_starts(
    facts: &[ImageFacts],
    index: &FoundSiftIndex,
) -> Result<Vec<u32>, BuildClusterPatchesError> {
    let mut starts = Vec::with_capacity(facts.len() + 1);
    let mut at = 0u64;
    starts.push(0u32);
    for image in facts {
        at += u64::from(image.features);
        starts.push(u32::try_from(at).map_err(|_| {
            index_error(
                index,
                "it holds more features than a .matches file can name",
            )
        })?);
    }
    let held = index.forest.len();
    if at != held as u64 {
        return Err(index_error(
            index,
            format!("it holds {held} descriptors and the .sift files hold {at}"),
        ));
    }
    Ok(starts)
}

/// The background-floor clustering over the index, with `sfm match
/// --cluster`'s defaults. The members name their images by the index's rows.
fn cluster(
    index: &FoundSiftIndex,
    row_starts: &[u32],
    progress: &Progress<'_>,
) -> Result<Clusters, BuildClusterPatchesError> {
    let mut phase = progress.phase("cluster features");
    let params = BackgroundFloorParams {
        d: CLUSTER_D,
        alpha: CLUSTER_ALPHA as f32,
        min_size: CLUSTER_MIN_SIZE,
        forest: KdForestParams {
            max_leaf_checks: CLUSTER_MAX_LEAF_CHECKS,
            ..KdForestParams::accurate()
        },
    };
    let clusters = background_floor_clusters_lazy(&index.forest, row_starts, &params, &phase)
        .map_err(|e| match e {
            LazyClusterError::Cancelled => BuildClusterPatchesError::Cancelled,
            LazyClusterError::Kdf(e) => index_read_error(index, e),
            e => index_error(index, e),
        })?;
    progress_note!(phase, "{} clusters", clusters.cluster_starts.len() - 1);
    Ok(clusters)
}

/// Every member's detected position and affine shape, read out of the index's
/// feature geometry, which holds the `.sift` values bit for bit.
fn member_detections(
    index: &FoundSiftIndex,
    clusters: &Clusters,
    row_starts: &[u32],
) -> Result<(Array2<f32>, Array3<f32>), BuildClusterPatchesError> {
    let feature_ids: Vec<u32> = (clusters.member_images.iter())
        .zip(&clusters.member_features)
        .map(|(&row, &feature)| row_starts[row as usize] + feature)
        .collect();
    let forest: &LazyKdForestU8 = &index.forest;
    let geometry = forest
        .resolve_feature_geometry(&feature_ids)
        .map_err(|e| index_read_error(index, e))?
        .ok_or_else(|| {
            index_error(
                index,
                "it holds no keypoint geometry, so the clusters have no detections to refine from",
            )
        })?;
    let members = feature_ids.len();
    let mut positions = Array2::<f32>::zeros((members, 2));
    let mut shapes = Array3::<f32>::zeros((members, 2, 2));
    for (k, [centre, row0, row1]) in geometry.into_iter().enumerate() {
        positions[[k, 0]] = centre[0];
        positions[[k, 1]] = centre[1];
        shapes[[k, 0, 0]] = row0[0];
        shapes[[k, 0, 1]] = row0[1];
        shapes[[k, 1, 0]] = row1[0];
        shapes[[k, 1, 1]] = row1[1];
    }
    Ok((positions, shapes))
}

/// The photographs of `images` as the photograph cache answers them, each a
/// tiled photograph read from a full pyramid, in the order of the index's rows.
///
/// The cache decodes a photograph it does not hold with
/// [`ImageU8::read_rgb`](crate::camera::image::ImageU8::read_rgb), the reader
/// under `sfm cluster-patches`' `read_image_rgb`, into a pyramid of
/// `full_levels` depth, so the two builds hand the refinement the same RGB
/// pixels. The refinement averages a score over the channels, so the channel
/// order is the order of a floating-point sum, and reading the same order
/// keeps the two builds' arithmetic the same. What it decodes stays in the
/// cache for the caller's other reads.
///
/// A photograph the cache cannot hand back fails the build naming it, with the
/// error the cache remembered for it.
fn read_photographs(
    recon: &SfmrReconstruction,
    images: &[usize],
    cache: &PhotographCache,
    progress: &Progress<'_>,
) -> Result<Vec<Arc<TiledPhotograph>>, BuildClusterPatchesError> {
    let mut phase = progress.phase("read photographs");
    let paths: Vec<PathBuf> = images
        .iter()
        .map(|&image| (recon.workspace_dir).join(&recon.image_set.images[image].name))
        .collect();
    let paths: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let (found, tally) = cache.get_many(&paths, &phase)?;
    progress_note!(phase, "{tally}, {}", cache.stats().occupancy());
    found
        .into_iter()
        .zip(paths)
        .map(|(photograph, path)| match photograph {
            Some(photograph) => Ok(photograph),
            // `get_many` drops the reason; `get` answers it from the failure
            // the cache remembered, and decodes again only when the file
            // changed since or the cache keeps nothing.
            None => cache.get(path, &phase).map_err(|e| match e {
                GetError::Cancelled => BuildClusterPatchesError::Cancelled,
                e => BuildClusterPatchesError::Photograph(e),
            }),
        })
        .collect()
}

/// The refinement's answer for every member, in the member order of the
/// clusters it was given.
struct Refined {
    reference_members: Vec<u32>,
    member_status: Vec<MemberStatus>,
    member_positions: Array2<f64>,
    member_affine_shapes: Array3<f64>,
    member_zncc: Vec<f32>,
    member_shift_px: Vec<f32>,
    member_consistency_residual: Vec<f32>,
    /// The members refused for their elongation.
    elongated_members: usize,
}

/// `sfm cluster-patches`' refinement with its defaults, in one kernel call
/// with a region pool of its own, which counts the clusters it refines in the
/// `refine patches` phase and stops when the phase is cancelled.
///
/// The kernel reads only the feature rows its members name, so each image's
/// arrays hold the members' detections at their own rows and zeros elsewhere,
/// which is how `sfm cluster-patches` presents them: the same values at the
/// same rows as a `.sift` read, without opening a `.sift` file.
fn refine(
    photographs: &[Arc<TiledPhotograph>],
    facts: &[ImageFacts],
    clusters: &Clusters,
    detected_positions: &Array2<f32>,
    detected_shapes: &Array3<f32>,
    progress: &Progress<'_>,
) -> Result<Refined, BuildClusterPatchesError> {
    let phase = progress.phase("refine patches");
    let member_images = clusters.member_images.as_slice().expect("contiguous");
    let member_features = clusters.member_features.as_slice().expect("contiguous");
    let starts = clusters.cluster_starts.as_slice().expect("contiguous");

    let mut positions: Vec<Array2<f32>> = facts
        .iter()
        .map(|image| Array2::zeros((image.features as usize, 2)))
        .collect();
    let mut shapes: Vec<Array3<f32>> = facts
        .iter()
        .map(|image| Array3::zeros((image.features as usize, 2, 2)))
        .collect();
    for (k, (&image, &feature)) in member_images.iter().zip(member_features).enumerate() {
        let (image, feature) = (image as usize, feature as usize);
        positions[image][[feature, 0]] = detected_positions[[k, 0]];
        positions[image][[feature, 1]] = detected_positions[[k, 1]];
        for r in 0..2 {
            for c in 0..2 {
                shapes[image][[feature, r, c]] = detected_shapes[[k, r, c]];
            }
        }
    }
    let features: Vec<FeatureGeometry<'_>> = positions
        .iter()
        .zip(&shapes)
        .map(|(p, a)| FeatureGeometry {
            positions_xy: ArrayView2::from(p),
            affine_shapes: ArrayView3::from(a),
        })
        .collect();

    let sources: Vec<&TiledPhotograph> = photographs.iter().map(|p| &**p).collect();
    let result = refine_cluster_patches_borrowed(
        &sources,
        &RegionPool::for_kernel_call(),
        &features,
        starts,
        member_images,
        member_features,
        &refine_params(),
        &phase,
    )
    .map_err(|e| match e {
        PhotographReadError::Cancelled => BuildClusterPatchesError::Cancelled,
        e => BuildClusterPatchesError::Refine(e.to_string()),
    })?;
    let mut refined = Refined {
        reference_members: result.reference_members,
        member_status: result.member_status,
        member_positions: result.member_positions,
        member_affine_shapes: result.member_affine_shapes,
        member_zncc: result.member_zncc,
        member_shift_px: result.member_shift_px,
        member_consistency_residual: Vec::new(),
        elongated_members: result.elongated_members,
    };
    refined.member_consistency_residual = warp_consistency_residuals(
        starts,
        member_images,
        &refined.member_status,
        &refined.reference_members,
        refined.member_affine_shapes.view(),
        photographs.len(),
    );
    Ok(refined)
}

/// The file `sfm match --cluster` and then `sfm cluster-patches` write, from
/// what the build computed.
#[allow(clippy::too_many_arguments)]
fn matches_data(
    recon: &SfmrReconstruction,
    index: &FoundSiftIndex,
    record: serde_json::Value,
    facts: &[ImageFacts],
    clusters: Clusters,
    detected_positions: Array2<f32>,
    detected_shapes: Array3<f32>,
    refined: Refined,
) -> MatchesData {
    let cluster_count = clusters.cluster_starts.len() - 1;
    let member_count = clusters.member_images.len();
    let forest: &LazyKdForestU8 = &index.forest;
    let index_name = index
        .path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let options = serde_json::json!({
        "mode": "background-floor",
        "d": CLUSTER_D,
        "alpha": CLUSTER_ALPHA,
        "min_size": CLUSTER_MIN_SIZE,
        "max_leaf_checks": CLUSTER_MAX_LEAF_CHECKS,
        "index": index_name,
        INDEX_HASH_OPTION: forest.content_xxh128(),
    });
    let matching_options = (options.as_object().expect("an object").iter())
        .map(|(key, value)| (key.clone(), value.clone()))
        .chain([(CLUSTER_PATCHES_KEY_OPTION.to_string(), record)])
        .collect();
    let mut workspace: WorkspaceMetadata = recon.metadata.workspace.clone();
    workspace.absolute_path = recon.workspace_dir.display().to_string();
    workspace.relative_path = "..".into();
    let (image_names, feature_tool_hashes, sift_content_hashes) = match forest.image_table() {
        Some(table) => (
            table.names.clone(),
            table.feature_tool_hashes.clone(),
            table.sift_content_hashes.clone(),
        ),
        None => Default::default(),
    };

    // The output's stage is refinement, so the members the cascade measured
    // carry its geometry and the rest keep the detection they came in with.
    let mut positions = detected_positions;
    let mut shapes = detected_shapes;
    for (k, status) in refined.member_status.iter().enumerate() {
        let measured = status.is_measured();
        if !measured {
            continue;
        }
        positions[[k, 0]] = refined.member_positions[[k, 0]] as f32;
        positions[[k, 1]] = refined.member_positions[[k, 1]] as f32;
        for r in 0..2 {
            for c in 0..2 {
                shapes[[k, r, c]] = refined.member_affine_shapes[[k, r, c]] as f32;
            }
        }
    }

    let settings = refine_params();
    MatchesData {
        metadata: MatchesMetadata {
            version: sfmtool_matches_format::MATCHES_FORMAT_VERSION,
            matching_method: "cluster".into(),
            matching_tool: "sfmtool".into(),
            matching_tool_version: env!("CARGO_PKG_VERSION").into(),
            matching_options,
            workspace,
            timestamp: jiff::ZonedDateTime::now()
                .strftime("%Y-%m-%dT%H:%M:%S%.6f%:z")
                .to_string(),
            image_count: image_names.len() as u32,
            image_pair_count: None,
            match_count: None,
            cluster_count: Some(cluster_count as u32),
            cluster_member_count: Some(member_count as u32),
            has_two_view_geometries: false,
            has_clusters: true,
            has_cluster_patches: true,
        },
        content_hash: MatchesContentHash {
            metadata_xxh128: String::new(),
            images_xxh128: String::new(),
            image_pairs_xxh128: None,
            clusters_xxh128: None,
            cluster_patches_xxh128: None,
            two_view_geometries_xxh128: None,
            content_xxh128: String::new(),
        },
        image_names,
        feature_tool_hashes,
        sift_content_hashes,
        feature_counts: facts.iter().map(|image| image.features).collect(),
        image_dims: Array2::from_shape_vec(
            (facts.len(), 2),
            facts.iter().flat_map(|image| image.dims).collect(),
        )
        .expect("two per image"),
        image_pairs: None,
        clusters: Some(ClustersData {
            cluster_starts: clusters.cluster_starts,
            member_images: clusters.member_images,
            member_features: clusters.member_features,
            member_positions: Some(positions),
            member_affine_shapes: Some(shapes),
            matcher_options: options,
        }),
        cluster_patches: Some(ClusterPatchData {
            reference_members: Array1::from(refined.reference_members),
            member_status: refined
                .member_status
                .iter()
                .map(|&status| status as u8)
                .collect(),
            member_zncc: Array1::from(refined.member_zncc),
            member_shift_px: Array1::from(refined.member_shift_px),
            member_consistency_residual: Array1::from(refined.member_consistency_residual),
            member_cells: None,
            refine_options: serde_json::json!({
                "patch_size": PATCH_SIZE,
                "resolution": settings.resolution,
                "min_zncc": settings.min_zncc,
                "max_shift_scales": settings.max_shift_scales,
                "max_member_zncc_self_similarity_radius": settings.max_member_zncc_self_similarity_radius,
                "regate_at_refined_shape": settings.regate_at_refined_shape,
                "max_capped_cells": settings.max_capped_cells,
                "rotation_starts": settings.rotation_starts,
            }),
        }),
        two_view_geometries: None,
    }
}
