// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Background-floor track-cluster matcher.
//!
//! Instead of matching image pairs, this matcher clusters the whole corpus of
//! SIFT descriptors directly: each track's observations form a tight cluster in
//! descriptor space, so a single k-NN query per descriptor over a randomized
//! kd-tree forest ([`crate::features::kdforest`]) recovers candidate co-observations. Each
//! descriptor sets its own membership radius from its *background floor* — its
//! `d`-th-nearest distance marks the shell of unrelated features, and neighbours
//! within `alpha` of that floor are kept as candidates. Clusters are then
//! materialized by density-ordered seeding into a hard partition (one feature
//! per image per cluster), and a derived view expands them into the familiar
//! per-image-pair matches.
//!
//! All distances here are Euclidean L2 (square-rooted): the tuned defaults
//! (`d = 10`, `alpha = 0.8`) were fit in L2 space, while the forest reports
//! squared L2 internally.
//!
//! See `specs/core/features/track-cluster-matching.md` for the algorithm's design and
//! empirical justification.

#[cfg(test)]
mod tests;

pub mod covisibility;

use std::borrow::Cow;
use std::sync::{Mutex, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::features::kdforest::{
    KdForestError, KdForestParams, KdForestU8, KdfError, LazyKdForestU8, MAX_NEIGHBORS,
};
use crate::progress::{Cancelled, Progress};

/// Env-gated stage timing for the matcher. Enabled by setting
/// `SFMTOOL_CLUSTER_TIMING`; one cached bool check plus a few `Instant::now()`
/// per call otherwise. When on, [`background_floor_clusters`] and
/// [`clusters_to_pair_matches`] each print one `CLUSTER_TIMING ...` line to
/// stderr with per-stage wall-clock milliseconds (the SIFT `SIFT_TIMING`
/// precedent).
static CLUSTER_TIMING: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("SFMTOOL_CLUSTER_TIMING").is_some());

/// Corpus rows, or matches, handled between two reports of progress and two
/// checks for cancellation: a few milliseconds of the serial passes, and one
/// unit of work of the parallel one.
const ROWS_PER_REPORT: usize = 1 << 16;

/// Clusters expanded into matches between two reports of progress: one unit
/// of work of the parallel expansion.
const CLUSTERS_PER_REPORT: usize = 1 << 9;

/// The most blocks of consecutive lower images the matches are sorted in: one
/// unit of work of the sort.
const SORT_BLOCKS: usize = 1 << 8;

/// Tuning for the background-floor matcher. `Default` is the production config.
/// The k-NN query width is derived, not configured: `d + 1` (self + the `d`
/// nearest others), exactly enough that the background rank is the last column.
#[derive(Clone, Debug)]
pub struct BackgroundFloorParams {
    /// Background rank: the `d`-th-nearest distance is the background floor
    /// `B_i = dist[i, d]`. At most [`MAX_D`](Self::MAX_D). Default 10.
    pub d: usize,
    /// Radius multiplier: keep neighbours within `alpha * B_i`. Default 0.8.
    pub alpha: f32,
    /// Record a cluster only if it spans at least this many images. Default 2.
    pub min_size: usize,
    /// Index build + per-query search budget. Default `KdForestParams::accurate()`.
    pub forest: KdForestParams,
}

impl BackgroundFloorParams {
    /// The largest background rank: the k-NN query is `d + 1` wide, and a
    /// batch search returns at most [`MAX_NEIGHBORS`] neighbours per query.
    pub const MAX_D: usize = MAX_NEIGHBORS - 1;
}

impl Default for BackgroundFloorParams {
    fn default() -> Self {
        Self {
            d: 10,
            alpha: 0.8,
            min_size: 2,
            forest: KdForestParams::accurate(),
        }
    }
}

/// Materialized track clusters — the matcher's primary output. CSR layout:
/// cluster `c` owns members `cluster_starts[c] .. cluster_starts[c+1]`. Within a
/// cluster, members are sorted by image index, and a cluster holds at most one
/// feature per image (so member count == image span). Clusters are disjoint (a
/// hard partition of the participating features).
#[derive(Debug)]
pub struct Clusters {
    /// `(C + 1,)` CSR offsets into the member arrays.
    pub cluster_starts: Array1<u32>,
    /// `(M,)` member image index, aligned with `member_features`.
    pub member_images: Array1<u32>,
    /// `(M,)` member feature index (row in that image's `.sift` file).
    pub member_features: Array1<u32>,
}

/// Cross-image matches, in the parallel-array form the `.matches` writer wants.
#[derive(Debug)]
pub struct PairMatches {
    /// `(P, 2)` image-index pairs, each `[i, j]` with `i < j`, sorted ascending
    /// by `(i, j)`.
    pub image_index_pairs: Array2<u32>,
    /// `(P,)` number of matches in each pair; `sum == M`. Aligned to
    /// `image_index_pairs`.
    pub match_counts: Array1<u32>,
    /// `(M, 2)` feature-index pairs `[feat_i, feat_j]`, grouped by pair in the
    /// same order as `image_index_pairs`. `feat_i` indexes image `i`'s `.sift`
    /// rows, `feat_j` indexes image `j`'s.
    pub match_feature_indexes: Array2<u32>,
    /// `(M,)` Euclidean L2 descriptor distance per match, aligned to
    /// `match_feature_indexes`.
    pub match_descriptor_distances: Array1<f32>,
}

/// Errors from the input validation of the background-floor matcher and of
/// [`clusters_to_pair_matches`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterMatchError {
    /// The descriptor corpus has no rows.
    EmptyCorpus,
    /// The corpus has too few descriptors for the background rank to exist.
    CorpusSmallerThanFloor { n: usize, d: usize },
    /// `d` is more than [`BackgroundFloorParams::MAX_D`].
    FloorRankTooLarge { d: usize },
    /// `image_starts` is not a valid CSR offset array over the corpus.
    BadOffsets { n: usize },
    /// A neighbour index is neither a corpus row nor the padding sentinel.
    BadNeighborIndex { index: u32, n: usize },
    /// The supplied neighbour table does not match the corpus and `d`.
    BadNeighborTable {
        expected_width: usize,
        width: usize,
        rows: usize,
        indexes: usize,
    },
    /// `member_images` and `member_features` differ in length.
    MemberLengthMismatch { images: usize, features: usize },
    /// `cluster_starts` is not a valid CSR offset array over the `members`.
    BadClusterOffsets { members: usize },
    /// A cluster member names an image `image_starts` does not hold, or a
    /// feature index past that image's rows.
    MemberOutOfRange {
        member: usize,
        image: u32,
        feature: u32,
    },
    /// The forest over the corpus refused its input: a forest parameter
    /// out of range, or a descriptor width it cannot index.
    Forest(KdForestError),
    /// The `progress` the matcher was given was cancelled.
    Cancelled,
}

impl From<Cancelled> for ClusterMatchError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<KdForestError> for ClusterMatchError {
    fn from(error: KdForestError) -> Self {
        match error {
            KdForestError::Cancelled => Self::Cancelled,
            error => Self::Forest(error),
        }
    }
}

impl std::fmt::Display for ClusterMatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyCorpus => write!(f, "descriptor corpus is empty"),
            Self::CorpusSmallerThanFloor { n, d } => write!(
                f,
                "corpus has {n} descriptors; need more than d ({d}) for the floor"
            ),
            Self::FloorRankTooLarge { d } => write!(
                f,
                "d (background rank) must be at most {}, got {d}",
                BackgroundFloorParams::MAX_D
            ),
            Self::BadOffsets { n } => write!(
                f,
                "image_starts must be non-decreasing, start at 0, and end at N ({n})"
            ),
            Self::BadNeighborIndex { index, n } => {
                write!(f, "neighbour index {index} is outside corpus of {n} rows")
            }
            Self::BadNeighborTable {
                expected_width,
                width,
                rows,
                indexes,
            } => write!(
                f,
                "neighbour table must be {rows} x {expected_width}; got width {width} \
                 and {indexes} indexes"
            ),
            Self::MemberLengthMismatch { images, features } => write!(
                f,
                "member_images ({images}) and member_features ({features}) must have the \
                 same length"
            ),
            Self::BadClusterOffsets { members } => write!(
                f,
                "cluster_starts must be non-decreasing, start at 0, and end at M ({members})"
            ),
            Self::MemberOutOfRange {
                member,
                image,
                feature,
            } => write!(
                f,
                "cluster member {member} (image {image}, feature {feature}) is out of range"
            ),
            Self::Forest(error) => error.fmt(f),
            Self::Cancelled => write!(f, "the cluster matching was cancelled"),
        }
    }
}

impl std::error::Error for ClusterMatchError {}

/// Euclidean L2 distance between two `u8` descriptor rows (integer squared-L2
/// accumulation, `sqrt` only when reporting — like the forest itself).
fn l2_distance(a: ArrayView1<'_, u8>, b: ArrayView1<'_, u8>) -> f32 {
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x as i64 - y as i64;
        acc += diff * diff;
    }
    (acc as f64).sqrt() as f32
}

/// Background-floor track-cluster matcher: materialize the clusters.
///
/// `descriptors` is the `(N, D)` corpus of every image's SIFT descriptors,
/// concatenated image by image (uint8, D = 128). `image_starts` is a CSR-style
/// offset array of length `n_images + 1`: image `i` owns rows
/// `image_starts[i] .. image_starts[i+1]`, and row `r` of that image has
/// feature index `r - image_starts[i]`. Returns the materialized clusters —
/// the primary artefact.
///
/// `progress` is split between three phases: `forest build`, which reports
/// the build's fraction of points placed, `neighbour search`, which reports
/// the self-join's count of `descriptor` queries answered, and `clustering`,
/// which [`background_floor_clusters_from_neighbors`] reports into. A cancel
/// stops whichever is running and returns [`ClusterMatchError::Cancelled`].
pub fn background_floor_clusters(
    descriptors: ArrayView2<'_, u8>,
    image_starts: &[u32],
    params: &BackgroundFloorParams,
    progress: &Progress<'_>,
) -> Result<Clusters, ClusterMatchError> {
    let n = descriptors.nrows();
    let dim = descriptors.ncols();
    validate_floor_corpus(n, image_starts, params)?;
    let k = params.d + 1;
    let corpus: Cow<'_, [u8]> = match descriptors.as_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(descriptors.iter().copied().collect()),
    };
    // The build and the search take about the same time; the clustering is
    // a small part of the whole.
    let [build_progress, search_progress, cluster_progress] = progress.split([0.45, 0.45, 0.1]);
    let timing = *CLUSTER_TIMING;
    let t = std::time::Instant::now();
    let forest = {
        let phase = build_progress.phase("forest build");
        KdForestU8::build(&corpus, n, dim, params.forest, &phase)?
    };
    let t_build = t.elapsed();
    let t = std::time::Instant::now();
    // Self-join batch: process the queries in the forest's descriptor-space
    // locality order so consecutive queries hit cache-resident point rows
    // (identical results in identical positions — only the schedule changes).
    let (indexes, distances_sq) = {
        let phase = search_progress.phase("neighbour search");
        forest.search_batch_with_distances_ordered(
            &corpus,
            n,
            k,
            params.forest.max_leaf_checks,
            None,
            forest.locality_order(),
            &phase,
        )?
    };
    let t_query = t.elapsed();
    if timing {
        eprintln!(
            "CLUSTER_TIMING build={:.1}ms query={:.1}ms",
            t_build.as_secs_f64() * 1e3,
            t_query.as_secs_f64() * 1e3
        );
    }
    let phase = cluster_progress.phase("clustering");
    background_floor_clusters_from_neighbors(
        n,
        image_starts,
        params,
        &NeighborTable {
            indexes,
            distances_sq,
            width: k,
        },
        &phase,
    )
}

/// Why [`background_floor_clusters_lazy`] produced no clusters.
#[derive(Debug)]
pub enum LazyClusterError {
    /// The inputs disagree with each other or with the corpus.
    Cluster(ClusterMatchError),
    /// Reading the `.kdf` failed.
    Kdf(KdfError),
    /// The `progress` the matcher was given was cancelled, in the join or in
    /// the clustering after it.
    Cancelled,
}

impl From<ClusterMatchError> for LazyClusterError {
    fn from(error: ClusterMatchError) -> Self {
        match error {
            ClusterMatchError::Cancelled => Self::Cancelled,
            error => Self::Cluster(error),
        }
    }
}

impl From<KdfError> for LazyClusterError {
    fn from(error: KdfError) -> Self {
        match error {
            KdfError::Cancelled(_) => Self::Cancelled,
            error => Self::Kdf(error),
        }
    }
}

impl std::fmt::Display for LazyClusterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cluster(e) => e.fmt(f),
            Self::Kdf(e) => e.fmt(f),
            Self::Cancelled => ClusterMatchError::Cancelled.fmt(f),
        }
    }
}

impl std::error::Error for LazyClusterError {}

/// [`background_floor_clusters`] over a forest that stays on disk.
///
/// The k-NN table comes from [`LazyKdForestU8::self_join_with_distances`]
/// rather than from a forest built here, so neither the corpus nor the index is
/// held in memory: what is resident is the file's bounded cache and the
/// `N x (d + 1)` neighbour table. Results are identical to the in-memory
/// matcher over the forest the file was written from, because the file stores
/// that forest's exact topology and leaf order.
///
/// `image_starts` are the CSR offsets of the corpus's images in the feature-ID
/// order the file was written in. The per-query budget is
/// `params.forest.max_leaf_checks`: a `.kdf` stores no build-time default, so
/// it is always the caller's. The inputs are checked before the join, so a
/// `d` the corpus cannot hold is refused without a search.
///
/// `progress` is split between two phases, named as
/// [`background_floor_clusters`] names them: `neighbour search`, which reports
/// the join's count of `descriptor` queries answered, and `clustering`. A
/// cancel stops whichever is running and returns
/// [`LazyClusterError::Cancelled`].
pub fn background_floor_clusters_lazy(
    forest: &LazyKdForestU8,
    image_starts: &[u32],
    params: &BackgroundFloorParams,
    progress: &Progress<'_>,
) -> Result<Clusters, LazyClusterError> {
    let n = forest.len();
    validate_floor_corpus(n, image_starts, params)?;
    let k = params.d + 1;
    let [search_progress, cluster_progress] = progress.split([0.95, 0.05]);
    let (indexes, distances_sq) = {
        let phase = search_progress.phase("neighbour search");
        forest.self_join_with_distances(k, params.forest.max_leaf_checks, None, &phase)?
    };
    let phase = cluster_progress.phase("clustering");
    Ok(background_floor_clusters_from_neighbors(
        n,
        image_starts,
        params,
        &NeighborTable {
            indexes,
            distances_sq,
            width: k,
        },
        &phase,
    )?)
}

fn validate_floor_corpus(
    n: usize,
    image_starts: &[u32],
    params: &BackgroundFloorParams,
) -> Result<(), ClusterMatchError> {
    if n == 0 {
        return Err(ClusterMatchError::EmptyCorpus);
    }
    if params.d > BackgroundFloorParams::MAX_D {
        return Err(ClusterMatchError::FloorRankTooLarge { d: params.d });
    }
    if n <= params.d {
        return Err(ClusterMatchError::CorpusSmallerThanFloor { n, d: params.d });
    }
    validate_image_starts(n, image_starts)
}

/// Check that `image_starts` is a CSR offset array over `n` corpus rows with
/// at least one image.
fn validate_image_starts(n: usize, image_starts: &[u32]) -> Result<(), ClusterMatchError> {
    let offsets_valid = image_starts.len() >= 2
        && image_starts[0] == 0
        && image_starts.windows(2).all(|w| w[0] <= w[1])
        && image_starts[image_starts.len() - 1] as usize == n;
    if !offsets_valid {
        return Err(ClusterMatchError::BadOffsets { n });
    }
    Ok(())
}

/// The k-NN table [`background_floor_clusters`] computes before clustering.
///
/// Row `i` occupies `indexes[i * width .. (i + 1) * width]`, nearest first,
/// with `u32::MAX` and `f32::INFINITY` padding unfilled slots. Distances are
/// **squared** L2, as the forest reports them.
#[derive(Clone, Debug)]
pub struct NeighborTable {
    pub indexes: Vec<u32>,
    pub distances_sq: Vec<f32>,
    /// Query width, which the matcher requires to be `d + 1`.
    pub width: usize,
}

/// [`background_floor_clusters`] from a k-NN table computed elsewhere.
///
/// The clustering stage never looks at a descriptor — only at neighbour indexes
/// and distances — so it is separable from the search that produced them. That
/// is what lets the same clustering run over a table from the in-memory forest
/// or from a file-backed one, and it means a corpus too large to hold can still
/// be clustered once its neighbours are known.
///
/// `progress` receives the fraction of rows whose candidates are gathered, and
/// then the count of `descriptor` rows visited as seeds. A cancel returns
/// [`ClusterMatchError::Cancelled`]; it is checked every 65,536 rows of either
/// pass, and between the two.
pub fn background_floor_clusters_from_neighbors(
    n: usize,
    image_starts: &[u32],
    params: &BackgroundFloorParams,
    neighbors: &NeighborTable,
    progress: &Progress<'_>,
) -> Result<Clusters, ClusterMatchError> {
    validate_floor_corpus(n, image_starts, params)?;
    let k = params.d + 1;
    if neighbors.width != k
        || Some(neighbors.indexes.len()) != n.checked_mul(k)
        || Some(neighbors.distances_sq.len()) != n.checked_mul(k)
    {
        return Err(ClusterMatchError::BadNeighborTable {
            expected_width: k,
            width: neighbors.width,
            rows: n,
            indexes: neighbors.indexes.len(),
        });
    }
    if let Some(&index) = neighbors
        .indexes
        .iter()
        .find(|&&i| i != u32::MAX && i as usize >= n)
    {
        return Err(ClusterMatchError::BadNeighborIndex { index, n });
    }
    let idx = &neighbors.indexes;
    let dist_sq = &neighbors.distances_sq;
    let n_images = image_starts.len() - 1;

    // Row -> owning image.
    let mut image_of = vec![0u32; n];
    for img in 0..n_images {
        let lo = image_starts[img] as usize;
        let hi = image_starts[img + 1] as usize;
        image_of[lo..hi].fill(img as u32);
    }

    let [radius_progress, seed_progress] = progress.split([0.35, 0.65]);
    let timing = *CLUSTER_TIMING;
    let t = std::time::Instant::now();

    // Per-row within-radius cross-image candidates, with the L2 distance kept
    // alongside for the per-image nearest resolution below. The stride is the
    // full query width `k`: with `alpha >= 1` the floor neighbour itself can
    // pass the radius test, and if the forest misses the self-hit every one of
    // the `k` columns can be a kept candidate, so `d` slots would not suffice.
    let d = params.d;
    let alpha = params.alpha;
    // Only the first `cand_count[i]` slots of row `i` are ever read, so the
    // buffers start as zeroed memory, which the system maps as the parallel
    // pass first touches it, rather than filled in one serial pass that no
    // cancel could stop.
    let mut cand = vec![0u32; n * k];
    let mut cand_dist = vec![0f32; n * k];
    let mut cand_count = vec![0u32; n];
    // The rows are counted and reported under one lock, so the fractions reach
    // the sink in increasing order whichever worker finishes a chunk.
    let gathered = Mutex::new(0usize);
    cand.par_chunks_mut(ROWS_PER_REPORT * k)
        .zip(cand_dist.par_chunks_mut(ROWS_PER_REPORT * k))
        .zip(cand_count.par_chunks_mut(ROWS_PER_REPORT))
        .enumerate()
        .try_for_each(|(chunk, ((crows, drows), ccounts))| {
            radius_progress.check_cancel()?;
            let rows = crows
                .chunks_exact_mut(k)
                .zip(drows.chunks_exact_mut(k))
                .zip(ccounts.iter_mut());
            for (i, ((crow, drow), ccount)) in (chunk * ROWS_PER_REPORT..).zip(rows) {
                // An infinite floor (forest miss at the background rank) keeps
                // nothing — the radius test below never passes.
                let radius = alpha * dist_sq[i * k + d].sqrt();
                let mut m = 0;
                for c in 0..k {
                    let j = idx[i * k + c];
                    if j == u32::MAX || j as usize == i || image_of[j as usize] == image_of[i] {
                        continue;
                    }
                    let dist = dist_sq[i * k + c].sqrt();
                    if dist <= radius {
                        crow[m] = j;
                        drow[m] = dist;
                        m += 1;
                    }
                }
                *ccount = m as u32;
            }
            let mut gathered = gathered.lock().unwrap_or_else(PoisonError::into_inner);
            *gathered += ccounts.len();
            radius_progress.set_fraction(*gathered as f32 / n as f32);
            Ok::<_, Cancelled>(())
        })?;

    let t_radius = t.elapsed();
    let t = std::time::Instant::now();

    // Density-ordered seeding: walk rows densest-first (row index breaks ties,
    // so the order — and the result — is deterministic), claiming members into
    // a hard partition.
    // A row has at most `k` candidates, so one counting pass sorts them:
    // `next[c]` is where the next row with `c` candidates goes.
    seed_progress.check_cancel()?;
    let mut next = vec![0usize; k + 1];
    for &count in &cand_count {
        next[count as usize] += 1;
    }
    let mut start = 0;
    for slot in next.iter_mut().rev() {
        start += std::mem::replace(slot, start);
    }
    let mut order = vec![0u32; n];
    for (row, &count) in cand_count.iter().enumerate() {
        let slot = &mut next[count as usize];
        order[*slot] = row as u32;
        *slot += 1;
    }

    let mut claimed = vec![false; n];
    let mut cluster_starts: Vec<u32> = vec![0];
    let mut member_images: Vec<u32> = Vec::new();
    let mut member_features: Vec<u32> = Vec::new();
    // Scratch: (image, distance to seed, row) — at most one entry per image.
    let mut members: Vec<(u32, f32, u32)> = Vec::with_capacity(d + 1);

    let mut visited = 0usize;
    for seeds in order.chunks(ROWS_PER_REPORT) {
        seed_progress.check_cancel()?;
        for &s in seeds {
            let si = s as usize;
            if claimed[si] {
                continue;
            }
            members.clear();
            members.push((image_of[si], 0.0, s));
            let count = cand_count[si] as usize;
            for c in 0..count {
                let j = cand[si * k + c];
                if claimed[j as usize] {
                    continue;
                }
                let dist = cand_dist[si * k + c];
                let image = image_of[j as usize];
                // One feature per image: keep the nearest to the seed, breaking
                // distance ties by the smaller row index.
                match members.iter_mut().find(|m| m.0 == image) {
                    Some(existing) => {
                        if (dist, j) < (existing.1, existing.2) {
                            existing.1 = dist;
                            existing.2 = j;
                        }
                    }
                    None => members.push((image, dist, j)),
                }
            }

            if members.len() >= params.min_size {
                members.sort_unstable_by_key(|m| m.0);
                for &(image, _, row) in &members {
                    claimed[row as usize] = true;
                    member_images.push(image);
                    member_features.push(row - image_starts[image as usize]);
                }
                cluster_starts.push(member_images.len() as u32);
            } else {
                claimed[si] = true;
            }
        }
        visited += seeds.len();
        seed_progress.count(visited as u64, Some(n as u64), "descriptor");
    }

    if timing {
        // Build and query are timed by whoever produced the neighbour table;
        // this stage reports only the work it does itself.
        eprintln!(
            "CLUSTER_TIMING floor radius_ms={:.1} seed_ms={:.1} n={} clusters={}",
            t_radius.as_secs_f64() * 1e3,
            t.elapsed().as_secs_f64() * 1e3,
            n,
            cluster_starts.len() - 1,
        );
    }

    Ok(Clusters {
        cluster_starts: Array1::from_vec(cluster_starts),
        member_images: Array1::from_vec(member_images),
        member_features: Array1::from_vec(member_features),
    })
}

/// A match as [`clusters_to_pair_matches`] sorts it: the lower and the higher
/// image, the feature index in each, and the descriptor distance.
type Match = (u32, u32, u32, u32, f32);

/// Derived view: expand clusters into cross-image matches, bucketed by image
/// pair. Every pair of members of one cluster that lie on different images is
/// one match, with the lower image first; members on one image give none. A
/// cluster may list its members in any order. For the matcher's own clusters,
/// sorted by image with at most one member per image, a cluster of `m`
/// members gives all its `m(m-1)/2` member pairs and each image pair is
/// one-to-one. `descriptors` and `image_starts` must be the same arrays the
/// clusters were built from; they supply the L2 match distances.
///
/// The inputs are checked before any work: `image_starts` must be a CSR
/// offset array over the rows of `descriptors`
/// ([`ClusterMatchError::BadOffsets`]), the two member arrays must have one
/// length ([`ClusterMatchError::MemberLengthMismatch`]), `cluster_starts` must
/// be a CSR offset array over the members
/// ([`ClusterMatchError::BadClusterOffsets`]), and every member must name an
/// image of `image_starts` and a feature within that image's rows
/// ([`ClusterMatchError::MemberOutOfRange`]). The `Clusters` arrays may have
/// any memory layout.
///
/// `progress` receives the count of `clusters` expanded, and then the
/// fraction of the matches sorted and grouped by image pair. A cancel returns
/// [`ClusterMatchError::Cancelled`]; it is checked for each cluster member,
/// before each block of matches is sorted, and at most every 65,536 matches
/// grouped.
pub fn clusters_to_pair_matches(
    clusters: &Clusters,
    descriptors: ArrayView2<'_, u8>,
    image_starts: &[u32],
    progress: &Progress<'_>,
) -> Result<PairMatches, ClusterMatchError> {
    let timing = *CLUSTER_TIMING;
    let t0 = std::time::Instant::now();
    validate_image_starts(descriptors.nrows(), image_starts)?;
    let starts = clusters.cluster_starts.as_standard_layout();
    let images = clusters.member_images.as_standard_layout();
    let features = clusters.member_features.as_standard_layout();
    let starts = starts.as_slice().expect("standard layout is contiguous");
    let images = images.as_slice().expect("standard layout is contiguous");
    let features = features.as_slice().expect("standard layout is contiguous");

    let m = images.len();
    if features.len() != m {
        return Err(ClusterMatchError::MemberLengthMismatch {
            images: m,
            features: features.len(),
        });
    }
    let csr_valid = !starts.is_empty()
        && starts[0] == 0
        && starts.windows(2).all(|w| w[0] <= w[1])
        && starts[starts.len() - 1] as usize == m;
    if !csr_valid {
        return Err(ClusterMatchError::BadClusterOffsets { members: m });
    }
    let n_images = image_starts.len() - 1;
    for (member, (&image, &feature)) in images.iter().zip(features).enumerate() {
        let img = image as usize;
        if img >= n_images
            || image_starts[img] as usize + feature as usize >= image_starts[img + 1] as usize
        {
            return Err(ClusterMatchError::MemberOutOfRange {
                member,
                image,
                feature,
            });
        }
    }
    let n_clusters = starts.len() - 1;

    let [expand_progress, sort_progress, group_progress] = progress.split([0.35, 0.35, 0.3]);

    // A cluster may list its members in any order and hold several members of
    // one image, so each member pair on two images is put lower image first,
    // and a pair on one image gives no match. The clusters are counted and
    // reported under one lock, so the counts reach the sink in increasing
    // order whichever worker finishes a chunk.
    let expanded = Mutex::new(0usize);
    let chunks: Vec<Vec<Match>> = (0..n_clusters)
        .step_by(CLUSTERS_PER_REPORT)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|first| {
            let end = (first + CLUSTERS_PER_REPORT).min(n_clusters);
            let mut edges = Vec::new();
            for c in first..end {
                let hi = starts[c + 1] as usize;
                for a in starts[c] as usize..hi {
                    expand_progress.check_cancel()?;
                    edges.extend(((a + 1)..hi).filter_map(|b| {
                        let (a, b) = match images[a].cmp(&images[b]) {
                            std::cmp::Ordering::Less => (a, b),
                            std::cmp::Ordering::Greater => (b, a),
                            std::cmp::Ordering::Equal => return None,
                        };
                        // In range: every member was checked above.
                        let row_a =
                            image_starts[images[a] as usize] as usize + features[a] as usize;
                        let row_b =
                            image_starts[images[b] as usize] as usize + features[b] as usize;
                        let dist = l2_distance(descriptors.row(row_a), descriptors.row(row_b));
                        Some((images[a], images[b], features[a], features[b], dist))
                    }));
                }
            }
            // So that each block of lower images is one slice of the chunk.
            edges.sort_unstable_by_key(|edge: &Match| edge.0);
            let mut expanded = expanded.lock().unwrap_or_else(PoisonError::into_inner);
            *expanded += end - first;
            expand_progress.count(*expanded as u64, Some(n_clusters as u64), "clusters");
            Ok(edges)
        })
        .collect::<Result<_, Cancelled>>()?;

    // Sort by image pair and then feature indexes, each block of lower images
    // on its own, so that a cancel is seen between blocks.
    let images_per_block = n_images.div_ceil(SORT_BLOCKS);
    let firsts: Vec<usize> = (0..n_images).step_by(images_per_block).collect();
    let sorted = Mutex::new(0usize);
    let blocks: Vec<Vec<Match>> = firsts
        .par_iter()
        .map(|&first| {
            let mut edges = Vec::new();
            for chunk in &chunks {
                sort_progress.check_cancel()?;
                let start = chunk.partition_point(|edge| (edge.0 as usize) < first);
                let rest = &chunk[start..];
                let len = rest.partition_point(|edge| (edge.0 as usize) < first + images_per_block);
                edges.extend_from_slice(&rest[..len]);
            }
            edges.sort_unstable_by_key(|edge| (edge.0, edge.1, edge.2, edge.3));
            let mut sorted = sorted.lock().unwrap_or_else(PoisonError::into_inner);
            *sorted += 1;
            sort_progress.set_fraction(*sorted as f32 / firsts.len() as f32);
            Ok(edges)
        })
        .collect::<Result<_, Cancelled>>()?;
    drop(chunks);

    let match_total: usize = blocks.iter().map(Vec::len).sum();
    let mut image_index_pairs: Vec<u32> = Vec::new();
    let mut match_counts: Vec<u32> = Vec::new();
    let mut match_feature_indexes: Vec<u32> = Vec::with_capacity(match_total * 2);
    let mut match_descriptor_distances: Vec<f32> = Vec::with_capacity(match_total);

    for group in blocks
        .iter()
        .flat_map(|block| block.chunks(ROWS_PER_REPORT))
    {
        group_progress.check_cancel()?;
        for &(img_lo, img_hi, feat_lo, feat_hi, dist) in group {
            let is_new_pair = match image_index_pairs.rchunks(2).next() {
                Some(last) => last != [img_lo, img_hi],
                None => true,
            };
            if is_new_pair {
                image_index_pairs.extend([img_lo, img_hi]);
                match_counts.push(0);
            }
            *match_counts.last_mut().unwrap() += 1;
            match_feature_indexes.extend([feat_lo, feat_hi]);
            match_descriptor_distances.push(dist);
        }
        group_progress.set_fraction(match_descriptor_distances.len() as f32 / match_total as f32);
    }
    // For clusters that give no match, whose loop reports nothing.
    group_progress.set_fraction(1.0);

    let pair_count = match_counts.len();
    let match_count = match_descriptor_distances.len();
    if timing {
        eprintln!(
            "CLUSTER_TIMING pairs total_ms={:.1} pairs={} matches={}",
            t0.elapsed().as_secs_f64() * 1e3,
            pair_count,
            match_count,
        );
    }
    Ok(PairMatches {
        image_index_pairs: Array2::from_shape_vec((pair_count, 2), image_index_pairs).unwrap(),
        match_counts: Array1::from_vec(match_counts),
        match_feature_indexes: Array2::from_shape_vec((match_count, 2), match_feature_indexes)
            .unwrap(),
        match_descriptor_distances: Array1::from_vec(match_descriptor_distances),
    })
}
