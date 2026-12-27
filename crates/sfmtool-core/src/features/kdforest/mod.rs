// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Randomized kd-tree forest: a pure-Rust approximate nearest-neighbor (ANN)
//! index for high-dimensional data such as SIFT descriptors.
//!
//! Implements the *multiple randomized kd-trees* of Muja & Lowe, "Fast
//! Approximate Nearest Neighbors with Automatic Algorithm Configuration"
//! (VISAPP 2009, §3.1), building on the randomized trees of Silpa-Anan &
//! Hartley, the priority-queue search of Arya et al., and the best-bin-first
//! fixed-budget stopping criterion of Beis & Lowe.
//!
//! Exact kd-trees (see [`crate::spatial`]) degenerate to near-linear search in
//! the ~128 dimensions of a SIFT descriptor. The forest trades a small,
//! controllable loss in accuracy for one to three orders of magnitude in speed:
//! it builds `T` independent trees whose split dimensions are randomized among
//! the top-variance axes, then searches them together under a single
//! best-bin-first priority queue with a fixed budget of distance computations.
//!
//! The index is generic over a scalar [`ForestScalar`] (`u8` for descriptors,
//! `f32` for general vectors) and works on flat row-major coordinate arrays,
//! mirroring [`crate::spatial::PointCloud`]. Descriptor distances stay in the
//! integer domain (`i64` squared-L2), matching
//! [`crate::features::feature_match::descriptor`]; `sqrt` is taken only when reporting.
//!
//! The design is `specs/core/features/randomized-kdtree-forest.md`; the
//! file-backed forest and the patch constellation query in this module have
//! their own specs, `lazy-kdforest-query.md` and `kdf-constellation-query.md`
//! in the same directory.
//!
//! # Example
//! ```
//! use sfmtool_core::features::kdforest::{KdForestU8, KdForestParams};
//! use sfmtool_core::progress::Progress;
//!
//! // Three 4-D u8 points, row-major.
//! let points: Vec<u8> = vec![
//!     0, 0, 0, 0,
//!     10, 10, 10, 10,
//!     0, 1, 0, 1,
//! ];
//! let forest = KdForestU8::build(&points, 3, 4, KdForestParams::balanced(), &Progress::none())
//!     .expect("the input is valid and nothing asked it to stop");
//! let nbrs = forest.search(&[0, 0, 0, 0], 1, 64, None).expect("the query is 4-D");
//! assert_eq!(nbrs[0].index, 0);
//! ```

mod build;
mod calibrate;
mod constellation;
mod distance;
mod error;
mod neighbor_index;
mod persistent;
mod search;

#[cfg(test)]
mod tests;

pub use constellation::{
    constellation_at_pixel, constellation_from_keypoints, constellation_query,
    radius_for_feature_count, AffineRefit, Constellation, ConstellationCorrespondence,
    ConstellationDescriptors, ConstellationMatch, ConstellationParams, FeatureSources,
    ImageKeypoints, PatchConstellation, QueryImage, ResidentSources,
};
pub use distance::{ForestScalar, OrdF32};
pub use error::KdForestError;
pub use neighbor_index::NeighborIndex;
pub use persistent::{LazyKdForest, LazyKdForestF32, LazyKdForestU8, LazyQueryStats};
pub use search::Neighbor;
pub use sfmtool_kdf_format::{
    FeatureGeometry, FeatureOrigin, KdfError, KdfImageTable, KdfIoStats, KdfOpenOptions,
    KdfSiftSources, KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions,
    KDF_FORMAT_VERSION,
};

use build::{build_tree, BuildProgress, Node, Tree, PARALLEL_MIN_POINTS};
use error::{check_finite, check_order, check_queries, check_rows, padded_tables};
use rayon::prelude::*;

use std::sync::{Mutex, PoisonError};

use crate::progress::{Cancelled, Progress};

/// How many batch queries pass between two counts a batch search
/// ([`KdForest::search_batch`] and its two siblings, and the file-backed
/// forest's batches and self-join) reports.
///
/// Large enough that the reporting costs nothing against the searches, and
/// small enough that the bar moves many times over a corpus of a few thousand
/// descriptors.
const BATCH_REPORT_EVERY: usize = 1024;

/// Print per-query search diagnostics to stderr when `SFMTOOL_KDFOREST_STATS` is
/// set, to any value (`0` and the empty string included).
///
/// Mirrors the SIFT/optical-flow `*_STATS`/`*_TIMING` precedent; one cached bool
/// check per batch when unset. Reported by [`KdForest::search_batch`] et al.
static KDFOREST_STATS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("SFMTOOL_KDFOREST_STATS").is_some());

/// The most neighbours a batch search returns for each query, in memory and
/// file-backed.
///
/// A batch allocates and fills `n_queries * k` slots of 8 bytes however few
/// points there are, so a `k` given by mistake would use up the machine's
/// memory. A single search has no such limit, as it holds no more neighbours
/// than there are points.
pub const MAX_NEIGHBORS: usize = 1024;

/// Tunable parameters for a [`KdForest`].
///
/// Defaults follow Muja & Lowe (2009); `max_leaf_checks` is the precision/speed
/// dial and the only value most callers vary (directly or via
/// [`KdForest::calibrate_max_leaf_checks`]).
#[derive(Clone, Copy, Debug)]
pub struct KdForestParams {
    /// `T`: number of independent randomized trees. More trees raise precision
    /// (gains saturate around ~20 in the paper) at linear memory cost. A
    /// build takes from 1 to [`MAX_NUM_TREES`](Self::MAX_NUM_TREES); a `.kdf`
    /// file with more is still read.
    pub num_trees: usize,
    /// Number of top-variance dimensions the split axis is drawn from at random
    /// (the paper's `D`). Its fixed `D = 5` works well across datasets.
    pub split_dim_candidates: usize,
    /// Maximum points per leaf bucket before a node is split.
    pub leaf_size: usize,
    /// `L_max`: default budget of unique distance computations per query. The
    /// precision dial — larger is more accurate and slower.
    pub max_leaf_checks: usize,
    /// Base RNG seed for reproducible tree construction.
    pub seed: u64,
}

impl Default for KdForestParams {
    fn default() -> Self {
        Self::balanced()
    }
}

impl KdForestParams {
    /// The most trees [`KdForest::build`] makes. A `.kdf` file with more is
    /// still read.
    ///
    /// Every tree holds an ID for each point as well as its nodes, so a build
    /// allocates in proportion to `num_trees` however few points there are,
    /// and a count given by mistake would use up the machine's memory.
    /// Precision stops gaining at around 20 trees, far below this.
    pub const MAX_NUM_TREES: usize = 1024;

    /// Balanced default: 4 trees, a moderate budget. Good for SIFT-sized work.
    pub fn balanced() -> Self {
        Self {
            num_trees: 4,
            split_dim_candidates: 5,
            leaf_size: 16,
            max_leaf_checks: 128,
            seed: 0,
        }
    }

    /// Fast preset: same forest, smaller budget — lower precision, lower latency.
    pub fn fast() -> Self {
        Self {
            max_leaf_checks: 32,
            ..Self::balanced()
        }
    }

    /// Accurate preset: more trees and a larger budget — higher precision.
    pub fn accurate() -> Self {
        Self {
            num_trees: 8,
            max_leaf_checks: 512,
            ..Self::balanced()
        }
    }

    /// The checks [`KdForest::build`] makes on the parameters, for a caller
    /// that checks them once before building many forests.
    ///
    /// # Errors
    ///
    /// [`KdForestError::InvalidInput`] for a `num_trees`,
    /// `split_dim_candidates` or `leaf_size` of 0, or a `num_trees` above
    /// [`MAX_NUM_TREES`](Self::MAX_NUM_TREES).
    pub fn validate(&self) -> Result<(), KdForestError> {
        for (name, value) in [
            ("num_trees", self.num_trees),
            ("split_dim_candidates", self.split_dim_candidates),
            ("leaf_size", self.leaf_size),
        ] {
            if value == 0 {
                return Err(KdForestError::invalid(name, "must be at least 1, got 0"));
            }
        }
        if self.num_trees > Self::MAX_NUM_TREES {
            return Err(KdForestError::invalid(
                "num_trees",
                format!(
                    "must be at most {}, got {}",
                    Self::MAX_NUM_TREES,
                    self.num_trees
                ),
            ));
        }
        Ok(())
    }
}

/// A randomized kd-tree forest over `n_points` points of dimension `dim`.
///
/// Built once from a flat row-major coordinate array, then queried many times.
/// `Send`/`Sync`: queries borrow the forest immutably and own their per-query
/// scratch, so [`search_batch`](KdForest::search_batch) parallelizes freely.
pub struct KdForest<S: ForestScalar> {
    points: Vec<S>,
    n_points: usize,
    dim: usize,
    trees: Vec<Tree<S>>,
    params: KdForestParams,
}

impl<S: ForestScalar> KdForest<S> {
    /// Build a forest from a flat row-major array of `n_points * dim` values.
    ///
    /// The `T` trees are constructed in parallel, each from its own seeded RNG
    /// (`seed + tree_index`), and within a tree the two subtrees of every node
    /// of at least 1,024 points are built in parallel too, each from the RNG
    /// state a depth-first build would reach it with. So the result is
    /// deterministic for a given seed regardless of thread count.
    ///
    /// A forest over a few million descriptors is seconds of work, which is
    /// long enough that a caller drawing a bar needs to hear from it, so
    /// `progress` is a parameter rather than an entry point of its own; a
    /// caller with nothing to report through passes [`Progress::none`], and a
    /// build behind one of those can never be cancelled. What it reports is a
    /// fraction of its own range, counted in **points placed in a leaf** across
    /// every tree: the trees are built in parallel, so per-tree reporting would
    /// be a handful of steps that all land at the end, while points placed
    /// moves evenly from the first leaf to the last. The forest is the same one
    /// either way -- the counter changes nothing about which points a split
    /// sends where.
    ///
    /// # Errors
    ///
    /// [`KdForestError::InvalidInput`] when `points` does not hold
    /// `n_points * dim` values, `dim` is not in `1..=u16::MAX`, `n_points` is
    /// more than `i32::MAX`, a coordinate is NaN or infinite, which would
    /// corrupt the distance ordering (see [`OrdF32`]), or `params` is refused
    /// by [`KdForestParams::validate`].
    ///
    /// [`KdForestError::Cancelled`] when the flag on `progress` is set, read
    /// once per leaf. Nothing is handed back then -- a forest missing the
    /// trees that had not finished is not a forest.
    ///
    /// ```
    /// use sfmtool_core::features::kdforest::{KdForestParams, KdForestU8};
    /// use sfmtool_core::progress::Progress;
    ///
    /// let points: Vec<u8> = vec![0, 0, 0, 0, 10, 10, 10, 10, 0, 1, 0, 1];
    /// let forest =
    ///     KdForestU8::build(&points, 3, 4, KdForestParams::balanced(), &Progress::none())
    ///         .expect("the input is valid and nothing asked it to stop");
    /// assert_eq!(forest.len(), 3);
    /// ```
    pub fn build(
        points: &[S],
        n_points: usize,
        dim: usize,
        params: KdForestParams,
        progress: &Progress<'_>,
    ) -> Result<Self, KdForestError> {
        if dim == 0 || dim > u16::MAX as usize {
            return Err(KdForestError::invalid(
                "dim",
                format!(
                    "(the number of values per point) must be from 1 to {}, got {dim}",
                    u16::MAX
                ),
            ));
        }
        // A tree's build indexes its nodes, up to `2 * n_points - 1` of them,
        // and its variance-sample positions, 100 for each node of more than
        // 100 points, with a u32. Both counts fit up to this many points.
        if n_points > i32::MAX as usize {
            return Err(KdForestError::invalid(
                "n_points",
                format!(
                    "must be at most {}, the most a tree's u32 indexes allow, got {n_points}",
                    i32::MAX
                ),
            ));
        }
        check_rows("points", points.len(), n_points, dim)?;
        params.validate()?;
        check_finite("points", points)?;

        let counter = BuildProgress::new(progress, params.num_trees, n_points);
        let trees: Vec<Tree<S>> = (0..params.num_trees)
            .into_par_iter()
            .map(|t| {
                let ids: Vec<u32> = (0..n_points as u32).collect();
                build_tree(
                    points,
                    dim,
                    ids,
                    &params,
                    params.seed.wrapping_add(t as u64),
                    &counter,
                    PARALLEL_MIN_POINTS,
                )
            })
            .collect::<Result<_, Cancelled>>()?;
        progress.set_fraction(1.0);

        Ok(Self {
            points: points.to_vec(),
            n_points,
            dim,
            trees,
            params,
        })
    }

    /// Number of points in the forest.
    pub fn len(&self) -> usize {
        self.n_points
    }

    /// Whether the forest is empty.
    pub fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Dimensionality of the indexed points.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The flat row-major coordinates the forest was built from,
    /// `len() * dim()` values, so a caller that queries another forest with
    /// them need not keep a second copy.
    pub fn points(&self) -> &[S] {
        &self.points
    }

    /// The parameters this forest was built with.
    pub fn params(&self) -> KdForestParams {
        self.params
    }

    /// Batched k-NN: flat `n_queries * dim` queries in, flat `n_queries * k`
    /// point indices out (row-major), `u32::MAX` padding where fewer than `k`
    /// neighbors are found (or fall within `max_dist`). Parallel over rows.
    ///
    /// `max_leaf_checks` is the soft per-query budget; see
    /// [`search`](KdForest::search) for its exact semantics.
    ///
    /// A batch over a whole corpus is seconds of work, so this takes a
    /// `progress`: it reports the count of `descriptor` queries answered, once
    /// per `BATCH_REPORT_EVERY` queries and at the end, and reads the cancel
    /// flag in front of every query. The answers are the same with or without
    /// a sink.
    ///
    /// # Errors
    ///
    /// [`KdForestError::InvalidInput`] when `queries` does not hold
    /// `n_queries * dim` values or holds a NaN or infinite coordinate,
    /// `max_dist` is negative or NaN, or `k` is more than [`MAX_NEIGHBORS`]
    /// or its `n_queries * k` results cannot be allocated.
    ///
    /// [`KdForestError::Cancelled`] when the flag on `progress` is set.
    /// Nothing is handed back then, since a partly filled table is not the
    /// batch's answer.
    pub fn search_batch(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: &Progress<'_>,
    ) -> Result<Vec<u32>, KdForestError> {
        self.search_batch_inner(
            queries,
            n_queries,
            k,
            max_leaf_checks,
            max_dist,
            None,
            progress,
        )
        .map(|(indices, _)| indices)
    }

    /// As [`search_batch`](KdForest::search_batch) but also returns the squared
    /// distances (flat `n_queries * k`, `f32::INFINITY` padding), for ratio
    /// tests and thresholding. It reports through `progress` and is cancelled
    /// by it as [`search_batch`](KdForest::search_batch) is.
    ///
    /// # Errors
    ///
    /// As [`search_batch`](KdForest::search_batch).
    pub fn search_batch_with_distances(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdForestError> {
        self.search_batch_inner(
            queries,
            n_queries,
            k,
            max_leaf_checks,
            max_dist,
            None,
            progress,
        )
    }

    /// As [`search_batch_with_distances`](KdForest::search_batch_with_distances),
    /// but *processing* the queries in the given order (a permutation of
    /// `0..n_queries`) while still returning results in query order.
    ///
    /// Each query is independent and deterministic, so the schedule changes
    /// nothing about the output — only about cache behavior: batch k-NN over a
    /// large corpus is bound by random point-row fetches, and queries that are
    /// neighbors in descriptor space check heavily overlapping row sets. An
    /// order that keeps similar queries consecutive (e.g.
    /// [`locality_order`](KdForest::locality_order) for self-join batches)
    /// turns most of those fetches into cache hits.
    ///
    /// It reports through `progress` and is cancelled by it as
    /// [`search_batch`](KdForest::search_batch) is.
    ///
    /// # Errors
    ///
    /// As [`search_batch`](KdForest::search_batch), and
    /// [`KdForestError::InvalidInput`] when `order` is not a permutation of
    /// `0..n_queries`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch_with_distances_ordered(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        order: &[u32],
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdForestError> {
        check_order(order, n_queries)?;
        self.search_batch_inner(
            queries,
            n_queries,
            k,
            max_leaf_checks,
            max_dist,
            Some(order),
            progress,
        )
    }

    /// A descriptor-space locality permutation of the indexed points: tree 0's
    /// leaf layout, in which neighboring entries fall in the same or nearby
    /// leaves. The natural processing order for self-join batches (querying
    /// the corpus against itself) via
    /// [`search_batch_with_distances_ordered`](KdForest::search_batch_with_distances_ordered).
    pub fn locality_order(&self) -> &[u32] {
        &self.trees[0].point_ids
    }

    /// One tree's leaf-ordered point IDs and the start of each leaf within them.
    ///
    /// Together over all trees this is the hypergraph a shared-corpus ordering
    /// policy optimizes against: each leaf is a set of point IDs that a single
    /// query evaluates together, so an assignment that keeps a leaf's members in
    /// one descriptor block turns its reads into one read. Returned rather than
    /// computed inside the writer because choosing that assignment is a policy
    /// question, and the useful policies are easier to try outside Rust.
    ///
    /// # Errors
    ///
    /// [`KdForestError::InvalidInput`] when `tree` is not below
    /// [`num_trees`](KdForest::num_trees).
    pub fn tree_leaves(&self, tree: usize) -> Result<(&[u32], Vec<u32>), KdForestError> {
        let t = self.trees.get(tree).ok_or_else(|| {
            KdForestError::invalid(
                "tree",
                format!(
                    "is out of range: the forest has {} trees, got {tree}",
                    self.trees.len()
                ),
            )
        })?;
        let mut starts: Vec<u32> = t
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::Leaf { start, .. } => Some(*start),
                _ => None,
            })
            .collect();
        starts.sort_unstable();
        Ok((&t.point_ids, starts))
    }

    /// Number of trees in the forest.
    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    /// Copy the indexed vectors for `feature_ids`, in request order, as a flat
    /// `feature_ids.len() * dim` row-major array.
    ///
    /// The resident counterpart of the file-backed corpus read
    /// (`LazyKdForest::resolve_descriptors`): a caller holding IDs rather than
    /// vectors -- a constellation taken from an image the forest itself indexes
    /// -- gets the same array from either path. It reports the same
    /// out-of-range error as that path so both are one `Result` to a caller
    /// generic over [`NeighborIndex`],
    /// rather than a panic here and an error there.
    pub fn resolve_descriptors(&self, feature_ids: &[u32]) -> Result<Vec<S>, KdfError> {
        let mut out = Vec::with_capacity(feature_ids.len() * self.dim);
        for &id in feature_ids {
            let row = id as usize;
            if row >= self.n_points {
                return Err(KdfError::InvalidQuery(format!(
                    "feature ID {id} is out of range"
                )));
            }
            out.extend_from_slice(&self.points[row * self.dim..(row + 1) * self.dim]);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_batch_inner(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        order: Option<&[u32]>,
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdForestError> {
        check_queries(queries, n_queries, self.dim, max_dist)?;
        let (mut indices, mut distances) = padded_tables(n_queries, k)?;
        if k == 0 {
            return Ok((indices, distances));
        }

        // Optional diagnostics: accumulated lock-free, only touched when enabled.
        let stats = (*KDFOREST_STATS).then(AtomicStats::default);

        // One reusable scratch per piece rayon splits the batch into (made by
        // `for_each_init`, so a worker may make several; reset per query)
        // keeps the query inner loop free of per-query heap/bitset allocation.
        // With an `order`, row `j` of the working arrays holds query
        // `order[j]`'s results until the scatter below restores query order.
        // Queries answered are counted in steps of `BATCH_REPORT_EVERY` and
        // reported under one lock, so the counts reach the sink in increasing
        // order whichever worker finishes a step.
        let answered = Mutex::new(0u64);
        indices
            .par_chunks_mut(k)
            .zip(distances.par_chunks_mut(k))
            .enumerate()
            .try_for_each_init(
                || search::SearchScratch::new(self.n_points),
                |scratch, (j, (irow, drow))| {
                    progress.check_cancel()?;
                    let i = order.map_or(j, |o| o[j] as usize);
                    let q = &queries[i * self.dim..(i + 1) * self.dim];
                    let mut s = search::QueryStats::default();
                    self.run_query(q, k, max_leaf_checks, max_dist, scratch, &mut s);
                    scratch.write_results_into(irow, drow);
                    if let Some(acc) = &stats {
                        acc.record(&s);
                    }
                    if (j + 1) % BATCH_REPORT_EVERY == 0 {
                        let mut done = answered.lock().unwrap_or_else(PoisonError::into_inner);
                        *done += BATCH_REPORT_EVERY as u64;
                        progress.count(*done, Some(n_queries as u64), "descriptor");
                    }
                    Ok::<_, Cancelled>(())
                },
            )?;
        progress.count(n_queries as u64, Some(n_queries as u64), "descriptor");

        if let Some(o) = order {
            // Scatter the processing-order rows back into query order.
            let (mut idx_out, mut dist_out) = padded_tables(n_queries, k)?;
            for (j, &i) in o.iter().enumerate() {
                let i = i as usize;
                idx_out[i * k..(i + 1) * k].copy_from_slice(&indices[j * k..(j + 1) * k]);
                dist_out[i * k..(i + 1) * k].copy_from_slice(&distances[j * k..(j + 1) * k]);
            }
            indices = idx_out;
            distances = dist_out;
        }

        if let Some(acc) = &stats {
            acc.report(n_queries, k, max_leaf_checks, self.params.num_trees);
        }

        Ok((indices, distances))
    }
}

/// Lock-free accumulator for [`search::QueryStats`] across a batch, used only
/// when `SFMTOOL_KDFOREST_STATS` is set.
#[derive(Default)]
struct AtomicStats {
    checks: std::sync::atomic::AtomicU64,
    pushes: std::sync::atomic::AtomicU64,
    pops: std::sync::atomic::AtomicU64,
}

impl AtomicStats {
    fn record(&self, s: &search::QueryStats) {
        use std::sync::atomic::Ordering::Relaxed;
        self.checks.fetch_add(s.checks, Relaxed);
        self.pushes.fetch_add(s.pushes, Relaxed);
        self.pops.fetch_add(s.pops, Relaxed);
    }

    fn report(&self, n_queries: usize, k: usize, max_leaf_checks: usize, num_trees: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let nq = n_queries.max(1) as f64;
        eprintln!(
            "KDFOREST_STATS: {n_queries} queries, k={k}, L_max={max_leaf_checks}, T={num_trees} | \
             avg checks {:.1}, avg pushes {:.1}, avg pops {:.1}",
            self.checks.load(Relaxed) as f64 / nq,
            self.pushes.load(Relaxed) as f64 / nq,
            self.pops.load(Relaxed) as f64 / nq,
        );
    }
}

/// A forest over `u8` descriptors (integer squared-L2), e.g. SIFT.
pub type KdForestU8 = KdForest<u8>;
/// A forest over `f32` vectors (floating squared-L2). Coordinates must be
/// finite; a build or a search refuses others. It has no hand-written SIMD
/// kernel and no benchmarks, and is exercised far less than the `u8` index.
pub type KdForestF32 = KdForest<f32>;
