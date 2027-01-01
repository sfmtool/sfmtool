// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Persistence bridge and file-backed best-bin-first traversal.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;
use sfmtool_kdf_format::{
    DecodedNode, KdfFile, KdfForestData, KdfNode, KdfScalar, KdfTree, NodeAddress,
};

/// Deferred far-child entry: `(Reverse(priority), tree, logical, chunk, local)`.
///
/// `Reverse` orders the max-heap by smallest priority first; the logical node ID
/// follows it so ties break on source-forest node identity rather than on where
/// repacking happened to place the child.
type QueueEntry<D> = (Reverse<D>, u32, u32, u32, u32);

use super::build::{Node, Tree};
use super::distance::ForestScalar;
use super::error::{check_max_dist, check_order, check_queries, check_query, padded_tables};
use super::search::Checked;
use super::KdForestParams;
use super::{KdForest, Neighbor, BATCH_REPORT_EVERY};
use crate::features::kdforest::{
    KdfError, KdfImageTable, KdfIoStats, KdfOpenOptions, KdfSiftSources, KdfWorkspaceMetadata,
    KdfWriteOptions,
};
use crate::progress::Progress;

/// Per-query counters used by parity tests and performance instrumentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LazyQueryStats {
    pub checks: u64,
    pub pushes: u64,
    pub pops: u64,
}

impl LazyQueryStats {
    fn plus(self, other: Self) -> Self {
        Self {
            checks: self.checks + other.checks,
            pushes: self.pushes + other.pushes,
            pops: self.pops + other.pops,
        }
    }
}

impl<S> KdForest<S>
where
    S: ForestScalar + KdfScalar,
{
    /// Persist this exact topology, leaf order, and original feature IDs.
    ///
    /// # Errors
    ///
    /// As [`write_kdf_ordered`](Self::write_kdf_ordered).
    pub fn write_kdf(
        &self,
        path: &Path,
        sources: Option<&KdfSiftSources>,
        options: &KdfWriteOptions,
        progress: &Progress<'_>,
    ) -> Result<(), KdfError> {
        self.write_kdf_ordered(path, sources, options, None, progress)
    }

    /// [`write_kdf`](Self::write_kdf) with an explicit corpus order, which is
    /// the one entry point the other delegates to.
    ///
    /// `descriptor_order[r]` is the feature stored at row `r`. `None` keeps tree
    /// 0's leaf order. Exists so an ordering policy can be measured without
    /// rebuilding the forest or touching the format: the row map a reader
    /// follows is stored either way.
    ///
    /// A corpus of a few million descriptors is several hundred megabytes
    /// through zstd, so `progress` is a parameter rather than an entry point of
    /// its own; a caller with nothing to report through passes
    /// [`Progress::none`]. The fraction it reports follows where that time goes
    /// rather than how many bytes are behind it.
    ///
    /// # Errors
    ///
    /// Whatever the write failed with, and `KdfError::Cancelled` when the flag
    /// on `progress` is set. A cancelled write leaves no file, and a write that
    /// [`KdfWriteOptions::replace_existing`] allowed to replace one leaves the
    /// file that was there: the archive is streamed into a temporary sibling
    /// and renamed over `path` only once it is complete.
    pub fn write_kdf_ordered(
        &self,
        path: &Path,
        sources: Option<&KdfSiftSources>,
        options: &KdfWriteOptions,
        descriptor_order: Option<&[u32]>,
        progress: &Progress<'_>,
    ) -> Result<(), KdfError> {
        let trees = self
            .trees
            .iter()
            .map(|tree| KdfTree {
                nodes: tree
                    .nodes
                    .iter()
                    .map(|node| match *node {
                        Node::Internal {
                            split_dim,
                            split_val,
                            left,
                            right,
                        } => KdfNode::Internal {
                            split_dimension: split_dim,
                            split: split_val,
                            left,
                            right,
                        },
                        Node::Leaf { start, len } => KdfNode::Leaf { start, len },
                    })
                    .collect(),
                feature_ids: tree.point_ids.clone(),
            })
            .collect();
        let data = KdfForestData {
            vectors: &self.points,
            feature_count: self.n_points,
            dimension: self.dim,
            trees,
            provenance: Some(serde_json::json!({
                "builder": "sfmtool randomized kd-forest",
                "num_trees": self.params.num_trees,
                "split_dim_candidates": self.params.split_dim_candidates,
                "leaf_size": self.params.leaf_size,
                "max_leaf_checks": self.params.max_leaf_checks,
                "seed": self.params.seed,
                "descriptor_order": if descriptor_order.is_some() {
                    "explicit"
                } else {
                    "tree_0_leaf_order"
                },
            })),
            descriptor_order,
        };
        sfmtool_kdf_format::write_kdf(path, &data, sources, options, progress)
    }
}

/// Recover build settings from a file's provenance, falling back to the
/// balanced preset for anything a writer did not record.
fn build_params_from(provenance: Option<&serde_json::Value>) -> KdForestParams {
    let mut params = KdForestParams::balanced();
    let Some(value) = provenance else {
        return params;
    };
    let get = |key: &str| value.get(key).and_then(|v| v.as_u64());
    if let Some(v) = get("num_trees") {
        params.num_trees = v as usize;
    }
    if let Some(v) = get("leaf_size") {
        params.leaf_size = v as usize;
    }
    if let Some(v) = get("split_dim_candidates") {
        params.split_dim_candidates = v as usize;
    }
    if let Some(v) = get("max_leaf_checks") {
        params.max_leaf_checks = v as usize;
    }
    if let Some(v) = get("seed") {
        params.seed = v;
    }
    params
}

impl<S> KdForest<S>
where
    S: ForestScalar + KdfScalar,
{
    /// Rebuild a full in-memory forest from a `.kdf`, without re-running a build.
    ///
    /// The third option between querying the file lazily and rebuilding from the
    /// `.sift` corpus. The file stores the exact topology, leaf order and feature
    /// IDs of the forest it was written from, so this is decompression and
    /// reassembly — no median splits, no randomization, and no dependence on the
    /// builder having stayed the same.
    ///
    /// Node identity is what makes reassembly possible: every node carries the
    /// logical ID it had in the source arena, and every child reference repeats
    /// the addressed child's logical ID, so the arena is rebuilt by placing each
    /// node at its own ID and rewriting child links to the IDs already stored.
    ///
    /// Leaf ranges are chunk-local on disk, so each chunk's feature IDs are
    /// appended to the tree's point list and its leaf starts shifted by where
    /// that chunk landed. The resulting point order is a valid leaf order but not
    /// necessarily the byte-for-byte order the original build produced; leaf
    /// membership, and therefore every query result, is identical either way.
    ///
    /// Every tree chunk and descriptor block is decoded, so this runs as long
    /// as the file is large. `progress` receives the count of them read, as
    /// `block`, and a cancel stops the read before its next block with
    /// [`KdfError::Cancelled`].
    pub fn read_kdf(
        path: &Path,
        options: KdfOpenOptions,
        progress: &Progress<'_>,
    ) -> Result<Self, KdfError> {
        let file = KdfFile::<S>::open(path, options)?;
        Self::from_kdf_file(&file, progress).map_err(|e| e.in_file(path))
    }

    /// [`Self::read_kdf`] of an open file.
    fn from_kdf_file(file: &KdfFile<S>, progress: &Progress<'_>) -> Result<Self, KdfError> {
        let n_points = file.len();
        let dim = file.dim();
        let mut points = vec![S::ZERO; n_points * dim];
        let mut trees = Vec::with_capacity(file.tree_count());
        let (rows, blocks) = file.descriptor_block_shape();
        let total = ((0..file.tree_count())
            .map(|ti| file.chunk_count(ti).expect("ti is below tree_count"))
            .sum::<usize>()
            + blocks) as u64;
        let mut read = 0;
        progress.count(read, Some(total), "block");

        for ti in 0..file.tree_count() {
            let node_count = file.tree_node_count(ti).expect("ti is below tree_count");
            let chunk_count = file.chunk_count(ti).expect("ti is below tree_count");
            let mut nodes = vec![Node::Leaf { start: 0, len: 0 }; node_count];
            let mut defined = vec![false; nodes.len()];
            let mut point_ids: Vec<u32> = Vec::with_capacity(n_points);
            for ci in 0..chunk_count {
                progress.check_cancel()?;
                let chunk = file.decoded_chunk(ti as u32, ci as u32)?;
                let base = point_ids.len() as u32;
                point_ids.extend_from_slice(&chunk.feature_ids);
                for (local, node) in chunk.nodes.iter().enumerate() {
                    let logical = chunk.logical_node_ids[local] as usize;
                    let slot = nodes.get_mut(logical).ok_or_else(|| {
                        KdfError::InvalidFormat(format!(
                            "tree {ti} logical node {logical} is out of range"
                        ))
                    })?;
                    if std::mem::replace(&mut defined[logical], true) {
                        return Err(KdfError::InvalidFormat("duplicate logical node ID".into()));
                    }
                    *slot = match *node {
                        DecodedNode::Internal {
                            split_dimension,
                            split,
                            left,
                            right,
                        } => Node::Internal {
                            split_dim: split_dimension,
                            split_val: split,
                            left: left.logical,
                            right: right.logical,
                        },
                        DecodedNode::Leaf { start, len } => Node::Leaf {
                            start: base + start,
                            len,
                        },
                    };
                }
                read += 1;
                progress.count(read, Some(total), "block");
            }
            if file.root(ti).is_some_and(|root| root.logical != 0) {
                return Err(KdfError::InvalidFormat(
                    "in-memory tree requires logical root 0".into(),
                ));
            }
            validate_loaded_tree(&nodes, &point_ids, n_points)?;
            trees.push(Tree { nodes, point_ids });
        }

        {
            // One pass over the corpus blocks, scattering each block's
            // rows to the feature IDs the row map names. Two things this avoids,
            // both measured at 9.7M descriptors. Walking feature-ID order instead
            // of storage order makes a bounded cache decode a block per
            // descriptor, because feature-ID order is the tree-0 leaf permutation
            // — twenty minutes against seconds. And reading through the
            // single-vector accessor pays a lock and a cache lookup per
            // descriptor, which cost more than rebuilding the index from
            // scratch.
            let order = file.storage_order();
            for block in 0..blocks {
                progress.check_cancel()?;
                let vectors = file.descriptor_block_vectors(block as u32)?;
                let base = block * rows;
                for (row, vector) in vectors.chunks_exact(dim).enumerate() {
                    let to = order[base + row] as usize * dim;
                    points[to..to + dim].copy_from_slice(vector);
                }
                read += 1;
                progress.count(read, Some(total), "block");
            }
        }

        Ok(Self {
            points,
            n_points,
            dim,
            // The writer records its build settings; they do not affect the
            // stored topology, only what a later query defaults its budget to.
            params: build_params_from(file.provenance()),
            trees,
        })
    }
}

/// The eager traversal omits the lazy reader's cycle checks. Validate the
/// reconstructed graph before exposing it to that unchecked traversal.
fn validate_loaded_tree<S: ForestScalar>(
    nodes: &[Node<S>],
    ids: &[u32],
    n: usize,
) -> Result<(), KdfError> {
    let mut seen = vec![false; nodes.len()];
    let mut features = vec![false; n];
    let mut stack = Vec::new();
    if !nodes.is_empty() {
        stack.push(0usize);
    }
    while let Some(at) = stack.pop() {
        let mark = seen
            .get_mut(at)
            .ok_or_else(|| KdfError::InvalidFormat("child node out of range".into()))?;
        if std::mem::replace(mark, true) {
            return Err(KdfError::InvalidFormat(
                "tree repeats a node or contains a cycle".into(),
            ));
        }
        match nodes[at] {
            Node::Internal { left, right, .. } => {
                stack.push(left as usize);
                stack.push(right as usize);
            }
            Node::Leaf { start, len } => {
                let end = (start as usize)
                    .checked_add(len as usize)
                    .ok_or_else(|| KdfError::InvalidFormat("leaf range overflow".into()))?;
                let leaf = ids
                    .get(start as usize..end)
                    .ok_or_else(|| KdfError::InvalidFormat("leaf range out of bounds".into()))?;
                for &id in leaf {
                    let mark = features
                        .get_mut(id as usize)
                        .ok_or_else(|| KdfError::InvalidFormat("feature ID out of range".into()))?;
                    if std::mem::replace(mark, true) {
                        return Err(KdfError::InvalidFormat("tree repeats a feature".into()));
                    }
                }
            }
        }
    }
    if seen.iter().any(|v| !v) || features.iter().any(|v| !v) {
        return Err(KdfError::InvalidFormat(
            "tree has unreachable nodes or missing features".into(),
        ));
    }
    Ok(())
}

/// The count of queries a file-backed batch has answered, reported through
/// its `Progress` as `descriptor`.
///
/// The workers finish rows in whatever order they take them, so what moves
/// the bar is how many are done rather than which row a worker is on: a
/// worker adds a step of `BATCH_REPORT_EVERY` queries when it finishes the
/// last query of one, and the step is counted and reported under one lock, so
/// the counts arrive in increasing order.
struct AnsweredQueries<'a, 'p> {
    progress: &'a Progress<'p>,
    total: u64,
    done: Mutex<u64>,
}

impl<'a, 'p> AnsweredQueries<'a, 'p> {
    fn new(progress: &'a Progress<'p>, total: usize) -> Self {
        Self {
            progress,
            total: total as u64,
            done: Mutex::new(0),
        }
    }

    /// Record the query at position `at` of the processing order as answered.
    fn answered(&self, at: usize) {
        if (at + 1).is_multiple_of(BATCH_REPORT_EVERY) {
            let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
            *done += BATCH_REPORT_EVERY as u64;
            self.progress.count(*done, Some(self.total), "descriptor");
        }
    }

    /// Report the whole batch answered.
    fn finish(&self) {
        self.progress
            .count(self.total, Some(self.total), "descriptor");
    }
}

/// A file-backed randomized kd-forest with a shared bounded decoded cache.
pub struct LazyKdForest<S: ForestScalar + KdfScalar> {
    file: KdfFile<S>,
    /// Start of each tree's logical node IDs in one flat index space, plus a
    /// final total. Lets one bitset cover every tree's nodes.
    tree_node_offsets: Vec<u32>,
    total_nodes: usize,
}

pub type LazyKdForestU8 = LazyKdForest<u8>;
pub type LazyKdForestF32 = LazyKdForest<f32>;

impl<S> LazyKdForest<S>
where
    S: ForestScalar + KdfScalar,
{
    /// Open a `.kdf` as [`KdfFile::open`] does, with its checks on `options`.
    ///
    /// The forest has no threads of its own. A batch or a self-join runs in
    /// parallel on rayon's global pool, or one query after another on the
    /// calling thread where that is a rayon worker.
    pub fn open(path: &Path, options: KdfOpenOptions) -> Result<Self, KdfError> {
        let file = KdfFile::open(path, options)?;
        let mut tree_node_offsets = Vec::with_capacity(file.tree_count() + 1);
        let mut total = 0usize;
        for tree in 0..file.tree_count() {
            tree_node_offsets.push(total as u32);
            total += file
                .tree_node_count(tree)
                .expect("tree is below tree_count");
        }
        tree_node_offsets.push(total as u32);
        Ok(Self {
            file,
            tree_node_offsets,
            total_nodes: total,
        })
    }

    pub fn len(&self) -> usize {
        self.file.len()
    }
    pub fn is_empty(&self) -> bool {
        self.file.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.file.dim()
    }
    pub fn io_stats(&self) -> KdfIoStats {
        self.file.io_stats()
    }
    /// Zero the cumulative I/O counters, keeping resident and in-flight bytes.
    pub fn reset_io_stats(&self) {
        self.file.reset_io_stats();
    }
    /// The names and hashes of the images the corpus's features come from,
    /// read at open ([`KdfFile::image_table`]); `None` for a corpus with no
    /// source images.
    pub fn image_table(&self) -> Option<&KdfImageTable> {
        self.file.image_table()
    }
    /// How many images the corpus's features come from
    /// ([`KdfFile::image_count`]); `None` for a corpus with no source images.
    pub fn image_count(&self) -> Option<usize> {
        self.file.image_count()
    }
    /// The workspace the file records ([`KdfFile::workspace`]); `None` for a
    /// corpus with no source images.
    pub fn workspace(&self) -> Option<&KdfWorkspaceMetadata> {
        self.file.workspace()
    }
    /// The format version the file was written in
    /// ([`KdfFile::format_version`]).
    pub fn format_version(&self) -> u32 {
        self.file.format_version()
    }
    /// The file's whole-content hash, as its writer recorded it
    /// ([`KdfFile::content_xxh128`]).
    pub fn content_xxh128(&self) -> &str {
        self.file.content_xxh128()
    }
    pub fn resolve_origins(
        &self,
        ids: &[u32],
    ) -> Result<Option<Vec<super::FeatureOrigin>>, KdfError> {
        self.file.resolve_origins(ids)
    }
    /// The range of feature IDs that holds every feature of one image
    /// ([`KdfFile::image_feature_span`]).
    pub(super) fn image_feature_span(
        &self,
        image_index: u32,
        progress: &Progress<'_>,
    ) -> Result<Option<std::ops::Range<u32>>, KdfError> {
        self.file.image_feature_span(image_index, progress)
    }
    pub fn resolve_feature_geometry(
        &self,
        ids: &[u32],
    ) -> Result<Option<Vec<super::FeatureGeometry>>, KdfError> {
        self.file.resolve_feature_geometry(ids)
    }

    /// Copy the corpus vectors for `feature_ids`, in request order, as a flat
    /// `feature_ids.len() * dim` row-major array.
    ///
    /// The companion of [`resolve_origins`](Self::resolve_origins) and
    /// [`resolve_feature_geometry`](Self::resolve_feature_geometry) for the one
    /// column they do not cover. A caller that holds IDs rather than vectors --
    /// a query constellation taken from an image this corpus already indexes --
    /// reads its descriptors back from here instead of reopening a `.sift`
    /// file, which is the whole point of embedding them. IDs that fall in one
    /// descriptor block share a single cache pin, so a request in ID order
    /// costs one block read per block it touches.
    pub fn resolve_descriptors(&self, feature_ids: &[u32]) -> Result<Vec<S>, KdfError> {
        let mut out = Vec::with_capacity(feature_ids.len() * self.dim());
        self.file
            .with_vectors(feature_ids, |_, vector| out.extend_from_slice(vector))?;
        Ok(out)
    }

    pub fn search(
        &self,
        query: &[S],
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
    ) -> Result<Vec<Neighbor>, KdfError> {
        self.search_with_stats(query, k, max_leaf_checks, max_dist)
            .map(|v| v.0)
    }

    pub fn search_with_stats(
        &self,
        query: &[S],
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
    ) -> Result<(Vec<Neighbor>, LazyQueryStats), KdfError> {
        check_query(query, self.dim(), max_dist)?;
        let mut scratch = self.new_scratch();
        let stats = self.search_into(query, k, max_leaf_checks, max_dist, &mut scratch)?;
        Ok((scratch.result.neighbors(), stats))
    }

    /// A scratch buffer sized for this forest, to reuse across many queries.
    pub fn new_scratch(&self) -> LazySearchScratch<S> {
        LazySearchScratch::new(self.len(), self.total_nodes)
    }

    /// One query, reusing `scratch`; results are left in it.
    ///
    /// The allocating entry points build a scratch per call, which is the right
    /// shape for a single query and the wrong one for a batch: a query's dedup
    /// sets, priority queue and descriptor buffer are all short-lived and all
    /// the same size every time, so a batch that reallocates them per query
    /// spends most of its time in the allocator.
    ///
    /// The caller has checked the query.
    fn search_into(
        &self,
        query: &[S],
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        scratch: &mut LazySearchScratch<S>,
    ) -> Result<LazyQueryStats, KdfError> {
        let cutoff = max_dist.map(S::cutoff_sq).unwrap_or(S::MAX_DIST);
        // No query has more neighbours than there are features, and the result
        // set reserves room for `k` of them.
        let k = k.min(self.len());
        scratch.reset(k, cutoff);
        if k == 0 {
            return Ok(LazyQueryStats::default());
        }
        let mut search = Search::<S> {
            file: &self.file,
            query,
            tree_node_offsets: &self.tree_node_offsets,
            scratch,
            stats: LazyQueryStats::default(),
        };
        for ti in 0..search.file.tree_count() {
            if let Some(root) = search.file.root(ti) {
                search.descend(ti as u32, root, S::ZERO_DIST)?;
            }
        }
        while let Some((Reverse(priority), tree, logical, chunk, local)) =
            search.scratch.queue.pop()
        {
            search.stats.pops += 1;
            if search.stats.checks >= max_leaf_checks as u64
                || priority > search.scratch.result.worst_dist()
            {
                break;
            }
            search.descend(
                tree,
                NodeAddress {
                    chunk,
                    local,
                    logical,
                },
                priority,
            )?;
        }
        Ok(search.stats)
    }

    /// Batched k-NN with distances: flat `n_queries * dim` queries in, flat
    /// `n_queries * k` feature IDs and squared distances out, `u32::MAX` and
    /// positive infinity where fewer than `k` neighbours were found. The
    /// answers are those of the in-memory forest's
    /// [`KdForest::search_batch_with_distances`] over the same forest.
    ///
    /// A batch over a corpus is seconds of searches and file reads, so this
    /// takes a `progress`, as the in-memory batch does: it reports the count
    /// of `descriptor` queries answered, once per `BATCH_REPORT_EVERY` queries
    /// and at the end, and reads the cancel flag in front of every query. The
    /// answers are the same with or without a sink.
    ///
    /// The queries run in parallel on rayon's global pool. Called from a rayon
    /// worker, as the body of `ThreadPool::install` or `rayon::scope` is, it
    /// runs serially on the calling thread.
    ///
    /// # Errors
    ///
    /// [`KdfError::InvalidQuery`] for queries of the wrong shape or with a
    /// non-finite coordinate, a negative or NaN `max_dist`, or a `k` that
    /// is more than [`MAX_NEIGHBORS`](super::MAX_NEIGHBORS) or whose
    /// `n_queries * k` results cannot be allocated; an I/O or
    /// format error from the file; and [`KdfError::Cancelled`] when the flag
    /// on `progress` is set, with no partly filled table handed back.
    pub fn search_batch_with_distances(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdfError> {
        self.search_batch_with_stats(queries, n_queries, k, max_leaf_checks, max_dist, progress)
            .map(|(i, d, _)| (i, d))
    }

    /// [`search_batch_with_distances`](Self::search_batch_with_distances) with
    /// the queries *processed* in `order`, results still written to their own
    /// rows.
    ///
    /// Only the schedule changes, never the answers. It matters more here than
    /// for the in-memory forest: consecutive queries in descriptor-space
    /// locality order tend to reach the same tree chunks and descriptor blocks,
    /// so the cache serves them instead of the file. `order` must be a
    /// permutation of `0..n_queries`, or the call returns
    /// [`KdfError::InvalidQuery`].
    ///
    /// It reports through `progress`, is cancelled by it and runs serially when
    /// called from a rayon worker as
    /// [`search_batch_with_distances`](Self::search_batch_with_distances) does.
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
    ) -> Result<(Vec<u32>, Vec<f32>), KdfError> {
        check_order(order, n_queries)?;
        check_queries(queries, n_queries, self.dim(), max_dist)?;
        let (mut indices, mut distances) = padded_tables(n_queries, k)?;
        if k == 0 {
            return Ok((indices, distances));
        }
        let dim = self.dim();
        self.answer_rows(&mut indices, &mut distances, k, progress, |at, scratch| {
            let row = order[at] as usize;
            let query = &queries[row * dim..(row + 1) * dim];
            self.search_into(query, k, max_leaf_checks, max_dist, scratch)
        })?;
        scatter_result_rows(&mut indices, &mut distances, k, &mut order.to_vec());
        Ok((indices, distances))
    }

    /// Query every stored descriptor against the forest, holding none of them.
    ///
    /// This is the self-join a whole-corpus matcher needs, and the reason it
    /// exists separately: the batch calls above take the queries as a slice, so
    /// a self-join through them would require the entire corpus in memory —
    /// exactly what a file-backed index is for avoiding. Here each query is read
    /// from the file, used, and dropped.
    ///
    /// Rows are visited in stored order, so consecutive queries fall in the same
    /// descriptor block and the cache serves most of the reads. Results are
    /// written to each feature's own row, so the output is identical to a batch
    /// over the corpus in feature-ID order.
    ///
    /// Peak memory is the cache budget plus the `n * k` result table, not the
    /// corpus.
    ///
    /// The join reports a count of the queries answered through `progress`
    /// and stops when it is cancelled. The flag is read in front of every
    /// query, which is one relaxed load against a forest search, and a
    /// cancelled join returns [`KdfError::Cancelled`] rather than a partly
    /// filled table. The count is reported once per `BATCH_REPORT_EVERY`
    /// queries, so a join over forty million descriptors sends tens of
    /// thousands of reports rather than forty million. The answers are the
    /// same either way.
    ///
    /// The join runs in parallel on rayon's global pool, and serially on the
    /// calling thread when that is a rayon worker.
    ///
    /// A `k` of more than [`MAX_NEIGHBORS`](super::MAX_NEIGHBORS), or whose
    /// `n * k` results cannot be allocated, is [`KdfError::InvalidQuery`].
    pub fn self_join_with_distances(
        &self,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>), KdfError> {
        let mut order = self.file.storage_order();
        let n = self.len();
        check_max_dist(max_dist)?;
        let (mut indices, mut distances) = padded_tables(n, k)?;
        if k == 0 {
            return Ok((indices, distances));
        }
        self.answer_rows(&mut indices, &mut distances, k, progress, |at, scratch| {
            // Taken out of the scratch for the search, which borrows both.
            let mut query = std::mem::take(&mut scratch.query);
            self.file.vector_into(order[at], &mut query)?;
            check_query(&query, self.dim(), max_dist)?;
            let stats = self.search_into(&query, k, max_leaf_checks, max_dist, scratch)?;
            scratch.query = query;
            Ok(stats)
        })?;
        scatter_result_rows(&mut indices, &mut distances, k, &mut order);
        Ok((indices, distances))
    }

    /// A batch query that also reports the batch's summed traversal counters.
    ///
    /// Read amplification — decoded chunk bytes over the vector bytes a query
    /// actually evaluated — needs both halves, and only this half is countable
    /// here: `io_stats` sees bytes moved, not how many descriptors those bytes
    /// were consulted for. The counters are summed over the batch rather than
    /// returned per query because the ratio is computed over a whole batch, and
    /// a per-query vector would allocate alongside every result row to say
    /// something no caller has asked for.
    ///
    /// It reports through `progress`, is cancelled by it and runs serially when
    /// called from a rayon worker as
    /// [`search_batch_with_distances`](Self::search_batch_with_distances) does.
    pub fn search_batch_with_stats(
        &self,
        queries: &[S],
        n_queries: usize,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: &Progress<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>, LazyQueryStats), KdfError> {
        check_queries(queries, n_queries, self.dim(), max_dist)?;
        let (mut indices, mut distances) = padded_tables(n_queries, k)?;
        if k == 0 {
            return Ok((indices, distances, LazyQueryStats::default()));
        }
        let dim = self.dim();
        let total =
            self.answer_rows(&mut indices, &mut distances, k, progress, |at, scratch| {
                let query = &queries[at * dim..(at + 1) * dim];
                self.search_into(query, k, max_leaf_checks, max_dist, scratch)
            })?;
        Ok((indices, distances, total))
    }

    /// Fill each `k`-wide row of `indices` and `distances` with the neighbours
    /// that `answer(at, scratch)` leaves in the scratch for row `at`, and sum
    /// the counters it returns. It is the one loop of every batch and of the
    /// self-join: it reads the cancel flag in front of each row and counts the
    /// rows through `progress`.
    ///
    /// The rows run in parallel on rayon's global pool, except where the caller
    /// is a rayon worker, of any pool: there they run one after another on the
    /// calling thread. A worker that waits for threads that took a part of its
    /// loop runs other jobs meanwhile. In a parallel loop whose items each
    /// search the forest, those jobs are further items, and each would wait
    /// inside the one before it, so the stack would grow with the number of
    /// items. The body of `ThreadPool::install` runs on a worker too, so a
    /// batch called there is serial. The rows and counters are the same either
    /// way.
    fn answer_rows(
        &self,
        indices: &mut [u32],
        distances: &mut [f32],
        k: usize,
        progress: &Progress<'_>,
        answer: impl Fn(usize, &mut LazySearchScratch<S>) -> Result<LazyQueryStats, KdfError> + Sync,
    ) -> Result<LazyQueryStats, KdfError> {
        let answered = AnsweredQueries::new(progress, indices.len() / k);
        let row = |scratch: &mut LazySearchScratch<S>,
                   (at, (out_idx, out_dist)): (usize, (&mut [u32], &mut [f32]))| {
            progress.check_cancel()?;
            let stats = answer(at, scratch)?;
            scratch.result.write_results(out_idx, out_dist);
            answered.answered(at);
            Ok::<_, KdfError>(stats)
        };
        let total = if rayon::current_thread_index().is_some() {
            let mut scratch = self.new_scratch();
            indices
                .chunks_mut(k)
                .zip(distances.chunks_mut(k))
                .enumerate()
                .try_fold(LazyQueryStats::default(), |sum, item| {
                    Ok::<_, KdfError>(sum.plus(row(&mut scratch, item)?))
                })
        } else {
            indices
                .par_chunks_mut(k)
                .zip(distances.par_chunks_mut(k))
                .enumerate()
                .map_init(|| self.new_scratch(), row)
                .try_reduce(LazyQueryStats::default, |a, b| Ok(a.plus(b)))
        }?;
        answered.finish();
        Ok(total)
    }
}

/// Rows were computed in locality order; permute them in place into feature or
/// query order. This avoids an N*k temporary plus one allocation per query.
fn scatter_result_rows(indices: &mut [u32], distances: &mut [f32], k: usize, order: &mut [u32]) {
    for at in 0..order.len() {
        while order[at] as usize != at {
            let to = order[at] as usize;
            for c in 0..k {
                indices.swap(at * k + c, to * k + c);
                distances.swap(at * k + c, to * k + c);
            }
            order.swap(at, to);
        }
    }
}

/// Per-worker reusable scratch for the file-backed query path.
///
/// The in-memory forest threads one of these through a batch so the priority
/// queue, dedup sets and result buffer are allocated once per worker rather than
/// once per query; this is the same idea for the lazy path, where it matters
/// more because the leaf-ID buffer is reused too.
///
/// Both dedup sets are bitsets with a touched-word list rather than hash sets:
/// they are reset per query, and an O(words touched) reset is what makes reuse
/// worth anything. `visited` is indexed by a tree's node offset plus the node's
/// logical ID, which the format guarantees is dense within a tree.
pub struct LazySearchScratch<S: ForestScalar> {
    queue: BinaryHeap<QueueEntry<S::Dist>>,
    checked: Checked,
    visited: Checked,
    result: ResultSet<S>,
    leaf_ids: Vec<u32>,
    /// The stored vector the self-join is asking about.
    query: Vec<S>,
}

impl<S: ForestScalar> LazySearchScratch<S> {
    fn new(features: usize, nodes: usize) -> Self {
        Self {
            queue: BinaryHeap::new(),
            checked: Checked::new(features),
            visited: Checked::new(nodes),
            result: ResultSet::new(0, S::MAX_DIST),
            leaf_ids: Vec::new(),
            query: Vec::new(),
        }
    }

    fn reset(&mut self, k: usize, cutoff: S::Dist) {
        self.queue.clear();
        self.checked.clear();
        self.visited.clear();
        self.result.reset(k, cutoff);
    }
}

struct Search<'a, S: ForestScalar + KdfScalar> {
    file: &'a KdfFile<S>,
    query: &'a [S],
    tree_node_offsets: &'a [u32],
    scratch: &'a mut LazySearchScratch<S>,
    stats: LazyQueryStats,
}

impl<S: ForestScalar + KdfScalar> Search<'_, S> {
    fn descend(
        &mut self,
        tree: u32,
        mut address: NodeAddress,
        priority: S::Dist,
    ) -> Result<(), KdfError> {
        loop {
            let current_chunk = address.chunk;
            // Keep one tree pin while following nodes within this chunk. Return
            // before admitting another tree or descriptor block.
            let leaf = self
                .file
                .with_tree_chunk(tree, current_chunk, |chunk| loop {
                    let local = address.local as usize;
                    if chunk.logical_node_ids.get(local) != Some(&address.logical) {
                        return Err(KdfError::InvalidFormat(
                            "child logical ID does not match addressed node".into(),
                        ));
                    }
                    let flat = self.tree_node_offsets[tree as usize] + address.logical;
                    if !self.scratch.visited.insert(flat) {
                        return Err(KdfError::InvalidFormat(format!(
                            "tree {tree} revisits logical node {}",
                            address.logical
                        )));
                    }
                    match chunk.nodes[local] {
                        DecodedNode::Internal {
                            split_dimension,
                            split,
                            left,
                            right,
                        } => {
                            let q = self.query[split_dimension as usize];
                            let (near, far) = if ForestScalar::coord_cmp(q, split)
                                == std::cmp::Ordering::Greater
                            {
                                (right, left)
                            } else {
                                (left, right)
                            };
                            let far_priority = priority + S::axis_dist_sq(q, split);
                            if far_priority <= self.scratch.result.worst_dist() {
                                self.scratch.queue.push((
                                    Reverse(far_priority),
                                    tree,
                                    far.logical,
                                    far.chunk,
                                    far.local,
                                ));
                                self.stats.pushes += 1;
                            }
                            address = near;
                            if address.chunk != current_chunk {
                                return Ok(false);
                            }
                        }
                        DecodedNode::Leaf { start, len } => {
                            if len as usize > self.file.options_max_leaf_features() {
                                return Err(KdfError::ResourceLimit(
                                    "leaf exceeds max_leaf_features".into(),
                                ));
                            }
                            self.scratch.leaf_ids.clear();
                            for &id in
                                chunk.feature_ids[start as usize..(start + len) as usize].iter()
                            {
                                if !self.scratch.checked.insert(id) {
                                    continue;
                                }
                                self.stats.checks += 1;
                                self.scratch.leaf_ids.push(id);
                            }
                            return Ok(true);
                        }
                    }
                })?;
            if leaf {
                if !self.scratch.leaf_ids.is_empty() {
                    self.file
                        .with_vectors(&self.scratch.leaf_ids, |id, vector| {
                            self.scratch
                                .result
                                .consider(id, S::dist_sq(self.query, vector));
                        })?;
                }
                return Ok(());
            }
        }
    }
}

struct ResultSet<S: ForestScalar> {
    k: usize,
    cutoff: S::Dist,
    items: Vec<(u32, S::Dist)>,
}
impl<S: ForestScalar> ResultSet<S> {
    fn new(k: usize, cutoff: S::Dist) -> Self {
        Self {
            k,
            cutoff,
            items: Vec::with_capacity(k),
        }
    }
    fn worst_dist(&self) -> S::Dist {
        if self.k != 0 && self.items.len() == self.k {
            self.items[self.k - 1].1
        } else {
            self.cutoff
        }
    }
    fn consider(&mut self, id: u32, d: S::Dist) {
        if d > self.cutoff || (self.items.len() == self.k && d >= self.items[self.k - 1].1) {
            return;
        }
        let pos = self.items.partition_point(|&(_, value)| value <= d);
        self.items.insert(pos, (id, d));
        if self.items.len() > self.k {
            self.items.pop();
        }
    }
    fn reset(&mut self, k: usize, cutoff: S::Dist) {
        self.k = k;
        self.cutoff = cutoff;
        self.items.clear();
        self.items.reserve(k);
    }
    fn write_results(&self, indices: &mut [u32], distances: &mut [f32]) {
        for (at, &(id, distance)) in self.items.iter().enumerate() {
            indices[at] = id;
            distances[at] = S::dist_sq_to_f32(distance);
        }
    }
    fn neighbors(&self) -> Vec<Neighbor> {
        self.items
            .iter()
            .map(|&(index, d)| Neighbor {
                index,
                dist_sq: S::dist_sq_to_f32(d),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
