// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding of `LazyKdForest`, a `.kdf` opened for file-backed queries.
//!
//! The file's own I/O — `write_kdf`, `read_kdf`, `read_kdf_metadata`,
//! `verify_kdf` and `verify_sift_sources` — is in `sfmtool.fileio`
//! ([`crate::fileio::kdf`]), as every format's is. This module holds the query
//! object, which a caller compares against the eager forest.
//!
//! Two consequences worth knowing before reading further:
//!
//! * **Every counter the benchmark plan asks for is reachable, and resettable.**
//!   [`PyLazyKdForest::io_stats`] returns the cache and read counters, and
//!   [`PyLazyKdForest::reset_io_stats`] zeroes them without reopening — which is
//!   what separates an open from the queries after it, or a cold pass from a
//!   warm one, inside a single measurement run.
//! * **Byte limits are per-instance and explicit.** The Rust defaults are
//!   generous (256 MiB of cache); a benchmark sweeping cache budgets sets them
//!   per open, so every one is a keyword argument rather than a global.
//!
//! `query` returns Euclidean distances, matching the eager `KdForest.query` it
//! is compared against — the underlying search works in squared distance, and
//! both bindings take the square root at the boundary so a caller never has to
//! ask which convention a given object uses.

use std::borrow::Cow;
use std::path::PathBuf;

use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::features::kdforest::{KdfOpenOptions, LazyKdForestU8};

use super::constellation_query::{DEFAULTS, DEFAULT_REFIT, DEFAULT_REFIT_SIGMA};
use super::kdforest::extract_u8_2d;
use crate::fileio::kdf::to_py_err;
use crate::progress::{run, PyProgress, Watch};

/// A `.kdf` opened for queries that decode only what they reach.
///
/// Construct with a path; every byte limit is a keyword argument so a sweep can
/// vary one per open. `dtype` is always `"uint8"`: the format also carries
/// `float32`, but the eager `KdForest` these are compared against is `uint8`
/// only, and binding a scalar with no counterpart to compare against would add
/// surface no benchmark can use.
#[pyclass(name = "LazyKdForest", module = "sfmtool.spatial")]
pub struct PyLazyKdForest {
    inner: LazyKdForestU8,
    path: PathBuf,
}

impl PyLazyKdForest {
    /// The forest itself, for a binding elsewhere in the crate that takes an
    /// open index as an argument rather than calling a method on one.
    pub(crate) fn inner(&self) -> &LazyKdForestU8 {
        &self.inner
    }
}

#[pymethods]
impl PyLazyKdForest {
    /// Open a `.kdf` without decoding tree or descriptor payloads.
    ///
    /// The image table is read and checked here, once; no query reads it.
    ///
    /// Args:
    ///     path: The `.kdf` file to open.
    ///     cache_bytes: Decoded-data cache budget (default 256 MiB).
    ///     max_in_flight_bytes: Ceiling on concurrent decode reservations.
    ///     max_compressed_bytes: Ceiling on one entry's compressed buffer
    ///         (default 384 MiB, set by the corpus row map).
    ///     max_metadata_bytes: Ceiling on the decoded metadata JSON
    ///         (default 384 MiB).
    ///     max_chunk_bytes: Ceiling on one decoded chunk.
    ///     max_address_map_bytes: Ceiling on the storage row map, read at open
    ///         (default 768 MiB, five bytes a feature).
    ///     max_leaf_features: Ceiling on the rows one leaf may own.
    ///     archive_readers: Read handles opened for each corpus of the file,
    ///         from 1 to 4096 (default 1). They matter on Windows, which runs
    ///         the reads of one handle in turn. The count does not set how
    ///         many threads a batch query runs on: it runs on every thread of
    ///         the process's pool, which `RAYON_NUM_THREADS` sizes.
    ///
    /// Raises:
    ///     ValueError: `archive_readers` is not from 1 to 4096, or the file's
    ///         descriptors are not uint8.
    ///     MemoryError: Another limit is zero, or cannot hold what the file
    ///         needs.
    ///     OSError: The file is malformed, two of its images have one name, or
    ///         a hash does not match.
    #[new]
    #[pyo3(signature = (path, *, cache_bytes=None, max_in_flight_bytes=None,
                        max_compressed_bytes=None, max_metadata_bytes=None,
                        max_chunk_bytes=None, max_address_map_bytes=None,
                        max_leaf_features=None, archive_readers=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        cache_bytes: Option<usize>,
        max_in_flight_bytes: Option<usize>,
        max_compressed_bytes: Option<usize>,
        max_metadata_bytes: Option<usize>,
        max_chunk_bytes: Option<usize>,
        max_address_map_bytes: Option<usize>,
        max_leaf_features: Option<usize>,
        archive_readers: Option<usize>,
    ) -> PyResult<Self> {
        let mut options = KdfOpenOptions::default();
        if let Some(v) = cache_bytes {
            options.cache_bytes = v;
        }
        if let Some(v) = max_in_flight_bytes {
            options.max_in_flight_bytes = v;
        }
        if let Some(v) = max_compressed_bytes {
            options.max_compressed_bytes = v;
        }
        if let Some(v) = max_metadata_bytes {
            options.max_metadata_bytes = v;
        }
        if let Some(v) = max_chunk_bytes {
            options.max_chunk_bytes = v;
        }
        if let Some(v) = max_address_map_bytes {
            options.max_address_map_bytes = v;
        }
        if let Some(v) = max_leaf_features {
            options.max_leaf_features = v;
        }
        if let Some(v) = archive_readers {
            options.archive_readers = v;
        }
        let opened = path.clone();
        let inner = py
            .detach(|| LazyKdForestU8::open(&opened, options))
            .map_err(to_py_err)?;
        Ok(Self { inner, path })
    }

    /// Number of indexed descriptors.
    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the file indexes no descriptors.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Descriptor dimensionality.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// The numpy dtype of the indexed descriptors (always "uint8").
    #[getter]
    fn dtype(&self) -> &'static str {
        "uint8"
    }

    /// The file this forest was opened from.
    #[getter]
    fn path(&self) -> &PathBuf {
        &self.path
    }

    /// Approximate k-NN query for a batch of descriptors.
    ///
    /// Args:
    ///     descriptors: (M, D) uint8 array; D must match the file's dim.
    ///     k: Neighbors per query, at most 1024 (default 2, for the ratio
    ///         test).
    ///     max_leaf_checks: Per-query leaf budget (default 128). Unlike the
    ///         eager forest, a `.kdf` stores no build-time default to fall back
    ///         on, so this is always the caller's choice.
    ///     max_dist: Optional Euclidean distance cutoff (None = unbounded).
    ///     progress: Optional `sfmtool.progress.Progress`. The count of
    ///         `descriptor` queries answered is reported through it, and
    ///         cancelling it stops the query.
    ///
    /// Returns:
    ///     Tuple (indices, distances) shaped (M, k), with 2**32-1 and +inf in
    ///     unfilled slots, matching `KdForest.query`.
    ///
    /// Raises:
    ///     TypeError: `descriptors` is not a 2D uint8 array.
    ///     ValueError: `descriptors` is not D wide, `max_dist` is negative or
    ///         NaN, `k` is above 1024, or the (M, k) results cannot be
    ///         allocated.
    ///     OSError: A chunk this query reached is damaged. Opening validates
    ///         structure but decodes nothing, so this is the first point a
    ///         corrupt payload can surface.
    ///     InterruptedError: the progress was cancelled.
    #[pyo3(signature = (descriptors, k=2, max_leaf_checks=128, max_dist=None, progress=None))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        descriptors: &Bound<'py, PyAny>,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: Option<PyRef<'py, PyProgress>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (indices, distances, _) = self.run_batch(
            py,
            descriptors,
            k,
            max_leaf_checks,
            max_dist,
            progress.as_deref(),
        )?;
        Ok((indices, distances))
    }

    /// `query`, plus the traversal counters the batch accumulated. It takes
    /// the same arguments, `progress` among them.
    ///
    /// Returns:
    ///     Tuple (indices, distances, stats), where stats is a dict with
    ///     `checks`, `pushes` and `pops` summed over the batch. `checks` is the
    ///     denominator of read amplification: pair it with the `decoded_bytes`
    ///     that `io_stats` reports across the same call.
    ///
    /// Raises:
    ///     TypeError, ValueError, OSError: as `query`.
    ///     InterruptedError: the progress was cancelled.
    #[pyo3(signature = (descriptors, k=2, max_leaf_checks=128, max_dist=None, progress=None))]
    fn query_with_stats<'py>(
        &self,
        py: Python<'py>,
        descriptors: &Bound<'py, PyAny>,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: Option<PyRef<'py, PyProgress>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyDict>)> {
        let (indices, distances, stats) = self.run_batch(
            py,
            descriptors,
            k,
            max_leaf_checks,
            max_dist,
            progress.as_deref(),
        )?;
        let d = PyDict::new(py);
        d.set_item("checks", stats.checks)?;
        d.set_item("pushes", stats.pushes)?;
        d.set_item("pops", stats.pops)?;
        Ok((indices, distances, d.unbind()))
    }

    /// Cache and read counters for everything this instance has done so far.
    ///
    /// Returns:
    ///     A dict with `read_calls`, `compressed_bytes`, `decoded_bytes`,
    ///     `cache_hits`, `cache_misses`, `evictions`, `duplicate_load_waits`,
    ///     `resident_bytes`, `peak_resident_bytes`, `in_flight_bytes`,
    ///     `peak_in_flight_bytes` and `address_map_bytes`. The counters are
    ///     cumulative; the `*_bytes` gauges without `peak_` are current.
    fn io_stats<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let s = self.inner.io_stats();
        let d = PyDict::new(py);
        d.set_item("read_calls", s.read_calls)?;
        d.set_item("compressed_bytes", s.compressed_bytes)?;
        d.set_item("decoded_bytes", s.decoded_bytes)?;
        d.set_item("cache_hits", s.cache_hits)?;
        d.set_item("cache_misses", s.cache_misses)?;
        d.set_item("evictions", s.evictions)?;
        d.set_item("duplicate_load_waits", s.duplicate_load_waits)?;
        d.set_item("resident_bytes", s.resident_bytes)?;
        d.set_item("peak_resident_bytes", s.peak_resident_bytes)?;
        d.set_item("in_flight_bytes", s.in_flight_bytes)?;
        d.set_item("peak_in_flight_bytes", s.peak_in_flight_bytes)?;
        d.set_item("address_map_bytes", s.address_map_bytes)?;
        Ok(d.unbind())
    }

    /// Zero the cumulative counters, keeping what the cache currently holds.
    ///
    /// The peaks restart from the current gauges rather than from zero, so a
    /// reported peak is never below a byte count already resident. Use this to
    /// separate an open from the queries after it without reopening — reopening
    /// would also drop the cache, which is usually the opposite of the intent.
    fn reset_io_stats(&self) {
        self.inner.reset_io_stats();
    }

    /// Resolve corpus feature IDs to their source image features.
    ///
    /// Args:
    ///     feature_ids: Sequence of uint32 corpus feature IDs.
    ///
    /// Returns:
    ///     Tuple (image_indexes, image_feature_indexes) as uint32 arrays in the
    ///     order asked for, repeats included; or None when the file carries no
    ///     sources. Only the origin blocks covering the requested IDs are read.
    fn resolve_origins<'py>(
        &self,
        py: Python<'py>,
        feature_ids: Vec<u32>,
    ) -> PyResult<Option<(Py<PyAny>, Py<PyAny>)>> {
        let resolved = py
            .detach(|| self.inner.resolve_origins(&feature_ids))
            .map_err(to_py_err)?;
        let Some(origins) = resolved else {
            return Ok(None);
        };
        let images: Vec<u32> = origins.iter().map(|o| o.image_index).collect();
        let features: Vec<u32> = origins.iter().map(|o| o.image_feature_index).collect();
        Ok(Some((
            numpy::PyArray1::from_vec(py, images).into_any().unbind(),
            numpy::PyArray1::from_vec(py, features).into_any().unbind(),
        )))
    }

    /// Resolve image-space keypoints and affine shapes for corpus features.
    ///
    /// Returns an `(M, 3, 2)` float32 array in request order, where each row is
    /// `[[x, y], [a11, a12], [a21, a22]]`, or `None` for a generic-vector KDF.
    /// Descriptor and geometry block numbers have identical row boundaries, so
    /// nearby descriptor results reuse the corresponding geometry block.
    fn resolve_feature_geometry<'py>(
        &self,
        py: Python<'py>,
        feature_ids: Vec<u32>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let resolved = py
            .detach(|| self.inner.resolve_feature_geometry(&feature_ids))
            .map_err(to_py_err)?;
        let Some(rows) = resolved else {
            return Ok(None);
        };
        let values: Vec<f32> = rows.into_iter().flatten().flatten().collect();
        Ok(Some(
            numpy::PyArray1::from_vec(py, values)
                .reshape([feature_ids.len(), 3, 2])?
                .into_any()
                .unbind(),
        ))
    }

    /// The image table, read when the file was opened.
    ///
    /// Returns:
    ///     A dict with `names`, `feature_tool_hashes` and `sift_content_hashes`
    ///     (both hash lists as 16-byte objects), or None when the file carries
    ///     no sources. It never opens a referenced `.sift` file.
    fn image_table<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        let Some(table) = self.inner.image_table() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("names", PyList::new(py, &table.names)?)?;
        d.set_item(
            "feature_tool_hashes",
            PyList::new(
                py,
                table
                    .feature_tool_hashes
                    .iter()
                    .map(|h| pyo3::types::PyBytes::new(py, h)),
            )?,
        )?;
        d.set_item(
            "sift_content_hashes",
            PyList::new(
                py,
                table
                    .sift_content_hashes
                    .iter()
                    .map(|h| pyo3::types::PyBytes::new(py, h)),
            )?,
        )?;
        Ok(Some(d.unbind()))
    }

    /// Rank the images that contain a constellation of features.
    ///
    /// Every tunable below defaults to the Rust `ConstellationParams::DEFAULT`,
    /// which is where those values are written down; the spec's parameter table
    /// lists them.
    ///
    /// Args:
    ///     positions: (N, 2) float32 positions of the constellation's features
    ///         in the query image.
    ///     descriptors: (N, D) uint8 descriptors for those features. Pass this
    ///         or `feature_ids`, not both.
    ///     feature_ids: Their corpus feature IDs, when the query image is
    ///         itself indexed; the descriptors are read from the corpus.
    ///     image_index: The query image's index in the file's image table.
    ///         Candidates from it are dropped.
    ///     center: The (x, y) pixel the patch is about, when there is one. It is
    ///         what `refit="center_weighted"` weighs distances from; without it
    ///         that mode fits as `"least_squares"`.
    ///     k: Neighbours per constellation feature, at most 1024. The default
    ///         is far above a matcher's, because the right image only has to
    ///         be among the candidates.
    ///     max_leaf_checks: Per-query leaf budget.
    ///     threshold_px: RANSAC inlier distance in the candidate's pixels.
    ///     iterations: Three-point samples drawn per candidate image, at most
    ///         100,000.
    ///     min_correspondences: Fewest correspondences to fit an image at all.
    ///     one_hit_per_image: Keep only the nearest hit of each constellation
    ///         feature in each candidate image, since only one feature of an
    ///         image can be that feature's match there. On by default; turn it
    ///         off to have every hit of every cell be a correspondence.
    ///     same_image_ratio: Lowe's ratio inside one (constellation feature,
    ///         candidate image) cell. Below 1.0 the cell collapses to its
    ///         nearest hit and keeps it only when that hit is nearer than the
    ///         cell's runner-up by this factor; 1.0 and above, the default, is
    ///         off and the cell keeps its nearest hit unconditionally.
    ///     min_inliers: Fewest inliers to report one.
    ///     max_scale: Widest scale change a model may claim, as `sqrt(|det|)`
    ///         of its 2x2 part; one mirroring the patch is always refused.
    ///     refit: How the reported affine is fitted to the consensus RANSAC
    ///         chose -- `"center_weighted"`, `"least_squares"` or `"none"`,
    ///         which reports the three-point model as drawn. Any other spelling
    ///         is a `ValueError`. The inlier set is the three-point model's
    ///         either way.
    ///     refit_sigma: The weighted fit's standard deviation, as a fraction of
    ///         the constellation's radius about `center`. Read only by
    ///         `"center_weighted"`, and must be finite and positive.
    ///     seed: Base RNG seed; candidate image i draws from `seed + i`.
    ///     progress: A `sfmtool.progress.Progress`. The index batch reports
    ///         its `descriptor` count to the first half of it and the fits
    ///         their `image` count to the second, and the query stops at a
    ///         cancel, in the batch, before the next candidate image's fit or
    ///         within 256 iterations of one. The query runs with the GIL
    ///         released on a thread of its own, so Ctrl+C stops it in the
    ///         same places, with or without a `progress`.
    ///
    /// Returns:
    ///     A list of dicts, most inliers first, with keys `image_index`,
    ///     `affine` ((2, 3) float64, query pixels to that image's pixels),
    ///     `inliers`, `correspondences` and `inlier_correspondences` -- itself a
    ///     dict of columns `query_index`, `feature_id`, `position` and
    ///     `affine_shape`.
    ///
    /// Raises:
    ///     TypeError: `positions` is not a float32 array.
    ///     ValueError: The arrays disagree, `k` is above 1024, `iterations` is
    ///         above 100,000, or the file carries no SIFT sources, so its
    ///         features have no image or geometry.
    ///     InterruptedError: `progress` was cancelled.
    #[pyo3(signature = (positions, *, descriptors=None, feature_ids=None, image_index=None,
                        center=None, k=DEFAULTS.k, max_leaf_checks=DEFAULTS.max_leaf_checks,
                        threshold_px=DEFAULTS.threshold_px, iterations=DEFAULTS.iterations,
                        min_correspondences=DEFAULTS.min_correspondences,
                        one_hit_per_image=DEFAULTS.one_hit_per_image,
                        same_image_ratio=DEFAULTS.same_image_ratio,
                        min_inliers=DEFAULTS.min_inliers, max_scale=DEFAULTS.max_scale,
                        refit=DEFAULT_REFIT, refit_sigma=DEFAULT_REFIT_SIGMA,
                        seed=DEFAULTS.seed, progress=None))]
    #[allow(clippy::too_many_arguments)]
    fn constellation_query<'py>(
        &self,
        py: Python<'py>,
        positions: &Bound<'py, PyAny>,
        descriptors: Option<&Bound<'py, PyAny>>,
        feature_ids: Option<Vec<u32>>,
        image_index: Option<u32>,
        center: Option<(f32, f32)>,
        k: usize,
        max_leaf_checks: usize,
        threshold_px: f64,
        iterations: usize,
        min_correspondences: usize,
        one_hit_per_image: bool,
        same_image_ratio: f32,
        min_inliers: usize,
        max_scale: f64,
        refit: &str,
        refit_sigma: f64,
        seed: u64,
        progress: Option<PyRef<'py, PyProgress>>,
    ) -> PyResult<Py<PyList>> {
        super::constellation_query::query(
            py,
            &self.inner,
            &self.inner,
            positions,
            descriptors,
            feature_ids,
            image_index,
            center,
            &super::constellation_query::QueryOptions {
                k,
                max_leaf_checks,
                threshold_px,
                iterations,
                min_correspondences,
                one_hit_per_image,
                same_image_ratio,
                min_inliers,
                max_scale,
                refit,
                refit_sigma,
                seed,
            },
            progress.as_deref(),
        )
    }

    /// `constellation_query` for a pixel and a radius in one image.
    ///
    /// The constellation is taken from the image's `.sift` file rather than
    /// from the corpus, because a `.kdf` stores geometry in corpus order and
    /// one image's keypoints are scattered across every block of it. Only the
    /// keypoint entries are read; when `image_index` is given, the descriptors
    /// come from the corpus by feature ID and the `.sift` file's descriptors
    /// are never decompressed.
    ///
    /// Args:
    ///     sift_path: The query image's `.sift` file.
    ///     center: (x, y) pixel the patch is centred on. It selects the
    ///         constellation and is then what the reported warp is fitted
    ///         towards, so `refit="center_weighted"` needs nothing further.
    ///     radius: Patch radius in that image's pixels.
    ///     image_index: Its index in the file's image table, when indexed.
    ///     progress: A `sfmtool.progress.Progress`. For an indexed image the
    ///         scan of the origin table for its feature IDs reports its
    ///         `feature` count to it; for an image not indexed the read of the
    ///         `.sift` file's descriptors reports its `entry` count. The query
    ///         then reports as `constellation_query` does, and each stops at a
    ///         cancel.
    ///     Remaining arguments are as `constellation_query`.
    ///
    /// Returns:
    ///     A dict with `feature_rows` (the `.sift` rows the constellation was
    ///     built from), `feature_ids` (their corpus IDs, empty when the image
    ///     is not indexed) and `matches`, the list `constellation_query`
    ///     returns.
    ///
    /// Raises:
    ///     ValueError: `k` is above 1024 or `iterations` above 100,000.
    ///     InterruptedError: `progress` was cancelled.
    #[pyo3(signature = (sift_path, center, radius, *, image_index=None,
                        k=DEFAULTS.k, max_leaf_checks=DEFAULTS.max_leaf_checks,
                        threshold_px=DEFAULTS.threshold_px, iterations=DEFAULTS.iterations,
                        min_correspondences=DEFAULTS.min_correspondences,
                        one_hit_per_image=DEFAULTS.one_hit_per_image,
                        same_image_ratio=DEFAULTS.same_image_ratio,
                        min_inliers=DEFAULTS.min_inliers, max_scale=DEFAULTS.max_scale,
                        refit=DEFAULT_REFIT, refit_sigma=DEFAULT_REFIT_SIGMA,
                        seed=DEFAULTS.seed, progress=None))]
    #[allow(clippy::too_many_arguments)]
    fn constellation_at_pixel<'py>(
        &self,
        py: Python<'py>,
        sift_path: PathBuf,
        center: (f32, f32),
        radius: f32,
        image_index: Option<u32>,
        k: usize,
        max_leaf_checks: usize,
        threshold_px: f64,
        iterations: usize,
        min_correspondences: usize,
        one_hit_per_image: bool,
        same_image_ratio: f32,
        min_inliers: usize,
        max_scale: f64,
        refit: &str,
        refit_sigma: f64,
        seed: u64,
        progress: Option<PyRef<'py, PyProgress>>,
    ) -> PyResult<Py<PyDict>> {
        super::constellation_query::at_pixel(
            py,
            &self.inner,
            &self.inner,
            sift_path,
            center,
            radius,
            image_index,
            &super::constellation_query::QueryOptions {
                k,
                max_leaf_checks,
                threshold_px,
                iterations,
                min_correspondences,
                one_hit_per_image,
                same_image_ratio,
                min_inliers,
                max_scale,
                refit,
                refit_sigma,
                seed,
            },
            progress.as_deref(),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "LazyKdForest(path={:?}, len={}, dim={})",
            self.path,
            self.inner.len(),
            self.inner.dim()
        )
    }
}

impl PyLazyKdForest {
    /// Shared body of `query` and `query_with_stats`.
    fn run_batch<'py>(
        &self,
        py: Python<'py>,
        descriptors: &Bound<'py, PyAny>,
        k: usize,
        max_leaf_checks: usize,
        max_dist: Option<f32>,
        progress: Option<&PyProgress>,
    ) -> PyResult<(
        Py<PyAny>,
        Py<PyAny>,
        sfmtool_core::features::kdforest::LazyQueryStats,
    )> {
        let descriptors = extract_u8_2d(descriptors, "query descriptors")?;
        let shape = descriptors.shape();
        let (m, dim) = (shape[0], shape[1]);
        if dim != self.inner.dim() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "query width {dim} does not match file dim {}",
                self.inner.dim()
            )));
        }
        let data: Cow<[u8]> = to_contiguous!(descriptors);
        let (indices, dist_sq, stats) = run(py, progress, Watch::Polled, |progress| {
            self.inner
                .search_batch_with_stats(&data, m, k, max_leaf_checks, max_dist, progress)
        })?
        .map_err(to_py_err)?;
        // Euclidean, matching `KdForest.query`; sqrt(inf) stays inf.
        let distances: Vec<f32> = dist_sq.into_iter().map(|d| d.sqrt()).collect();
        let idx = numpy::PyArray1::from_vec(py, indices).reshape([m, k])?;
        let dst = numpy::PyArray1::from_vec(py, distances).reshape([m, k])?;
        Ok((idx.into_any().unbind(), dst.into_any().unbind(), stats))
    }
}

// ── Registration ──────────────────────────────────────────────────────────

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLazyKdForest>()?;
    Ok(())
}
