// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for cluster covisibility (see
//! `specs/core/features/cluster-covisibility.md`): per-image-pair shared-cluster
//! counts plus the grouping queries built on them, and the selection queries
//! (pair displacement, banded thinning, reach; see
//! `specs/core/features/covisibility-selection.md`).

use std::borrow::Cow;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;

use pyo3::types::PyDict;
use sfmtool_core::features::cluster_match::covisibility::{
    ClusterCovisibility as CoreClusterCovisibility, DisplacementNeighborhood, SeedImageGroup,
    SeedImageGroupParams,
};

use crate::fileio::matches_file::PyMatchesFile;

use super::cluster::extract_u32_1d;

/// Extract an `(M, 2)` positions array as the `f32` pairs the kernel takes,
/// with a clear error if the dtype or shape is wrong.
///
/// `float32` is the `.matches` backbone's own width and is taken as it lies.
/// `float64` is accepted and cast, because a caller holding positions read out
/// of such a file has `f32`-originated values in a `float64` array and the cast
/// is exact for every one of them.
fn extract_positions_xy(arr: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<[f32; 2]>> {
    let width_err = |width: usize| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{what} must be an (M, 2) array; got width {width}"
        ))
    };
    if let Ok(a) = arr.extract::<numpy::PyReadonlyArray2<f32>>() {
        if a.shape()[1] != 2 {
            return Err(width_err(a.shape()[1]));
        }
        return Ok(a
            .as_array()
            .rows()
            .into_iter()
            .map(|r| [r[0], r[1]])
            .collect());
    }
    let a = arr.extract::<numpy::PyReadonlyArray2<f64>>().map_err(|_| {
        let dtype = arr
            .getattr("dtype")
            .and_then(|d| d.getattr("name"))
            .and_then(|n| n.extract::<String>())
            .unwrap_or_else(|_| "?".to_string());
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{what} must be an (M, 2) float32 or float64 array, got {dtype}"
        ))
    })?;
    if a.shape()[1] != 2 {
        return Err(width_err(a.shape()[1]));
    }
    Ok(a.as_array()
        .rows()
        .into_iter()
        .map(|r| [r[0] as f32, r[1] as f32])
        .collect())
}

/// Extract a 1-D `bool` array, with a clear error if the dtype is wrong.
fn extract_bool_1d<'py>(
    arr: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<PyReadonlyArray1<'py, bool>> {
    arr.extract::<PyReadonlyArray1<bool>>().map_err(|_| {
        let dtype = arr
            .getattr("dtype")
            .and_then(|d| d.getattr("name"))
            .and_then(|n| n.extract::<String>())
            .unwrap_or_else(|_| "?".to_string());
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{what} must be a 1-D bool array, got {dtype}"
        ))
    })
}

/// Per-image-pair shared-cluster counts (symmetric, zero diagonal) with the
/// grouping queries built on them: greedy mutually-covisible seed groups and
/// candidate ranking. Construct via ``from_arrays`` or ``from_matches``.
///
/// This is *cluster* covisibility — a pre-reconstruction quantity computed
/// from match clusters, distinct from the post-reconstruction shared-3D-track
/// covisibility of ``sfm analyze --coviz``.
#[pyclass(name = "ClusterCovisibility", module = "sfmtool.matching", frozen)]
pub struct PyClusterCovisibility {
    inner: CoreClusterCovisibility,
}

impl PyClusterCovisibility {
    /// The count matrix, for a binding that takes one.
    pub(crate) fn inner(&self) -> &CoreClusterCovisibility {
        &self.inner
    }

    /// The sparse displacement neighborhood, or a ValueError when the matrix
    /// was constructed without positions.
    fn neighborhood(&self) -> PyResult<&DisplacementNeighborhood> {
        self.inner.displacement_neighborhood().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "constructed without positions_xy — displacement queries are unavailable",
            )
        })
    }

    /// ValueError when `image` is out of range.
    fn check_image(&self, image: u32) -> PyResult<()> {
        let n = self.inner.num_images();
        if image as usize >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "image index {image} out of range for {n} images"
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyClusterCovisibility {
    /// Build the count matrix from CSR cluster arrays (the layout
    /// ``read_matches`` returns for the ``clusters/`` section).
    ///
    /// Args:
    ///     cluster_starts: (C+1,) uint32 CSR offsets; cluster c owns members
    ///         ``cluster_starts[c]:cluster_starts[c+1]``.
    ///     member_images: (M,) uint32 member image index.
    ///     num_images: Number of images the indexes refer to.
    ///     member_accepted: Optional (M,) bool mask; only accepted members
    ///         count. None (default) counts every member. Each cluster
    ///         contributes at most 1 to any pair; clusters spanning fewer
    ///         than 2 accepted images contribute nothing.
    ///     positions_xy: Optional (M, 2) float32 per-member observation
    ///         positions (pixels), parallel to member_images -- the width the
    ///         ``.matches`` backbone stores them at. A float64 array is
    ///         accepted and cast, which is exact for the f32-originated values
    ///         a caller reads out of such a file. Enables the
    ///         displacement queries (``pair_displacement_magnitude``,
    ///         ``pair_displacement_counts``) and the
    ///         isolation-ordered
    ///         thinning sweep: one seeded sampled pass at construction draws
    ///         one uniform distinct-member pair per multi-member cluster
    ///         (same-image pairs skipped). The counts are unchanged.
    ///     seed: Seed for the displacement sampling pass (default 0).
    #[staticmethod]
    #[pyo3(signature = (cluster_starts, member_images, num_images, member_accepted=None,
                        positions_xy=None, seed=0))]
    fn from_arrays(
        cluster_starts: &Bound<'_, PyAny>,
        member_images: &Bound<'_, PyAny>,
        num_images: usize,
        member_accepted: Option<&Bound<'_, PyAny>>,
        positions_xy: Option<&Bound<'_, PyAny>>,
        seed: u64,
    ) -> PyResult<Self> {
        let cluster_starts = extract_u32_1d(cluster_starts, "cluster_starts")?;
        let member_images = extract_u32_1d(member_images, "member_images")?;
        let starts: Cow<'_, [u32]> = to_contiguous!(cluster_starts);
        let images: Cow<'_, [u32]> = to_contiguous!(member_images);
        let accepted = member_accepted
            .map(|arr| extract_bool_1d(arr, "member_accepted"))
            .transpose()?;
        let mask: Option<Cow<'_, [bool]>> = accepted.as_ref().map(|a| to_contiguous!(a));
        let positions = positions_xy
            .map(|arr| extract_positions_xy(arr, "positions_xy"))
            .transpose()?;
        let inner = CoreClusterCovisibility::from_clusters_with_positions(
            &starts,
            &images,
            mask.as_deref(),
            num_images,
            positions.as_deref(),
            seed,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Build the count matrix from an open ``MatchesFile`` (a selection
    /// included), whose cluster backbone already IS the layout
    /// ``from_arrays`` takes.
    ///
    /// When the file carries a ``cluster_patches/`` section, the acceptance
    /// mask is status ∈ {reference, kept}; otherwise every member counts.
    /// Custom masks: use ``read_matches`` + numpy + ``from_arrays``.
    ///
    /// The backbone's member positions come along, so the displacement
    /// queries (``pair_displacement_magnitude``, ``nearest``,
    /// ``pair_magnitude``, ``pair_vector``, …) and the isolation-ordered
    /// ``thin`` sweep answer on the result.
    ///
    /// Args:
    ///     matches_file: A ``MatchesFile`` storing the cluster backbone
    ///         (``clusters/``), not the pairwise one.
    ///     seed: Seed for the displacement sampling pass (default 0).
    #[staticmethod]
    #[pyo3(signature = (matches_file, seed=0))]
    fn from_matches(matches_file: PyRef<'_, PyMatchesFile>, seed: u64) -> PyResult<Self> {
        let inner = CoreClusterCovisibility::from_matches(matches_file.data(), seed)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Number of images the matrix covers.
    #[getter]
    fn num_images(&self) -> usize {
        self.inner.num_images()
    }

    /// The full count matrix as a numpy (N, N) uint32 copy.
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let n = self.inner.num_images();
        let mut flat: Vec<u32> = Vec::with_capacity(n * n);
        for i in 0..n {
            flat.extend_from_slice(self.inner.row(i as u32));
        }
        Ok(PyArray1::from_vec(py, flat)
            .reshape([n, n])?
            .into_any()
            .unbind())
    }

    /// Mean *sampled* feature displacement magnitude per covisible pair as a
    /// numpy (N, N) float64 copy (symmetric, 0 where no sample landed) — the
    /// seeded one-sample-per-cluster estimate, not the neighborhood's
    /// exhaustive mean.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    fn pair_displacement_magnitude<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let mean = self.inner.pair_displacement_magnitude().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "constructed without positions_xy — displacement queries are unavailable",
            )
        })?;
        let n = self.inner.num_images();
        Ok(PyArray1::from_slice(py, mean)
            .reshape([n, n])?
            .into_any()
            .unbind())
    }

    /// Samples behind each ``pair_displacement_magnitude`` mean as a numpy
    /// (N, N) uint32 copy, for callers that gate on support.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    fn pair_displacement_counts<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let count = self.inner.pair_displacement_counts().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "constructed without positions_xy — displacement queries are unavailable",
            )
        })?;
        let n = self.inner.num_images();
        Ok(PyArray1::from_slice(py, count)
            .reshape([n, n])?
            .into_any()
            .unbind())
    }

    /// The k lowest-mean-displacement partners of ``image`` with at least
    /// ``min_shared`` shared clusters (near-duplicate viewpoints; ties break
    /// by ascending partner index), as a uint32 numpy array. Backed by the
    /// sparse displacement neighborhood (exhaustive per-pair means; see
    /// ``specs/core/geometry/pose-verification.md``), not the sampled tables.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    ///
    /// Args:
    ///     image: Query image index.
    ///     k: Maximum partners returned.
    ///     min_shared: Shared-cluster floor (default 1).
    #[pyo3(signature = (image, k, min_shared=1))]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        k: usize,
        min_shared: u32,
    ) -> PyResult<Py<PyAny>> {
        self.check_image(image)?;
        let nb = self.neighborhood()?;
        Ok(PyArray1::from_vec(py, nb.nearest(image, k, min_shared))
            .into_any()
            .unbind())
    }

    /// The k highest-mean-displacement partners of ``image`` with at least
    /// ``min_shared`` shared clusters (wide-baseline pairs; ties break by
    /// ascending partner index), as a uint32 numpy array.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    ///
    /// Args:
    ///     image: Query image index.
    ///     k: Maximum partners returned.
    ///     min_shared: Shared-cluster floor (default 1).
    #[pyo3(signature = (image, k, min_shared=1))]
    fn farthest<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        k: usize,
        min_shared: u32,
    ) -> PyResult<Py<PyAny>> {
        self.check_image(image)?;
        let nb = self.neighborhood()?;
        Ok(PyArray1::from_vec(py, nb.farthest(image, k, min_shared))
            .into_any()
            .unbind())
    }

    /// ``(shared count, mean displacement magnitude)`` for the pair
    /// ``(i, j)`` from the sparse displacement neighborhood, or None when the
    /// pair is unrealized (or ``i == j``).
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    fn pair_magnitude(&self, i: u32, j: u32) -> PyResult<Option<(u32, f64)>> {
        self.check_image(i)?;
        self.check_image(j)?;
        Ok(self.neighborhood()?.pair_magnitude(i, j))
    }

    /// ``(shared count, (dx, dy))`` for the pair ``(i, j)`` from the sparse
    /// displacement neighborhood — the mean displacement *vector* — or None
    /// when the pair is unrealized (or ``i == j``). The vector runs from the
    /// lower-indexed image's keypoint to the higher-indexed image's, so the
    /// answer does not depend on the argument order.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    fn pair_vector(&self, i: u32, j: u32) -> PyResult<Option<(u32, (f64, f64))>> {
        self.check_image(i)?;
        self.check_image(j)?;
        Ok(self
            .neighborhood()?
            .pair_vector(i, j)
            .map(|(shared, [dx, dy])| (shared, (dx, dy))))
    }

    /// The displacement neighborhood's compact serialization: a dict of
    /// parallel per-pair numpy arrays ``{"i" (n_pairs,) uint32, "j"
    /// (n_pairs,) uint32, "count" (n_pairs,) uint32, "mean_magnitude"
    /// (n_pairs,) float64, "mean_vector" (n_pairs, 2) float64}`` with
    /// ``i < j``, sorted by ``(i, j)``; every ``mean_vector`` row runs
    /// ``i`` → ``j``. Persist them (e.g. ``np.savez``) and feed the
    /// magnitude columns back to ``verify_poses`` / ``repair_poses``, so one
    /// computation serves a multi-stage pipeline.
    ///
    /// Raises ValueError when constructed without ``positions_xy``.
    fn neighborhood_arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (pi, pj, count, mean_magnitude, mean_vector) = self.neighborhood()?.to_arrays();
        let n_pairs = mean_vector.len();
        let flat: Vec<f64> = mean_vector.into_iter().flatten().collect();
        let d = PyDict::new(py);
        d.set_item("i", PyArray1::from_vec(py, pi))?;
        d.set_item("j", PyArray1::from_vec(py, pj))?;
        d.set_item("count", PyArray1::from_vec(py, count))?;
        d.set_item("mean_magnitude", PyArray1::from_vec(py, mean_magnitude))?;
        d.set_item(
            "mean_vector",
            PyArray1::from_vec(py, flat).reshape([n_pairs, 2])?,
        )?;
        Ok(d)
    }

    /// Redundancy-thinned subset as a sorted uint32 numpy array: a greedy
    /// sweep in decreasing isolation (largest nearest-covisible-partner
    /// displacement first; construction order without positions) keeps an
    /// image only when its best shared-cluster count against the kept set
    /// falls in the band [tau/8, tau). The first swept image is always kept.
    ///
    /// Args:
    ///     tau: Band upper bound (exclusive); must be finite.
    fn thin<'py>(&self, py: Python<'py>, tau: f64) -> PyResult<Py<PyAny>> {
        if !tau.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "tau must be finite, got {tau}"
            )));
        }
        Ok(PyArray1::from_vec(py, self.inner.thin(tau))
            .into_any()
            .unbind())
    }

    /// Thin to approximately ``target`` images (sorted uint32 numpy array):
    /// bisects ``tau`` over [1, median row peak] and returns the subset whose
    /// size lands closest to ``target`` among those computed. Sizes that
    /// need a larger ``tau`` are never returned; see
    /// ``specs/core/features/covisibility-selection.md``.
    ///
    /// Args:
    ///     target: Requested subset size.
    fn thin_to<'py>(&self, py: Python<'py>, target: usize) -> PyResult<Py<PyAny>> {
        Ok(PyArray1::from_vec(py, self.inner.thin_to(target))
            .into_any()
            .unbind())
    }

    /// Fraction of all images sharing at least ``min_shared`` clusters with
    /// at least one image of ``images`` (subset members count as reached).
    /// An empty subset reaches nothing (0.0).
    ///
    /// Args:
    ///     images: (K,) uint32 subset image indexes.
    ///     min_shared: Shared-cluster bar (default 8).
    #[pyo3(signature = (images, min_shared=8))]
    fn reach(&self, images: &Bound<'_, PyAny>, min_shared: u32) -> PyResult<f64> {
        let images = extract_u32_1d(images, "images")?;
        let subset: Cow<'_, [u32]> = to_contiguous!(images);
        let n = self.inner.num_images();
        if let Some(&bad) = subset.iter().find(|&&i| i as usize >= n) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "subset image index {bad} out of range for {n} images"
            )));
        }
        Ok(self.inner.reach(&subset, min_shared))
    }

    /// ``candidates`` reordered by descending covisibility with ``image``
    /// (ties: ascending index); zero-covisibility candidates are dropped.
    ///
    /// Args:
    ///     image: Query image index.
    ///     candidates: (K,) uint32 candidate image indexes.
    ///
    /// Returns:
    ///     uint32 numpy array (at most K entries).
    fn rank_by_covisibility<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        candidates: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let candidates = extract_u32_1d(candidates, "candidates")?;
        let cands: Cow<'_, [u32]> = to_contiguous!(candidates);
        let n = self.inner.num_images();
        if image as usize >= n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "image index {image} out of range for {n} images"
            )));
        }
        if let Some(&bad) = cands.iter().find(|&&c| c as usize >= n) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "candidate image index {bad} out of range for {n} images"
            )));
        }
        let ranked = self.inner.rank_by_covisibility(image, &cands);
        Ok(PyArray1::from_vec(py, ranked).into_any().unbind())
    }

    /// Lazy iterator of greedy mutually-covisible groups of images, per the
    /// spec's Seed-group algorithm: each step takes the strongest remaining
    /// edge and greedily extends it maximizing the minimum shared count vs
    /// the group, then excludes the yielded images. Deterministic; groups
    /// are disjoint; ends when the strongest remaining edge is below
    /// ``min_shared``.
    ///
    /// Each step yields a ``SeedImageGroup``, whose numpy-array attributes a
    /// consumer does its arithmetic on directly.
    ///
    /// Args:
    ///     group_size: Maximum images per group (default 5).
    ///     min_shared: Minimum within-group pairwise covisibility
    ///         (default 8); keyword-only.
    #[pyo3(signature = (group_size=5, *, min_shared=8))]
    fn seed_image_groups(
        slf: PyRef<'_, Self>,
        group_size: usize,
        min_shared: u32,
    ) -> PySeedImageGroups {
        let num_images = slf.inner.num_images();
        PySeedImageGroups {
            parent: slf.into(),
            excluded: vec![false; num_images],
            params: SeedImageGroupParams {
                group_size,
                min_shared,
            },
        }
    }
}

/// One greedy mutually-covisible group of images: the group itself, the edge
/// it was grown from, and the covisibility evidence for the group's internal
/// pairs. Yielded by ``ClusterCovisibility.seed_image_groups``.
///
/// ``pair_shared``, ``pair_displacement_magnitude`` and
/// ``pair_displacement_vector`` are condensed upper triangles over
/// ``images``, so a consumer classifying the group's motion regime does numpy
/// arithmetic on them (an ``argmax``, a boolean mask) rather than querying the
/// covisibility object pair by pair.
#[pyclass(name = "SeedImageGroup", module = "sfmtool.matching", frozen)]
pub struct PySeedImageGroup {
    inner: SeedImageGroup,
}

#[pymethods]
impl PySeedImageGroup {
    /// The group's image indexes, sorted ascending, as a uint32 numpy array.
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.inner.images)
    }

    /// The strongest-edge pair the group was grown from, ``(i, j)`` with
    /// ``i < j``. It is the group's maximum-shared pair, so a caller wanting
    /// the best-supported pair reads it instead of re-scanning the group.
    #[getter]
    fn seed_pair(&self) -> (u32, u32) {
        self.inner.seed_pair
    }

    /// That pair's shared-cluster count, the maximum over ``pair_shared``.
    #[getter]
    fn seed_shared(&self) -> u32 {
        self.inner.seed_shared
    }

    /// Shared-cluster count for every internal pair of ``images``, as a
    /// uint32 numpy array in condensed upper-triangle order: for ``a < b``
    /// indexing ``images``, the entry sits at
    /// ``a*(2*len - a - 1)//2 + (b - a - 1)`` — the pairs enumerated
    /// ``(0,1), (0,2), …, (0,len-1), (1,2), …``, the same order
    /// ``scipy.spatial.distance.pdist`` uses, so
    /// ``scipy.spatial.distance.squareform`` reshapes it into a dense
    /// group-local matrix. Length ``len*(len-1)//2``. Read straight off the
    /// counts matrix; its entry for ``seed_pair`` is ``seed_shared``.
    #[getter]
    fn pair_shared<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.inner.pair_shared)
    }

    /// Mean keypoint displacement magnitude in pixels for the same pairs in
    /// the same condensed order, as a float32 numpy array — the sparse
    /// displacement neighborhood's exhaustive per-pair mean, not the seeded
    /// one-sample-per-cluster tables behind
    /// ``ClusterCovisibility.pair_displacement_magnitude()``. ``0.0`` for a
    /// pair sharing no accepted cluster. None when the matrix was constructed
    /// without ``positions_xy``.
    #[getter]
    fn pair_displacement_magnitude<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner
            .pair_displacement_magnitude
            .as_ref()
            .map(|d| PyArray1::from_slice(py, d))
    }

    /// Mean keypoint displacement *vector* in pixels for the same pairs in
    /// the same condensed order, as an (n_pairs, 2) float32 numpy array from
    /// the same neighborhood entries. Each row runs from the earlier image of
    /// its pair to the later one (``images`` is sorted ascending, so that is
    /// the condensed enumeration's own order). ``(0.0, 0.0)`` for a pair
    /// sharing no accepted cluster. None when the matrix was constructed
    /// without ``positions_xy``.
    #[getter]
    fn pair_displacement_vector<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyAny>>> {
        let Some(v) = self.inner.pair_displacement_vector.as_ref() else {
            return Ok(None);
        };
        let flat: Vec<f32> = v.iter().flatten().copied().collect();
        Ok(Some(
            PyArray1::from_vec(py, flat)
                .reshape([v.len(), 2])?
                .into_any()
                .unbind(),
        ))
    }

    fn __repr__(&self) -> String {
        let g = &self.inner;
        let (i, j) = g.seed_pair;
        let span = match (g.images.first(), g.images.last()) {
            (Some(lo), Some(hi)) => format!("{} images {lo}..{hi}", g.images.len()),
            _ => "0 images".to_string(),
        };
        format!(
            "SeedImageGroup({span}, seed_pair=({i}, {j}), seed_shared={})",
            g.seed_shared
        )
    }
}

/// Lazy iterator over a [`PyClusterCovisibility`]'s seed image groups. Holds
/// a reference to its parent plus the excluded-image mask; each ``__next__``
/// re-runs the shared core step function against the parent's counts, so the
/// sequence is identical to the core `SeedImageGroups` iterator.
#[pyclass(
    name = "ClusterCovisibilitySeedImageGroups",
    module = "sfmtool.matching"
)]
pub struct PySeedImageGroups {
    parent: Py<PyClusterCovisibility>,
    excluded: Vec<bool>,
    params: SeedImageGroupParams,
}

#[pymethods]
impl PySeedImageGroups {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<PySeedImageGroup> {
        self.parent
            .get()
            .inner
            .next_seed_image_group(&mut self.excluded, &self.params)
            .map(|inner| PySeedImageGroup { inner })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyClusterCovisibility>()?;
    m.add_class::<PySeedImageGroup>()?;
    m.add_class::<PySeedImageGroups>()?;
    Ok(())
}
