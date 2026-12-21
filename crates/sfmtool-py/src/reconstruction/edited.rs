// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python wrapper for [`EditedReconstruction`]: a shared immutable base plus
//! the point edits made on it, the accessor that reads through the overlay, and
//! the materialisation with its row map.
//!
//! A point record crosses the boundary as a dict, one key per column, with a
//! key present exactly when the base carries that column. The same shape is
//! read back by [`PyEditedReconstruction::point`], so a caller reads a point,
//! changes one key, and hands it to `replace_point`. The patch surface keys,
//! `patch_height_codes_y_x`, `patch_visibility_y_x_bits` and
//! `patch_surface_status`, are stored as stated, so a caller that changes the
//! position, `w` or patch frame deletes them, and the edit carries the
//! patch's rows and status into its frame by the rule every edit follows.

use std::sync::Arc;

use nalgebra::Vector3;
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods, PyList};

use sfmtool_core::geometry::batch_resection::ResectOptions;
use sfmtool_core::geometry::{
    resect_image_in_place, BaSchedule, FreePointPolicy, ResectImageOptions, ResectInPlaceError,
    DEFAULT_MAX_CLUSTER_RESIDUAL_PX,
};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::bundle_adjust::{
    bundle_adjust as core_bundle_adjust, BundleAdjustOptions, CameraRelease,
    RollingShutterScanlinesChoice, ScanlinesRace,
};
use sfmtool_core::reconstruction::edited::{
    EditedReconstruction, PointMap, PointRecord, RecordObservation, RowMap,
};
use sfmtool_core::reconstruction::move_camera::move_camera as core_move_camera;
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations as core_prune_covered, PruneCoveredOptions,
};
use sfmtool_core::{Point3D, RotQuaternion, Se3Transform, SfmrReconstruction};

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::value_err;

/// The plain reconstruction a version is, for a **bulk** edit to run over.
///
/// Borrowed when the overlay is empty, because an empty one materialises to its
/// own base and the copy would buy nothing; owned when it is not. This is the
/// same rule the viewer applies before a bulk edit, so the two reach the core
/// function with the same value.
pub(super) fn materialised(
    edited: &EditedReconstruction,
) -> std::borrow::Cow<'_, SfmrReconstruction> {
    if !edited.has_edits() {
        std::borrow::Cow::Borrowed(&edited.base)
    } else {
        std::borrow::Cow::Owned(edited.materialize().0)
    }
}

/// The value at `key`, or `None` when the dict does not carry the key (or
/// carries it as `None`).
fn get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(d.get_item(key)?.filter(|v| !v.is_none()))
}

/// The value at `key`, or a `ValueError` naming the missing key.
fn require<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    get(d, key)?.ok_or_else(|| PyValueError::new_err(format!("point record needs a '{key}'")))
}

/// A fixed-length vector out of a Python sequence, refusing the wrong length
/// rather than silently taking a prefix.
fn fixed<const N: usize, T: Copy + Default>(v: Vec<T>, key: &str) -> PyResult<[T; N]> {
    if v.len() != N {
        return Err(PyValueError::new_err(format!(
            "'{key}' must hold {N} values, and holds {}",
            v.len()
        )));
    }
    let mut out = [T::default(); N];
    out.copy_from_slice(&v);
    Ok(out)
}

/// Build a [`PointRecord`] from the dict form.
///
/// Nothing here checks a record against the base -- the core's own validation
/// does that, once, at the edit -- so this only turns Python values into Rust
/// ones and refuses what is not a record at all.
fn record_from_dict(d: &Bound<'_, PyDict>) -> PyResult<PointRecord> {
    let position: [f64; 3] = fixed(require(d, "position")?.extract()?, "position")?;
    let color: [u8; 3] = match get(d, "color")? {
        Some(v) => fixed(v.extract()?, "color")?,
        None => [0, 0, 0],
    };
    let normal: [f32; 3] = match get(d, "normal")? {
        Some(v) => fixed(v.extract()?, "normal")?,
        None => [0.0, 0.0, 0.0],
    };
    let point = Point3D {
        position: nalgebra::Point3::new(position[0], position[1], position[2]),
        w: get(d, "w")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(1.0),
        color,
        rms_reprojection_error: get(d, "rms_reprojection_error")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(0.0),
        normal: nalgebra::Vector3::new(normal[0], normal[1], normal[2]),
    };

    let image_indexes: Vec<u32> = require(d, "image_indexes")?.extract()?;
    let feature_indexes: Option<Vec<u32>> = get(d, "feature_indexes")?
        .map(|v| v.extract())
        .transpose()?;
    let keypoints: Option<Vec<Vec<f32>>> =
        get(d, "keypoints_xy")?.map(|v| v.extract()).transpose()?;
    let confidence: Option<Vec<u8>> = get(d, "observation_confidence")?
        .map(|v| v.extract())
        .transpose()?;
    let k = image_indexes.len();
    // Optional whatever the base carries, with its "options": a record without
    // it adds rows with nothing measured, as does one read under other options
    // than the value's.
    let readings = match get(d, "observation_readings")? {
        Some(v) => crate::readings::readings_from_py(&v, Some(k))?,
        None => None,
    };
    // Optional whatever the base carries: a record without them says nothing
    // about the patch surface, and the edit keeps the point's own rows where
    // its patch frame is unchanged.
    let visibility: Option<Array2<u8>> = match get(d, "patch_visibility_y_x_bits")? {
        Some(v) => Some(
            v.extract::<PyReadonlyArray2<u8>>()?
                .as_array()
                .as_standard_layout()
                .into_owned(),
        ),
        None => None,
    };
    if let Some(bits) = &visibility {
        if bits.nrows() != k {
            return Err(PyValueError::new_err(format!(
                "'patch_visibility_y_x_bits' holds {} rows and 'image_indexes' holds {k}",
                bits.nrows()
            )));
        }
    }
    for (name, len) in [
        ("feature_indexes", feature_indexes.as_ref().map(|v| v.len())),
        ("keypoints_xy", keypoints.as_ref().map(|v| v.len())),
        (
            "observation_confidence",
            confidence.as_ref().map(|v| v.len()),
        ),
    ] {
        if let Some(len) = len {
            if len != k {
                return Err(PyValueError::new_err(format!(
                    "'{name}' holds {len} rows and 'image_indexes' holds {k}"
                )));
            }
        }
    }
    let observations = (0..k)
        .map(|i| {
            Ok(RecordObservation {
                image_index: image_indexes[i],
                feature_index: feature_indexes.as_ref().map(|f| f[i]),
                keypoint_xy: keypoints
                    .as_ref()
                    .map(|kp| fixed::<2, f32>(kp[i].clone(), "keypoints_xy"))
                    .transpose()?,
                confidence: confidence.as_ref().map(|c| c[i]),
                reading: readings.as_ref().map(|r| r.rows[i]),
                patch_visibility_y_x_bits: visibility.as_ref().map(|b| b.row(i).to_vec()),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;

    let patch_bitmap = match get(d, "patch_bitmap")? {
        Some(b) => Some(
            b.extract::<PyReadonlyArray3<u8>>()?
                .as_array()
                .as_standard_layout()
                .into_owned(),
        ),
        None => None,
    };
    let patch_height_codes_y_x = match get(d, "patch_height_codes_y_x")? {
        Some(h) => Some(
            h.extract::<PyReadonlyArray2<i8>>()?
                .as_array()
                .as_standard_layout()
                .into_owned(),
        ),
        None => None,
    };
    let patch_surface_status = match get(d, "patch_surface_status")? {
        Some(s) => Some(
            sfmtool_sfmr_format::PatchSurfaceStatus::try_from(s.extract::<u8>()?)
                .map_err(|e| PyValueError::new_err(format!("'patch_surface_status': {e}")))?,
        ),
        None => None,
    };
    let constraint: Option<(u8, f64, u32)> =
        get(d, "constraint")?.map(|v| v.extract()).transpose()?;
    let halfvec = |key: &'static str| -> PyResult<Option<[f32; 3]>> {
        match get(d, key)? {
            Some(v) => Ok(Some(fixed(v.extract()?, key)?)),
            None => Ok(None),
        }
    };

    Ok(PointRecord {
        point,
        observations,
        patch_u_halfvec: halfvec("patch_u_halfvec")?,
        patch_v_halfvec: halfvec("patch_v_halfvec")?,
        patch_bitmap,
        patch_height_codes_y_x,
        patch_surface_status,
        normal_confidence: get(d, "normal_confidence")?
            .map(|v| v.extract())
            .transpose()?,
        constraint,
        reference_observation: get(d, "reference_observation")?
            .map(|v| v.extract())
            .transpose()?,
        // Only the viewer's display render marks a pick, and a reconstruction
        // Python holds never carries the marks.
        display_only_reference: false,
        // The options the readings were taken under; the value turns rows read
        // under other options than its own into rows with nothing measured.
        reading_options: readings.as_ref().map(|r| r.options),
    })
}

/// The dict form of a record: every column the base carries, and no key for a
/// column it does not.
fn record_to_dict<'py>(py: Python<'py>, r: &PointRecord) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let p = &r.point;
    d.set_item(
        "position",
        PyArray1::from_vec(py, vec![p.position.x, p.position.y, p.position.z]),
    )?;
    d.set_item("w", p.w)?;
    d.set_item("color", PyArray1::from_vec(py, p.color.to_vec()))?;
    d.set_item("rms_reprojection_error", p.rms_reprojection_error)?;
    d.set_item(
        "normal",
        PyArray1::from_vec(py, vec![p.normal.x, p.normal.y, p.normal.z]),
    )?;
    d.set_item(
        "image_indexes",
        PyArray1::from_vec(py, r.observations.iter().map(|o| o.image_index).collect()),
    )?;
    if r.observations
        .first()
        .is_some_and(|o| o.feature_index.is_some())
    {
        let v: Vec<u32> = r
            .observations
            .iter()
            .map(|o| o.feature_index.unwrap_or_default())
            .collect();
        d.set_item("feature_indexes", PyArray1::from_vec(py, v))?;
    }
    if r.observations
        .first()
        .is_some_and(|o| o.keypoint_xy.is_some())
    {
        let mut kp = Array2::<f32>::zeros((r.observations.len(), 2));
        for (i, o) in r.observations.iter().enumerate() {
            let [x, y] = o.keypoint_xy.unwrap_or_default();
            kp[[i, 0]] = x;
            kp[[i, 1]] = y;
        }
        d.set_item("keypoints_xy", kp.into_pyarray(py))?;
    }
    if r.observations
        .first()
        .is_some_and(|o| o.confidence.is_some())
    {
        let v: Vec<u8> = r
            .observations
            .iter()
            .map(|o| o.confidence.unwrap_or_default())
            .collect();
        d.set_item("observation_confidence", PyArray1::from_vec(py, v))?;
    }
    // Labelled with the options the record's readings stand under, so a
    // record handed back keeps them, and a value whose readings stand under
    // others takes its rows as not measured.
    if let Some(options) = r
        .reading_options
        .filter(|_| r.observations.iter().any(|o| o.reading.is_some()))
    {
        let rows = r
            .observations
            .iter()
            .map(|o| {
                o.reading
                    .unwrap_or(sfmtool_core::reconstruction::ObservationReading::NOT_MEASURED)
            })
            .collect();
        let readings = sfmtool_core::reconstruction::ObservationReadings { rows, options };
        d.set_item(
            "observation_readings",
            crate::readings::readings_to_py(py, &readings)?,
        )?;
    }
    if let Some(u) = r.patch_u_halfvec {
        d.set_item("patch_u_halfvec", PyArray1::from_vec(py, u.to_vec()))?;
    }
    if let Some(v) = r.patch_v_halfvec {
        d.set_item("patch_v_halfvec", PyArray1::from_vec(py, v.to_vec()))?;
    }
    if let Some(b) = &r.patch_bitmap {
        d.set_item("patch_bitmap", b.clone().into_pyarray(py))?;
    }
    if let Some(h) = &r.patch_height_codes_y_x {
        d.set_item("patch_height_codes_y_x", h.clone().into_pyarray(py))?;
    }
    if let Some(s) = r.patch_surface_status {
        d.set_item("patch_surface_status", s.code())?;
    }
    if let Some(width) = r
        .observations
        .first()
        .and_then(|o| o.patch_visibility_y_x_bits.as_ref())
        .map(Vec::len)
    {
        let mut bits = Array2::<u8>::zeros((r.observations.len(), width));
        for (i, o) in r.observations.iter().enumerate() {
            if let Some(row) = o
                .patch_visibility_y_x_bits
                .as_ref()
                .filter(|b| b.len() == width)
            {
                bits.row_mut(i)
                    .assign(&ndarray::ArrayView1::from(row.as_slice()));
            }
        }
        d.set_item("patch_visibility_y_x_bits", bits.into_pyarray(py))?;
    }
    if let Some(c) = r.normal_confidence {
        d.set_item("normal_confidence", c)?;
    }
    if let Some(c) = r.constraint {
        d.set_item("constraint", c)?;
    }
    if let Some(reference) = r.reference_observation {
        d.set_item("reference_observation", reference)?;
    }
    Ok(d)
}

/// What one edit did to point indexes.
///
/// It is what a caller holding a point index across an edit follows: a
/// selection, a stored id, a row of its own bookkeeping. Every edit that can
/// change an index answers in this one vocabulary, so a caller reads
/// :meth:`forward` and :meth:`inverse` without knowing which edit made the map.
///
/// :attr:`kind` says which case it is, and :attr:`payload` is that case's
/// content:
///
/// - ``"removed"``: the indexes that stopped resolving, as a list of ints.
///   Every other index is unchanged.
/// - ``"replaced"``: ``(before, after)`` pairs, as a list of tuples. Every
///   index not named is unchanged.
/// - ``"created"``: the indexes the created points took, as a list of ints.
///   Forward is the identity; the inverse has no answer for one of these.
/// - ``"rows"``: a whole-value edit's row map. It renumbers everything, so it
///   has no short payload and ``payload`` is ``None``; read it through
///   :meth:`forward` and :meth:`inverse`.
/// - ``"chain"``: the steps one edit took, as a list of ``PointMap``, applied
///   in order.
#[pyclass(name = "PointMap", module = "sfmtool.reconstruction", frozen)]
#[derive(Clone)]
pub struct PyPointMap {
    inner: PointMap,
}

impl PyPointMap {
    /// The wrapper an edit's report hands back.
    pub fn wrap(inner: PointMap) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPointMap {
    /// Which case this map is: ``"removed"``, ``"replaced"``, ``"created"``,
    /// ``"rows"`` or ``"chain"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            PointMap::Removed(_) => "removed",
            PointMap::Replaced(_) => "replaced",
            PointMap::Created(_) => "created",
            PointMap::Rows(_) => "rows",
            PointMap::Chain(_) => "chain",
        }
    }

    /// The case's content, as the class docstring describes it.
    #[getter]
    fn payload<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner {
            PointMap::Removed(indexes) | PointMap::Created(indexes) => {
                Ok(PyList::new(py, indexes)?.into_any())
            }
            PointMap::Replaced(pairs) => {
                Ok(PyList::new(py, pairs.iter().map(|&(from, to)| (from, to)))?.into_any())
            }
            PointMap::Rows(_) => Ok(py.None().into_bound(py)),
            PointMap::Chain(steps) => {
                let steps = steps
                    .iter()
                    .map(|step| Py::new(py, PyPointMap::wrap(step.clone())))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(PyList::new(py, steps)?.into_any())
            }
        }
    }

    /// Where `index` lands after this edit, or ``None`` when the point it
    /// named is gone.
    fn forward(&self, index: u32) -> Option<u32> {
        self.inner.forward(index)
    }

    /// Where `index` came from before this edit, or ``None`` when the edit
    /// created the point it names.
    fn inverse(&self, index: u32) -> Option<u32> {
        self.inner.inverse(index)
    }

    fn __repr__(&self) -> String {
        format!("PointMap({})", describe_map(&self.inner))
    }
}

/// One map as the text its `__repr__` shows, a chain's steps included.
fn describe_map(map: &PointMap) -> String {
    match map {
        PointMap::Removed(indexes) => format!("removed={indexes:?}"),
        PointMap::Replaced(pairs) => format!("replaced={pairs:?}"),
        PointMap::Created(indexes) => format!("created={indexes:?}"),
        PointMap::Rows(_) => "rows".to_string(),
        PointMap::Chain(steps) => {
            let steps: Vec<String> = steps.iter().map(describe_map).collect();
            format!("chain=[{}]", steps.join(", "))
        }
    }
}

/// A reconstruction that is a shared immutable base plus the point edits made
/// on it.
///
/// Build one from a :class:`SfmrReconstruction`, delete, replace and add
/// points, read a point back through the overlay, and materialise the plain
/// reconstruction with the map from these indexes to its rows. The base is
/// never written: every edit is a change to the overlay, and an index that
/// resolved before an edit resolves to the same point after it.
#[pyclass(name = "EditedReconstruction", module = "sfmtool.reconstruction")]
pub struct PyEditedReconstruction {
    // `pub(crate)` so the bench bindings, which commit a track into a version,
    // can read the value and hand back the next one without a second wrapper.
    pub(crate) inner: EditedReconstruction,
}

#[pymethods]
impl PyEditedReconstruction {
    /// Wrap `recon` as the base of a version with no edits.
    ///
    /// The base is copied out of the Python object, so later edits to that
    /// object do not reach this one.
    #[new]
    fn new(recon: &PySfmrReconstruction) -> Self {
        Self {
            inner: EditedReconstruction::new(Arc::new(recon.inner().clone())),
        }
    }

    /// The points this version holds: the base's, less the deletions, plus the
    /// additions.
    #[getter]
    fn point_count(&self) -> usize {
        self.inner.point_count()
    }

    /// The images, which are the base's.
    #[getter]
    fn image_count(&self) -> usize {
        self.inner.image_count()
    }

    /// The base's point count, where the addition indexes start.
    #[getter]
    fn base_point_count(&self) -> usize {
        self.inner.base_point_count()
    }

    /// One past the largest index handed out; no index below it is reused.
    #[getter]
    fn index_bound(&self) -> u32 {
        self.inner.index_bound()
    }

    /// How many indexes have been deleted or replaced.
    #[getter]
    fn deleted_count(&self) -> usize {
        self.inner.deleted_points.len()
    }

    /// The `feature_source` discriminator, the base's.
    #[getter]
    fn feature_source(&self) -> &str {
        self.inner.feature_source()
    }

    /// Which optional columns the base carries, and so which keys a record must
    /// have, as a dict of flags.
    #[getter]
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("feature_indexes", self.inner.has_feature_indexes())?;
        d.set_item("keypoints_xy", self.inner.has_keypoints())?;
        d.set_item(
            "observation_confidence",
            self.inner.has_observation_confidence(),
        )?;
        d.set_item(
            "observation_readings",
            self.inner.has_observation_readings(),
        )?;
        d.set_item("patch_frames", self.inner.has_patch_frames())?;
        d.set_item("patch_bitmaps", self.inner.has_patch_bitmaps())?;
        d.set_item("normal_confidence", self.inner.has_normal_confidence())?;
        d.set_item("point_constraints", self.inner.has_point_constraints())?;
        d.set_item(
            "reference_observations",
            self.inner.has_reference_observations(),
        )?;
        Ok(d)
    }

    /// Whether `index` named a point that has since been deleted or replaced.
    fn is_deleted(&self, index: u32) -> bool {
        self.inner.is_deleted(index)
    }

    /// Every live index, ascending.
    fn live_indexes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_vec(py, self.inner.live_indexes().collect())
    }

    /// The point at `index` as a record dict, or ``None`` when that index names
    /// no live point. Read through the overlay: nothing is materialised.
    ///
    /// Every array in the dict is this call's own copy.
    fn point<'py>(&self, py: Python<'py>, index: u32) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.point(index) {
            None => Ok(None),
            Some(view) => Ok(Some(record_to_dict(py, &view.to_record())?)),
        }
    }

    /// Delete the point at `index`.
    fn delete_point(&mut self, index: u32) -> PyResult<()> {
        self.inner.delete_point(index).map_err(value_err)
    }

    /// Delete every point in `indices`, or none of them. Every index is checked
    /// before any is deleted, so a refusal leaves the value as it was;
    /// duplicates count once, and an empty list changes nothing.
    fn delete_points(&mut self, indices: Vec<u32>) -> PyResult<()> {
        self.inner.delete_points(&indices).map_err(value_err)
    }

    /// Replace the point at `index` with `record`, and give back the index the
    /// replacement took. The base index it occupies is remembered, so a
    /// materialisation puts it back in its place. The record's observations
    /// are stored in image order, and its ``reference_observation`` is
    /// renumbered to follow the observation it names.
    ///
    /// Where the base holds a patch surface, the ``patch_height_codes_y_x`` and
    /// ``patch_visibility_y_x_bits`` a record states are stored as stated,
    /// checked against the format's rules, with the status
    /// ``patch_surface_status`` gives them: ``1`` (measured) or no key states a
    /// measured surface, except for a point whose patch frame gives it no
    /// patch surface, and ``0`` (unmeasured) one whose rows must be the
    /// default rows. A caller that changes the position, ``w`` or patch frame
    /// of a record it read from :meth:`point` deletes those three keys, so the
    /// patch's rows and status are carried into its frame by the rule every
    /// edit follows rather than stored with the old rows. Without
    /// ``patch_height_codes_y_x``, ``patch_surface_status=0`` makes the point
    /// unmeasured with the default rows, and ``patch_surface_status=1`` is
    /// accepted where the rule keeps or resamples the point's measured rows
    /// and raises ``ValueError`` where the rule would leave it unmeasured.
    fn replace_point(&mut self, index: u32, record: &Bound<'_, PyDict>) -> PyResult<u32> {
        let record = record_from_dict(record)?;
        self.inner.replace_point(index, record).map_err(value_err)
    }

    /// Add a point the base does not hold, and give back its index. The
    /// record's observations are stored in image order, as in
    /// ``replace_point``. A record that states no ``patch_height_codes_y_x`` gives
    /// an unmeasured patch, and one that states ``patch_surface_status=1``
    /// without it raises ``ValueError``.
    fn add_point(&mut self, record: &Bound<'_, PyDict>) -> PyResult<u32> {
        let record = record_from_dict(record)?;
        self.inner.add_point(record).map_err(value_err)
    }

    /// Re-estimate `image`'s pose against structure held out from it, and give
    /// back the answer as this version's successor.
    ///
    /// The estimate is ``geometry.resect_images`` on the one-element target set
    /// (see ``specs/gui/edits/resect-image.md``): the points the image observes are
    /// re-triangulated without it, its pose is fit to what is left, and the
    /// points it observes are re-triangulated again at the new pose. A **bulk**
    /// edit, so the value that comes back is a whole new base with an empty
    /// overlay, and this object is not changed.
    ///
    /// Unlike ``geometry.resect_images``, a refused estimate raises rather than
    /// coming back as a reconstruction with the stored pose in it: installed as
    /// this version's successor, that answer would be a version that moved the
    /// points and left the pose alone.
    ///
    /// Args:
    ///     image: The image's index in this version's image set.
    ///     cluster_patches_path: Optional cluster-patches ``.matches`` file.
    ///         Without it the 2D-3D pairs are the tracks' alone; with it the
    ///         file's clusters are used beside them, each as a track of its
    ///         own (see ``geometry.resect_images``).
    ///     min_obs: Held-out finite correspondences below which the estimate
    ///         takes the rotation-only path (default 8).
    ///     accept_gate: Accept the estimate at or above this inlier fraction
    ///         (default 0.30).
    ///     seed: RANSAC seed; the same inputs and seed give a bit-identical
    ///         answer (default 0).
    ///     max_cluster_residual_px: The clusters' self-consistency threshold in
    ///         pixels (default 1.5; see ``geometry.resect_images``).
    ///
    /// Returns:
    ///     ``(EditedReconstruction, report)``, the report being the one target's
    ///     dict of ``geometry.resect_images``. Raises ``ValueError`` with the
    ///     reason when the estimate is refused or the call cannot be attempted,
    ///     and ``OSError`` when the observations cannot be read.
    #[pyo3(signature = (image, *, cluster_patches_path=None, min_obs=8, accept_gate=0.30, seed=0, max_cluster_residual_px=DEFAULT_MAX_CLUSTER_RESIDUAL_PX))]
    #[allow(clippy::too_many_arguments)]
    fn resect_image_in_place(
        &self,
        py: Python<'_>,
        image: usize,
        cluster_patches_path: Option<std::path::PathBuf>,
        min_obs: usize,
        accept_gate: f64,
        seed: u64,
        max_cluster_residual_px: f64,
    ) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
        let clusters = crate::geometry::resect_images::read_cluster_patches(
            py,
            cluster_patches_path.as_deref(),
        )?;
        let options = ResectImageOptions {
            resect: ResectOptions {
                min_obs,
                accept_gate,
                seed,
            },
            max_cluster_residual_px,
        };
        let value = materialised(&self.inner);
        let (next, report) = py
            .detach(|| {
                resect_image_in_place(
                    &value,
                    image,
                    crate::geometry::resect_images::source(clusters.as_ref()),
                    &options,
                )
            })
            .map_err(|e| match e {
                ResectInPlaceError::Resect(e) => crate::geometry::resect_images::err_to_py(e),
                ResectInPlaceError::Refused(reason) => value_err(reason),
            })?;
        let d = crate::geometry::resect_images::report_to_py(py, &report)?;
        Ok((
            PyEditedReconstruction {
                inner: EditedReconstruction::new(Arc::new(next)),
            },
            d.unbind(),
        ))
    }

    /// Put image `image` at `world_from_camera`, and give back the answer as
    /// this version's successor.
    ///
    /// The pose is world-from-camera in **this reconstruction's own frame**:
    /// ``quaternion_wxyz`` carries camera axes onto world axes and
    /// ``translation`` is the camera centre. The tracks that image observes are
    /// then settled on their own evidence (see
    /// ``specs/core/reconstruction/move-camera.md``): a finite point two or more
    /// pixels see is re-triangulated at the new pose, with its patch frame
    /// rescaled and its stored error rewritten; a bearing only this image sees
    /// rotates with the camera; everything else keeps its position, a track that
    /// will not re-triangulate included. A **bulk** edit, so the value that
    /// comes back is a whole new base with an empty overlay, and this object is
    /// not changed.
    ///
    /// Returns:
    ///     ``(EditedReconstruction, report)``. The report carries ``image``,
    ///     ``rotation_deg``, ``translation``, ``translation_scene``,
    ///     ``observed``, ``retriangulated``, ``kept``, ``rotated_bearings``,
    ///     ``residual_before_px`` and ``residual_after_px`` -- the last two the
    ///     median and 90th percentile of this image's own reprojection
    ///     residuals, or ``None`` where the value carries no inline keypoints.
    ///     Raises ``ValueError`` with the reason when the move is refused.
    #[pyo3(signature = (image, quaternion_wxyz, translation))]
    fn move_camera(
        &self,
        py: Python<'_>,
        image: usize,
        quaternion_wxyz: [f64; 4],
        translation: [f64; 3],
    ) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
        let pose = Se3Transform::new(
            RotQuaternion::from_wxyz_array(quaternion_wxyz),
            Vector3::from_row_slice(&translation),
            1.0,
        );
        let value = materialised(&self.inner);
        let (next, report) = py
            .detach(|| core_move_camera(&value, image, &pose))
            .map_err(value_err)?;

        let d = PyDict::new(py);
        d.set_item("image", report.image)?;
        d.set_item("rotation_deg", report.rotation_deg)?;
        d.set_item("translation", report.translation)?;
        d.set_item("translation_scene", report.translation_scene)?;
        d.set_item("observed", report.observed)?;
        d.set_item("retriangulated", report.retriangulated)?;
        d.set_item("kept", report.kept)?;
        d.set_item("rotated_bearings", report.rotated_bearings)?;
        d.set_item(
            "residual_before_px",
            report
                .residual_before_px
                .map(|r| PyArray1::from_vec(py, r.to_vec())),
        )?;
        d.set_item(
            "residual_after_px",
            report
                .residual_after_px
                .map(|r| PyArray1::from_vec(py, r.to_vec())),
        )?;
        Ok((
            PyEditedReconstruction {
                inner: EditedReconstruction::new(Arc::new(next)),
            },
            d.unbind(),
        ))
    }

    /// Retire every observation of this version that a finer tracked one
    /// covers, and give back the value that is left.
    ///
    /// Per observation the rule reads two lengths off one projection of the
    /// point's patch frame into the observing camera (see
    /// ``specs/core/reconstruction/prune-covered-observations.md``). The
    /// **radius** is the mean of the projected frame's two column norms, and
    /// the **footprint** containment is asked within is ``footprint_fraction``
    /// of it. An observation is retired where another observation in the same
    /// image, on another point, sits inside that footprint with a radius at
    /// least ``ratio`` times smaller; the coarse side goes, never the fine one.
    /// A point the value ranges or holds is never retired and still covers, and
    /// a point left under ``min_observations`` is dropped with its survivors.
    ///
    /// Nothing is re-solved: no point, camera or lens moves, and a surviving
    /// point keeps its position, frame, bitmap, colour and constraint. A
    /// **bulk** edit, so the value that comes back is a whole new base with an
    /// empty overlay, and this object is not changed. A prune that retires
    /// nothing gives this version back as it stands, with ``changed`` false.
    ///
    /// Args:
    ///     footprint_fraction: The fraction of an observation's projected
    ///         radius its footprint is (default 1.0, the whole projected
    ///         patch, so a finer feature anywhere inside a coarse patch
    ///         retires it). A keypoint's own support is stated at a
    ///         half-extent of 2.5 feature sizes, which is ``2.5 / 7.5 =
    ///         0.333`` of the radius on a file embedded at the default patch
    ///         size of 15 and ``2.5 / 5.5 = 0.4545`` on one embedded at 11.
    ///     ratio: How many times finer the covering observation has to be
    ///         (default 2.0, one octave).
    ///     min_fine_radius_px: A covering observation whose projected radius is
    ///         below this says nothing (default 1.0): a feature that projects
    ///         to a fraction of a pixel is a collapsed measurement.
    ///     min_observations: Surviving observations a point needs to be kept
    ///         (default 2, and at least 1).
    ///
    /// Returns:
    ///     ``(EditedReconstruction, report)``. The report carries ``changed``,
    ///     ``map`` (a ``PointMap``), ``points_before``, ``points_after``,
    ///     ``observations_before``, ``observations_after``,
    ///     ``degenerate_rows``, ``protected_rows``, ``protected_rows_spared``,
    ///     ``census`` (the rule's own counts) and ``bands``, a list of
    ///     ``{"band", "lower_px", "upper_px", "rows", "rows_retired",
    ///     "points_dropped"}`` coarsest first. Raises ``ValueError`` with the
    ///     reason when the prune is refused.
    // This is a Python docstring (rendered by `help()`), not Rust prose: its
    // indented `Args:` / `Returns:` continuation paragraphs read as Markdown
    // indented code blocks, which rustdoc then tries to parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        *,
        footprint_fraction=1.0,
        ratio=2.0,
        min_fine_radius_px=1.0,
        min_observations=2,
    ))]
    fn prune_covered_observations(
        &self,
        py: Python<'_>,
        footprint_fraction: f64,
        ratio: f64,
        min_fine_radius_px: f64,
        min_observations: usize,
    ) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
        let options = PruneCoveredOptions {
            footprint_fraction,
            ratio,
            min_fine_radius_px,
            min_observations,
        };
        let (next, map, report) = py
            .detach(|| core_prune_covered(&self.inner, &options, &Progress::none()))
            .map_err(value_err)?;

        let census = PyDict::new(py);
        census.set_item("rows", report.census.rows)?;
        census.set_item("pairs_contained", report.census.pairs_contained)?;
        census.set_item("pairs_finer", report.census.pairs_finer)?;
        census.set_item("rows_flagged", report.census.rows_flagged)?;
        census.set_item("rows_spared", report.census.rows_spared)?;
        census.set_item("rows_removed", report.census.rows_removed)?;
        census.set_item(
            "owners_dropped_all_covered",
            report.census.owners_dropped_all_covered,
        )?;
        census.set_item(
            "owners_dropped_by_sweep",
            report.census.owners_dropped_by_sweep,
        )?;
        census.set_item("owners_kept", report.census.owners_kept)?;

        let bands = PyList::empty(py);
        for band in &report.bands {
            let b = PyDict::new(py);
            b.set_item("band", band.band)?;
            b.set_item("lower_px", band.lower_px)?;
            b.set_item("upper_px", band.upper_px)?;
            b.set_item("rows", band.rows)?;
            b.set_item("rows_retired", band.rows_retired)?;
            b.set_item("points_dropped", band.points_dropped)?;
            bands.append(b)?;
        }

        let d = PyDict::new(py);
        d.set_item("changed", report.changed)?;
        d.set_item("map", PyPointMap::wrap(map))?;
        d.set_item("points_before", report.points_before)?;
        d.set_item("points_after", report.points_after)?;
        d.set_item("observations_before", report.observations_before)?;
        d.set_item("observations_after", report.observations_after)?;
        d.set_item("degenerate_rows", report.degenerate_rows)?;
        d.set_item("protected_rows", report.protected_rows)?;
        d.set_item("protected_rows_spared", report.protected_rows_spared)?;
        d.set_item("census", census)?;
        d.set_item("bands", bands)?;
        Ok((PyEditedReconstruction { inner: next }, d.unbind()))
    }

    /// Bundle-adjust this version, and give back the answer as its successor.
    ///
    /// Every posed image's pose, every point's position and, where a camera's
    /// release says so, that camera's focal, its k1 or radial spline, and its
    /// principal point are refined together against every observation that carries a pixel (see
    /// ``specs/core/reconstruction/bundle-adjust.md``). The posed images may be
    /// taken through any number of cameras, each solved through its own lens.
    /// A free point goes in as the position or direction it is and, unless
    /// ``free_points_cross`` is ``False``, comes back as whichever the
    /// point-or-bearing test reads at the end of the solve; a held point comes
    /// back exactly as it went in, and a point the solve leaves unsupported is
    /// deleted from the value that comes back. A **bulk** edit, so that value is
    /// a whole new base with an empty overlay, and this object is not changed.
    ///
    /// Args:
    ///     opt_f: Release the focal length of every camera the posed images
    ///         use (default ``False``). Raises, naming the camera, when one of
    ///         them has a model whose focal the adjustment cannot solve.
    ///     opt_distortion: Release the lens distortion of every camera the
    ///         posed images use: ``k1`` on ``SIMPLE_RADIAL_FISHEYE``, the
    ///         spline on ``SFMTOOL_FISHEYE`` and ``SFMTOOL_PINHOLE`` (default
    ///         ``False``). Needs ``opt_f``: neither ``k1`` nor the spline can
    ///         change the scale at the centre, which is the focal's job. Raises,
    ///         naming the camera, when ``opt_f`` is off or a camera's model has
    ///         no such distortion; pass ``releases`` to release some cameras
    ///         and hold the others.
    ///     opt_pp: Release the principal point of every camera the posed
    ///         images use (default ``False``). Accepted on every camera model,
    ///         with or without ``opt_f``; a step that would put a principal
    ///         point off its image is rejected.
    ///     opt_image_f: Release each posed image's focal scale, on every camera
    ///         the posed images use (default ``False``), on the models
    ///         ``opt_f`` accepts. The camera's focal is held in the solve and
    ///         takes its images' mean after every round, so it moves too; with
    ///         ``opt_f`` it is the same release. Counts as the focal that
    ///         ``opt_distortion`` needs.
    ///     opt_image_pp: Release each posed image's principal-point offset, on
    ///         every camera the posed images use (default ``False``), on every
    ///         model. The camera's principal point takes its images' mean
    ///         after every round.
    ///     opt_image_radial_bspline: Release each posed image's radial
    ///         correction, on every camera the posed images use (default
    ///         ``False``). Accepted on ``SFMTOOL_PINHOLE`` with a positive,
    ///         finite ``bspline_rho_max``. The mean of the camera's images'
    ///         corrections is held and moved into its spline after every round.
    ///     opt_image_rolling_shutter: Release each posed image's
    ///         rolling-shutter rates, on every camera the posed images use
    ///         (default ``False``), on ``SFMTOOL_PINHOLE``. The mean of the
    ///         camera's images' rates is held. The rates are solved on the
    ///         camera's stored ``rolling_shutter_scanlines``, or, where it has
    ///         none, once on rows and once on columns, keeping the solve with
    ///         the lower cost; ``releases`` chooses per camera.
    ///     image_prior: The widths of the prior that holds each image's
    ///         adjustment toward its camera's mean: a dict of ``loose`` and
    ///         ``floor`` (each a dict of ``focal``, ``principal_point``,
    ///         ``radial_bspline`` and ``rolling_shutter``, defaults 0.1, 0.1,
    ///         0.01 and 0.01 loose and 0.001, 0.001, 1e-4 and 1e-4 floor; the
    ///         focal's of the log focal scale ``log(1 + s)``, read as a
    ///         fraction, the principal point's in units of the image's short
    ///         side, the radial correction's in units of the normalized radius
    ///         and the rates' in radians per short side of readout) and
    ///         ``fixed`` (such a dict, or ``None``, the default, to derive each
    ///         camera's widths from the solve). The focal scale is held and
    ///         re-centred as its log, so the camera's focal takes the geometric
    ///         mean of its images'.
    ///     releases: One entry per camera of the image set, in camera index order,
    ///         each a dict ``{"focal": bool, "distortion": bool,
    ///         "principal_point": bool, "image_focal": bool,
    ///         "image_principal_point": bool, "image_radial_bspline": bool,
    ///         "image_rolling_shutter": bool, "rolling_shutter_scanlines":
    ///         str}`` (a missing flag is ``False``).
    ///         ``rolling_shutter_scanlines`` is ``"ROWS"``, ``"COLUMNS"`` or
    ///         ``"UNKNOWN"`` (solve with each, keep the lower cost); missing
    ///         or ``None`` it is the camera's stored setting, or ``"UNKNOWN"``
    ///         where it has none. Overrides ``opt_f``, ``opt_distortion``,
    ///         ``opt_pp``, ``opt_image_f``, ``opt_image_pp``,
    ///         ``opt_image_radial_bspline`` and ``opt_image_rolling_shutter``.
    ///         A camera with neither is held; an entry for a camera no posed
    ///         image uses is ignored. Every refusal ``opt_f`` and
    ///         ``opt_distortion`` raise applies to each entry and names the
    ///         camera; a list whose length is not the camera count raises.
    ///     schedule: ``None`` (the default) runs the adjustment in passes
    ///         (``geometry.bundle_adjust_in_passes``). ``[(trim_px,
    ///         loss_scale), ...]`` runs the staged kernel over those rounds
    ///         instead, as every adjustment did before the passes; the
    ///         kernel's default is ``[(50, 5), (12, 2), (4, 1)]``.
    ///     passes: The passes' settings, a dict whose keys are
    ///         ``geometry.bundle_adjust_in_passes``' keyword arguments
    ///         ``loss_scale_sigmas``, ``guard_sigmas``, ``noise``,
    ///         ``classes``, ``resection``, ``mismatch``, ``tracks``,
    ///         ``max_passes``, ``settled_fraction``, ``settled_sigma_fall`` and
    ///         ``consensus_start``, a missing key at its default. Raises
    ///         ``ValueError`` beside a ``schedule``.
    ///     max_iters: LM iteration budget of each solve, or of each round of
    ///         a schedule (default 60).
    ///     min_track: Under a ``schedule``, the trim survivors a point needs
    ///         to stay in a round's solve (default 2); a point that falls
    ///         below it is deleted. Raises ``ValueError`` without one: the
    ///         passes' track test takes ``passes={"tracks": {"min_track":
    ///         n}}``.
    ///     min_obs: Below this many observations to solve over a solve exits
    ///         degenerate, which this call raises on rather than handing back
    ///         an unsolved value (default 12).
    ///     free_points_cross: Solve every free point in inverse depth and store
    ///         it as a position or a direction by the storage decision at the
    ///         end of the solve (default ``True``). ``False`` keeps each point
    ///         in the representation it has.
    ///     bspline_trend: The support weight ``κ`` of the trend
    ///         regularization of a released spline (default ``0.01``, the
    ///         kernel's default setting), as ``geometry.bundle_adjust`` takes
    ///         it: a weakly supported coefficient is placed on a global trend
    ///         the supported coefficients decide, and an ``SFMTOOL_FISHEYE``
    ///         map is kept reaching its farthest observation. ``None`` turns
    ///         it off.
    ///
    /// Returns:
    ///     ``(EditedReconstruction, report)``. The report carries ``images``,
    ///     ``points``, ``observations``, ``points_deleted``,
    ///     ``median_residual_before``, ``median_residual_after`` and
    ///     ``cameras``, a list with one dict per camera in the solve, in
    ///     camera index order: ``camera`` (its index), ``images`` (the
    ///     posed images taken through it), ``focal_before``, ``focal_after``,
    ///     ``focal_released``, ``distortion_released``,
    ///     ``principal_point_released``, ``principal_point_before`` and
    ///     ``principal_point_after`` (each ``(cx, cy)`` in pixels; the after
    ///     is the before unless the principal point was released) and
    ///     ``outermost_observed``, the camera's outermost
    ///     observation under the solved camera (a dict of ``radius_px``,
    ///     ``theta_deg``, ``image`` and ``xy``, or ``None``),
    ///     ``image_focal_released``, ``image_principal_point_released``,
    ///     ``image_radial_bspline_released``, ``image_rolling_shutter_released``,
    ///     ``rolling_shutter_scanlines`` (``"ROWS"`` or ``"COLUMNS"``, the
    ///     setting the rates were solved on and the camera now stores, or
    ///     ``None`` where they were not released), ``scanlines_race`` (where
    ///     the scanlines were unknown, a dict of ``rows_cost`` and
    ///     ``columns_cost``, in units of ``sigma_px`` squared, ``observations``,
    ///     ``sigma_px``, ``stopped_early`` and ``stop``: ``None`` where both
    ///     solves ran to the end and the costs are their final ones, and where
    ///     the trailing solve was stopped early, with the costs then the two at
    ///     the stop, a dict of ``stopped`` (``"ROWS"`` or ``"COLUMNS"``),
    ///     ``round`` and ``iteration`` (each counted from 1), ``gap`` (the
    ///     trailing cost less the leading one there) and ``winner_cost`` (the
    ///     winner's cost at the end of its schedule, in units of the noise level
    ///     of its own final round squared); otherwise ``None``) and
    ///     ``image_adjustments``: ``None`` where the camera released nothing
    ///     per image, and otherwise a dict of ``images``, ``focal_mean`` and
    ///     ``focal_std`` (of the log focal scale ``log(1 + s)``, the units of
    ///     the prior's focal width, read as fractions), ``principal_point_mean`` and
    ///     ``principal_point_std`` (``(x, y)`` in pixels),
    ///     ``radial_bspline_mean`` and ``radial_bspline_std`` (``(e_0, e_1)``),
    ///     ``rolling_shutter_mean`` and ``rolling_shutter_std``
    ///     (``(wx, wy, wz)``), ``prior`` and ``spread`` (dicts of ``focal``,
    ///     ``principal_point``, ``radial_bspline`` and ``rolling_shutter``,
    ///     ``NaN`` for a parameter not released per image or not derived),
    ///     ``prior_derived``, and ``near_prior``, a list of dicts of
    ///     ``image``, ``parameter`` (``"focal"``, ``"principal_point"``,
    ///     ``"radial_bspline"`` or ``"rolling_shutter"``) and ``widths``, the
    ///     images whose adjustment ended more than two prior widths from the
    ///     camera's mean. ``focal_released`` and
    ///     ``principal_point_released`` are true where the per-image release
    ///     of the kind was. It also carries
    ///     ``free_point_decision``, the last solve's storage decision as
    ///     ``geometry.bundle_adjust`` reports it (``sigma_px``,
    ///     ``observation_count``, ``outlier_count``, ``decided``,
    ///     ``converged``, ``to_finite``, ``to_direction``, ``unscored``),
    ///     its ``to_finite`` and ``to_direction`` under the passes the points
    ///     the returned value holds in the other representation from this
    ///     one's, over the whole adjustment, and under a ``schedule`` the
    ///     kernel's last solve's, or
    ///     ``None`` with ``free_points_cross=False``, and ``rounds``, one dict
    ///     per round of the solve whose result is returned, as
    ///     ``geometry.bundle_adjust`` reports it (``end``,
    ///     ``kept_observations``, ``sigma_px``, ``start_cost``, ``cost``): the
    ///     last scanlines race's winner where a race ran, else the last
    ///     pass's solve, else the ``schedule``'s,
    ///     and ``passes``: ``None`` under a ``schedule``, and otherwise a dict
    ///     of ``sigma_px`` (the noise level at the value returned, or
    ///     ``None``), ``end`` (``"settled"`` or ``"pass_limit"``),
    ///     ``consensus_start`` (as ``geometry.bundle_adjust_in_passes`` reports
    ///     it, its ``set_aside`` as track rows, or ``None``), ``passes``
    ///     (one dict per pass, as ``geometry.bundle_adjust_in_passes``
    ///     reports it, its images and observations in this value's indexes),
    ///     ``inclusion`` (the ``geometry.Inclusion`` the passes ended with,
    ///     over the solve's own arrays), ``images`` and ``observations``
    ///     (``int64``: the image index and track row of each of its image and
    ///     observation entries), ``set_aside`` (the track rows of the
    ///     observations still set aside, which stay in their tracks),
    ///     ``points_set_aside`` (the points still set aside, which the
    ///     returned value does not hold), ``stuck`` and ``unconstrained``
    ///     (image indexes). Indexes are this value's: a point follows the
    ///     deletions through ``RowMap``.
    ///     Raises ``ValueError`` with the reason when the adjustment is
    ///     refused.
    ///
    /// The adjustment refines the spline coefficients a camera has; it does
    /// not change their count or the spline's domain. That is a refit of the
    /// camera, ``switch_camera_model`` to its own spline model with
    /// ``coeff_count`` and ``spline_domain_deg``.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, opt_f=false, opt_distortion=false, opt_pp=false, opt_image_f=false, opt_image_pp=false, opt_image_radial_bspline=false, opt_image_rolling_shutter=false, image_prior=None, releases=None, schedule=None, passes=None, max_iters=60, min_track=None, min_obs=12, free_points_cross=true, bspline_trend=Some(sfmtool_core::geometry::SplineTrendOptions::default().support_weight)))]
    fn bundle_adjust(
        &self,
        py: Python<'_>,
        opt_f: bool,
        opt_distortion: bool,
        opt_pp: bool,
        opt_image_f: bool,
        opt_image_pp: bool,
        opt_image_radial_bspline: bool,
        opt_image_rolling_shutter: bool,
        image_prior: Option<Bound<'_, PyDict>>,
        releases: Option<Vec<Bound<'_, PyDict>>>,
        schedule: Option<Vec<(f64, f64)>>,
        passes: Option<Bound<'_, PyDict>>,
        max_iters: usize,
        min_track: Option<usize>,
        min_obs: usize,
        free_points_cross: bool,
        bspline_trend: Option<f64>,
    ) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
        let value = materialised(&self.inner);
        let (releases, rolling_shutter_scanlines) = match releases {
            Some(entries) => entries
                .iter()
                .enumerate()
                .map(|(i, entry)| camera_release_from_py(i, entry))
                .collect::<PyResult<Vec<_>>>()?
                .into_iter()
                .unzip(),
            None => (
                vec![
                    CameraRelease {
                        focal: opt_f,
                        distortion: opt_distortion,
                        principal_point: opt_pp,
                        image_focal: opt_image_f,
                        image_principal_point: opt_image_pp,
                        image_radial_bspline: opt_image_radial_bspline,
                        image_rolling_shutter: opt_image_rolling_shutter,
                    };
                    value.image_set.cameras.len()
                ],
                Vec::new(),
            ),
        };
        if schedule.is_some() && passes.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "passes are the settings of the adjustment in passes, which a schedule \
                 replaces; give one or the other",
            ));
        }
        if schedule.is_none() && min_track.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_track is the schedule's; the passes' track test takes \
                 passes={'tracks': {'min_track': n}}",
            ));
        }
        let options = BundleAdjustOptions {
            releases,
            rolling_shutter_scanlines,
            schedule: schedule.map(|rounds| {
                rounds
                    .into_iter()
                    .map(|(trim_px, loss_scale)| BaSchedule {
                        trim_px,
                        loss_scale,
                    })
                    .collect()
            }),
            passes: crate::geometry::bundle_adjust_in_passes::passes_options_from_py(
                passes.as_ref(),
                max_iters,
                min_obs,
            )?,
            max_iters,
            min_track: min_track.unwrap_or(BundleAdjustOptions::default().min_track),
            min_obs,
            free_points: FreePointPolicy {
                cross: free_points_cross,
            },
            image_prior: crate::geometry::bundle_adjust::image_prior_from_py(image_prior.as_ref())?,
            scanlines_early_stop: Default::default(),
            bspline_trend: bspline_trend.map(|support_weight| {
                sfmtool_core::geometry::SplineTrendOptions {
                    support_weight,
                    ..Default::default()
                }
            }),
        };
        let (next, report) = py
            .detach(|| core_bundle_adjust(&value, &options, &Progress::none()))
            .map_err(value_err)?;

        let d = PyDict::new(py);
        d.set_item("images", report.images)?;
        d.set_item("points", report.points)?;
        d.set_item("observations", report.observations)?;
        d.set_item("points_deleted", report.points_deleted)?;
        d.set_item("median_residual_before", report.median_residual_before)?;
        d.set_item("median_residual_after", report.median_residual_after)?;
        let cameras = PyList::empty(py);
        for camera in &report.cameras {
            let c = PyDict::new(py);
            c.set_item("camera", camera.camera)?;
            c.set_item("images", camera.images)?;
            c.set_item("focal_before", camera.focal_before)?;
            c.set_item("focal_after", camera.focal_after)?;
            c.set_item("focal_released", camera.focal_released)?;
            c.set_item("distortion_released", camera.distortion_released)?;
            c.set_item("principal_point_released", camera.principal_point_released)?;
            c.set_item("principal_point_before", camera.principal_point_before)?;
            c.set_item("principal_point_after", camera.principal_point_after)?;
            c.set_item(
                "outermost_observed",
                super::switch_camera_model::reach_to_py(py, camera.outermost_observed.as_ref())?,
            )?;
            c.set_item("image_focal_released", camera.image_focal_released)?;
            c.set_item(
                "image_principal_point_released",
                camera.image_principal_point_released,
            )?;
            c.set_item(
                "image_radial_bspline_released",
                camera.image_radial_bspline_released,
            )?;
            c.set_item(
                "image_rolling_shutter_released",
                camera.image_rolling_shutter_released,
            )?;
            c.set_item(
                "rolling_shutter_scanlines",
                camera.rolling_shutter_scanlines.map(|s| s.as_str()),
            )?;
            c.set_item(
                "scanlines_race",
                scanlines_race_to_py(py, camera.scanlines_race.as_ref())?,
            )?;
            c.set_item(
                "image_adjustments",
                image_adjustment_spread_to_py(py, camera.image_adjustments.as_ref())?,
            )?;
            cameras.append(c)?;
        }
        d.set_item("cameras", cameras)?;
        d.set_item(
            "free_point_decision",
            crate::geometry::bundle_adjust::free_point_decision_to_py(
                py,
                report.free_point_decision.as_ref(),
            )?,
        )?;
        d.set_item(
            "rounds",
            crate::geometry::bundle_adjust::rounds_to_py(py, &report.rounds)?,
        )?;
        d.set_item("passes", passes_report_to_py(py, report.passes.as_ref())?)?;
        Ok((
            PyEditedReconstruction {
                inner: EditedReconstruction::new(Arc::new(next)),
            },
            d.unbind(),
        ))
    }

    /// The plain reconstruction this version is, with every point in its place,
    /// and the row map both ways.
    ///
    /// Returns ``(reconstruction, forward, inverse)``. ``forward`` is indexed by
    /// this version's indexes over ``0..index_bound`` and holds the new row, or
    /// ``-1`` where the index names no live point; ``inverse`` is indexed by the
    /// new rows and holds the index each came from. Both are ``int64`` copies.
    fn materialize<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        PySfmrReconstruction,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    ) {
        let (recon, map) = self.inner.materialize();
        let point_count = recon.point_count() as u32;
        let forward = row_map_forward(&map, self.inner.index_bound());
        let inverse: Vec<i64> = map
            .inverse_dense(point_count)
            .into_iter()
            .map(|v| v as i64)
            .collect();
        (
            PySfmrReconstruction::new(recon),
            PyArray1::from_vec(py, forward),
            PyArray1::from_vec(py, inverse),
        )
    }

    /// The base's ``content_xxh128``, computed from the value rather than from
    /// a file, and kept after the first call.
    ///
    /// It equals the hash a save of the base writes, as long as nothing stamps
    /// new metadata onto the value in between.
    fn base_content_hash(&self) -> PyResult<String> {
        Ok(self
            .inner
            .base_content_hash()
            .map_err(value_err)?
            .content_xxh128
            .clone())
    }

    /// The content hash of a point edit that would create `records` on this
    /// base: a function of the base, the images and pixels the observations
    /// name, and the points they triangulate to.
    fn point_edit_hash(&self, records: Vec<Bound<'_, PyDict>>) -> PyResult<String> {
        let records = records
            .iter()
            .map(record_from_dict)
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.point_edit_hash(&records).map_err(value_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "EditedReconstruction(points={}, base_points={}, deleted={}, added={})",
            self.inner.point_count(),
            self.inner.base_point_count(),
            self.inner.deleted_points.len(),
            self.inner.replaces.len()
        )
    }
}

/// The forward row map as an `int64` array over `0..index_bound`, `-1` where
/// the index names no live point.
fn row_map_forward(map: &RowMap, index_bound: u32) -> Vec<i64> {
    map.forward_dense(index_bound)
        .into_iter()
        .map(|v| v.map_or(-1, |n| n as i64))
        .collect()
}

/// What the passes did, as the dict the report carries, or ``None`` under a
/// schedule.
fn passes_report_to_py<'py>(
    py: Python<'py>,
    passes: Option<&sfmtool_core::BundleAdjustPasses>,
) -> PyResult<Bound<'py, PyAny>> {
    use crate::geometry::bundle_adjust_in_passes::{
        consensus_start_to_py, pass_to_py, passes_end_name,
    };
    use crate::geometry::bundle_adjust_inclusion::{indexes_to_py, PyInclusion};
    let Some(passes) = passes else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("sigma_px", passes.sigma_px)?;
    d.set_item("end", passes_end_name(passes.end))?;
    d.set_item(
        "consensus_start",
        passes
            .consensus_start
            .as_ref()
            .map(|c| consensus_start_to_py(py, c))
            .transpose()?,
    )?;
    let list = PyList::empty(py);
    for pass in &passes.passes {
        list.append(pass_to_py(py, pass)?)?;
    }
    d.set_item("passes", list)?;
    d.set_item(
        "inclusion",
        PyInclusion {
            inner: passes.inclusion.clone(),
        },
    )?;
    d.set_item("images", indexes_to_py(py, &passes.images))?;
    d.set_item("observations", indexes_to_py(py, &passes.observations))?;
    d.set_item("set_aside", indexes_to_py(py, &passes.set_aside))?;
    d.set_item(
        "points_set_aside",
        indexes_to_py(py, &passes.points_set_aside),
    )?;
    d.set_item("stuck", indexes_to_py(py, &passes.stuck))?;
    d.set_item("unconstrained", indexes_to_py(py, &passes.unconstrained))?;
    Ok(d.into_any())
}

/// What a per-image release did to one camera's images, as the dict the report
/// carries, or ``None`` where the camera released nothing per image.
fn image_adjustment_spread_to_py<'py>(
    py: Python<'py>,
    spread: Option<&sfmtool_core::reconstruction::bundle_adjust::ImageAdjustmentSpread>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(spread) = spread else {
        return Ok(py.None().into_bound(py));
    };
    let widths = crate::geometry::bundle_adjust::widths_to_py;
    let d = PyDict::new(py);
    d.set_item("images", spread.images)?;
    d.set_item("focal_mean", spread.focal_mean)?;
    d.set_item("focal_std", spread.focal_std)?;
    d.set_item("principal_point_mean", spread.principal_point_mean)?;
    d.set_item("principal_point_std", spread.principal_point_std)?;
    d.set_item("radial_bspline_mean", spread.radial_bspline_mean)?;
    d.set_item("radial_bspline_std", spread.radial_bspline_std)?;
    d.set_item("rolling_shutter_mean", spread.rolling_shutter_mean)?;
    d.set_item("rolling_shutter_std", spread.rolling_shutter_std)?;
    d.set_item("prior", widths(py, &spread.prior)?)?;
    d.set_item("prior_derived", spread.prior_derived)?;
    d.set_item("spread", widths(py, &spread.spread)?)?;
    let near = PyList::empty(py);
    for n in &spread.near_prior {
        let e = PyDict::new(py);
        e.set_item("image", n.image)?;
        e.set_item("parameter", n.parameter.name())?;
        e.set_item("widths", n.widths)?;
        near.append(e)?;
    }
    d.set_item("near_prior", near)?;
    Ok(d.into_any())
}

/// The comparison that chose a camera's scanlines, as the dict the report
/// carries, or ``None`` where the scanlines were given or stored.
fn scanlines_race_to_py<'py>(
    py: Python<'py>,
    race: Option<&ScanlinesRace>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(race) = race else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("rows_cost", race.rows_cost)?;
    d.set_item("columns_cost", race.columns_cost)?;
    d.set_item("observations", race.observations)?;
    d.set_item("sigma_px", race.sigma_px)?;
    d.set_item("stopped_early", race.stopped_early)?;
    match race.stop {
        Some(stop) => {
            let s = PyDict::new(py);
            s.set_item("stopped", stop.stopped.as_str())?;
            s.set_item("round", stop.round)?;
            s.set_item("iteration", stop.iteration)?;
            s.set_item("gap", stop.gap)?;
            s.set_item("winner_cost", stop.winner_cost)?;
            d.set_item("stop", s)?;
        }
        None => d.set_item("stop", py.None())?,
    }
    Ok(d.into_any())
}

/// One entry of ``bundle_adjust``'s ``releases``: a dict of ``focal``,
/// ``distortion``, ``principal_point``, ``image_focal``,
/// ``image_principal_point``, ``image_radial_bspline`` and
/// ``image_rolling_shutter``, each a bool and ``False`` where missing, and
/// ``rolling_shutter_scanlines``, ``"ROWS"``, ``"COLUMNS"`` or ``"UNKNOWN"``,
/// the camera's default where missing or ``None``. Any other key raises, so a
/// misspelt release is not silently a held camera.
fn camera_release_from_py(
    index: usize,
    entry: &Bound<'_, PyDict>,
) -> PyResult<(CameraRelease, Option<RollingShutterScanlinesChoice>)> {
    let mut release = CameraRelease::HELD;
    let mut scanlines = None;
    for (key, value) in entry.iter() {
        let key: String = key.extract().map_err(|_| {
            PyValueError::new_err(format!("releases[{index}]: keys must be strings"))
        })?;
        if key == "rolling_shutter_scanlines" {
            if !value.is_none() {
                let name: String = value.extract().map_err(|_| {
                    PyValueError::new_err(format!(
                        "releases[{index}]['rolling_shutter_scanlines'] must be \"ROWS\", \
                         \"COLUMNS\", \"UNKNOWN\" or None"
                    ))
                })?;
                scanlines = Some(
                    RollingShutterScanlinesChoice::parse(&name)
                        .map_err(|e| PyValueError::new_err(format!("releases[{index}]: {e}")))?,
                );
            }
            continue;
        }
        let flag: bool = value.extract().map_err(|_| {
            PyValueError::new_err(format!("releases[{index}]['{key}'] must be a bool"))
        })?;
        match key.as_str() {
            "focal" => release.focal = flag,
            "distortion" => release.distortion = flag,
            "principal_point" => release.principal_point = flag,
            "image_focal" => release.image_focal = flag,
            "image_principal_point" => release.image_principal_point = flag,
            "image_radial_bspline" => release.image_radial_bspline = flag,
            "image_rolling_shutter" => release.image_rolling_shutter = flag,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "releases[{index}] has the key '{key}'; an entry takes 'focal', \
                     'distortion', 'principal_point', 'image_focal', \
                     'image_principal_point', 'image_radial_bspline', \
                     'image_rolling_shutter' and 'rolling_shutter_scanlines'"
                )))
            }
        }
    }
    Ok((release, scanlines))
}
