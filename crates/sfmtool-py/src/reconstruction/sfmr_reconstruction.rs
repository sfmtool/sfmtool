// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python wrapper for the sfmtool-core SfmrReconstruction type.

use nalgebra::Point3;
use numpy::ndarray::{Array, Array2, ArrayView, ArrayView1, Dimension};
use numpy::{
    Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;

use sfmtool_core::geometry::viewing_angle::viewing_rays;
use sfmtool_core::patch::cloud::{PatchExtent, PatchNormal, ViewReduce};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::minimal::SaveStamp;
use sfmtool_core::reconstruction::triangulation::{depth_uncertainty_batch, triangulate_batch};
use sfmtool_core::SfmrReconstruction;

use crate::fileio::sfmr::parse_sfmr_data_from_dict;
use crate::helpers::{os_err, read_only, serde_to_py, u128_bytes_to_py, value_err};
use crate::PyCameraIntrinsics;

/// Parse a per-view reduce policy name into a [`ViewReduce`].
fn parse_view_reduce(s: &str) -> PyResult<ViewReduce> {
    match s {
        "min" => Ok(ViewReduce::Min),
        "max" => Ok(ViewReduce::Max),
        "median" => Ok(ViewReduce::Median),
        "mean" => Ok(ViewReduce::Mean),
        other => Err(PyValueError::new_err(format!(
            "unknown reduce: {other:?} (expected min|max|median|mean)"
        ))),
    }
}

/// A loaded SfM reconstruction from a `.sfmr` file.
///
/// Wraps the Rust `SfmrReconstruction` and exposes scalar properties,
/// metadata, cameras, and image names to Python.
///
/// Every numpy array a getter returns is read-only: writing into it raises,
/// and a caller that wants to edit one takes ``.copy()``. No getter copies a
/// column again on a later read, so reading one inside a loop costs almost
/// nothing after the first read. A column the reconstruction keeps as a list
/// of per-point or per-image records (``positions``, ``colors``,
/// ``quaternions_wxyz``, ``track_image_indexes``, …) is gathered into an
/// array on the first read, and every later read returns that same array. A
/// column it already keeps as one block (``observation_counts``,
/// ``keypoints_xy``, ``patch_bitmaps``, ``thumbnails_y_x_rgb``, …) is
/// returned as a view of that block: each read is a new view object of the
/// same memory, which copies nothing and keeps this object alive while the
/// view is. Either way the array holds the values the object holds. The one
/// getter whose values a method changes, ``rms_reprojection_errors``, is
/// gathered again after :meth:`recompute_point_errors` or
/// :meth:`recompute_infinity_point_errors`, and an array read before that
/// call keeps the errors it was read with.
#[pyclass(name = "SfmrReconstruction", module = "sfmtool.reconstruction")]
pub struct PySfmrReconstruction {
    // Private, so that the only code that can reach the reconstruction mutably
    // is this module's `&mut self` methods: the views the block-column getters
    // return point into it (see `view`).
    inner: SfmrReconstruction,
    cache: ArrayCache,
}

/// The arrays the record-backed getters have gathered, each built on its
/// getter's first read and returned on every later one.
///
/// An entry is cleared by any `&mut self` method that changes the values it
/// was gathered from; today that is `rms_reprojection_errors`, by the two
/// recompute methods.
struct ArrayCache {
    camera_indexes: PyOnceLock<Py<PyArray1<u32>>>,
    quaternions_wxyz: PyOnceLock<Py<PyArray2<f64>>>,
    translations: PyOnceLock<Py<PyArray2<f64>>>,
    focal_adjustments: PyOnceLock<Option<Py<PyArray1<f64>>>>,
    principal_point_adjustments_xy: PyOnceLock<Option<Py<PyArray2<f64>>>>,
    radial_bspline_adjustments: PyOnceLock<Option<Py<PyArray2<f64>>>>,
    rolling_shutter_rates_xyz: PyOnceLock<Option<Py<PyArray2<f64>>>>,
    sharpness: PyOnceLock<Option<Py<PyArray1<f32>>>>,
    gradient_structure_tensors_xx_yy_xy: PyOnceLock<Option<Py<PyArray2<f32>>>>,
    positions: PyOnceLock<Py<PyArray2<f64>>>,
    positions_xyzw: PyOnceLock<Py<PyArray2<f64>>>,
    point_is_at_infinity: PyOnceLock<Py<PyArray1<bool>>>,
    colors: PyOnceLock<Py<PyArray2<u8>>>,
    rms_reprojection_errors: PyOnceLock<Py<PyArray1<f32>>>,
    normals: PyOnceLock<Py<PyArray2<f32>>>,
    point_view_direction_coefficients: PyOnceLock<Py<PyArray2<f32>>>,
    point_view_direction_status: PyOnceLock<Py<PyArray1<u8>>>,
    track_image_indexes: PyOnceLock<Py<PyArray1<u32>>>,
    track_point_indexes: PyOnceLock<Py<PyArray1<u32>>>,
    depth_histogram_counts: PyOnceLock<Py<PyArray2<u32>>>,
}

// Written out because `#[derive(Default)]` would ask `Py<T>: Default`, which
// it is not, although an empty `PyOnceLock` needs no value.
impl Default for ArrayCache {
    fn default() -> Self {
        Self {
            camera_indexes: PyOnceLock::new(),
            quaternions_wxyz: PyOnceLock::new(),
            translations: PyOnceLock::new(),
            focal_adjustments: PyOnceLock::new(),
            principal_point_adjustments_xy: PyOnceLock::new(),
            radial_bspline_adjustments: PyOnceLock::new(),
            rolling_shutter_rates_xyz: PyOnceLock::new(),
            sharpness: PyOnceLock::new(),
            gradient_structure_tensors_xx_yy_xy: PyOnceLock::new(),
            positions: PyOnceLock::new(),
            positions_xyzw: PyOnceLock::new(),
            point_is_at_infinity: PyOnceLock::new(),
            colors: PyOnceLock::new(),
            rms_reprojection_errors: PyOnceLock::new(),
            normals: PyOnceLock::new(),
            point_view_direction_coefficients: PyOnceLock::new(),
            point_view_direction_status: PyOnceLock::new(),
            track_image_indexes: PyOnceLock::new(),
            track_point_indexes: PyOnceLock::new(),
            depth_histogram_counts: PyOnceLock::new(),
        }
    }
}

/// The array in `cell`, gathered by `build` and made read-only on the first
/// call.
fn cached<'py, T: Element, D: Dimension>(
    py: Python<'py>,
    cell: &PyOnceLock<Py<PyArray<T, D>>>,
    build: impl FnOnce() -> Array<T, D>,
) -> Bound<'py, PyArray<T, D>> {
    cell.get_or_init(py, || read_only(build().into_pyarray(py)).unbind())
        .bind(py)
        .clone()
}

/// [`cached`] for a getter that returns `None` when the reconstruction
/// carries no such column; the `None` is kept too.
fn cached_optional<'py, T: Element, D: Dimension>(
    py: Python<'py>,
    cell: &PyOnceLock<Option<Py<PyArray<T, D>>>>,
    build: impl FnOnce() -> Option<Array<T, D>>,
) -> Option<Bound<'py, PyArray<T, D>>> {
    cell.get_or_init(py, || {
        build().map(|a| read_only(a.into_pyarray(py)).unbind())
    })
    .as_ref()
    .map(|a| a.bind(py).clone())
}

/// An `(n, C)` array of `rows`, gathered into one buffer that becomes the
/// array's own, so the values are copied once.
fn array_from_rows<T, const C: usize>(rows: impl ExactSizeIterator<Item = [T; C]>) -> Array2<T> {
    let n = rows.len();
    let mut flat = Vec::with_capacity(n * C);
    for row in rows {
        flat.extend(row);
    }
    Array2::from_shape_vec((n, C), flat).expect("n rows of C values fill an (n, C) array")
}

/// A read-only numpy view of the block `select` picks out of `owner`'s
/// reconstruction, or `None` when `select` finds none; the view copies
/// nothing and holds a reference to `owner` as its base.
///
/// The invariant that makes this sound: a field a view is taken of is never
/// replaced, reallocated or written after the reconstruction is wrapped.
/// `inner` is private to this module, and its `&mut self` methods change only
/// the metadata (`save`) and each point's `rms_reprojection_error`
/// (`recompute_point_errors`, `recompute_infinity_point_errors`), neither of
/// which is a block a view is taken of. Every other method builds a new
/// reconstruction. A new `&mut self` method that touches one of these blocks
/// must stop handing out views of it. The Python test
/// `test_views_survive_every_mutating_method` holds a view of each across all
/// of them.
fn view<'py, T: Element, D: Dimension>(
    owner: &Bound<'py, PySfmrReconstruction>,
    select: impl for<'a> FnOnce(&'a SfmrReconstruction) -> Option<ArrayView<'a, T, D>>,
) -> Option<Bound<'py, PyArray<T, D>>> {
    let borrow = owner.borrow();
    let block = select(&borrow.inner)?;
    // SAFETY: the base of the view is `owner`, which owns the block (directly,
    // or through a share of the `Arc` it sits in) for as long as the view keeps
    // it alive, and by the invariant above the block is not moved, reallocated
    // or written while `owner` lives.
    let array = unsafe { PyArray::borrow_from_array(&block, owner.clone().into_any()) };
    Some(read_only(array))
}

impl PySfmrReconstruction {
    /// Wrap `inner` for Python, with no array gathered yet.
    pub(crate) fn new(inner: SfmrReconstruction) -> Self {
        Self {
            inner,
            cache: ArrayCache::default(),
        }
    }

    /// The wrapped reconstruction, for the other bindings that read it.
    pub(crate) fn inner(&self) -> &SfmrReconstruction {
        &self.inner
    }
}

#[pymethods]
impl PySfmrReconstruction {
    /// Load a reconstruction from a `.sfmr` file path.
    ///
    /// The core call reports its stages to a `Progress`; the bindings pass
    /// `Progress::none()`, so the Python-visible signature is unchanged.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        let inner = SfmrReconstruction::load(&path, &Progress::none())
            .map_err(crate::format_errors::read_err)?;
        Ok(Self::new(inner))
    }

    /// Build a reconstruction from a data dict (same format as `write_sfmr`).
    ///
    /// The dict must contain metadata, cameras, image data, point data,
    /// and track data. Depth statistics and reprojection errors are
    /// recomputed from scratch (using camera models and `.sift` files),
    /// so the values passed in for those fields are ignored. The normals are
    /// handled as `write_sfmr` handles them: a ``normals_xyz`` array is kept as
    /// given, except that each zero row is filled with the point's
    /// mean-viewing normal; an explicit ``None`` gives a reconstruction without
    /// normals; and a missing key gives every finite point a mean-viewing
    /// normal. A point at infinity has no mean-viewing normal, so its row stays
    /// zero. A dict from `read_sfmr` therefore keeps the normals it was read
    /// with, beside the patch frame it was read with. A caller that moves or
    /// rotates the points in the dict updates ``normals_xyz`` with them, or
    /// deletes the key to have them computed again. A ``sift_files`` dict
    /// without ``keypoints_xy`` gets the column from the ``.sift`` files
    /// when every one it needs is present and matches ``sift_content_hashes``.
    /// The image readings (``image_to_gray``, ``sharpness``,
    /// ``gradient_structure_tensors_xx_yy_xy``) are optional here: a dict
    /// without them gives a reconstruction whose :meth:`save` gathers them.
    /// The colour model (``colour_model``, the dict `read_sfmr` returns) is
    /// optional too: a dict without it, or with ``None``, gives a
    /// reconstruction with the identity model, no image calibrated. So are the
    /// view-direction terms (``point_view_direction_coefficients`` and
    /// ``point_view_direction_status``, given together or not at all).
    ///
    /// Track rows that are not in point order are sorted by point and image, as
    /// `write_sfmr` sorts them.
    ///
    /// Args:
    ///     workspace_dir: Resolved workspace directory path.
    ///     data: Dict with the same keys as `write_sfmr` expects. Its
    ///         ``workspace_dir``, ``content_hash``, ``depth_statistics`` and
    ///         ``observed_depth_histogram_counts`` are taken and not read.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phase ``keypoints``, with a count of ``image``, each
    ///         ``.sift`` file read, when the inline keypoints are read from
    ///         them, and the phase ``Compute depth statistics``, with a count
    ///         of the ``images`` whose statistics are done. When the pixels are
    ///         not read, because the dict holds them or the observations are
    ///         embedded patches, the ``keypoints`` phase reports its ``Enter``
    ///         and no ``Leave``. Cancelling the progress stops the call in
    ///         either phase and before the reprojection errors,
    ///         which are not counted or stopped once they have begun. The GIL
    ///         is released once the dict has been read.
    ///
    /// Raises:
    ///     ValueError: the dict, or a dict in it with fixed keys, has a key
    ///         that `write_sfmr` does not take; the message names it and the
    ///         keys taken. Or a column does not have the length its ``metadata`` count
    ///         gives, or names a camera, image or point that is not there, or
    ///         ``observation_counts`` is not each point's number of track rows.
    ///         The message names the column and the row.
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: when ``progress`` was cancelled.
    #[staticmethod]
    #[pyo3(signature = (workspace_dir, data, *, progress = None))]
    fn from_data(
        py: Python<'_>,
        workspace_dir: PathBuf,
        data: &Bound<'_, PyDict>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Self> {
        use crate::progress::{cancelled_err, run, Watch};
        use sfmtool_core::reconstruction::SiftKeypointFill;

        let mut sfmr_data = parse_sfmr_data_from_dict(py, data, false)?;
        sfmr_data.workspace_dir = Some(workspace_dir.clone());
        let inner = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
            let mut inner = SfmrReconstruction::from_sfmr_data(sfmr_data)
                .map_err(crate::format_errors::write_err)?;
            inner.workspace_dir = workspace_dir;
            let [p_keypoints, p_depths, _] = progress.split([0.7, 0.15, 0.15]);
            // Every `sift_files` value carries its observations' pixels inline,
            // as one read from a file does (`SfmrReconstruction::load`), when
            // the `.sift` files can supply them.
            let phase = p_keypoints.phase("keypoints");
            match inner.fill_keypoints_from_sift(&phase) {
                SiftKeypointFill::Filled | SiftKeypointFill::Unavailable { .. } => drop(phase),
                SiftKeypointFill::AlreadyPresent
                | SiftKeypointFill::NotSiftFiles
                | SiftKeypointFill::Cancelled => phase.cancel(),
            }
            inner
                .recompute_depth_statistics(&p_depths.phase("Compute depth statistics"))
                .map_err(reconstruction_err)?;
            progress.check_cancel().map_err(cancelled_err)?;
            inner.recompute_point_errors().map_err(os_err)?;
            progress.set_fraction(1.0);
            Ok::<_, PyErr>(inner)
        })??;
        Ok(Self::new(inner))
    }

    /// Save this reconstruction to a `.sfmr` file path.
    ///
    /// Optionally updates the metadata with operation details before writing.
    /// If ``operation`` is provided, the metadata fields ``operation``, ``tool``,
    /// ``tool_version``, and counts are updated automatically. The write
    /// timestamp is stamped by the writer, which records it outside the content
    /// hash and hands it back, so ``metadata()['timestamp']`` after a save is the
    /// value stored in the file.
    ///
    /// Args:
    ///     path: Output file path.
    ///     operation: Name of the operation (e.g. ``"xform"``, ``"sfm_solve"``).
    ///     tool_name: Tool that performed the operation (default ``"sfmtool"``).
    ///     tool_options: Optional dict of operation-specific metadata to merge
    ///         into ``metadata.tool_options``.
    ///     minimal: Write the metadata a file meant to travel between machines
    ///         carries: an empty ``workspace.absolute_path`` (none recorded) and
    ///         ``tool_options`` replaced by the ``tool_options`` given here
    ///         rather than merged into the inherited ones. What
    ///         ``sfm xform --minimal`` saves with. The in-memory value keeps
    ///         whatever the save wrote, like the other metadata a save stamps.
    ///     workspace_path: Record this as ``workspace.relative_path`` instead of
    ///         measuring it from the output's directory to the workspace. Given
    ///         verbatim (``\`` turned into ``/``, since the field is POSIX), so
    ///         ``"."`` is a file written beside its workspace marker and ``""``
    ///         is no path recorded. Needs ``operation``, which is what makes the
    ///         save a stamped one. What ``sfm xform --minimal wspath=<path>``
    ///         passes.
    ///
    /// The write preserves the in-memory ``normals`` of every point that has one
    /// (recomputing only the missing/zero rows from geometry), except that a
    /// finite point with a patch takes its patch frame's ``normalize(u × v)``,
    /// which the file derives rather than stores, and with the patch
    /// frame a point at infinity's normal is zero. So normals set via
    /// ``clone_with_changes(normals=...)`` survive the round trip for points
    /// without a patch; for a point with one, turn its patch frame (as ``sfm
    /// xform --refine-normals`` does, through ``patches=``). A reconstruction with
    /// ``has_normals`` ``False`` writes no normals at all. Any attached patch
    /// cloud is written as the per-point patch frame in ``points3d/``.
    ///
    /// The file stores every image's :attr:`sharpness` and
    /// :attr:`gradient_structure_tensors_xx_yy_xy`. A reconstruction that does
    /// not hold them for every image, such as one a solve or an import built,
    /// has them gathered for the write: each image's own readings
    /// first, then its ``.sift`` file when that belongs to the image and
    /// records them through the same :attr:`image_to_gray`, then its
    /// photograph, checked against the reconstruction's record of its hash.
    /// The reconstruction itself is not changed. When an image has none of
    /// the three, nothing is written and ``ValueError`` names each such image
    /// with the paths tried. Gathering them reads a ``.sift`` file or decodes a
    /// photograph per image, with the GIL released.
    ///
    /// ``progress``, a :class:`sfmtool.progress.Progress`, receives the
    /// phase ``image readings`` when they are gathered, with a count of
    /// ``image`` that climbs toward the image count, and the phase
    /// ``keypoints`` when a ``sift_files`` reconstruction's inline keypoints
    /// are read from its ``.sift`` files; cancelling it before the file is
    /// written stops the save, and nothing is written. The save runs on a
    /// thread of its own while the calling thread runs the signal handlers
    /// every 50 ms, since the gather reads its images on the rayon pool:
    /// Ctrl+C, or an exception ``on_event`` raises, stops it within about
    /// 50 ms, the images already being read finish, nothing is written, and
    /// the exception is raised from the save.
    ///
    /// Raises:
    ///     InterruptedError: ``progress`` was cancelled.
    // Every argument is one Python keyword of the save's surface, so they are a
    // list rather than a struct: a `SaveOptions` here would be a type the caller
    // cannot name.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, operation=None, tool_name=None, tool_options=None, minimal=false, workspace_path=None, progress=None))]
    fn save(
        &mut self,
        py: Python<'_>,
        path: PathBuf,
        operation: Option<&str>,
        tool_name: Option<&str>,
        tool_options: Option<&Bound<'_, PyDict>>,
        minimal: bool,
        workspace_path: Option<&str>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<()> {
        use crate::progress::{run, Watch};

        // The workspace path is one of the fields the stamp writes, so a save
        // that states it and names no operation would drop it silently.
        if workspace_path.is_some() && operation.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "The workspace path is recorded by a stamped save; pass operation \
                 alongside workspace_path.",
            ));
        }

        // Update metadata if operation is provided. The stamp and the minimal
        // clearing are sfmtool-core's, the one definition the viewer's
        // Save As Minimal writes through too.
        if let Some(op) = operation {
            let tool = tool_name.unwrap_or("sfmtool");
            // The version of the sfmtool that wrote this file, not of whatever
            // wrote the one it was read from; another tool's version is kept.
            let tool_version = if tool == "sfmtool" {
                env!("CARGO_PKG_VERSION").to_string()
            } else {
                self.inner.metadata.tool_version.clone()
            };
            self.inner.stamp_save(
                &path,
                &SaveStamp {
                    operation: op,
                    tool,
                    tool_version: &tool_version,
                    workspace_path,
                },
            );
        }

        // A minimal file records nothing about the machine or the history it was
        // written on: no absolute path, no ancestry, and only the options of the
        // operation that wrote it.
        if minimal {
            self.inner.clear_minimal_metadata();
        }

        // Merge tool_options if provided
        if let Some(opts) = tool_options {
            for (key, value) in opts.iter() {
                let k: String = key.extract()?;
                let v: serde_json::Value = crate::helpers::py_to_serde(py, &value)?;
                self.inner.metadata.tool_options.insert(k, v);
            }
        }

        // The readings the save gathers are read on the rayon pool, whose
        // events run no signal handler.
        let inner = &self.inner;
        let record = run(py, progress.as_deref(), Watch::Polled, |p| {
            inner.save(&path, p)
        })?
        .map_err(crate::format_errors::write_err)?;
        // The value is untouched by the save; the in-memory metadata echoes the
        // write record so a caller reading it back sees what the file carries.
        self.inner.metadata.timestamp = record.timestamp;
        Ok(())
    }

    /// Number of registered images.
    #[getter]
    fn image_count(&self) -> usize {
        self.inner.image_count()
    }

    /// Number of 3D points.
    #[getter]
    fn point_count(&self) -> usize {
        self.inner.point_count()
    }

    /// Number of 3D points at infinity (`w == 0`).
    #[getter]
    fn infinity_point_count(&self) -> usize {
        self.inner.point_set.infinity_point_count
    }

    /// Number of track observations.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.observation_count()
    }

    /// Number of camera models.
    #[getter]
    fn camera_count(&self) -> usize {
        self.inner.camera_count()
    }

    /// Whether the colour model is an identity model: no image is calibrated
    /// and no camera has a vignetting curve, so nothing was fitted. ``False``
    /// for a reconstruction that holds a calibrated image or a camera's curve.
    #[getter]
    fn colour_model_is_identity(&self) -> bool {
        self.inner.image_set.colour_model_in_step().is_identity()
    }

    /// The colour model, as a dict of the same form as the ``colour_model``
    /// of the dict ``read_sfmr`` returns: the ten columns of the file's
    /// ``colour_model/`` section under their entries' names
    /// (``image_exposure_offsets`` ``(N,)``, ``image_channel_offsets_rgb``
    /// ``(N, 3)``, ``image_status`` ``(N,)`` uint8, ``0`` not calibrated and
    /// ``1`` calibrated, ``image_exposure_offset_standard_errors`` ``(N,)``
    /// and ``image_channel_offset_standard_errors`` ``(N,)``, the standard
    /// errors of each image's exposure offset and of each of its channel
    /// offsets,
    /// ``camera_vignetting_rgb_r2_r4_r6`` ``(C, 3, 3)``,
    /// ``camera_vignetting_covered_radii`` ``(C,)``, ``camera_response_q2``
    /// ``(C,)``, each camera's response coefficient in stops,
    /// ``camera_response_covered_levels`` ``(C,)``, on the stored scale, and
    /// ``camera_response_status`` ``(C,)`` uint8, ``0`` not calibrated and
    /// ``1`` calibrated, float32 but the statuses), and ``calibration``, the
    /// record of the last joint calibration as a dict, its
    /// ``held_out_leftover_levels_rgb`` ``None`` where that calibration did
    /// not measure it and its ``colour_test``, the noise floors, bar and
    /// minimum region that calibration read through the model, ``None``
    /// where it read none, and its ``view_direction_term``, the figures
    /// :attr:`point_view_direction_coefficients` was fitted under, ``None``
    /// where no point has a term, or ``None`` where no image is calibrated. Each value is in the
    /// one spelling a file stores: ``+0`` for a ``-0``, and the format's one
    /// ``NaN``.
    ///
    /// A new dict is built on each read, and its arrays are read-only. Set
    /// the model with ``clone_with_changes(colour_model=...)``, run a
    /// calibration with :meth:`calibrate_colour_model` or
    /// :meth:`calibrate_uncalibrated_images`, and reset it with
    /// :meth:`drop_colour_model`.
    #[getter]
    fn colour_model<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let columns = self.inner.colour_model_columns();
        crate::colour_model::colour_model_to_py(py, &columns, true)
    }

    /// Number of physical distances (`0` when absent).
    #[getter]
    fn annotation_distance_count(&self) -> usize {
        self.inner.annotation_distance_count()
    }

    /// Number of edges drawn in the photographs (`0` when absent).
    #[getter]
    fn annotation_edge_count(&self) -> usize {
        self.inner.annotation_edge_count()
    }

    /// Number of vertices of all the edges together (`0` when there are no
    /// edges). An edit that drops images drops the vertices in them, and an
    /// edge left with fewer than two vertices, so a caller reads this and
    /// ``annotation_edge_count`` before and after such an edit to say what
    /// was dropped.
    #[getter]
    fn edge_vertex_count(&self) -> usize {
        self.inner.edge_vertex_count()
    }

    /// Resolved workspace directory path as a string.
    #[getter]
    fn workspace_dir(&self) -> String {
        self.inner.workspace_dir.to_string_lossy().to_string()
    }

    /// The `content_xxh128` hash of the file this value was read from, 32
    /// lowercase hex characters; the empty string for a value read from no
    /// file, or changed since, such as one `clone_with_changes` changed or an
    /// edit built.
    #[getter]
    fn content_xxh128(&self) -> &str {
        &self.inner.content_hash.content_xxh128
    }

    /// Reconstruction metadata as a Python dict (serialized via JSON).
    ///
    /// The keys are the top-level metadata fields the format defines. A key it
    /// does not define, such as the retired `lineage` an older file may carry,
    /// is skipped on read and does not appear.
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.metadata)
    }

    /// Camera intrinsic parameters as a Python list of CameraIntrinsics objects.
    #[getter]
    fn cameras(&self) -> Vec<PyCameraIntrinsics> {
        self.inner
            .image_set
            .cameras
            .iter()
            .map(|c| PyCameraIntrinsics { inner: c.clone() })
            .collect()
    }

    /// The intrinsics image `image_index` was taken with: its camera's, with
    /// the image's intrinsic adjustment applied (its focal times `1 + s`, its
    /// principal point moved by its offset times the camera's short side,
    /// `min(width, height)`). Equal to its camera for an image without an
    /// adjustment.
    ///
    /// Raises `IndexError` for an index past the images.
    fn image_intrinsics(&self, image_index: usize) -> PyResult<PyCameraIntrinsics> {
        if image_index >= self.inner.image_count() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "image index {image_index} is past the {} images",
                self.inner.image_count()
            )));
        }
        Ok(PyCameraIntrinsics {
            inner: self.inner.image_intrinsics(image_index).into_owned(),
        })
    }

    /// Each image's focal scale `s`, shape `(N,)` float64: its focal is its
    /// camera's times `1 + s`. `None` when no camera varies the focal per
    /// image and every image's scale is zero, as `read_sfmr` gives the column.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn focal_adjustments<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        cached_optional(py, &self.cache.focal_adjustments, || {
            let image_set = &self.inner.image_set;
            let listed = image_set.per_image_adjustments.iter().any(|f| f.focal);
            let values: Vec<f64> = image_set
                .images
                .iter()
                .map(|im| im.intrinsic_adjustment.focal)
                .collect();
            (listed || values.iter().any(|&v| v != 0.0)).then(|| Array::from_vec(values))
        })
    }

    /// Each image's principal-point offset, shape `(N, 2)` float64, in the
    /// short-side unit `min(width, height)` of its camera. `None` when no
    /// camera varies the principal point per image and every image's offset
    /// is zero, as `read_sfmr` gives the column.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn principal_point_adjustments_xy<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray2<f64>>> {
        cached_optional(py, &self.cache.principal_point_adjustments_xy, || {
            let image_set = &self.inner.image_set;
            let listed = image_set
                .per_image_adjustments
                .iter()
                .any(|f| f.principal_point);
            let values = || {
                image_set
                    .images
                    .iter()
                    .map(|im| im.intrinsic_adjustment.principal_point)
            };
            (listed || values().any(|r| r != [0.0, 0.0])).then(|| array_from_rows(values()))
        })
    }

    /// Each image's radial correction `(e_0, e_1)`, shape `(N, 2)` float64:
    /// the coefficients of the two-coefficient basis on its camera's spline
    /// domain, added to the camera's spline. `None` when no camera varies it
    /// per image and every image's correction is zero, as `read_sfmr` gives
    /// the column.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn radial_bspline_adjustments<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray2<f64>>> {
        cached_optional(py, &self.cache.radial_bspline_adjustments, || {
            let image_set = &self.inner.image_set;
            let listed = image_set
                .per_image_adjustments
                .iter()
                .any(|f| f.radial_bspline);
            let values = || {
                image_set
                    .images
                    .iter()
                    .map(|im| im.intrinsic_adjustment.radial_bspline)
            };
            (listed || values().any(|r| r != [0.0, 0.0])).then(|| array_from_rows(values()))
        })
    }

    /// Each image's rolling-shutter rates `(wx, wy, wz)`, shape `(N, 3)`
    /// float64, in radians per short side of readout, read on its camera's
    /// :attr:`rolling_shutter_scanlines`. `None` when no camera varies them
    /// per image and every image's rates are zero, as `read_sfmr` gives the
    /// column.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn rolling_shutter_rates_xyz<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        cached_optional(py, &self.cache.rolling_shutter_rates_xyz, || {
            let image_set = &self.inner.image_set;
            let listed = image_set
                .per_image_adjustments
                .iter()
                .any(|f| f.rolling_shutter);
            let values = || {
                image_set
                    .images
                    .iter()
                    .map(|im| im.intrinsic_adjustment.rolling_shutter)
            };
            (listed || values().any(|r| r != [0.0; 3])).then(|| array_from_rows(values()))
        })
    }

    /// Each image's sharpness, shape `(N,)` float32: the population variance
    /// of the Laplacian over the interior of its reading image, computed
    /// through :attr:`image_to_gray`. For comparing the images of this
    /// reconstruction with each other; it depends on scene content. `None`
    /// unless every image holds its readings, as for a reconstruction a solve
    /// or an import built (:meth:`save` gathers them).
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn sharpness<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        cached_optional(py, &self.cache.sharpness, || {
            let image_set = &self.inner.image_set;
            image_set.has_image_readings().then(|| {
                image_set
                    .images
                    .iter()
                    .map(|im| im.readings.map_or(0.0, |r| r.sharpness))
                    .collect()
            })
        })
    }

    /// Each image's gradient structure tensor `[Exx, Eyy, Exy]`, shape
    /// `(N, 3)` float32: the means of `Gx²`, `Gy²` and `Gx·Gy` over the
    /// interior of its reading image, not normalised, `x` to the right and `y`
    /// down. `None` exactly when :attr:`sharpness` is.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn gradient_structure_tensors_xx_yy_xy<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray2<f32>>> {
        cached_optional(py, &self.cache.gradient_structure_tensors_xx_yy_xy, || {
            let image_set = &self.inner.image_set;
            image_set.has_image_readings().then(|| {
                array_from_rows(image_set.images.iter().map(|im| {
                    im.readings
                        .map_or([0.0; 3], |r| r.gradient_structure_tensor_xx_yy_xy)
                }))
            })
        })
    }

    /// The `{"formula": …, "quantize_bits": …}` grey conversion the image
    /// readings were computed through, a new dict on each read; `None`
    /// exactly when :attr:`sharpness` is.
    #[getter]
    fn image_to_gray(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let image_set = &self.inner.image_set;
        match (&image_set.image_to_gray, image_set.has_image_readings()) {
            (Some(conversion), true) => Ok(Some(serde_to_py(py, &conversion.to_json())?)),
            _ => Ok(None),
        }
    }

    /// Per camera, its rolling-shutter scanlines setting, `"ROWS"`,
    /// `"COLUMNS"` or `None` where it is not known.
    #[getter]
    fn rolling_shutter_scanlines(&self) -> Vec<Option<&'static str>> {
        self.inner
            .image_set
            .rolling_shutter_scanlines()
            .into_iter()
            .map(|s| s.map(|s| s.as_str()))
            .collect()
    }

    /// Per camera, the parameters its images vary: a list of `"focal"`,
    /// `"principal_point"`, `"radial_bspline"` and `"rolling_shutter"`, in
    /// that order, empty for a camera that varies nothing.
    #[getter]
    fn per_image_adjustments(&self) -> Vec<Vec<String>> {
        let image_set = &self.inner.image_set;
        (0..image_set.cameras.len())
            .map(|c| image_set.camera_per_image_adjustments(c).names())
            .collect()
    }

    /// List of image names (paths relative to the workspace).
    #[getter]
    fn image_names(&self) -> Vec<String> {
        self.inner
            .image_set
            .images
            .iter()
            .map(|im| im.name.clone())
            .collect()
    }

    // ── Image data array getters ─────────────────────────────────────

    /// Camera index for each image, shape `(N,)`. Read-only, and the same
    /// array on each read.
    #[getter]
    fn camera_indexes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        cached(py, &self.cache.camera_indexes, || {
            self.inner
                .image_set
                .images
                .iter()
                .map(|im| im.camera_index)
                .collect()
        })
    }

    /// WXYZ quaternions for each image pose, shape `(N, 4)`. Read-only, and
    /// the same array on each read.
    #[getter]
    fn quaternions_wxyz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cached(py, &self.cache.quaternions_wxyz, || {
            array_from_rows(self.inner.image_set.images.iter().map(|im| {
                let q = im.quaternion_wxyz.quaternion();
                [q.w, q.i, q.j, q.k]
            }))
        })
    }

    /// Translation vectors for each image pose, shape `(N, 3)`. Read-only,
    /// and the same array on each read.
    #[getter]
    fn translations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cached(py, &self.cache.translations, || {
            array_from_rows(self.inner.image_set.images.iter().map(|im| {
                [
                    im.translation_xyz.x,
                    im.translation_xyz.y,
                    im.translation_xyz.z,
                ]
            }))
        })
    }

    /// Per-image feature tool hashes as ``list[bytes]`` (16 bytes each), or
    /// ``None`` unless :attr:`feature_source` is ``"sift_files"`` (an
    /// ``embedded_patches`` reconstruction has no `.sift` link).
    #[getter]
    fn feature_tool_hashes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        self.inner
            .feature_tool_hashes()
            .map(|h| u128_bytes_to_py(py, h))
            .transpose()
    }

    /// Per-image SIFT content hashes as ``list[bytes]`` (16 bytes each), or
    /// ``None`` unless :attr:`feature_source` is ``"sift_files"``.
    #[getter]
    fn sift_content_hashes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        self.inner
            .sift_content_hashes()
            .map(|h| u128_bytes_to_py(py, h))
            .transpose()
    }

    /// Each image's source-file hash (XXH128 of the photograph's bytes) as
    /// ``bytes`` (16 bytes), or ``None`` for an image whose hash is not known.
    ///
    /// An ``"embedded_patches"`` reconstruction stores the hashes, so every
    /// image has one. A ``"sift_files"`` one does not: each comes from the
    /// ``image_file_xxh128`` its ``.sift`` file records, in the feature folder
    /// the reconstruction records, reading only the file's metadata. An image
    /// whose ``.sift`` file is missing or unreadable, or is not the extraction
    /// :attr:`sift_content_hashes` records, gets ``None``; that is not an
    /// error. No photograph is read. The ``.sift`` files are read with the
    /// GIL released.
    ///
    /// ``progress``, a :class:`sfmtool.progress.Progress`, receives the
    /// phase ``read image file hashes`` when ``.sift`` files are read, with a
    /// count of ``image`` that climbs toward the image count; cancelling it
    /// stops the call. Ctrl+C, or an exception ``on_event`` raises, stops it
    /// at the next image and is raised from it.
    ///
    /// :func:`sfmtool.analysis.pair_images` pairs two reconstructions' images
    /// by these hashes.
    ///
    /// Raises:
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (progress=None))]
    fn find_image_file_hashes<'py>(
        &self,
        py: Python<'py>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Bound<'py, PyList>> {
        use crate::progress::{cancelled_err, run, Watch};

        // The `.sift` files are read one after another on the calling thread.
        let inner = &self.inner;
        let hashes = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            inner.find_image_file_hashes(p)
        })?
        .map_err(cancelled_err)?;
        PyList::new(
            py,
            hashes
                .iter()
                .map(|h| h.as_ref().map(|h| PyBytes::new(py, h))),
        )
    }

    /// Observation source: ``"sift_files"`` (observations reference ``.sift``
    /// features) or ``"embedded_patches"`` (per-observation keypoints stored
    /// inline). See "Observation source" in ``specs/formats/sfmr-file-format.md``.
    #[getter]
    fn feature_source(&self) -> &str {
        self.inner.feature_source()
    }

    /// Per-observation sub-pixel keypoints ``(K, 2)`` (image-space ``(u, v)``),
    /// parallel to the track arrays, or ``None`` when the reconstruction carries
    /// none inline. Always present when :attr:`feature_source` is
    /// ``"embedded_patches"``. Under ``"sift_files"`` it states where each
    /// observation sits, which consumers read in preference to the ``.sift``
    /// features, and a ``.sfmr`` file stores it. A version 16 file may lack
    /// it: :meth:`load` and :meth:`from_data` build it from the ``.sift``
    /// files when the data lacks it, so it is ``None`` only when those files
    /// are missing or do not match the reconstruction, and :meth:`save` then
    /// raises ``ValueError`` rather than write the file.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn keypoints_xy<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray2<f32>>> {
        view(self_, |r| r.keypoints_xy().map(|kp| kp.view()))
    }

    /// Per-observation confidence in that observation's **photometric sharpness
    /// relative to its track's consensus**, as a 1-D uint8 array parallel to the
    /// track arrays, or ``None`` when the reconstruction carries no such
    /// information — which is *not* the same as "every observation is sharp".
    ///
    /// ``0`` means the observation has no data-derived support: nothing measured
    /// it. Measured values run ``1`` (maximally soft against the track's
    /// consensus) to ``255`` (fully sharp). Treat the value monotonically rather
    /// than switching on exact codes. Set it with
    /// ``clone_with_changes(observation_confidence=...)``; it is stored and
    /// written untouched, and every pass that drops or reorders observations
    /// selects its rows in lockstep.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn observation_confidence<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<u8>>> {
        view(self_, |r| {
            r.point_set
                .observation_confidence
                .as_deref()
                .map(ArrayView1::from)
        })
    }

    /// Each observation's readings on its own ``R×R`` render, as the ``.sfmr``
    /// file stores them, or ``None`` when the reconstruction carries none.
    ///
    /// A dict of eight numpy arrays parallel to the track arrays, named as
    /// the file names them: ``zncc_self_similarity_ellipse_axes`` ``(M, 2)``
    /// float32 (semi-major and semi-minor axes, grid px; the semi-major axis
    /// is the ZNCC self-similarity radius),
    /// ``zncc_self_similarity_ellipse_axes_is_at_least`` ``(M, 2)`` uint8,
    /// ``zncc_self_similarity_ellipse_major_angle`` ``(M,)`` float32 (radians
    /// in ``[0, π)`` from the patch's ``u`` axis towards ``v``),
    /// ``zncc_self_similarity_cos_view_angle`` ``(M,)`` float32,
    /// ``zncc_self_similarity_tilt_angle`` ``(M,)`` float32 (radians in
    /// ``[0, π)``, ``NaN`` facing the patch head on),
    /// ``zncc_self_similarity_zoom`` ``(M, 2)`` float32 (``[least, most]``,
    /// grid px per photograph px), ``plain_bitmap_zncc`` and
    /// ``blur_matched_bitmap_zncc`` ``(M,)`` float32 (scores against the
    /// stored bitmap, ``1`` for the reference observation); and ``"options"``,
    /// a dict of the options every row stands under: the renders' ``resolution``,
    /// ``sampler``, ``score_window`` and ``score_window_sigma``, the reading's
    /// ``max_radius``, ``flat_floor``, ``noise`` and ``relative_tolerance``, and
    /// the sampler rule's ``anisotropic_threshold``; passing readings requires it.
    /// ``NaN`` axes mean the observation was not measured; a ``NaN`` score
    /// means it was not read. Set it with
    /// ``clone_with_changes(observation_readings=...)``; every pass that drops
    /// or reorders observations moves each row with its observation.
    #[getter]
    fn observation_readings<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .point_set
            .observation_readings
            .as_ref()
            .map(|r| crate::readings::readings_to_py(py, r))
            .transpose()
    }

    /// Per point, the index of its **reference observation** within its own
    /// track (``0`` to ``observation_counts[i] - 1``), the observation the
    /// point's patch bitmap is, or is to be, rendered from, as a 1-D int32
    /// array; ``None`` for a reconstruction without patch frames. With
    /// :attr:`patch_bitmaps`, a point's bitmap is that observation's ``R×R``
    /// render; without them the column stays, and a later render
    /// (``sfm xform --add-patch-bitmaps``) renders each point from it. ``-1``
    /// where the point has no reference observation in its track: a stored
    /// bitmap is then not the render of one of its observations (a fused mean
    /// an older file stores, or the render of an observation since removed
    /// from the point, which an
    /// image subset or filter keeps), and a later render runs the
    /// reference-view rule for the point.
    ///
    /// Set it with ``clone_with_changes(reference_observations=...)``. A call
    /// that does not pass it keeps the references, whether it keeps, replaces
    /// or drops the bitmaps or passes a new ``patches`` frame for the same
    /// points. A call that replaces the tracks moves each reference to the
    /// observation of the same image in the point's new track (``-1`` where
    /// there is none): the image at the same index when the image set is
    /// unchanged (the same names in the same order), and otherwise the image
    /// of the same name, so images appended or reordered in the same call
    /// carry it. A call that has patch frames and either changes the point
    /// count, or replaces the tracks and changes the image set while an
    /// image a reference is in no longer has its name on exactly one image,
    /// has no way to carry the references, and is refused unless it passes
    /// ``reference_observations`` (or the input names none). A point left with
    /// a zero patch frame keeps its reference: the observation is still in its
    /// track.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn reference_observations<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<i32>>> {
        view(self_, |r| {
            r.point_set
                .reference_observations
                .as_deref()
                .map(ArrayView1::from)
        })
    }

    /// Per point, the index of the point whose patch is the **parent** of this
    /// point's patch, the larger patch whose surface this one is a part of, as
    /// a 1-D uint32 array; ``None`` for a reconstruction without patch frames.
    /// ``4294967295`` where the patch has no parent, and where the point has no
    /// patch.
    ///
    /// Set it with ``clone_with_changes(patch_parent_point_indexes=...)``. An
    /// operation that drops or reorders points moves the links with them: a
    /// patch whose parent was dropped, or lost its patch, goes to the nearest
    /// ancestor that is kept, and has no parent where none is. An operation
    /// that builds its points from scratch, as a merge does, leaves every patch
    /// without a parent.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn patch_parent_point_indexes<'py>(
        self_: &Bound<'py, Self>,
    ) -> Option<Bound<'py, PyArray1<u32>>> {
        view(self_, |r| {
            r.point_set
                .patch_parent_point_indexes
                .as_deref()
                .map(ArrayView1::from)
        })
    }

    /// Per-image source-image hashes as ``list[bytes]`` (16-byte XXH128 each), or
    /// ``None`` unless :attr:`feature_source` is ``"embedded_patches"``. The same
    /// value the image's ``.sift`` records as ``image_file_xxh128``.
    #[getter]
    fn image_file_hashes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        self.inner
            .image_file_hashes()
            .map(|h| u128_bytes_to_py(py, h))
            .transpose()
    }

    /// Per-point maximum keypoint feature size in pixels ``(M,)``, derived from
    /// each observation's projected patch frame (the same size the Track View
    /// reports). ``None`` unless :attr:`feature_source` is ``"embedded_patches"``
    /// — a ``sift_files`` reconstruction has no inline patch frames, so read the
    /// per-image ``.sift`` affine shapes instead. A point with no patch, or whose
    /// observations all project degenerately, reports ``0.0``.
    fn max_embedded_feature_size_per_point<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner
            .max_embedded_feature_size_per_point()
            .map(|v| PyArray1::from_vec(py, v))
    }

    // ── Point data array getters ─────────────────────────────────────

    /// 3D point positions, shape `(M, 3)`.
    ///
    /// For a finite point this is its Euclidean position; for a point at
    /// infinity (`w == 0`) it is a unit-length direction. Use
    /// `point_is_at_infinity` to disambiguate the two, or `positions_xyzw` for
    /// the unambiguous homogeneous form.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cached(py, &self.cache.positions, || {
            array_from_rows(
                self.inner
                    .point_set
                    .points
                    .iter()
                    .map(|pt| [pt.position.x, pt.position.y, pt.position.z]),
            )
        })
    }

    /// Homogeneous 3D point positions, shape `(M, 4)`.
    ///
    /// Each row is `(x, y, z, w)`: a finite point has `w == 1` with Euclidean
    /// coordinates `(x, y, z)`; a point at infinity has `w == 0` with a
    /// unit-length direction `(x, y, z)`. This is the canonical form: it is
    /// what `clone_with_changes(positions=...)` accepts and what `.sfmr`
    /// files store.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn positions_xyzw<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        cached(py, &self.cache.positions_xyzw, || {
            array_from_rows(
                self.inner
                    .point_set
                    .points
                    .iter()
                    .map(|pt| [pt.position.x, pt.position.y, pt.position.z, pt.w]),
            )
        })
    }

    /// Boolean mask of points at infinity (`w == 0`), shape `(M,)`.
    ///
    /// Pairs with `positions` for finite-only handling, e.g.
    /// ``recon.positions[~recon.point_is_at_infinity]`` selects the Euclidean
    /// positions of just the finite points.
    ///
    /// Read-only, and the same array on each read.
    #[getter]
    fn point_is_at_infinity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        cached(py, &self.cache.point_is_at_infinity, || {
            self.inner
                .point_set
                .points
                .iter()
                .map(|pt| pt.is_at_infinity())
                .collect()
        })
    }

    /// RGB colors for 3D points, shape `(M, 3)`. Read-only, and the same
    /// array on each read.
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        cached(py, &self.cache.colors, || {
            array_from_rows(self.inner.point_set.points.iter().map(|pt| pt.color))
        })
    }

    /// Root-mean-square reprojection error of each 3D point in pixels, shape `(M,)`.
    ///
    /// Read-only, and the same array on each read until
    /// :meth:`recompute_point_errors` or :meth:`recompute_infinity_point_errors`
    /// changes the errors; the next read after either returns a new array, and
    /// an array read before keeps the errors it was read with.
    #[getter]
    fn rms_reprojection_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        cached(py, &self.cache.rms_reprojection_errors, || {
            self.inner
                .point_set
                .points
                .iter()
                .map(|pt| pt.rms_reprojection_error)
                .collect()
        })
    }

    /// Surface normals for 3D points, shape `(M, 3)`.
    ///
    /// Always returns an array; when :attr:`has_normals` is ``False`` every row
    /// is ``(0, 0, 0)`` (the reconstruction carries no normals). Read-only, and
    /// the same array on each read.
    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        cached(py, &self.cache.normals, || {
            array_from_rows(
                self.inner
                    .point_set
                    .points
                    .iter()
                    .map(|pt| [pt.normal.x, pt.normal.y, pt.normal.z]),
            )
        })
    }

    /// Whether this reconstruction carries per-point normals. When ``False``,
    /// :attr:`normals` is all-zero and no `normals_xyz` array is written.
    #[getter]
    fn has_normals(&self) -> bool {
        self.inner.point_set.has_normals
    }

    /// Per-point confidence in :attr:`normals`, shape ``(M,)`` ``uint8``, or
    /// ``None`` when this reconstruction carries no confidence information —
    /// which is *not* the same as "every normal is trustworthy".
    ///
    /// ``0`` means the corresponding normal has no data-derived support (a
    /// placeholder, e.g. a view-direction fallback); ``255`` means fully
    /// data-derived. Intermediate values are a reserved graded scale, so treat
    /// the value monotonically rather than switching on exact codes. Set it with
    /// ``clone_with_changes(normal_confidence=...)``; it is stored and written
    /// untouched.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn normal_confidence<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<u8>>> {
        view(self_, |r| {
            r.point_set
                .normal_confidence
                .as_deref()
                .map(ArrayView1::from)
        })
    }

    /// Each point's view-direction coefficients, shape ``(N, 3)`` float32,
    /// in stops: along the unit vectors of its patch frame's ``u`` and ``v``
    /// and along its outward normal ``normalize(u x v)``. The point's patch is
    /// their dot product with ``d`` stops brighter from the unit direction
    /// ``d``, from the point to the camera's centre in that frame. A row is
    /// ``(0, 0, 0)`` where :attr:`point_view_direction_status` says the
    /// point's term is not fitted, and every row is where the reconstruction
    /// holds none.
    ///
    /// An edit that turns a patch frame turns the coefficients with it, so
    /// they are held to float32 precision; a file stores float16. The figures
    /// they were fitted under are
    /// ``colour_model["calibration"]["view_direction_term"]``. Set both
    /// columns with ``clone_with_changes(point_view_direction_coefficients=...,
    /// point_view_direction_status=...)``. Read-only, and the same array on
    /// each read.
    #[getter]
    fn point_view_direction_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        cached(py, &self.cache.point_view_direction_coefficients, || {
            self.inner
                .point_set
                .view_direction_term_columns()
                .coefficients
        })
    }

    /// Whether each point has a view-direction term, shape ``(N,)`` uint8:
    /// ``0`` not fitted and ``1`` fitted. A point at
    /// infinity, and one whose patch frame gives no normal, is not fitted.
    /// Read-only, and the same array on each read. See
    /// :attr:`point_view_direction_coefficients`.
    #[getter]
    fn point_view_direction_status<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        cached(py, &self.cache.point_view_direction_status, || {
            self.inner.point_set.view_direction_term_columns().status
        })
    }

    /// What the solve owns of each point, shape ``(N,)`` ``uint8``, or ``None``
    /// when this reconstruction constrains no point -- which is every point
    /// free.
    ///
    /// ``0`` is free (the solve owns the point outright), ``1`` is ranged (the
    /// caller owns the distance in :attr:`constraint_distances`, the solve owns the
    /// direction) and ``2`` is held (the caller owns the whole coordinate) --
    /// the numbering ``sfmtool.fileio.POINT_CONSTRAINT_NAMES`` labels,
    /// whichever legend the file this was loaded from stored its own column on.
    /// The three constraint columns travel as a set: set them with
    /// ``clone_with_changes(point_constraints=..., constraint_distances=...,
    /// constraint_reference_images=...)``, and they are stored and written untouched.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is. So are the other two.
    #[getter]
    fn point_constraints<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<u8>>> {
        view(self_, |r| {
            r.point_set
                .point_constraints
                .as_ref()
                .map(|c| ArrayView1::from(&c.point_constraints))
        })
    }

    /// The distance each ranged point sits at from its reference, shape
    /// ``(N,)`` ``float64``, or ``None`` when this reconstruction constrains no
    /// point.
    ///
    /// A strictly positive distance in scene units, or ``+inf`` where the point is
    /// a direction; ``NaN`` on every free and held row. See :attr:`point_constraints`.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn constraint_distances<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<f64>>> {
        view(self_, |r| {
            r.point_set
                .point_constraints
                .as_ref()
                .map(|c| ArrayView1::from(&c.constraint_distances))
        })
    }

    /// The image each finite distance is measured from, shape ``(N,)``
    /// ``uint32``, or ``None`` when this reconstruction constrains no point.
    ///
    /// The distance runs from that image's camera centre at whatever pose the
    /// reader holds. ``0xFFFFFFFF`` marks a row that names no image: every free
    /// and held point, and a ranged point at an infinite distance. See
    /// :attr:`point_constraints`.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn constraint_reference_images<'py>(
        self_: &Bound<'py, Self>,
    ) -> Option<Bound<'py, PyArray1<u32>>> {
        view(self_, |r| {
            r.point_set
                .point_constraints
                .as_ref()
                .map(|c| ArrayView1::from(&c.constraint_reference_images))
        })
    }

    /// The attached oriented-patch cloud, or ``None`` when this reconstruction
    /// carries no patch data. The returned cloud is a copy (geometry only;
    /// bitmaps, if stored, are not loaded into the cloud). Raises ``ValueError``
    /// when the patch frame columns are not one row per point.
    #[getter]
    fn patches(&self) -> PyResult<Option<crate::PyPatchCloud>> {
        let cloud = sfmtool_core::patch::PatchCloud::from_stored_patch_frames(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("patches: {e}")))?;
        Ok(cloud.map(|inner| crate::PyPatchCloud { inner }))
    }

    /// The per-3D-point RGBA patch bitmaps as a ``(N, R, R, 4)`` uint8 array, or
    /// ``None`` when none are stored. Rows for points with no patch are zero; the
    /// alpha channel holds a per-pixel cross-view agreement confidence. Attach via
    /// ``clone_with_changes(patch_bitmaps=…)`` (the patch frame must be present).
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is. The column is shared with every
    /// reconstruction made from this one that kept its bitmaps.
    #[getter]
    fn patch_bitmaps<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray4<u8>>> {
        view(self_, |r| {
            r.point_set
                .patch_bitmaps_y_x_rgba
                .as_deref()
                .map(|b| b.view())
        })
    }

    /// The height field of the patch surface as an ``(N, R, R)`` int8 array,
    /// one code per texel of each point's patch square: ``-128`` for an
    /// excluded texel, otherwise a height along the patch frame's normal in
    /// half-extents, ``h = code * (32 + |code|) / 20193``. ``None`` when the
    /// reconstruction holds no patch surface. A point with no patch surface
    /// (no patch, or a degenerate frame) has a zero row.
    ///
    /// A read-only view of the column this object holds, like
    /// :attr:`patch_bitmaps`. Set it with ``clone_with_changes(patch_height_codes_y_x=...,
    /// patch_visibility_y_x_bits=..., patch_surface_status=...)``. Every pass
    /// that drops or reorders points moves each row with its point; one that
    /// changes a patch frame carries a measured patch's row into the new
    /// frame or leaves the patch unmeasured, every texel included at height
    /// ``0`` (:attr:`patch_surface_status`).
    #[getter]
    fn patch_height_codes_y_x<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray3<i8>>> {
        view(self_, |r| {
            r.point_set
                .patch_surface
                .as_deref()
                .map(|s| s.height_codes_y_x.view())
        })
    }

    /// The visibility bits of the patch surface as an ``(M, B)`` uint8 array,
    /// ``B = ceil(R * R / 8)``: per observation, one bit per texel of its
    /// point's patch square, ``1`` where its photograph shows the surface,
    /// packed in texel order ``y * R + x``, least significant bit first.
    /// ``None`` when the reconstruction holds no patch surface.
    ///
    /// A read-only view of the column this object holds. Every pass that
    /// drops or reorders observations moves each row with its observation; a
    /// new observation, and every observation of an unmeasured patch, has
    /// the default row, ``1`` at every included texel.
    #[getter]
    fn patch_visibility_y_x_bits<'py>(
        self_: &Bound<'py, Self>,
    ) -> Option<Bound<'py, PyArray2<u8>>> {
        view(self_, |r| {
            r.point_set
                .patch_surface
                .as_deref()
                .map(|s| s.visibility_y_x_bits.view())
        })
    }

    /// The status of the patch surface as an ``(N,)`` uint8 array: ``1``
    /// where a point's rows state a measured surface, ``0`` where the point
    /// is unmeasured, its patch the flat square of its frame with the default
    /// rows (every code ``0`` and every bit ``1``, or zero rows for a point
    /// with no patch surface). ``None`` when the reconstruction holds no
    /// patch surface.
    ///
    /// A read-only view of the column this object holds. Every pass that
    /// drops or reorders points moves each status with its point; one that
    /// changes a patch frame keeps an unmeasured patch unmeasured, and leaves
    /// a measured one unmeasured only where its surface cannot be carried
    /// into the new frame.
    #[getter]
    fn patch_surface_status<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<u8>>> {
        view(self_, |r| {
            r.point_set
                .patch_surface
                .as_deref()
                .map(|s| s.status.view())
        })
    }

    /// The edge ``R`` a render of the patch bitmaps uses where its caller
    /// names no resolution, as ``PatchCloud.render_bitmaps`` and
    /// ``PatchCloud.refine_keypoints`` take ``resolution=None``: the patch
    /// surface's resolution where the reconstruction holds one, else 24.
    #[getter]
    fn default_bitmap_resolution(&self) -> u32 {
        self.inner.point_set.default_bitmap_resolution()
    }

    /// The edge ``R`` of the patch surface's texel grid, or ``None`` when the
    /// reconstruction holds no patch surface.
    #[getter]
    fn patch_surface_resolution(&self) -> Option<usize> {
        self.inner.point_set.patch_surface().map(|s| s.resolution)
    }

    /// The edge ``R`` of the stored ``(P, R, R, 4)`` patch bitmaps, or ``None``
    /// when the reconstruction carries none.
    #[getter]
    fn patch_bitmap_resolution(&self) -> Option<usize> {
        self.inner
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_deref()
            .map(|b| b.shape()[1])
    }

    // ── Track data array getters ─────────────────────────────────────

    /// Image indexes for track observations, shape `(K,)`. Read-only, and the
    /// same array on each read.
    #[getter]
    fn track_image_indexes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        cached(py, &self.cache.track_image_indexes, || {
            self.inner
                .point_set
                .tracks
                .iter()
                .map(|t| t.image_index)
                .collect()
        })
    }

    /// Feature indexes for track observations, shape `(K,)`, or ``None`` unless
    /// :attr:`feature_source` is ``"sift_files"`` (an ``embedded_patches``
    /// reconstruction has none; use :attr:`keypoints_xy` instead).
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn track_feature_indexes<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray1<u32>>> {
        view(self_, |r| r.feature_indexes().map(ArrayView1::from))
    }

    /// 3D point indexes for track observations, shape `(K,)`. Read-only, and
    /// the same array on each read.
    #[getter]
    fn track_point_indexes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        cached(py, &self.cache.track_point_indexes, || {
            self.inner
                .point_set
                .tracks
                .iter()
                .map(|t| t.point_index)
                .collect()
        })
    }

    /// Observation counts per 3D point, shape `(M,)`.
    ///
    /// A read-only view of the column this object holds: it copies nothing,
    /// and keeps the object alive while it is.
    #[getter]
    fn observation_counts<'py>(self_: &Bound<'py, Self>) -> Bound<'py, PyArray1<u32>> {
        view(self_, |r| {
            Some(ArrayView1::from(&r.point_set.observation_counts))
        })
        .expect("the observation counts are always present")
    }

    /// RGB thumbnails for each image, shape
    /// `(N, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)`, or ``None`` for a
    /// reconstruction without them (a load never fills them in).
    ///
    /// A read-only view of the thumbnails this object holds: it copies
    /// nothing, and keeps the object alive while it is. The buffer is shared
    /// with every reconstruction made from this one that did not replace its
    /// thumbnails.
    #[getter]
    fn thumbnails_y_x_rgb<'py>(self_: &Bound<'py, Self>) -> Option<Bound<'py, PyArray4<u8>>> {
        // Through the `Arc`: the view must point at the array itself, not at
        // the pointer that owns it.
        view(self_, |r| {
            r.image_set.thumbnails_y_x_rgb.as_deref().map(|t| t.view())
        })
    }

    // ── Depth data getters ───────────────────────────────────────────

    /// Depth statistics as a Python dict (serialized via JSON).
    #[getter]
    fn depth_statistics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.image_set.depth_statistics)
    }

    /// Depth histogram counts, shape `(N, num_buckets)`. Read-only, and the
    /// same array on each read.
    #[getter]
    fn depth_histogram_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let array = self
            .cache
            .depth_histogram_counts
            .get_or_try_init(py, || -> PyResult<_> {
                let rows = &self.inner.image_set.depth_histogram_counts;
                let buckets = rows.first().map_or(0, Vec::len);
                if let Some(row) = rows.iter().find(|row| row.len() != buckets) {
                    return Err(PyValueError::new_err(format!(
                        "depth histograms of {} and {buckets} buckets in one reconstruction",
                        row.len()
                    )));
                }
                let flat = rows.concat();
                let array = Array2::from_shape_vec((rows.len(), buckets), flat)
                    .expect("every row has the first row's bucket count");
                Ok(read_only(array.into_pyarray(py)).unbind())
            })?;
        Ok(array.bind(py).clone())
    }

    /// Return a new reconstruction containing only the images at
    /// `image_indices` (0-based, in the given order).
    ///
    /// Observations referencing removed images are dropped. Frames with no
    /// kept image are dropped; rig and sensor definitions are preserved.
    ///
    /// If ``drop_orphaned_points`` is true, 3D points with zero remaining
    /// observations are removed and point IDs are remapped. Otherwise, all
    /// 3D points are kept (some may have zero observations).
    ///
    /// Each point's kept observations are sorted by their new image index, so
    /// a reordered ``image_indices`` still gives tracks in image order, and
    /// every per-observation column moves with its observation.
    ///
    /// Each kept point's :attr:`reference_observations` entry moves with its
    /// observation to the observation's place in the shortened track. A point
    /// whose reference observation was in a dropped image gets ``-1`` and
    /// keeps its patch bitmap, which is then the render of an observation the
    /// point no longer has.
    ///
    /// A stored distance's endpoint in a dropped image moves to a kept image
    /// that reads the same place, and the distance is dropped where there is
    /// none. A stored edge's vertex moves the same way, and is dropped where
    /// there is none; an edge left with fewer than two vertices is dropped whole.
    /// :meth:`subset_by_image_indices_with_report` says how many.
    #[pyo3(signature = (image_indices, drop_orphaned_points=false))]
    fn subset_by_image_indices(
        &self,
        image_indices: PyReadonlyArray1<u32>,
        drop_orphaned_points: bool,
    ) -> PyResult<Self> {
        let indices = to_contiguous!(image_indices);
        let filtered = self
            .inner
            .subset_by_image_indices(&indices, drop_orphaned_points)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self::new(filtered))
    }

    /// :meth:`subset_by_image_indices`, with what it did to the stored
    /// annotations: a tuple of the new reconstruction and a dict with one dict
    /// per kind, ``distances`` and ``edges``.
    ///
    /// ``distances`` holds ``endpoints_moved``, the number of the kept
    /// distances' endpoints that were in a dropped image and are now in a kept
    /// one that reads the same place, and ``distances_dropped``, the number of
    /// distances dropped because an endpoint in a dropped image had none to move
    /// to. ``edges`` holds ``vertices_moved``, the number of the edges' vertices
    /// that were in a dropped image and are now in a kept one that sees the
    /// same place; ``vertices_dropped``, the number the result no longer holds,
    /// those of the edges dropped whole included; and ``edges_dropped``, the
    /// number of edges dropped whole because fewer than two of their vertices
    /// were left. All are 0 for a reconstruction that stores none of the kind.
    /// ``text`` in each says the same in the words of SfM Explorer's Action Log
    /// (``distances: 1 endpoint moved to another image``,
    /// ``edges: 3 of 4 vertices moved to other images, 1 dropped``), and is
    /// ``None`` where the counts are 0.
    #[pyo3(signature = (image_indices, drop_orphaned_points=false))]
    fn subset_by_image_indices_with_report<'py>(
        &self,
        py: Python<'py>,
        image_indices: PyReadonlyArray1<u32>,
        drop_orphaned_points: bool,
    ) -> PyResult<(Self, Bound<'py, PyDict>)> {
        let indices = to_contiguous!(image_indices);
        let (filtered, report) = self
            .inner
            .subset_by_image_indices_with_report(&indices, drop_orphaned_points)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let distances = PyDict::new(py);
        distances.set_item("endpoints_moved", report.distances.endpoints_moved)?;
        distances.set_item("distances_dropped", report.distances.distances_dropped)?;
        distances.set_item("text", report.distances.text(&self.inner))?;
        let edges = PyDict::new(py);
        edges.set_item("vertices_moved", report.edges.vertices_moved)?;
        edges.set_item("vertices_dropped", report.edges.vertices_dropped)?;
        edges.set_item("edges_dropped", report.edges.edges_dropped)?;
        edges.set_item("text", report.edges.text(&self.inner))?;
        let dict = PyDict::new(py);
        dict.set_item("distances", distances)?;
        dict.set_item("edges", edges)?;
        Ok((Self::new(filtered), dict))
    }

    /// Filter 3D points by a boolean mask, returning a new reconstruction.
    ///
    /// Points where `mask[i]` is `true` are kept. Tracks are filtered and
    /// remapped to contiguous point IDs. Image data is copied unchanged. Each
    /// kept point keeps its :attr:`reference_observations` entry and its patch
    /// bitmap, since its track is unchanged.
    fn filter_points_by_mask(&self, mask: PyReadonlyArray1<bool>) -> PyResult<Self> {
        let mask_slice = to_contiguous!(mask);
        if mask_slice.len() != self.inner.point_set.points.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "mask length ({}) must match point count ({})",
                mask_slice.len(),
                self.inner.point_set.points.len()
            )));
        }
        let filtered = self.inner.filter_points_by_mask(&mask_slice);
        Ok(Self::new(filtered))
    }

    /// Compute per-observation reprojection errors for a single image.
    ///
    /// Projects each observed 3D point through the camera and returns the
    /// pixel distance between projected and observed positions. The observed
    /// positions come from the inline `keypoints_xy` column when the
    /// reconstruction has one, and otherwise from the image's `.sift` file.
    ///
    /// Returns a `(K, 2)` array with one row per observation of the image.
    /// Column 1 is the reprojection error in pixels; points behind the camera
    /// produce NaN. Column 0 is the observation's feature index for a
    /// `sift_files` reconstruction, and its row in the track arrays for an
    /// `embedded_patches` one, which has no feature indexes.
    fn compute_observation_reprojection_errors<'py>(
        &self,
        py: Python<'py>,
        image_index: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if image_index >= self.inner.image_count() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "image_index {} out of range (image_count={})",
                image_index,
                self.inner.image_count()
            )));
        }
        let results = self
            .inner
            .compute_observation_reprojection_errors(image_index)
            .map_err(os_err)?;

        let n = results.len();
        let mut flat = Vec::with_capacity(n * 2);
        for (feat_idx, error) in &results {
            flat.push(*feat_idx as f32);
            flat.push(*error);
        }
        let arr = ndarray::Array2::from_shape_vec((n, 2), flat).map_err(value_err)?;
        Ok(arr.into_pyarray(py))
    }

    /// Recompute per-point root-mean-square reprojection errors from scratch.
    ///
    /// Reprojects every observed point through its camera and measures the
    /// pixel distance to the observation's keypoint, read from the inline
    /// ``keypoints_xy`` column when the reconstruction has one and otherwise
    /// from the images' ``.sift`` files. Each point's error is set to the root
    /// mean square of those distances. A point at infinity projects its
    /// bearing; an observation the camera cannot image (a point behind it) is
    /// left out, and a point with none left gets ``0.0``.
    ///
    /// This replaces any errors read from COLMAP/GLOMAP binary files,
    /// ensuring errors are always in pixel coordinates. A writer that changes
    /// a reconstruction's keypoints, tracks, cameras, poses or positions
    /// through :meth:`clone_with_changes` calls this on the result.
    fn recompute_point_errors(&mut self) -> PyResult<()> {
        // Cleared first: a call that fails part way may have changed some of
        // the errors.
        self.cache.rms_reprojection_errors = PyOnceLock::new();
        self.inner.recompute_point_errors().map_err(os_err)
    }

    /// Recompute root-mean-square reprojection errors for points at infinity only.
    ///
    /// Finite points keep their existing errors. Reads `.sift` files only for
    /// images that observe a point at infinity. For a reconstruction whose
    /// points at infinity were set by hand or by a pass that leaves their
    /// errors as they were; ``classify_points_at_infinity`` recomputes the
    /// errors of the points it changes itself.
    fn recompute_infinity_point_errors(&mut self) -> PyResult<()> {
        self.cache.rms_reprojection_errors = PyOnceLock::new();
        self.inner.recompute_infinity_point_errors().map_err(os_err)
    }

    /// Apply an SE(3) similarity transform to this reconstruction.
    ///
    /// Transforms all 3D point positions and camera poses. Returns a new
    /// reconstruction; the original is unchanged.
    fn apply_transform(&self, transform: &crate::PySe3Transform) -> Self {
        Self::new(self.inner.apply_se3_transform(&transform.inner))
    }

    /// Convert this ``sift_files`` reconstruction into an ``embedded_patches`` one
    /// **without photometric adaptation**, returning a new reconstruction.
    ///
    /// Each point gets a ``(u, v)`` patch frame from the chosen ``normal`` /
    /// ``extent`` policy (no normal refinement) — finite points get a planar
    /// surfel frame, points at infinity a tangent-sphere frame around their
    /// direction (normal ``normalize(-d)``), so the point set is preserved; each
    /// observation's inline ``keypoints_xy`` is copied verbatim from its
    /// ``.sift`` feature; and each
    /// image's ``image_file_hashes`` entry is read from the ``.sift`` metadata
    /// (``image_file_xxh128`` — a minimal metadata read). The ``.sift`` files must
    /// still be present where the reconstruction was created.
    ///
    /// The result stores no patch bitmaps and keeps each point's
    /// :attr:`reference_observations` entry, so a later render renders a point
    /// from its reference and runs the reference-view rule only for a point at
    /// ``-1``. An input without the column (no patch frames) gives every point
    /// ``-1``.
    ///
    /// Args:
    ///     normal: Patch-frame normal policy — ``"mean_viewing"`` (default; mean
    ///         direction to the observing cameras), ``"stored"``, or
    ///         ``"geometric"`` (local PCA fit over ``k_neighbors`` points).
    ///     k_neighbors: Neighbor count for the ``"geometric"`` policy.
    ///     extent: Half-size policy — ``"feature_size"`` (default; ``extent_value``
    ///         × each observation's keypoint scale), ``"fixed"``,
    ///         ``"relative_spacing"``, or ``"pixel_radius"``.
    ///     extent_value: The scalar for the chosen extent policy (a half-extent;
    ///         default 7.5, so the full patch edge is ``15 ×`` the feature size,
    ///         the size ``sfm xform --to-embedded-patches``, ``sfm
    ///         embed-patches`` and the viewer's conversion use).
    ///     pixel_reduce: View reduce for ``"pixel_radius"``.
    ///     feature_reduce: View reduce for ``"feature_size"``.
    #[pyo3(signature = (
        *, normal="mean_viewing", k_neighbors=12, extent="feature_size",
        extent_value=7.5, pixel_reduce="min", feature_reduce="median"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn to_embedded_patches(
        &self,
        normal: &str,
        k_neighbors: usize,
        extent: &str,
        extent_value: f64,
        pixel_reduce: &str,
        feature_reduce: &str,
    ) -> PyResult<Self> {
        let normal = match normal {
            "stored" => PatchNormal::Stored,
            "mean_viewing" | "mean" => PatchNormal::MeanViewing,
            "geometric" => PatchNormal::Geometric { k_neighbors },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown normal policy: {other:?} (expected stored|mean_viewing|geometric)"
                )))
            }
        };
        let extent = match extent {
            "fixed" => PatchExtent::Fixed(extent_value),
            "relative_spacing" => PatchExtent::RelativeToSpacing(extent_value),
            "pixel_radius" => PatchExtent::PixelRadius {
                radius_px: extent_value,
                across: parse_view_reduce(pixel_reduce)?,
            },
            "feature_size" => PatchExtent::FeatureSize {
                factor: extent_value,
                across: parse_view_reduce(feature_reduce)?,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown extent policy: {other:?} \
                     (expected fixed|relative_spacing|pixel_radius|feature_size)"
                )))
            }
        };
        // The core call reports its stages to a `Progress` and can be asked to
        // stop through it; the bindings pass `Progress::none()`, so the
        // Python-visible signature is unchanged.
        let inner = self
            .inner
            .to_embedded_patches(normal, extent, &Progress::none())
            .map_err(value_err)?;
        Ok(Self::new(inner))
    }

    /// This reconstruction holding patch surfaces, every point unmeasured,
    /// as a new reconstruction.
    ///
    /// Each point with a patch surface gets the default rows (every texel
    /// included at height ``0``, every visibility bit of its observations
    /// ``1``), and a point with no patch surface zero rows, at the stored
    /// bitmaps' resolution, or at :attr:`default_bitmap_resolution` without
    /// stored bitmaps. In this mode the op ``refine_all_normals`` with
    /// ``masked_plane_normal`` stores each surface it measures.
    /// ``progress``, a :class:`sfmtool.progress.Progress`, receives the phases
    /// ``patch frames``, with a count of ``points`` that climbs toward the
    /// point count, and ``rows``; cancelling it stops the call. The call runs
    /// with the GIL released, and Ctrl+C, or an exception ``on_event``
    /// raises, stops it and is raised from it.
    ///
    /// Raises:
    ///     ValueError: The reconstruction has no patch frames (embed its
    ///         patches first, with :meth:`to_embedded_patches`), or already
    ///         holds patch surfaces.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (*, progress = None))]
    fn to_patch_surfaces(
        &self,
        py: Python<'_>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Self> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        // The conversion reports from the thread it runs on.
        let inner = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.to_patch_surfaces(p)
        })?
        .map_err(reconstruction_err)?;
        Ok(Self::new(inner))
    }

    /// This reconstruction holding no patch surfaces, as a new
    /// reconstruction: every height field, status and visibility row is
    /// discarded, **measured surfaces with them**, and each patch is its flat
    /// square again.
    ///
    /// A measured point's stored bitmap and readings were made through its
    /// surface. With ``images`` (one decoded image per image of the
    /// reconstruction, or an :class:`ImagePyramidSet`) each such point's
    /// bitmap, colour and observation readings are rendered and read again
    /// on its flat square; without them the patch bitmap column is dropped,
    /// the reference observations kept, and those points' readings cleared to
    /// nothing measured. Every other point keeps its rows. ``progress``, a
    /// :class:`sfmtool.progress.Progress`, receives a count of ``patches``
    /// that climbs toward the count of points rendered again; cancelling it
    /// stops the call. The call runs with the GIL released, and Ctrl+C, or
    /// an exception ``on_event`` raises, stops it and is raised from it.
    ///
    /// Returns ``(SfmrReconstruction, how)``, ``how`` being
    /// ``"nothing_else"`` where no point was measured or the reconstruction
    /// stores neither bitmaps nor readings, ``"rendered_again"`` or
    /// ``"cleared"``.
    ///
    /// Raises:
    ///     ValueError: The reconstruction holds no patch surfaces.
    ///     OSError: A photograph could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (images = None, *, progress = None))]
    fn drop_patch_surfaces(
        &self,
        py: Python<'_>,
        images: Option<&Bound<'_, PyAny>>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, &'static str)> {
        use crate::progress::{run, Watch};
        use sfmtool_core::camera::sampler::RegionPool;
        use sfmtool_core::reconstruction::DroppedSurfaces;

        let posed = crate::patches::views::PosedViews::from_reconstruction(&self.inner);
        let pyramids = images
            .map(|images| crate::patches::views::resolve_pyramids(&posed, images))
            .transpose()?;
        let views = pyramids
            .as_ref()
            .map(|pyramids| crate::bench::views_of(&posed, pyramids));
        let recon = &self.inner;
        // The points are rendered and read again on the rayon pool.
        let (inner, how) = run(py, progress.as_deref(), Watch::Polled, |p| {
            recon.drop_patch_surfaces(views.as_deref(), &RegionPool::for_kernel_call(), p)
        })?
        .map_err(reconstruction_err)?;
        let how = match how {
            DroppedSurfaces::NothingElse => "nothing_else",
            DroppedSurfaces::RenderedAgain => "rendered_again",
            DroppedSurfaces::Cleared => "cleared",
        };
        Ok((Self::new(inner), how))
    }

    /// Calibrate the colour model jointly, every image's record and every
    /// camera's vignetting together, from this reconstruction's own tracks,
    /// and return a new reconstruction holding the result, with the report.
    ///
    /// Each point with a patch frame and at least ``min_observations`` views
    /// is rendered in every view at its stored keypoint, each view's gain
    /// against the point's other views is measured, and the model is fitted
    /// to those gains in rounds; a held-out half of the points decides which
    /// images are calibrated and measures the held-out leftover, and fits
    /// that each leave out a group of photographs decide which cameras keep
    /// a vignetting curve and a response. The reconstruction returned holds the
    /// model, each calibrated record's standard error and the calibration
    /// record, which replace whatever model this one held; this one is
    /// unchanged. The calibration record holds the colour test read through
    /// the model from the same images, at the defaults of
    /// :meth:`clear_inconsistent_colour`, which that step and the
    /// masked-plane normal then judge by. Too little data is a result, not an
    /// error: a calibration that calibrates no image stores the identity model
    /// (``specs/core/reconstruction/colour-model.md``).
    ///
    /// ``images`` is one decoded image per image of the reconstruction, or
    /// an :class:`ImagePyramidSet`, as :meth:`drop_patch_surfaces` takes
    /// them. ``left_out_views`` is a ``(M,)`` bool array, one entry per
    /// observation of this reconstruction in its track order: an observation
    /// it marks takes no part in the calibration, as if this reconstruction
    /// did not hold it, nor in the colour test stored with it. ``None`` leaves
    /// none out. Any other keyword left ``None`` takes the Rust default:
    /// ``min_observations`` 3 (at least 2), ``min_texels`` 20 (at least 1),
    /// ``trim_share`` 0.8 (in ``(0, 1]``), ``max_rounds`` 20 (at least 1),
    /// ``tolerance_stops`` 0.003 (finite, 0 or more) and ``sampler``
    /// ``"per_view"`` (or ``"bilinear"``, ``"bilinear_mip"``,
    /// ``"anisotropic"``). ``progress``, a :class:`sfmtool.progress.Progress`,
    /// receives the phases ``render tiles``, with a count of ``points``, and
    /// ``fit colour model``, with a count of ``fits`` up to 32 and, inside it
    /// where points have view-direction terms, ``settle direction terms`` with
    /// a count of ``repeats``, then
    /// ``read noise floors`` and ``read null views`` of the colour test, each
    /// with a count of ``points``; cancelling it stops the call. The points are rendered in parallel with the GIL
    /// released, while the calling thread takes the GIL every 50 ms to run
    /// Python's signal handlers and deliver the events, so Ctrl+C, or an
    /// exception ``on_event`` raises, stops the call and is raised from it.
    ///
    /// Returns ``(SfmrReconstruction, report)``. The report is a dict:
    /// ``state`` (``"calibrated"`` or ``"not_calibrated"``),
    /// ``calibrated_image_count``, ``image_calibrated`` (``(N,)`` bool),
    /// ``image_connected_sets`` (``(N,)`` uint32),
    /// ``image_observation_counts`` (``(N,)`` uint32, the views of each image
    /// used), ``image_exposure_offset_standard_errors_stops`` and
    /// ``image_channel_offset_standard_errors_stops`` (``(N,)`` float32 each,
    /// the standard errors of each image's exposure offset and of each of its
    /// channel offsets, ``inf`` for an image with no used view that has a
    /// gain in every channel beside another such view of its point),
    /// ``point_count``,
    /// ``observation_count``, ``common_texel_count``,
    /// ``clipped_texel_count``, ``held_out_leftover_stops_rgb`` (three
    /// floats, ``nan`` when nothing was calibrated),
    /// ``held_out_leftover_common_stops``,
    /// ``held_out_leftover_chromatic_stops``,
    /// ``held_out_leftover_levels_rgb`` (three floats, the held-out leftover
    /// in stored levels, ``nan`` when nothing was calibrated),
    /// ``held_out_view_spread_common_stops`` and
    /// ``held_out_view_spread_chromatic_stops`` (the spread of one view's
    /// own error in stops, the leftover's two parts without the noise of the
    /// views each view is read against, ``nan`` when nothing was calibrated),
    /// ``held_out_record_variance_ratio_common`` and
    /// ``held_out_record_variance_ratio_chromatic`` (the variance the errors
    /// of the half fits' image records add to the part of a held-out residual
    /// common to the channels and to its chromatic part, over the part's
    /// variance without them, ``nan`` when nothing was calibrated; equal
    /// where no point has a view-direction term),
    /// ``view_direction_term`` (the figures the points' view-direction terms
    /// were fitted under, a dict with the keys of
    /// ``colour_model["calibration"]["view_direction_term"]``, or ``None``
    /// where no point has one; the terms are
    /// :attr:`point_view_direction_coefficients` of the reconstruction),
    /// ``uncorrected_spread_stops_rgb``, ``rounds`` (the rounds the fit on
    /// every point that gave the model ran), ``converged`` (whether that fit
    /// met ``tolerance_stops`` rather than ending on ``max_rounds`` short of
    /// it, which holds no response where it did not; ``True`` when nothing
    /// was calibrated), ``keep_passes`` (how many passes judged the
    /// vignetting and the responses: 1, or 2 where the first dropped a term
    /// and kept another, so the terms kept were judged again without it; 0
    /// where nothing was fitted), ``judged_fit_returned`` (whether the terms
    /// kept were judged in the fit that gave the model),
    /// ``camera_keeps_vignetting`` (``(C,)`` bool),
    /// ``camera_covered_radii`` (``(C,)`` float32),
    /// ``camera_vignetting_log2_gains_at_covered_radii_rgb`` (``(C, 3)``
    /// float32, the value at the covered radius, per channel in stops, of
    /// the curve the keep rule judged),
    /// ``camera_vignetting_standard_errors_stops_rgb`` (``(C, 3)`` float32,
    /// its standard errors by the jackknife over groups of photographs;
    /// ``inf`` for a camera whose views are in fewer than four groups),
    /// ``camera_vignetting_f_values`` and ``camera_vignetting_p_values``
    /// (``(C,)`` float32, ``F`` of the three values taken together and its
    /// ``p``; ``0`` and ``1`` for a camera in fewer than four groups; a
    /// camera keeps its vignetting where ``p`` is under 0.05; the four are
    /// ``nan`` for a camera with no data and for every camera when nothing
    /// was calibrated), ``camera_vignetting_reasons`` (a list with one
    /// entry per camera: ``None`` for a camera that keeps its vignetting,
    /// and otherwise a dict whose ``reason`` is ``"no_data"``,
    /// ``"not_converged"`` (a fit that judged its curve did not meet
    /// ``tolerance_stops`` in ``max_rounds``) or ``"not_determined"`` (with
    /// ``f``, ``p``, ``max_p`` and ``standard_errors_stops_rgb``: ``p`` is
    /// not under ``max_p``, 0.05)),
    /// ``camera_response_coefficients`` (``(C,)`` float32, each camera's
    /// response coefficient in stops, ``0`` where it is not calibrated),
    /// ``camera_response_covered_levels`` (``(C,)`` float32, on the stored
    /// scale), ``camera_response_log2_gains_at_covered_levels`` (``(C,)``
    /// float32, each camera's ``log2_response`` at its covered level, in
    /// stops), ``camera_response_calibrated`` (``(C,)`` bool),
    /// ``camera_response_coefficient_standard_errors`` (``(C,)`` float32,
    /// the standard error of each camera's response coefficient, by a
    /// jackknife over groups of photographs; ``inf`` for a camera whose
    /// views are in fewer than three groups, and ``nan`` for a camera the
    /// jackknife was not read for: one with no data, one refused before it,
    /// and every camera when nothing was calibrated),
    /// ``camera_response_z_values`` (``(C,)`` float32, the coefficient of
    /// the fit on every point in absolute value over that standard error,
    /// ``0`` for a zero coefficient or an infinite standard error, ``nan``
    /// where the standard error is) and ``camera_response_reasons``, a list
    /// with one entry per camera: ``None`` for a camera whose response is
    /// calibrated, and otherwise a dict whose ``reason`` is ``"no_data"``
    /// (nothing to fit a curve to), ``"not_converged"`` (a fit of its
    /// response did not meet ``tolerance_stops`` in ``max_rounds``; given to
    /// every camera whose response was kept where the fit on every point
    /// with it did not, the model then fitted with no response),
    /// ``"not_increasing"`` (a fit's curve is not strictly increasing),
    /// ``"not_better"`` (with ``levels_without`` and ``levels_with``, two
    /// floats: the camera's held-out leftover in stored levels, its three
    /// channels' residuals taken together, without and with the responses,
    /// where it is not lower with them: equal, higher or ``nan``) or
    /// ``"not_determined"`` (with ``z``, ``min_z`` and
    /// ``coefficient_standard_error``: ``z`` is under ``min_z``, 3). Its
    /// arrays are read-only.
    ///
    /// Raises:
    ///     ValueError: An option is out of its range or ``sampler`` is not a
    ///         sampler's name, ``left_out_views`` does not have one entry per
    ///         observation, the reconstruction stores no inline keypoints
    ///         (a ``sift_files`` one), or its patch frames do not agree with
    ///         its points.
    ///     TypeError: ``left_out_views`` is not a 1-D bool array.
    ///     OverflowError: A count is negative.
    ///     RuntimeError: A photograph could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (
        images,
        *,
        left_out_views = None,
        min_observations = None,
        min_texels = None,
        trim_share = None,
        max_rounds = None,
        tolerance_stops = None,
        sampler = None,
        progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate_colour_model<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        left_out_views: Option<numpy::PyReadonlyArray1<'py, bool>>,
        min_observations: Option<usize>,
        min_texels: Option<usize>,
        trim_share: Option<f32>,
        max_rounds: Option<usize>,
        tolerance_stops: Option<f32>,
        sampler: Option<&str>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Bound<'py, PyDict>)> {
        use crate::progress::{run, Watch};
        use sfmtool_core::camera::sampler::RegionPool;

        let options = crate::colour_model::calibration_options(
            min_observations,
            min_texels,
            trim_share,
            max_rounds,
            tolerance_stops,
            sampler,
        )?;
        // Refuse the settings before the photographs are decoded.
        options.validate().map_err(crate::helpers::kernel_err)?;
        let posed = crate::patches::views::PosedViews::from_reconstruction(&self.inner);
        let pyramids = crate::patches::views::resolve_pyramids(&posed, images)?;
        let views: Vec<_> = crate::bench::views_of(&posed, &pyramids)
            .into_iter()
            .map(Some)
            .collect();
        let left_out_views = left_out_views.map(|flags| flags.as_array().to_vec());
        let recon = &self.inner;
        // The points are rendered on the rayon pool.
        let (inner, calibration) = run(py, progress.as_deref(), Watch::Polled, |p| {
            recon.calibrate_colour_model(
                &views,
                left_out_views.as_deref(),
                &RegionPool::for_kernel_call(),
                &options,
                p,
            )
        })?
        .map_err(crate::helpers::kernel_err)?;
        let report = crate::colour_model::calibration_report_to_py(py, &calibration)?;
        Ok((Self::new(inner), report))
    }

    /// Calibrate the images the colour model holds as not calibrated, each
    /// against the calibrated views of the points it sees, and return a new
    /// reconstruction holding the result, with the report.
    ///
    /// The model's calibrated records and every camera's vignetting are held
    /// as they are and nothing is recentred, so everything computed through
    /// them stays as it was. An image's record is kept where the standard
    /// error of its exposure offset is below the held-out leftover common to
    /// the channels of the last joint calibration, and that of its channel
    /// offsets below its chromatic leftover; an image the data do not
    /// determine stays not calibrated. The calibration record keeps the counts, leftover and
    /// options of the last joint calibration and takes the connected set
    /// each newly calibrated image was fitted in; this reconstruction is
    /// unchanged (``specs/core/reconstruction/colour-model.md``
    /// § "Calibrating the images that are not calibrated").
    ///
    /// ``images`` and ``progress`` are as :meth:`calibrate_colour_model`
    /// takes them; the phases are ``render tiles``, with a count of
    /// ``points``, and ``fit colour records``, with a count of ``images``
    /// over those not calibrated. ``min_observations``, ``min_texels``,
    /// ``trim_share`` and ``sampler`` are as there, and a point needs
    /// ``min_observations - 1`` calibrated views, and never fewer than two,
    /// to compare an image's view with; the calibration runs no rounds, so it
    /// takes no ``max_rounds`` or ``tolerance_stops``.
    ///
    /// Returns ``(SfmrReconstruction, report)``. The report is a dict:
    /// ``image_outcomes`` (a list of ``"already_calibrated"``,
    /// ``"newly_calibrated"`` or ``"not_calibrated"``, one per image), the
    /// counts ``already_calibrated``, ``newly_calibrated`` and
    /// ``not_calibrated``, ``image_connected_sets`` (``(N,)`` uint32),
    /// ``image_observation_counts`` (``(N,)`` uint32, the views each record
    /// was fitted on), ``image_exposure_offset_standard_errors_stops`` and
    /// ``image_channel_offset_standard_errors_stops`` (``(N,)`` float32
    /// each: ``inf`` for an image not calibrated with no usable view,
    /// ``nan`` for one calibrated already), ``point_count``,
    /// ``observation_count``, ``common_texel_count``,
    /// ``clipped_texel_count``, ``held_out_leftover_common_stops`` and
    /// ``held_out_leftover_chromatic_stops``, the leftovers the images were
    /// judged against, and
    /// ``not_calibrated_reasons``, a list with one entry per image: ``None``
    /// for an image that was calibrated already or is newly calibrated, and
    /// for an image left not calibrated a dict whose ``reason`` is
    /// ``"no_comparable_view"`` (no view of it could be compared with
    /// calibrated views, and no record was fitted) or ``"standard_error"``
    /// (a standard error of its record is not below its leftover), the latter
    /// with ``part`` (``"exposure_offset"`` or ``"channel_offsets"``, the
    /// part whose standard error is furthest above its leftover, a leftover
    /// of 0 counting as furthest), ``standard_error_stops`` and
    /// ``held_out_leftover_stops`` of that part. Its arrays are read-only.
    ///
    /// Raises:
    ///     ValueError: The colour model has no calibrated image, so there is
    ///         no joint calibration to calibrate against (call
    ///         :meth:`calibrate_colour_model` first), which is refused before
    ///         ``images`` is read; or as :meth:`calibrate_colour_model`.
    ///     OverflowError: A count is negative.
    ///     RuntimeError: A photograph could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (
        images,
        *,
        min_observations = None,
        min_texels = None,
        trim_share = None,
        sampler = None,
        progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn calibrate_uncalibrated_images<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        min_observations: Option<usize>,
        min_texels: Option<usize>,
        trim_share: Option<f32>,
        sampler: Option<&str>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Bound<'py, PyDict>)> {
        use crate::progress::{run, Watch};
        use sfmtool_core::camera::sampler::RegionPool;
        use sfmtool_core::reconstruction::colour_model::UncalibratedImageCalibrationOptions;
        let d = UncalibratedImageCalibrationOptions::default();
        let options = UncalibratedImageCalibrationOptions {
            min_observations: min_observations.unwrap_or(d.min_observations),
            min_texels: min_texels.unwrap_or(d.min_texels),
            trim_share: trim_share.unwrap_or(d.trim_share),
            sampler: match sampler {
                Some(name) => crate::patches::args::parse_sampler(name)?,
                None => d.sampler,
            },
        };
        // Refuse the settings, and a model with no joint calibration to
        // calibrate against, before the photographs are decoded; the
        // operation refuses both itself.
        options.validate().map_err(crate::helpers::kernel_err)?;
        self.inner
            .can_calibrate_uncalibrated_images()
            .map_err(crate::helpers::kernel_err)?;
        let posed = crate::patches::views::PosedViews::from_reconstruction(&self.inner);
        let pyramids = crate::patches::views::resolve_pyramids(&posed, images)?;
        let views: Vec<_> = crate::bench::views_of(&posed, &pyramids)
            .into_iter()
            .map(Some)
            .collect();
        let recon = &self.inner;
        // The points are rendered on the rayon pool.
        let (inner, calibration) = run(py, progress.as_deref(), Watch::Polled, |p| {
            recon.calibrate_uncalibrated_images(&views, &RegionPool::for_kernel_call(), &options, p)
        })?
        .map_err(crate::helpers::kernel_err)?;
        let report = crate::colour_model::uncalibrated_report_to_py(py, &calibration)?;
        Ok((Self::new(inner), report))
    }

    /// Why :meth:`calibrate_uncalibrated_images` cannot run on this
    /// reconstruction, as the sentence of the ``ValueError`` it would raise
    /// before reading its images, or ``None`` where it can: the colour model
    /// has a calibrated image, and so a joint calibration to calibrate the
    /// other images against. It is the check the operation makes.
    #[getter]
    fn calibrate_uncalibrated_images_refusal(&self) -> Option<String> {
        self.inner
            .can_calibrate_uncalibrated_images()
            .err()
            .map(|e| e.to_string())
    }

    /// This reconstruction with its colour model dropped, as a new
    /// reconstruction: the identity model, every image not calibrated, every
    /// camera with no vignetting curve and no response, and no calibration
    /// record. A
    /// reconstruction that holds the identity model already comes back as
    /// it is, with its content hash.
    ///
    /// Returns ``(SfmrReconstruction, dropped)``, ``dropped`` a dict of what
    /// the model held: ``calibrated_images``, the images that were
    /// calibrated, ``cameras_with_vignetting``, the cameras that had a
    /// vignetting curve (coefficients that are not all 0 and a covered radius
    /// past the centre), and ``cameras_with_response``, the cameras whose
    /// response was calibrated.
    fn drop_colour_model<'py>(&self, py: Python<'py>) -> PyResult<(Self, Bound<'py, PyDict>)> {
        let (inner, dropped) = self.inner.drop_colour_model();
        let d = PyDict::new(py);
        d.set_item("calibrated_images", dropped.calibrated_images)?;
        d.set_item("cameras_with_vignetting", dropped.cameras_with_vignetting)?;
        d.set_item("cameras_with_response", dropped.cameras_with_response)?;
        Ok((Self::new(inner), d))
    }

    /// Clear inconsistent colour: through the colour model, find the texels
    /// where one view of a point differs in colour from what the point's
    /// other views agree on, by more than two nearly identical views of the
    /// reconstruction differ, and return a new reconstruction with the
    /// observations of the views flagged over too much of their patch
    /// retired, with the report. It writes no visibility bit. This
    /// reconstruction is unchanged
    /// (``specs/core/reconstruction/clear-inconsistent-colour.md``).
    ///
    /// A view is judged where its image is calibrated, the point has a patch
    /// frame, is not held or ranged by a constraint and has at least two such
    /// views. A view whose flagged share of its read texels is over its
    /// point's limit, ``max_flagged_share_surface`` for a point with a
    /// measured patch surface and ``max_flagged_share_flat`` for a flat
    /// point, is ``retired``, and a flagged view at or under it is
    /// ``kept_whole``, with its observation and every bit it held. A point
    /// left with fewer than two observations is dropped. Where a point's
    /// reference view has a flagged texel, the reference view is chosen
    /// again, and the stored bitmap and readings of each point whose
    /// reference changed are rendered and read again.
    ///
    /// The noise floors, the bar and the minimum region are those the colour
    /// model stores where its calibration read them at the settings given
    /// here (the ``colour_test`` of :attr:`colour_model`'s calibration), and
    /// are read from the reconstruction otherwise.
    ///
    /// ``images`` and ``progress`` are as :meth:`calibrate_colour_model`
    /// takes them; the phases are ``read noise floors`` and ``read null
    /// views`` where the test is read, and ``judge views``, each with a count
    /// of ``points``, then ``choose references`` and ``write back``.
    /// ``left_out_views`` is as :meth:`calibrate_colour_model` takes it: a view
    /// it marks is in no other view's consensus, view-direction term or
    /// noise-floor fit, and is judged itself against its point's views that
    /// are not left out. The colour model does not record which views its
    /// calibration left out, so give both calls the same ones. Any other
    /// keyword left ``None`` takes the
    /// Rust default: ``texel_quantile`` 0.9973 and ``view_quantile`` 0.99
    /// (each in ``(0, 1)``), ``max_flagged_share_surface`` 0.33 and
    /// ``max_flagged_share_flat`` 0.5 (each in ``[0, 1]``),
    /// ``min_null_pairs`` 100, ``pair_max_angle_deg`` 5 (in ``(0, 180]``),
    /// ``pair_max_scale_ratio`` 1.15 (finite, at least 1) and ``sampler``
    /// ``"per_view"`` (or ``"bilinear"``, ``"bilinear_mip"``,
    /// ``"anisotropic"``), and ``view_direction_term`` ``True``. With
    /// ``view_direction_term=True`` a view of a point the colour model stores
    /// a view-direction term for (``point_view_direction_status`` 1) is
    /// compared with its other views through three coefficients that say how
    /// the patch's brightness varies with the direction it is viewed from,
    /// fitted to those other views under the stored figures (the
    /// ``view_direction_term`` of :attr:`colour_model`'s calibration). Where
    /// no point stores a term the option changes nothing.
    ///
    /// Returns ``(SfmrReconstruction, report)``. The report is a dict:
    /// ``bar`` (the bar on ``q``, ``inf`` where no null view was read),
    /// ``min_region_texels``, ``null`` (``"near_identical_pairs"`` or
    /// ``"all_views"``, what the bar and the minimum region were read from),
    /// ``null_pair_count``, ``null_view_count``, ``noise_floors_levels``
    /// (``(3, 2)`` float32: per plane, level and two chroma, the floor that
    /// does not depend on a view's scale and the one that falls with it, in
    /// stored levels), ``noise_floors_fitted``; ``view_direction_term``
    /// (``None`` where the option is off, and otherwise a dict of
    /// ``point_count``, the points compared through coefficients,
    /// ``coefficient_spread_stops``, the stored standard deviation of a
    /// coefficient between points, and ``leftover_common_stops``, the common leftover
    /// their views were judged with: what the terms leave of the
    /// calibration's held-out view spread, without its records' errors); ``counts``, ``flat`` and
    /// ``surface``, the decisions over every view, the views of flat points
    /// and those of points with a measured surface, each a dict of
    /// ``judged``, ``clean``, ``kept_whole``, ``retired``,
    /// ``flagged``, ``not_judged`` (a dict of the count per reason),
    /// ``not_judged_total``, ``read_texels``, ``flagged_texels``,
    /// ``brighter``, ``darker`` and ``chroma``; one entry per observation of
    /// this reconstruction, in its track order: ``observation_decisions``
    /// (uint8 codes indexing ``decision_names``: ``"clean"``,
    /// ``"kept_whole"``, ``"retired"``, ``"not_judged"``),
    /// ``observation_not_judged_reasons`` (uint8 codes indexing
    /// ``not_judged_reason_names``: ``"image_not_calibrated"``,
    /// ``"no_photograph"``, ``"no_patch"``, ``"point_constrained"``,
    /// ``"too_few_calibrated_views"``, ``"no_texel_read"``; 255 for a judged
    /// view), ``observation_read_texels`` and
    /// ``observation_flagged_texels`` (uint32), ``observation_directions``
    /// (uint8 codes indexing ``direction_names``: ``"brighter"``,
    /// ``"darker"``, ``"chroma"``; 255 for a view with no flagged texel);
    /// per image, ``image_judged``, ``image_clean``, ``image_kept_whole``,
    /// ``image_retired``, ``image_flagged`` (uint32),
    /// ``image_not_judged`` (``(N, 6)`` uint32, columns in
    /// ``not_judged_reason_names`` order), ``image_read_texels`` and
    /// ``image_flagged_texels`` (uint64) and
    /// ``image_flagged_share_of_judged`` (float32); per point of this
    /// reconstruction, ``point_measured``, ``point_observations_before``,
    /// ``point_observations_after``, ``point_judged``, ``point_flagged``,
    /// ``point_retired``, ``point_reference_flagged`` and ``point_dropped``;
    /// one entry per point whose reference view had a flagged texel,
    /// ``reference_change_points``, ``reference_change_from_images``,
    /// ``reference_change_from_flagged_shares``,
    /// ``reference_change_to_images`` (int64, ``-1`` where the point has no
    /// reference left) and ``reference_change_outcomes`` (uint8 codes
    /// indexing ``reference_outcome_names``: ``"replaced_by_unflagged"``,
    /// ``"replaced_by_least_flagged"``, ``"replaced_by_not_judged"``,
    /// ``"kept"``, ``"no_reference"``); ``dropped_points`` (uint32, the
    /// points dropped in this reconstruction's numbering, ascending);
    /// ``remade`` (``"nothing_to_remake"``, ``"rendered_again"``, or
    /// ``"cleared"`` where an image had no photograph, the bitmap column was
    /// dropped and the readings of the points whose reference changed
    /// cleared); and ``changed``. Its arrays are read-only.
    ///
    /// Raises:
    ///     ValueError: An option is out of its range or ``sampler`` is not a
    ///         sampler's name; the colour model has no calibrated image
    ///         (calibrate it first with :meth:`calibrate_colour_model`) or
    ///         the reconstruction stores no inline keypoints, which are
    ///         refused before ``images`` is read; ``images`` is not one
    ///         image per image; ``left_out_views`` does not have one entry per
    ///         observation; or the patch frames do not agree with the
    ///         points.
    ///     TypeError: ``left_out_views`` is not a 1-D bool array.
    ///     OverflowError: A count is negative.
    ///     RuntimeError: A photograph could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (
        images,
        *,
        left_out_views = None,
        texel_quantile = None,
        view_quantile = None,
        max_flagged_share_surface = None,
        max_flagged_share_flat = None,
        min_null_pairs = None,
        pair_max_angle_deg = None,
        pair_max_scale_ratio = None,
        sampler = None,
        view_direction_term = None,
        progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn clear_inconsistent_colour<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        left_out_views: Option<numpy::PyReadonlyArray1<'py, bool>>,
        texel_quantile: Option<f64>,
        view_quantile: Option<f64>,
        max_flagged_share_surface: Option<f32>,
        max_flagged_share_flat: Option<f32>,
        min_null_pairs: Option<usize>,
        pair_max_angle_deg: Option<f64>,
        pair_max_scale_ratio: Option<f64>,
        sampler: Option<&str>,
        view_direction_term: Option<bool>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Bound<'py, PyDict>)> {
        use crate::progress::{run, Watch};
        use sfmtool_core::camera::sampler::RegionPool;
        use sfmtool_core::reconstruction::inconsistent_colour::{
            can_clear_inconsistent_colour, clear_inconsistent_colour_at_views,
        };

        let options = crate::inconsistent_colour::options(
            texel_quantile,
            view_quantile,
            max_flagged_share_surface,
            max_flagged_share_flat,
            min_null_pairs,
            pair_max_angle_deg,
            pair_max_scale_ratio,
            sampler,
            view_direction_term,
        )?;
        // Refuse the settings, and a reconstruction the step cannot read,
        // before the photographs are decoded; the step refuses both itself.
        options.validate().map_err(crate::helpers::kernel_err)?;
        can_clear_inconsistent_colour(&self.inner).map_err(crate::helpers::kernel_err)?;
        let posed = crate::patches::views::PosedViews::from_reconstruction(&self.inner);
        let pyramids = crate::patches::views::resolve_pyramids(&posed, images)?;
        let views: Vec<_> = crate::bench::views_of(&posed, &pyramids)
            .into_iter()
            .map(Some)
            .collect();
        let left_out_views = left_out_views.map(|flags| flags.as_array().to_vec());
        let recon = &self.inner;
        // The points are rendered on the rayon pool.
        let (inner, report) = run(py, progress.as_deref(), Watch::Polled, |p| {
            clear_inconsistent_colour_at_views(
                recon,
                &views,
                left_out_views.as_deref(),
                &RegionPool::for_kernel_call(),
                &options,
                p,
            )
        })?
        .map_err(crate::helpers::kernel_err)?;
        let report = crate::inconsistent_colour::report_to_py(py, &report)?;
        Ok((Self::new(inner), report))
    }

    /// Why :meth:`clear_inconsistent_colour` cannot run on this
    /// reconstruction, as the sentence of the ``ValueError`` it would raise
    /// before reading its images, or ``None`` where it can: the colour model
    /// has a calibrated image and the reconstruction stores inline
    /// keypoints. It is the check the step makes.
    #[getter]
    fn clear_inconsistent_colour_refusal(&self) -> Option<String> {
        sfmtool_core::reconstruction::inconsistent_colour::can_clear_inconsistent_colour(
            &self.inner,
        )
        .err()
        .map(|e| e.to_string())
    }

    /// What each view of a point shows less what the stored colour model
    /// predicts for it, in stops, positive where the view is brighter. See
    /// ``specs/core/reconstruction/colour-residual.md``.
    ///
    /// Each view is rendered at its stored keypoint, through its point's
    /// measured surface where it has one, and taken into the common colour
    /// space; its brightness in each channel is read against the median of
    /// its point's views, the point's view-direction term is taken off, and
    /// what is left is given relative to the median over the views. Nothing
    /// is judged and the reconstruction is not changed.
    ///
    /// Args:
    ///     images: One ``HxW[xC]`` ``uint8`` numpy array per image, or an
    ///         :class:`ImagePyramidSet` of them, as
    ///         :meth:`clear_inconsistent_colour` takes them.
    ///     points: The indexes of the points to read, or ``None`` (the
    ///         default) for every point.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phase ``read colour residuals`` and can cancel the call.
    ///
    /// Returns:
    ///     A dict of read-only arrays with one entry per observation of the
    ///     points asked for, in the order of ``points`` and each point's in
    ///     track order, so with ``points=None`` entry ``i`` is observation
    ///     ``i`` of the reconstruction: ``observation_indexes``,
    ///     ``point_indexes`` and ``image_indexes`` (uint32);
    ///     ``level_stops``, the mean of the three channels' residuals, and
    ///     ``chroma_stops``, the root mean square of what is left of each
    ///     (float32); ``stops_rgb``, each channel's residual (``(N, 3)``
    ///     float32); ``level_uncertainty_stops`` and
    ///     ``chroma_uncertainty_stops``, the sizes expected of the two
    ///     (float32); ``read_texels``, the texels the view was compared on,
    ///     and ``view_counts``, the views its point's level was taken over, in
    ///     the channel with the fewest (uint32); and ``no_residual_reasons``
    ///     (uint8 codes indexing the list
    ///     ``no_residual_reason_names``: ``"image_not_calibrated"``,
    ///     ``"no_photograph"``, ``"no_patch"``,
    ///     ``"too_few_calibrated_views"``, ``"no_texel_read"``; 255 for a
    ///     view that has a residual). A view with none has NaN for its
    ///     figures in stops and ``0`` for its counts.
    ///
    /// Raises:
    ///     ValueError: The colour model has no calibrated image (calibrate it
    ///         first with :meth:`calibrate_colour_model`), the reconstruction
    ///         stores no inline keypoints, ``images`` is not one image per
    ///         image, a point is past the reconstruction's points, or the
    ///         patch frames do not agree with the points.
    ///     TypeError: ``points`` is not a sequence of integers.
    ///     OverflowError: An entry of ``points`` is negative or over 32 bits.
    ///     RuntimeError: A photograph could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (images, points = None, *, progress = None))]
    fn colour_residuals<'py>(
        &self,
        py: Python<'py>,
        images: &Bound<'py, PyAny>,
        points: Option<Vec<u32>>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use crate::progress::{run, Watch};
        use sfmtool_core::camera::sampler::RegionPool;
        use sfmtool_core::reconstruction::inconsistent_colour::{
            can_read_colour_residuals, colour_residuals_at_views,
        };

        // Refuse a reconstruction and points that cannot be read before the
        // photographs are decoded; the core function refuses both itself.
        can_read_colour_residuals(&self.inner, points.as_deref())
            .map_err(crate::helpers::kernel_err)?;
        let posed = crate::patches::views::PosedViews::from_reconstruction(&self.inner);
        let pyramids = crate::patches::views::resolve_pyramids(&posed, images)?;
        let views: Vec<_> = crate::bench::views_of(&posed, &pyramids)
            .into_iter()
            .map(Some)
            .collect();
        let recon = &self.inner;
        // The points are rendered on the rayon pool.
        let residuals = run(py, progress.as_deref(), Watch::Polled, |p| {
            colour_residuals_at_views(
                recon,
                &views,
                points.as_deref(),
                &RegionPool::for_kernel_call(),
                p,
            )
        })?
        .map_err(crate::helpers::kernel_err)?;
        crate::inconsistent_colour::residuals_to_py(py, &residuals)
    }

    /// Decide every point with the point-or-bearing test and store it the way
    /// its verdict says, returning a new reconstruction and what changed.
    ///
    /// Each point, finite or at infinity, is scored on the rays of its
    /// observed pixels (see ``point_or_bearing_scores``) at ``sigma_px`` and
    /// judged at ``DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD``. A finite point
    /// with a bearing verdict is demoted to ``w = 0`` at its scored bearing,
    /// unless that bearing is behind one of its observing cameras. A point at
    /// infinity with a finite verdict is promoted to the plain least-squares
    /// point fit, unless the fit gives no point in front of every observing
    /// camera and at least ``DEFAULT_MIN_DEPTH_FRACTION`` of the scene scale
    /// from each. A finite point stored where no point can be (behind or on top
    /// of a camera) is re-fitted from there, or demoted when the fit gives no
    /// such point either. A changed point gets a zero normal and normal confidence,
    /// its error recomputed, its patch frame converted between world and
    /// angular extents, and its constraint released. No point is added or
    /// removed.
    ///
    /// Args:
    ///     sigma_px: Per-axis pixel noise the rays are weighted by; defaults to
    ///         the measured ``reprojection_noise()``.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phases ``read pixels``, with a count of the ``images`` whose
    ///         ``.sift`` file is read, ``residuals``, with a count of
    ///         ``observations``, when the noise is measured, ``score points``
    ///         and ``store verdicts``, each with a count of ``points``, and
    ///         ``carry patch surfaces``, with a count of ``patches`` where
    ///         the reconstruction holds surfaces.
    ///         Cancelling it stops the call, between ``.sift`` reads and
    ///         between blocks of observations. The call runs with the GIL
    ///         released, and Ctrl+C, or an exception ``on_event`` raises,
    ///         stops it and is raised from it.
    ///
    /// Returns:
    ///     ``(reconstruction, summary)``. ``summary`` is a dict: ``sigma_px``
    ///     (float, or ``None`` when none was given and the reconstruction has
    ///     no observation of a finite point, in which case the reconstruction
    ///     is returned unchanged), ``noise`` (``reprojection_noise()``'s dict
    ///     when the noise was measured, else ``None``), and the counts
    ///     ``promoted``, ``demoted``, ``kept``, ``refitted`` (finite points
    ///     moved off a stored position behind or on top of a camera),
    ///     ``bearing_behind_camera`` (left finite), ``no_usable_point`` (left
    ///     at infinity), ``left_unusable`` (finite points stored behind or on
    ///     top of a camera that neither a point nor the bearing describes, left
    ///     where they are) and ``unscored`` (fewer than two usable rays).
    ///
    /// Raises:
    ///     ValueError: ``sigma_px`` is not finite and positive.
    ///     IOError: A ``.sift`` file could not be read or is not
    ///         the one the reconstruction was built from.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (sigma_px=None, *, progress=None))]
    fn classify_points_at_infinity(
        &self,
        py: Python<'_>,
        sigma_px: Option<f64>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        // The pass reports from the thread it runs on.
        let (inner, summary) = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.classify_points_at_infinity(sigma_px, p)
        })?
        .map_err(point_or_bearing_err)?;
        let dict = PyDict::new(py);
        dict.set_item("sigma_px", summary.sigma_px)?;
        match &summary.noise {
            Some(noise) => dict.set_item("noise", noise_to_py(py, noise)?)?,
            None => dict.set_item("noise", py.None())?,
        }
        dict.set_item("promoted", summary.promoted)?;
        dict.set_item("demoted", summary.demoted)?;
        dict.set_item("kept", summary.kept)?;
        dict.set_item("refitted", summary.refitted)?;
        dict.set_item("bearing_behind_camera", summary.bearing_behind_camera)?;
        dict.set_item("no_usable_point", summary.no_usable_point)?;
        dict.set_item("left_unusable", summary.left_unusable)?;
        dict.set_item("unscored", summary.unscored)?;
        Ok((Self::new(inner), dict.into_any().unbind()))
    }

    /// Drop every repeat observation, returning a new reconstruction and what
    /// was dropped.
    ///
    /// A repeat observation is one of a point's observations beyond one per
    /// image. For each point and each image in which its track holds more than
    /// one observation, the observation with the lowest reprojection error
    /// against the point is kept and the others in that image are dropped; a
    /// point at infinity projects its bearing. An observation the camera cannot
    /// image, or whose pixel is not known, ranks after every one that
    /// projects, and equal errors keep the observation that comes first in the
    /// track. No point moves or is removed, and each keeps every image it was
    /// seen in. A changed point's error is scored again over the observations
    /// it keeps, and the per-image depth statistics are derived again; normals
    /// are kept. The COLMAP import runs this on every reconstruction it reads.
    ///
    /// ``progress``, a :class:`sfmtool.progress.Progress`, receives a count of
    /// the ``images`` whose ``.sift`` file is read, where there are no inline
    /// keypoints, and then the phase ``Compute depth statistics``, with a count
    /// of the ``images`` whose statistics are done. Cancelling it stops the
    /// call. The GIL is released while it runs.
    ///
    /// Returns:
    ///     ``(reconstruction, summary)``. ``summary`` is a dict of the counts
    ///     ``observations_dropped`` and ``points_changed``. A reconstruction
    ///     with no repeat observation is returned unchanged.
    ///
    /// Raises:
    ///     OSError: A ``.sift`` file could not be read or is not
    ///         the one the reconstruction was built from.
    ///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
    ///     or ``progress``'s ``on_event`` raised while the call ran, which
    ///     stops it.
    ///     InterruptedError: when ``progress`` was cancelled.
    #[pyo3(signature = (*, progress = None))]
    fn drop_repeat_observations(
        &self,
        py: Python<'_>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        let (inner, report) = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.drop_repeat_observations(p)
        })?
        .map_err(reconstruction_err)?;
        let dict = PyDict::new(py);
        dict.set_item("observations_dropped", report.observations_dropped)?;
        dict.set_item("points_changed", report.points_changed)?;
        Ok((Self::new(inner), dict.into_any().unbind()))
    }

    /// Triangulation observability diagnostics for the stored finite points.
    ///
    /// Re-triangulates each finite point from its observing cameras' rays toward
    /// the *stored* point (no ``.sift`` reads) and returns the per-point
    /// conditioning and the noise-calibrated depth uncertainty. Points at
    /// infinity and points with fewer than two observations get ``NaN`` (their
    /// depth is undefined). Arrays are length ``M = point_count`` and align with
    /// ``positions`` / ``rms_reprojection_errors`` for masking.
    ///
    /// Args:
    ///     noise_px: Per-ray pixel localisation noise; the per-point noise is
    ///         ``max(reprojection_error, noise_px)``. Defaults to 1.0.
    ///
    /// Returns:
    ///     A dict of arrays, each shape ``(M,)`` float64: ``condition_number``
    ///     (of the normal matrix ``A``, scales with track length),
    ///     ``depth_sigma`` (1σ depth uncertainty along the mean viewing
    ///     direction), and ``inverse_depth_z`` (scale-free ``depth / sigma``;
    ///     small ⇒ near-infinity).
    #[pyo3(signature = (noise_px=1.0))]
    fn triangulation_diagnostics(&self, py: Python<'_>, noise_px: f64) -> PyResult<Py<PyAny>> {
        let recon = &self.inner;
        let centers: Vec<Point3<f64>> = recon
            .image_set
            .images
            .iter()
            .map(|im| im.camera_center())
            .collect();
        let focal_max: Vec<f64> = (0..recon.image_set.images.len())
            .map(|i| {
                let (fx, fy) = recon.image_intrinsics(i).focal_lengths();
                fx.max(fy)
            })
            .collect();

        let m = recon.point_set.points.len();
        let mut condition_number = vec![f64::NAN; m];
        let mut depth_sigma = vec![f64::NAN; m];
        let mut inverse_depth_z = vec![f64::NAN; m];

        // Build one CSR batch over every diagnosable finite point.
        let mut dirs = Vec::new();
        let mut ray_centers = Vec::new();
        let mut sigma_rad = Vec::new();
        let mut offsets = vec![0usize];
        let mut point_of_track = Vec::new();
        for (pidx, pt) in recon.point_set.points.iter().enumerate() {
            if pt.is_at_infinity() {
                continue;
            }
            let obs = recon
                .observations_for_point(pidx)
                .expect("pidx runs over the point set");
            if obs.len() < 2 {
                continue;
            }
            let rays = viewing_rays(
                pt.position,
                &centers,
                obs.iter().map(|o| o.image_index as usize),
            );
            if rays.len() < 2 {
                continue;
            }
            let noise = (pt.rms_reprojection_error as f64).max(noise_px);
            for (img, r) in &rays {
                dirs.push(*r);
                ray_centers.push(centers[*img]);
                sigma_rad.push(noise / focal_max[*img]);
            }
            offsets.push(dirs.len());
            point_of_track.push(pidx);
        }

        let tris = triangulate_batch(&dirs, &ray_centers, &offsets)
            .expect("a direction, a centre and a noise pushed together per ray");
        let dus = depth_uncertainty_batch(&tris, &dirs, &ray_centers, &offsets, &sigma_rad)
            .expect("a direction, a centre and a noise pushed together per ray");
        for (track, &pidx) in point_of_track.iter().enumerate() {
            condition_number[pidx] = tris[track].condition_number;
            depth_sigma[pidx] = dus[track].sigma;
            inverse_depth_z[pidx] = dus[track].inverse_depth_z;
        }

        let dict = PyDict::new(py);
        dict.set_item("condition_number", PyArray1::from_vec(py, condition_number))?;
        dict.set_item("depth_sigma", PyArray1::from_vec(py, depth_sigma))?;
        dict.set_item("inverse_depth_z", PyArray1::from_vec(py, inverse_depth_z))?;
        Ok(dict.into_any().unbind())
    }

    /// The RMS per-axis reprojection residual in pixels over the observations
    /// of finite points, gross outliers left out, or ``None`` when there are
    /// none.
    ///
    /// The residual is measured against the inline keypoints, or against the
    /// ``.sift`` positions for a ``sift_files`` reconstruction without them
    /// (those files must then be in the workspace). Points at infinity are left
    /// out, as is an observation whose residual is more than
    /// ``REPROJECTION_NOISE_OUTLIER_GATE`` robust spreads of its camera's
    /// residuals. This is the default noise level of
    /// ``point_or_bearing_scores`` and ``classify_points_at_infinity``.
    ///
    /// Args:
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phases ``read pixels``, with a count of the ``images`` whose
    ///         ``.sift`` file is read, and ``residuals``, with a count of
    ///         ``observations``; cancelling it stops the call, between
    ///         ``.sift`` reads too. The
    ///         call runs with the GIL released, and Ctrl+C, or an exception
    ///         ``on_event`` raises, stops it and is raised from it.
    ///
    /// Raises:
    ///     OSError: A ``.sift`` file the pixels come from could not be read or is not
    ///         the one the reconstruction was built from.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (*, progress = None))]
    fn reprojection_noise_px(
        &self,
        py: Python<'_>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Option<f64>> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        // The measure reports from the thread it runs on.
        run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.reprojection_noise_px(p)
        })?
        .map_err(reconstruction_err)
    }

    /// ``reprojection_noise_px`` over all cameras and for each camera.
    ///
    /// Args:
    ///     progress: As for ``reprojection_noise_px``.
    ///
    /// Returns:
    ///     A dict: ``sigma_px`` (float or ``None``), ``observation_count``
    ///     (int), ``outlier_count`` (int, the observations left out as
    ///     outliers), ``per_camera_sigma_px`` ``(C,)`` float64 (NaN for a
    ///     camera with no counted observation) and
    ///     ``per_camera_observation_count`` ``(C,)`` int64, indexed as the
    ///     reconstruction's cameras.
    ///
    /// Raises:
    ///     OSError: A ``.sift`` file the pixels come from could not be read or is not
    ///         the one the reconstruction was built from.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (*, progress = None))]
    fn reprojection_noise(
        &self,
        py: Python<'_>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Py<PyAny>> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        // The measure reports from the thread it runs on.
        let noise = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.reprojection_noise(p)
        })?
        .map_err(reconstruction_err)?;
        noise_to_py(py, &noise)
    }

    /// The point-or-bearing test on points of this reconstruction.
    ///
    /// Each observation of each point becomes a ray and its 2x3 noise weight
    /// (see ``sfmtool.analysis.observed_rays``), from the
    /// observation's pixel and its image's camera and pose, and each track is
    /// scored with ``bearing_score_batch``. Points at infinity are scored like
    /// finite points.
    ///
    /// Args:
    ///     point_indexes: Points to score, a 1-D integer array of any integer
    ///         dtype or a list of ints; every point when ``None``.
    ///     sigma_px: Per-axis pixel noise; defaults to
    ///         ``reprojection_noise_px()``.
    ///     fit: Also fit both models with ``fit_point_and_bearing_batch``, each
    ///         finite point warm-started from its stored position.
    ///     threshold: Threshold of ``is_finite``, finite and not negative.
    ///         Defaults to
    ///         ``DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD`` (25).
    ///     soft_l1_scale: The fit's soft-L1 scale in noise units, or ``None``
    ///         (the default here) for plain least squares, whose likelihood
    ///         ratio is the statistic ``depth_score`` approximates.
    ///     max_iterations: The fit's Levenberg-Marquardt iterations.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phases ``read pixels``, with a count of the ``images`` whose
    ///         ``.sift`` file is read, ``residuals``, with a count of
    ///         ``observations``, when the noise is measured, and ``score
    ///         points`` and, with ``fit``, ``fit points``, each with a count
    ///         of ``points``.
    ///         Cancelling it stops the call, between ``.sift`` reads and
    ///         between blocks of observations. The call runs with the GIL
    ///         released, and Ctrl+C, or an exception ``on_event`` raises,
    ///         stops it and is raised from it.
    ///
    /// Returns:
    ///     The dict ``bearing_score_batch`` returns, one row per point in
    ///     ``point_indexes`` (``scored`` false where fewer than two
    ///     observations give a usable ray), plus ``sigma_px`` (float) and
    ///     ``point_indexes`` ``(M,)`` int64; and with ``fit``, ``fit``: the
    ///     dict ``fit_point_and_bearing_batch`` returns, aligned the same way.
    ///
    /// Raises:
    ///     IndexError: A point index is out of range.
    ///     ValueError: ``sigma_px`` is not finite and positive, or is not given
    ///         and the reconstruction has no observation of a finite point; or
    ///         ``fit`` is true and ``soft_l1_scale`` is not finite and positive.
    ///     IOError: A ``.sift`` file could not be read or is not
    ///         the one the reconstruction was built from.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (
        point_indexes=None,
        sigma_px=None,
        fit=false,
        threshold=sfmtool_core::reconstruction::triangulation::DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
        soft_l1_scale=None,
        max_iterations=sfmtool_core::reconstruction::triangulation::DEFAULT_POINT_FIT_MAX_ITERATIONS,
        *,
        progress=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn point_or_bearing_scores(
        &self,
        py: Python<'_>,
        point_indexes: Option<Bound<'_, PyAny>>,
        sigma_px: Option<f64>,
        fit: bool,
        threshold: f64,
        soft_l1_scale: Option<f64>,
        max_iterations: usize,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Py<PyAny>> {
        use crate::progress::{run, Watch};

        crate::analysis::point_or_bearing::check_threshold(threshold)?;
        let indexes: Option<Vec<usize>> = point_indexes
            .as_ref()
            .map(crate::analysis::point_or_bearing::point_index_list)
            .transpose()?;
        let options = sfmtool_core::reconstruction::triangulation::PointBearingFitOptions {
            soft_l1_scale,
            max_iterations,
        };
        let recon = &self.inner;
        // The test reports from the thread it runs on.
        let result = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.point_or_bearing_scores(indexes.as_deref(), sigma_px, fit.then_some(&options), p)
        })?
        .map_err(point_or_bearing_err)?;

        let dict =
            crate::analysis::point_or_bearing::scores_to_dict(py, &result.scores, threshold)?;
        dict.set_item("sigma_px", result.sigma_px)?;
        dict.set_item(
            "point_indexes",
            PyArray1::from_vec(py, result.point_indexes.iter().map(|&i| i as i64).collect()),
        )?;
        if let Some(fits) = &result.fits {
            dict.set_item(
                "fit",
                crate::analysis::point_or_bearing::fits_to_dict(py, fits)?,
            )?;
        }
        Ok(dict.into_any().unbind())
    }

    /// Full triangulation analysis of a single 3D point, re-deriving its rays
    /// from its observed pixels: the inline keypoints when the reconstruction
    /// carries them (every ``embedded_patches`` file), otherwise the observing
    /// images' ``.sift`` files, which must then be present.
    /// Returns a dict: ``w``, ``position`` (3,), ``error``, ``color`` (3,),
    /// ``verdict`` (``"finite"`` or ``"at_infinity"``, the point-or-bearing
    /// test at the measured noise level and the default threshold, or
    /// ``None`` when no level can be measured or the point has fewer than two
    /// usable rays) with ``sigma_px``, ``bearing_cost``, ``depth_score``,
    /// ``midpoint_bound`` and ``depth_likelihood_ratio`` (the plain
    /// least-squares fit's) beside it (``NaN`` without a verdict),
    /// ``triangulated_point`` (3,), ``eigenvalues`` (3,), ``condition_number``,
    /// ``in_front``, ``depth``, ``sigma``, ``inverse_depth_z``,
    /// ``resolvable_distance``, ``finite_horizon``, ``baseline_span``,
    /// ``max_angle_from_mean_deg``, and ``observations`` (list of dicts with
    /// ``image_index``, ``image_name``, ``feature_index``, ``incidence_deg``;
    /// ``feature_index`` is ``None`` for an ``embedded_patches``
    /// reconstruction, and ``incidence_deg`` NaN for an observation whose
    /// pixel could not be read).
    ///
    /// Args:
    ///     point_index: Index into the points array.
    ///     noise_px: The noise floor of the inverse-depth z diagnostic: its
    ///         per-point noise is ``max(reprojection_error, noise_px)``.
    ///         Defaults to 1.0. The point-or-bearing verdict reads the
    ///         measured noise level instead.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phases ``read the point's pixels``, with a count of the
    ///         ``images`` whose ``.sift`` file is read, and then those of
    ///         ``point_or_bearing_scores`` with ``fit``, whose noise level is
    ///         measured over every observation of the reconstruction.
    ///         Cancelling it stops the call, between ``.sift`` reads and
    ///         between blocks of observations. The call runs with the GIL
    ///         released, and Ctrl+C, or an exception ``on_event`` raises,
    ///         stops it and is raised from it.
    ///
    /// Raises:
    ///     IndexError: ``point_index`` is not below ``point_count``.
    ///     ValueError: The reconstruction's arrays disagree with each other,
    ///         such as ``observation_counts`` that do not give each point its
    ///         own observations.
    ///     OSError: A ``.sift`` file the pixels come from cannot be read or is not
    ///         the one the reconstruction was built from.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (point_index, noise_px=1.0, *, progress=None))]
    fn inspect_point(
        &self,
        py: Python<'_>,
        point_index: usize,
        noise_px: f64,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<Py<PyAny>> {
        use crate::progress::{run, Watch};
        use sfmtool_core::analysis::point_inspect::InspectPointError;
        use sfmtool_core::reconstruction::ReconstructionError;

        let recon = &self.inner;
        // The inspection reports from the thread it runs on.
        let rep = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.inspect_point(point_index, noise_px, p)
        })?
        .map_err(|e| match e {
            InspectPointError::PointIndexOutOfRange { .. } => {
                pyo3::exceptions::PyIndexError::new_err(e.to_string())
            }
            InspectPointError::Inconsistent(_) => PyValueError::new_err(e.to_string()),
            InspectPointError::Reconstruction(ReconstructionError::Cancelled) => {
                pyo3::exceptions::PyInterruptedError::new_err(e.to_string())
            }
            InspectPointError::Reconstruction(_) => os_err(e),
        })?;

        let dict = PyDict::new(py);
        dict.set_item("w", rep.w)?;
        dict.set_item("position", [rep.position.x, rep.position.y, rep.position.z])?;
        dict.set_item("error", rep.error)?;
        dict.set_item("color", [rep.color[0], rep.color[1], rep.color[2]])?;
        let verdict = rep.point_or_bearing.as_ref();
        dict.set_item(
            "verdict",
            verdict.map(|v| if v.finite { "finite" } else { "at_infinity" }),
        )?;
        dict.set_item("sigma_px", verdict.map_or(f64::NAN, |v| v.sigma_px))?;
        dict.set_item(
            "bearing_cost",
            verdict.map_or(f64::NAN, |v| v.score.bearing_cost),
        )?;
        dict.set_item(
            "depth_score",
            verdict.map_or(f64::NAN, |v| v.score.depth_score),
        )?;
        dict.set_item(
            "midpoint_bound",
            verdict.map_or(f64::NAN, |v| v.score.midpoint_bound),
        )?;
        dict.set_item(
            "depth_likelihood_ratio",
            verdict
                .and_then(|v| v.fit)
                .map_or(f64::NAN, |f| f.depth_likelihood_ratio),
        )?;
        dict.set_item(
            "triangulated_point",
            [
                rep.triangulated_point.x,
                rep.triangulated_point.y,
                rep.triangulated_point.z,
            ],
        )?;
        dict.set_item("eigenvalues", rep.eigenvalues.to_vec())?;
        dict.set_item("condition_number", rep.condition_number)?;
        dict.set_item("in_front", rep.in_front)?;
        dict.set_item("depth", rep.depth)?;
        dict.set_item("sigma", rep.sigma)?;
        dict.set_item("inverse_depth_z", rep.inverse_depth_z)?;
        dict.set_item("resolvable_distance", rep.resolvable_distance)?;
        dict.set_item("finite_horizon", rep.finite_horizon)?;
        dict.set_item("baseline_span", rep.baseline_span)?;
        dict.set_item("max_angle_from_mean_deg", rep.max_angle_from_mean_deg)?;

        let obs_list = PyList::empty(py);
        for o in &rep.observations {
            let od = PyDict::new(py);
            od.set_item("image_index", o.image_index)?;
            od.set_item("image_name", &o.image_name)?;
            od.set_item("feature_index", o.feature_index)?;
            od.set_item("incidence_deg", o.incidence_deg)?;
            obs_list.append(od)?;
        }
        dict.set_item("observations", obs_list)?;
        Ok(dict.into_any().unbind())
    }

    /// Materialise every point at infinity as a finite point, returning a new
    /// reconstruction.
    ///
    /// A ``w = 0`` point is placed along its stored direction, at the
    /// camera-cloud centroid plus the largest per-camera distance beyond which
    /// its parallax falls below one pixel. This does not triangulate — a point
    /// at infinity has no depth to recover. Finite points are unchanged.
    fn materialize_points_at_infinity(&self) -> Self {
        Self::new(self.inner.materialize_points_at_infinity())
    }

    /// Discover points at infinity and append them as new points/tracks,
    /// returning a new reconstruction and a summary.
    ///
    /// Un-projects every untracked keypoint in every image to a world-space
    /// direction, clusters co-directional keypoints within ``eps_deg`` on the
    /// unit sphere, confirms each cluster with mutual SIFT descriptor matching
    /// (Lowe ratio + one feature per image), and keeps each track that spans at
    /// least ``min_views`` images. Each track is decided with the
    /// point-or-bearing test at the per-axis pixel noise ``sigma_px`` (the
    /// measured reprojection noise when None): a bearing verdict is appended as
    /// a ``w = 0`` point at the closed-form bearing, and a track with a finite
    /// verdict, a bearing behind a camera, or too few usable rays is dropped.
    ///
    /// Args:
    ///     eps_deg: Angular clustering radius in degrees. Tighter values demand
    ///         more nearly parallel rays (more "infinite").
    ///     desc_thresh: Maximum L2 SIFT descriptor distance for a match.
    ///     ratio: Lowe ratio test against the second-best in-image match.
    ///     min_views: Minimum distinct images a track must span.
    ///     max_features: Per-image cap on the largest keypoints to read; reads
    ///         all when None.
    ///     sigma_px: Per-axis pixel noise to weight the rays by; measured from
    ///         the reconstruction's finite points when None.
    ///     progress: A :class:`sfmtool.progress.Progress` that receives the
    ///         phases ``measuring noise``, when ``sigma_px`` is None, with
    ///         ``read pixels`` and ``residuals`` (counts of ``images`` and
    ///         ``observations``) inside it, in the first tenth of the
    ///         range, then ``reading keypoints``, with a
    ///         count of ``images`` read, ``clustering directions`` and
    ///         ``deciding tracks``; cancelling
    ///         it stops the call. The call runs with the GIL released, and
    ///         Ctrl+C, or an exception ``on_event`` raises, stops it and is
    ///         raised from it.
    ///
    /// Returns:
    ///     ``(reconstruction, summary)``. ``summary`` is a dict: ``sigma_px``
    ///     (the noise level used, or None when none was given and none could
    ///     be measured, in which case nothing is searched and the
    ///     reconstruction is returned unchanged), ``noise``
    ///     (``reprojection_noise()``'s dict when measured, else None), and the
    ///     counts ``candidates``, ``bearings`` (appended), ``short_baseline``
    ///     (appended bearings whose cameras have a baseline too short to
    ///     resolve a point at the camera extents), ``finite``, ``bearing_behind_camera`` and
    ///     ``unscored`` (dropped).
    ///
    /// Raises:
    ///     ValueError: ``eps_deg`` is not finite or not in ``(0, 180]``;
    ///         ``desc_thresh``, ``ratio`` or ``sigma_px`` is not finite and
    ///         positive; or ``min_views`` is under 2.
    ///     IOError: The reconstruction is ``embedded_patches``, or a ``.sift``
    ///         file could not be read.
    ///     InterruptedError: ``progress`` was cancelled.
    #[pyo3(signature = (eps_deg, desc_thresh=200.0, ratio=0.8, min_views=2, max_features=None, sigma_px=None, *, progress=None))]
    #[allow(clippy::too_many_arguments)]
    fn find_points_at_infinity(
        &self,
        py: Python<'_>,
        eps_deg: f64,
        desc_thresh: f64,
        ratio: f64,
        min_views: usize,
        max_features: Option<usize>,
        sigma_px: Option<f64>,
        progress: Option<PyRef<'_, crate::progress::PyProgress>>,
    ) -> PyResult<(Self, Py<PyAny>)> {
        use crate::progress::{run, Watch};

        let recon = &self.inner;
        // The search reports from the thread it runs on.
        let (inner, summary) = run(py, progress.as_deref(), Watch::AtEvents, |p| {
            recon.find_points_at_infinity(
                eps_deg,
                desc_thresh,
                ratio,
                min_views,
                max_features,
                sigma_px,
                p,
            )
        })?
        .map_err(point_or_bearing_err)?;
        let dict = PyDict::new(py);
        dict.set_item("sigma_px", summary.sigma_px)?;
        match &summary.noise {
            Some(noise) => dict.set_item("noise", noise_to_py(py, noise)?)?,
            None => dict.set_item("noise", py.None())?,
        }
        dict.set_item("candidates", summary.candidates)?;
        dict.set_item("bearings", summary.bearings)?;
        dict.set_item("finite", summary.finite)?;
        dict.set_item("short_baseline", summary.short_baseline)?;
        dict.set_item("bearing_behind_camera", summary.bearing_behind_camera)?;
        dict.set_item("unscored", summary.unscored)?;
        Ok((Self::new(inner), dict.into_any().unbind()))
    }

    /// Source metadata as a Python dict.
    #[getter]
    fn source_metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.metadata)
    }

    /// Rig/frame data as a Python dict, or None if no rig data.
    #[getter]
    fn rig_frame_data(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use crate::helpers::rig_frame_data_to_py;
        match &self.inner.image_set.rig_frame_data {
            Some(rf) => rig_frame_data_to_py(py, rf),
            None => Ok(py.None()),
        }
    }

    /// The annotations as a dict of kinds, or None when there are none.
    ///
    /// When present, returns a fresh dict built on each read with a key for
    /// each kind present; a kind that is absent has no key.
    ///
    /// ``"distance"`` is a dict with ``distances`` (``(N,)`` float32),
    /// ``units`` (``(N,)`` uint8 canonical codes indexing
    /// ``sfmtool.fileio.LENGTH_UNIT_NAMES``), ``image_indexes`` (``(N, 2)``
    /// uint32), ``endpoints_xy`` (``(N, 2, 2)`` float32) and ``labels``
    /// (``list[str]`` of length ``N``). ``"edge"`` is a dict with
    /// ``vertex_counts`` (``(N,)`` uint32, the vertices of each edge),
    /// ``image_indexes`` (``(V,)`` uint32), ``vertices_xy`` and
    /// ``vertex_tangents_xy`` (``(V, 2)`` float32),
    /// ``vertex_sides_left_right`` (``(V, 2)`` uint8) and ``labels``
    /// (``list[str]`` of length ``N``).
    ///
    /// Set or clear with ``clone_with_changes(annotations=...)``, which
    /// replaces every kind: to change one and keep the other, pass both.
    #[getter]
    fn annotations<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        crate::annotations::annotations_to_py(py, &self.inner.image_set.annotations)
    }

    /// World space unit string, or None.
    #[getter]
    fn world_space_unit(&self) -> Option<String> {
        self.inner.metadata.world_space_unit.clone()
    }

    /// Create a copy of this reconstruction with some fields replaced.
    ///
    /// Accepts optional keyword arguments for the fields to replace.
    /// Unspecified fields are copied from the original.
    ///
    /// ``positions`` accepts either ``(N, 3)`` Euclidean coordinates (``w = 1``)
    /// or ``(N, 4)`` homogeneous coordinates (``w = 0`` marks a point at
    /// infinity).
    ///
    /// Supported fields: ``positions``, ``colors``, ``rms_reprojection_errors``,
    /// ``quaternions_wxyz``, ``translations``, ``track_image_indexes``,
    /// ``track_feature_indexes``, ``track_point_indexes``, ``observation_counts``,
    /// ``normals`` (a finite point with a patch is saved with its patch frame's
    /// normal whatever this holds; see :meth:`save`), ``normal_confidence`` (an
    /// ``(N,)`` uint8 array or ``None``
    /// to drop it), ``point_constraints`` / ``constraint_distances`` / ``constraint_reference_images``
    /// (the constraint triple: pass all three together, or any one as ``None``
    /// to drop the set), ``patches`` (a ``PatchCloud`` or ``None``),
    /// ``patch_bitmaps`` (an ``(N, R, R, 4)`` uint8 array or ``None``; requires
    /// the patch frame, so pass ``patches`` too unless one is already attached),
    /// ``reference_observations`` (an ``(N,)`` int32 array, each point's
    /// reference observation within its track or ``-1``; see
    /// :attr:`reference_observations` for what happens when it is not passed),
    /// ``patch_parent_point_indexes`` (an ``(N,)`` uint32 array, the point whose
    /// patch is the parent of each point's patch or ``4294967295``, checked
    /// against the format's rules; when it is not passed, the links follow the
    /// points as :attr:`patch_parent_point_indexes` says, and a changed point
    /// count without ``source_point_indexes`` leaves every patch without a
    /// parent),
    /// ``patch_height_codes_y_x``, ``patch_visibility_y_x_bits`` and
    /// ``patch_surface_status`` (the patch surface: an ``(N, R, R)`` int8
    /// array, an ``(M, ceil(R * R / 8))`` uint8 array and an ``(N,)`` uint8
    /// array of ``0`` unmeasured and ``1`` measured, passed together and
    /// checked against the format's rules, or all three ``None`` to drop it;
    /// when they are not passed, an unmeasured patch stays unmeasured, and a
    /// measured patch keeps its rows where its point and its patch frame are
    /// unchanged or moved by less than the keep threshold, has its old
    /// surface read again from its new frame where they moved further, and
    /// becomes unmeasured where that leaves less than half of it, a changed
    /// point count leaving every patch unmeasured, and an observation keeps or
    /// carries its bits where it is the observation of the same point and
    /// image name),
    /// ``source_point_indexes`` (an ``(N,)`` int64 array naming, for each
    /// point of the result, the point of this reconstruction it is, or ``-1``
    /// for a new one, so that a call that drops, reorders or adds points
    /// carries the patch surface rows, the view-direction term and the patch
    /// parent of each point it names by the same rules),
    /// ``point_view_direction_coefficients`` and
    /// ``point_view_direction_status`` (the view-direction terms: an
    /// ``(N, 3)`` float32 array and an ``(N,)`` uint8 array, passed together
    /// and checked by the format's rules after ``colour_model`` is applied,
    /// or both ``None`` to drop the terms; when they are not passed, a point
    /// whose patch frame turned has its coefficients turned with it, one
    /// whose patch changed size, or that has no source point, has none, and
    /// every other keeps its own),
    /// ``image_names``, ``camera_indexes``, ``cameras``,
    /// ``feature_tool_hashes``, ``sift_content_hashes``, ``thumbnails_y_x_rgb``,
    /// ``rig_frame_data``, ``annotations`` (a dict of kinds,
    /// ``{"distance": {...}, "edge": {...}}`` as :attr:`annotations` gives
    /// it, in place of every kind held, so a kind it does not name is
    /// dropped, or ``None`` to drop them all; validated against the final
    /// cameras and image camera assignments whether replaced or kept),
    /// ``world_space_unit``,
    /// ``feature_source``,
    /// ``keypoints_xy`` (a ``(K, 2)`` float32 array or ``None``),
    /// ``image_file_hashes`` (a ``list[bytes]`` or ``None``),
    /// ``focal_adjustments`` (an ``(N,)`` float64 array, or ``None`` for every
    /// image's scale zero), ``principal_point_adjustments_xy`` (an ``(N, 2)``
    /// float64 array or ``None``), ``radial_bspline_adjustments`` (an
    /// ``(N, 2)`` float64 array or ``None``), ``rolling_shutter_rates_xyz``
    /// (an ``(N, 3)`` float64 array or ``None``), ``per_image_adjustments``
    /// (one list of names per camera, as :attr:`per_image_adjustments` gives
    /// it) and ``rolling_shutter_scanlines`` (one ``"ROWS"``, ``"COLUMNS"`` or
    /// ``None`` per camera, as :attr:`rolling_shutter_scanlines` gives it, or
    /// ``None`` for no camera's setting). An image keeps its intrinsic
    /// adjustment, and a camera its scanlines setting, by index unless these
    /// are passed, so a caller that reorders or replaces the images or the
    /// cameras passes them too. Every image is then checked against its
    /// camera, and one its camera cannot take (a radial correction or rates
    /// on a model other than ``SFMTOOL_PINHOLE``, rates without a scanlines
    /// setting, a value that is not finite) raises ``ValueError``. To produce an
    /// ``embedded_patches`` reconstruction, set ``feature_source``,
    /// ``keypoints_xy``, and ``image_file_hashes`` together.
    ///
    /// The image readings ``image_to_gray`` (a dict), ``sharpness`` (an
    /// ``(N,)`` float32 array) and ``gradient_structure_tensors_xx_yy_xy`` (an
    /// ``(N, 3)`` float32 array) are passed together, and replace every image's
    /// readings and their conversion, or are passed as ``None`` together to
    /// drop them. Values the format refuses (a reading that is not finite, a
    /// negative sharpness, ``Exx`` or ``Eyy``, a conversion that does not parse)
    /// raise ``ValueError``. When they are not passed, each image keeps the
    /// readings of the image of the same name in this reconstruction, so a
    /// subset, a reorder or a merge that renames the images moves the rows
    /// with them, and an image this reconstruction does not hold has none,
    /// which :meth:`save` gathers from its ``.sift`` file or its photograph.
    ///
    /// ``colour_model`` (a dict of the form :attr:`colour_model` gives, or
    /// ``None`` for the identity model) sets the colour model after every
    /// other keyword argument is applied. The dict is checked by the
    /// format's rules against the result's images and cameras: columns of
    /// other counts, channel offsets that do not sum to zero, a record or a
    /// standard error on an image that is not calibrated, and a calibration
    /// record that does not match the images calibrated, and a response
    /// the format refuses (a coefficient that is not finite, a covered level
    /// outside ``0`` to ``255``, a coefficient on a response that is not
    /// calibrated, a curve that is not increasing) raise
    /// ``ValueError``, an unknown key ``ValueError``, a column of another
    /// dtype ``TypeError``, and a missing column ``KeyError`` naming it, as
    /// for every dict ``write_sfmr`` and ``from_data`` take; a missing
    /// ``calibration`` is ``None``. The points' view-direction terms belong
    /// to the calibration, so a model whose ``view_direction_term`` figures
    /// are not those held here drops them.
    ///
    /// Without it the colour model is carried. An image
    /// is carried by name where this reconstruction holds an image of its
    /// name. A camera takes the vignetting curve and the response of a
    /// camera of this reconstruction where at least one image carried by
    /// name uses it, every such image used that one camera here, and the two
    /// have the same width and height; the cameras' indexes play no part, so
    /// renumbering the cameras moves each curve with its images. An image
    /// carried by name keeps its colour record where its camera took its
    /// curves. Every other image is not calibrated, and every other camera
    /// has no vignetting curve and the identity response.
    ///
    /// The points' stored errors are not scored again, whatever is replaced:
    /// each keeps its ``rms_reprojection_errors`` entry (a point added by a
    /// longer ``positions`` gets ``0.0``). A caller that changes the keypoints,
    /// tracks, cameras, poses or positions calls :meth:`recompute_point_errors`
    /// on the result, so the stored errors are the RMS for what the value holds.
    ///
    /// When the track arrays are replaced, ``observation_counts`` is recomputed
    /// from the new tracks (which must stay in point order, each point's rows
    /// together), so an ``observation_counts`` value passed in the same call
    /// is ignored. A point added by a longer ``positions`` has no observation.
    /// Every track row must name an image of the result and be one of the rows
    /// ``observation_counts`` gives its point: a ``track_image_indexes`` entry
    /// past the image set, a ``track_point_indexes`` entry past the points or
    /// out of point order, ``observation_counts`` that are not each point's
    /// number of track rows, and kept tracks that name an image or a point a
    /// shorter ``image_names`` or ``positions`` drops, raise ``ValueError``.
    /// So does a call that changes the number of images or points and keeps
    /// ``thumbnails_y_x_rgb`` or ``normal_confidence`` of the old length: pass
    /// the column for the new images or points, or ``None``.
    ///
    /// ``keypoints_xy=None`` raises ``ValueError`` in either mode, since a
    /// ``.sfmr`` file stores every observation's pixel. On a ``sift_files``
    /// reconstruction, when the track arrays are replaced and
    /// ``keypoints_xy`` is not passed, the column is rebuilt for the new
    /// tracks: an observation this reconstruction also has (the same image
    /// name and feature index) keeps its pixel, and the rest are read from the
    /// ``.sift`` files. If those files cannot supply them, the result carries
    /// no column, and :meth:`save` raises ``ValueError`` rather than write it.
    #[pyo3(signature = (**kwargs))]
    fn clone_with_changes(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self::new(super::clone::clone_with_changes(
            &self.inner,
            py,
            kwargs,
        )?))
    }

    fn __repr__(&self) -> String {
        format!(
            "SfmrReconstruction(images={}, points={}, observations={})",
            self.inner.image_count(),
            self.inner.point_count(),
            self.inner.observation_count(),
        )
    }
}

/// ``reprojection_noise()``'s dict.
fn noise_to_py(
    py: Python<'_>,
    noise: &sfmtool_core::analysis::reprojection_noise::ReprojectionNoise,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("sigma_px", noise.sigma_px)?;
    dict.set_item("observation_count", noise.observation_count)?;
    dict.set_item("outlier_count", noise.outlier_count)?;
    dict.set_item(
        "per_camera_sigma_px",
        PyArray1::from_vec(
            py,
            noise
                .per_camera_sigma_px
                .iter()
                .map(|s| s.unwrap_or(f64::NAN))
                .collect(),
        ),
    )?;
    dict.set_item(
        "per_camera_observation_count",
        PyArray1::from_vec(
            py,
            noise
                .per_camera_observation_count
                .iter()
                .map(|&n| n as i64)
                .collect(),
        ),
    )?;
    Ok(dict.into_any().unbind())
}

/// The Python exception for what the point-or-bearing passes return: a point
/// index out of range is an `IndexError`, a cancelled call an
/// `InterruptedError`, observations that cannot be read an `OSError`, and
/// everything else a `ValueError`.
fn point_or_bearing_err(e: sfmtool_core::analysis::point_or_bearing::PointOrBearingError) -> PyErr {
    use sfmtool_core::analysis::point_or_bearing::PointOrBearingError;
    use sfmtool_core::reconstruction::ReconstructionError;
    let message = e.to_string();
    match e {
        PointOrBearingError::PointIndexOutOfRange { .. } => {
            pyo3::exceptions::PyIndexError::new_err(message)
        }
        PointOrBearingError::Reconstruction(ReconstructionError::Cancelled) => {
            pyo3::exceptions::PyInterruptedError::new_err(message)
        }
        PointOrBearingError::Reconstruction(_) => pyo3::exceptions::PyOSError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// A conversion's refusal as the Python exception it is raised as.
fn reconstruction_err(e: sfmtool_core::reconstruction::ReconstructionError) -> PyErr {
    use sfmtool_core::reconstruction::ReconstructionError;
    let message = e.to_string();
    match e {
        ReconstructionError::Cancelled => pyo3::exceptions::PyInterruptedError::new_err(message),
        ReconstructionError::Photograph(_) | ReconstructionError::SiftRead { .. } => {
            pyo3::exceptions::PyOSError::new_err(message)
        }
        ReconstructionError::Unsupported(_) => PyValueError::new_err(message),
        ReconstructionError::ImageIndexOutOfRange { .. } => {
            pyo3::exceptions::PyIndexError::new_err(message)
        }
    }
}
