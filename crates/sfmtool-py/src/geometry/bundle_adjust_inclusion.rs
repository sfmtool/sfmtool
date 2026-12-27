// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the plain solve and the decision steps of a bundle adjustment
//! decided between solves: `bundle_adjust_solve`, the shared state
//! `Inclusion`, the noise estimate `median_noise` and its `MedianNoise`, and
//! the steps `classify_images`, `decide_mismatches` and `decide_tracks`
//! (`specs/core/geometry/bundle-adjustment.md` § "The plain solve" and
//! § "Deciding inclusion between solves").

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use nalgebra::{UnitQuaternion, Vector3};
use sfmtool_core::geometry::{
    bundle_adjust_solve as core_bundle_adjust_solve, classify_images as core_classify_images,
    decide_mismatches as core_test_mismatches, decide_tracks as core_test_tracks,
    median_noise as core_median_noise, BundleAdjustment, BundleSolveOptions, FreePointPolicy,
    ImageClass, ImageClassOptions, Inclusion, MedianNoise, MedianNoiseOptions, MismatchOptions,
    ObservationInclusion, PointInclusion, SplineTrendOptions, TrackOptions,
    DEFAULT_PROTECTED_LOSS_SCALE,
};
use sfmtool_core::progress::Cancelled;

use crate::geometry::bundle_adjust::{
    adjustment_to_py, image_prior_from_py, read_cameras, read_mask, read_points, read_scene,
    spline_trend, Releases, SceneArgs,
};
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{cancelled_err, run, PyProgress, Watch};

/// The name of each observation state code, in code order: the
/// `Inclusion.observations` codes.
const OBSERVATION_INCLUSION_NAMES: [&str; 3] = ["included", "mismatch", "excluded"];
/// The name of each point state code, in code order: the `Inclusion.points`
/// codes.
const POINT_INCLUSION_NAMES: [&str; 3] = ["included", "inconsistent", "excluded"];
/// The name of each image class code, in code order: the `Inclusion.images`
/// codes.
const IMAGE_CLASS_NAMES: [&str; 3] = ["fitting", "stuck", "unconstrained"];

fn observation_code(state: ObservationInclusion) -> u8 {
    match state {
        ObservationInclusion::Included => 0,
        ObservationInclusion::Mismatch => 1,
        ObservationInclusion::Excluded => 2,
    }
}

fn point_code(state: PointInclusion) -> u8 {
    match state {
        PointInclusion::Included => 0,
        PointInclusion::Inconsistent => 1,
        PointInclusion::Excluded => 2,
    }
}

fn image_code(class: ImageClass) -> u8 {
    match class {
        ImageClass::Fitting => 0,
        ImageClass::Stuck => 1,
        ImageClass::Unconstrained => 2,
    }
}

/// Read a code array into its states, refusing a code past `names` with a
/// `ValueError` naming the entry.
fn read_codes<T: Copy>(
    codes: &PyReadonlyArray1<'_, u8>,
    what: &str,
    names: &[&str; 3],
    states: [T; 3],
) -> PyResult<Vec<T>> {
    to_contiguous!(codes)
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            states.get(c as usize).copied().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{what}[{i}] is {c}; a code is 0, 1 or 2, indexing {names:?}"
                ))
            })
        })
        .collect()
}

/// Indexes as an int64 array.
pub(crate) fn indexes_to_py<'py>(py: Python<'py>, indexes: &[usize]) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(py, indexes.iter().map(|&i| i as i64).collect())
}

/// Which observations, points and images the next solve takes: the state the
/// decision steps share (``specs/core/geometry/bundle-adjustment.md``
/// § "The shared state").
///
/// Each entry is a ``uint8`` code. ``observations`` (n_obs,) indexes
/// ``OBSERVATION_INCLUSION_NAMES``, ``("included", "mismatch", "excluded")``;
/// ``points`` (n_pt,) indexes ``POINT_INCLUSION_NAMES``, ``("included",
/// "inconsistent", "excluded")``; ``images`` (n_img,) indexes
/// ``IMAGE_CLASS_NAMES``, ``("fitting", "stuck", "unconstrained")``.
/// ``mismatch`` and ``inconsistent`` are the steps' own decisions, which they
/// test again on every call; ``excluded`` is the caller's, which no step
/// tests or re-admits, and is how a hand edit survives the steps and the
/// passes.
///
/// An ``Inclusion`` does not change: each step returns a new one, and a hand
/// edit is a new one built from edited copies of the arrays.
///
/// Args:
///     observations: (n_obs,) uint8 observation state codes.
///     points: (n_pt,) uint8 point state codes.
///     images: (n_img,) uint8 image class codes.
///
/// Raises:
///     ValueError: When a code is not 0, 1 or 2.
#[pyclass(name = "Inclusion", module = "sfmtool.geometry", frozen, eq)]
#[derive(Clone, PartialEq)]
pub struct PyInclusion {
    pub(crate) inner: Inclusion,
}

#[pymethods]
impl PyInclusion {
    #[new]
    fn new(
        observations: PyReadonlyArray1<'_, u8>,
        points: PyReadonlyArray1<'_, u8>,
        images: PyReadonlyArray1<'_, u8>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Inclusion {
                observations: read_codes(
                    &observations,
                    "observations",
                    &OBSERVATION_INCLUSION_NAMES,
                    [
                        ObservationInclusion::Included,
                        ObservationInclusion::Mismatch,
                        ObservationInclusion::Excluded,
                    ],
                )?,
                points: read_codes(
                    &points,
                    "points",
                    &POINT_INCLUSION_NAMES,
                    [
                        PointInclusion::Included,
                        PointInclusion::Inconsistent,
                        PointInclusion::Excluded,
                    ],
                )?,
                images: read_codes(
                    &images,
                    "images",
                    &IMAGE_CLASS_NAMES,
                    [
                        ImageClass::Fitting,
                        ImageClass::Stuck,
                        ImageClass::Unconstrained,
                    ],
                )?,
            },
        })
    }

    /// Every observation and every point included, every image fitting: the
    /// first pass's start.
    #[staticmethod]
    fn everything(n_obs: usize, n_pt: usize, n_img: usize) -> Self {
        Self {
            inner: Inclusion::everything(n_obs, n_pt, n_img),
        }
    }

    /// (n_obs,) uint8 observation state codes, indexing
    /// ``OBSERVATION_INCLUSION_NAMES``. A new array on every read.
    #[getter]
    fn observations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_iter(
            py,
            self.inner.observations.iter().map(|&s| observation_code(s)),
        )
    }

    /// (n_pt,) uint8 point state codes, indexing ``POINT_INCLUSION_NAMES``.
    /// A new array on every read.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_iter(py, self.inner.points.iter().map(|&s| point_code(s)))
    }

    /// (n_img,) uint8 image class codes, indexing ``IMAGE_CLASS_NAMES``. A
    /// new array on every read.
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_iter(py, self.inner.images.iter().map(|&c| image_code(c)))
    }

    /// The ``included`` mask ``bundle_adjust_solve`` takes: True where an
    /// observation and its point are both included.
    ///
    /// Args:
    ///     obs_point: (n_obs,) uint32 point index per observation.
    ///
    /// Raises:
    ///     ValueError: When ``obs_point`` is not as long as ``observations``
    ///         or names a point past ``points``.
    fn included_observations<'py>(
        &self,
        py: Python<'py>,
        obs_point: PyReadonlyArray1<'py, u32>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let mask = self
            .inner
            .included_observations(&to_contiguous!(obs_point))
            .map_err(value_err)?;
        Ok(PyArray1::from_vec(py, mask))
    }

    fn __repr__(&self) -> String {
        format!(
            "Inclusion(observations={}, points={}, images={})",
            self.inner.observations.len(),
            self.inner.points.len(),
            self.inner.images.len()
        )
    }
}

/// The noise the residuals measure, as ``median_noise`` estimates it
/// (``specs/core/geometry/bundle-adjustment.md`` § "The noise estimate"). The
/// decision steps take it as their ``noise``. Made only by ``median_noise``.
#[pyclass(name = "MedianNoise", module = "sfmtool.geometry", frozen)]
pub struct PyMedianNoise {
    pub(crate) inner: MedianNoise,
}

#[pymethods]
impl PyMedianNoise {
    /// The capture's per-axis σ in pixels, or ``None`` with no observation
    /// to measure it over.
    #[getter]
    fn sigma_px(&self) -> Option<f64> {
        self.inner.sigma_px
    }

    /// (n_img,) float64: each image's σ, ``max(σ_image, σ)`` or the
    /// capture's; NaN exactly where ``sigma_px`` is ``None``.
    #[getter]
    fn image_sigma_px<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_iter(
            py,
            self.inner
                .image_sigma_px
                .iter()
                .map(|s| s.unwrap_or(f64::NAN)),
        )
    }

    /// (n_img,) int64: the included observations with a valid residual each
    /// image's own median was read over.
    #[getter]
    fn image_observations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        indexes_to_py(py, &self.inner.image_observations)
    }

    /// The observations ``sigma_px`` was measured over.
    #[getter]
    fn observations(&self) -> usize {
        self.inner.observations
    }

    fn __repr__(&self) -> String {
        match self.inner.sigma_px {
            Some(s) => format!(
                "MedianNoise(sigma_px={s}, observations={})",
                self.inner.observations
            ),
            None => "MedianNoise(sigma_px=None, observations=0)".to_string(),
        }
    }
}

/// Estimate the noise the residuals measure: the capture's per-axis σ and
/// each image's (``specs/core/geometry/bundle-adjustment.md`` § "The noise
/// estimate").
///
/// Args:
///     residual_norms: (n_obs,) float64 residual norms, +inf where the
///         residual is not valid.
///     obs_image: (n_obs,) uint32 image index per observation.
///     obs_point: (n_obs,) uint32 point index per observation.
///     inclusion: The ``Inclusion`` the residuals are read under.
///     keypoint_resolution_px: The least σ may be; positive and finite.
///     min_image_observations: An image with fewer observations in the data
///         reads the capture's σ (default 10).
///
/// Returns:
///     A ``MedianNoise``.
///
/// Raises:
///     ValueError: For an array not as long as ``obs_image`` or
///         ``inclusion.observations``, an index past ``inclusion``'s images or
///         points, a residual norm that is negative or NaN, and a
///         ``keypoint_resolution_px`` that is not positive and finite.
#[pyfunction]
#[pyo3(signature = (
    residual_norms,
    obs_image,
    obs_point,
    inclusion,
    keypoint_resolution_px,
    *,
    min_image_observations = MedianNoiseOptions::default().min_image_observations,
))]
pub fn median_noise(
    residual_norms: PyReadonlyArray1<'_, f64>,
    obs_image: PyReadonlyArray1<'_, u32>,
    obs_point: PyReadonlyArray1<'_, u32>,
    inclusion: PyRef<'_, PyInclusion>,
    keypoint_resolution_px: f64,
    min_image_observations: usize,
) -> PyResult<PyMedianNoise> {
    let inner = core_median_noise(
        &to_contiguous!(residual_norms),
        &to_contiguous!(obs_image),
        &to_contiguous!(obs_point),
        &inclusion.inner,
        keypoint_resolution_px,
        &MedianNoiseOptions {
            min_image_observations,
        },
    )
    .map_err(value_err)?;
    Ok(PyMedianNoise { inner })
}

/// Classify each image as fitting, stuck or unconstrained
/// (``specs/core/geometry/bundle-adjustment.md`` § "The image classes").
///
/// Args:
///     residual_norms: (n_obs,) float64 residual norms, +inf where not valid.
///     obs_image: (n_obs,) uint32 image index per observation.
///     obs_point: (n_obs,) uint32 point index per observation.
///     noise: The ``MedianNoise`` of the residuals; its capture σ is read.
///     inclusion: The ``Inclusion`` to classify under; not changed.
///     point_at_infinity: Optional (n_pt,) bool, the points that are
///         directions, whose observations do not count toward
///         ``min_observations``.
///     inlier_sigmas: The inlier test in units of the capture's σ (default 5).
///     stuck_fraction: Under this share within the test an image is stuck
///         (default 0.5).
///     leave_stuck_fraction: A stuck image is fitting again at this share
///         (default 0.6).
///     min_observations: Fewer observations of finite points in the data:
///         unconstrained (default 6).
///
/// Returns:
///     A dict ``{"inclusion", "observations_of_finite_points" (n_img,) int64,
///     "inlier_fraction" (n_img,) float64, "changed" int64}``: the new
///     ``Inclusion`` with the classes written, each image's count of
///     observations of finite points in the data, the share of its included
///     observations within the test (NaN with none or with no σ), and the
///     images whose class changed.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, a residual norm that is negative or NaN, a
///         noise level that is not positive and finite, and a setting out of
///         its range.
#[pyfunction]
#[pyo3(signature = (
    residual_norms,
    obs_image,
    obs_point,
    noise,
    inclusion,
    *,
    point_at_infinity = None,
    inlier_sigmas = ImageClassOptions::default().inlier_sigmas,
    stuck_fraction = ImageClassOptions::default().stuck_fraction,
    leave_stuck_fraction = ImageClassOptions::default().leave_stuck_fraction,
    min_observations = ImageClassOptions::default().min_observations,
))]
#[allow(clippy::too_many_arguments)]
pub fn classify_images<'py>(
    py: Python<'py>,
    residual_norms: PyReadonlyArray1<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    noise: PyRef<'py, PyMedianNoise>,
    inclusion: PyRef<'py, PyInclusion>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    inlier_sigmas: f64,
    stuck_fraction: f64,
    leave_stuck_fraction: f64,
    min_observations: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut next = inclusion.inner.clone();
    let at_infinity = point_at_infinity.as_ref().map(|m| to_contiguous!(m));
    let out = core_classify_images(
        &to_contiguous!(residual_norms),
        &to_contiguous!(obs_image),
        &to_contiguous!(obs_point),
        at_infinity.as_deref(),
        &noise.inner,
        &mut next,
        &ImageClassOptions {
            inlier_sigmas,
            stuck_fraction,
            leave_stuck_fraction,
            min_observations,
        },
    )
    .map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("inclusion", PyInclusion { inner: next })?;
    d.set_item(
        "observations_of_finite_points",
        indexes_to_py(py, &out.observations_of_finite_points),
    )?;
    d.set_item(
        "inlier_fraction",
        PyArray1::from_vec(py, out.inlier_fraction),
    )?;
    d.set_item("changed", indexes_to_py(py, &out.changed))?;
    Ok(d)
}

/// A step's report of what it set aside and re-admitted, with the new
/// ``Inclusion``.
fn changes_to_py<'py>(
    py: Python<'py>,
    inclusion: Inclusion,
    set_aside: &[usize],
    readmitted: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("inclusion", PyInclusion { inner: inclusion })?;
    d.set_item("set_aside", indexes_to_py(py, set_aside))?;
    d.set_item("readmitted", indexes_to_py(py, readmitted))?;
    Ok(d)
}

/// Set aside the observations that do not fit an image and a point that
/// otherwise fit, and re-admit those that fit again
/// (``specs/core/geometry/bundle-adjustment.md`` § "The mismatch test").
///
/// Args:
///     residual_norms: (n_obs,) float64 residual norms, +inf where not valid.
///     obs_image: (n_obs,) uint32 image index per observation.
///     obs_point: (n_obs,) uint32 point index per observation.
///     noise: The ``MedianNoise`` of the residuals; each image's σ is read.
///     inclusion: The ``Inclusion`` to test under; not changed.
///     protected: Optional (n_obs,) bool; a protected observation is never
///         set aside.
///     set_aside_sigmas: Over this many of the image's σ an included
///         observation is set aside (default 5; +inf sets nothing aside).
///     readmit_sigmas: Under this many a set-aside one is re-admitted
///         (default 4; at most ``set_aside_sigmas``).
///
/// Returns:
///     A dict ``{"inclusion", "set_aside" int64, "readmitted" int64}``: the
///     new ``Inclusion`` and the observations this call set aside and
///     re-admitted.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, a residual norm that is negative or NaN, a
///         noise level that is not positive and finite, and a setting out of
///         its range.
#[pyfunction]
#[pyo3(signature = (
    residual_norms,
    obs_image,
    obs_point,
    noise,
    inclusion,
    *,
    protected = None,
    set_aside_sigmas = MismatchOptions::default().set_aside_sigmas,
    readmit_sigmas = MismatchOptions::default().readmit_sigmas,
))]
#[allow(clippy::too_many_arguments)]
pub fn decide_mismatches<'py>(
    py: Python<'py>,
    residual_norms: PyReadonlyArray1<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    noise: PyRef<'py, PyMedianNoise>,
    inclusion: PyRef<'py, PyInclusion>,
    protected: Option<PyReadonlyArray1<'py, bool>>,
    set_aside_sigmas: f64,
    readmit_sigmas: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut next = inclusion.inner.clone();
    let protected = protected.as_ref().map(|m| to_contiguous!(m));
    let out = core_test_mismatches(
        &to_contiguous!(residual_norms),
        &to_contiguous!(obs_image),
        &to_contiguous!(obs_point),
        protected.as_deref(),
        &noise.inner,
        &mut next,
        &MismatchOptions {
            set_aside_sigmas,
            readmit_sigmas,
        },
    )
    .map_err(value_err)?;
    changes_to_py(py, next, &out.set_aside, &out.readmitted)
}

/// Set aside the points too few of whose observations are consistent with
/// them, and re-admit those with enough again
/// (``specs/core/geometry/bundle-adjustment.md`` § "The track test").
///
/// Args:
///     residual_norms: (n_obs,) float64 residual norms, +inf where not valid.
///     obs_image: (n_obs,) uint32 image index per observation.
///     obs_point: (n_obs,) uint32 point index per observation.
///     noise: The ``MedianNoise`` of the residuals; each image's σ is read.
///     inclusion: The ``Inclusion`` to test under; not changed.
///     protected: Optional (n_obs,) bool; a point with an included protected
///         observation is never set aside.
///     constrained: Optional (n_pt,) bool; a point whose position or
///         distance the caller owns (held or ranged) is never set aside, and
///         re-admitted where it was.
///     min_track: Fewer consistent observations: set aside (default 2).
///     inlier_sigmas: Consistent within this many of the image's σ
///         (default 5).
///     readmit_sigmas: Re-admission counts only those under this many
///         (default 4; at most ``inlier_sigmas``).
///
/// Returns:
///     A dict ``{"inclusion", "set_aside" int64, "readmitted" int64}``: the
///     new ``Inclusion`` and the points this call set aside and re-admitted.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, a residual norm that is negative or NaN, a
///         noise level that is not positive and finite, and a setting out of
///         its range.
#[pyfunction]
#[pyo3(signature = (
    residual_norms,
    obs_image,
    obs_point,
    noise,
    inclusion,
    *,
    protected = None,
    constrained = None,
    min_track = TrackOptions::default().min_track,
    inlier_sigmas = TrackOptions::default().inlier_sigmas,
    readmit_sigmas = TrackOptions::default().readmit_sigmas,
))]
#[allow(clippy::too_many_arguments)]
pub fn decide_tracks<'py>(
    py: Python<'py>,
    residual_norms: PyReadonlyArray1<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    noise: PyRef<'py, PyMedianNoise>,
    inclusion: PyRef<'py, PyInclusion>,
    protected: Option<PyReadonlyArray1<'py, bool>>,
    constrained: Option<PyReadonlyArray1<'py, bool>>,
    min_track: usize,
    inlier_sigmas: f64,
    readmit_sigmas: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut next = inclusion.inner.clone();
    let protected = protected.as_ref().map(|m| to_contiguous!(m));
    let constrained = constrained.as_ref().map(|m| to_contiguous!(m));
    let out = core_test_tracks(
        &to_contiguous!(residual_norms),
        &to_contiguous!(obs_image),
        &to_contiguous!(obs_point),
        protected.as_deref(),
        constrained.as_deref(),
        &noise.inner,
        &mut next,
        &TrackOptions {
            min_track,
            inlier_sigmas,
            readmit_sigmas,
        },
    )
    .map_err(value_err)?;
    changes_to_py(py, next, &out.set_aside, &out.readmitted)
}

/// The dict of one plain solve: [`adjustment_to_py`]'s, with ``kept``, the
/// observations the solve ran over as int64 indexes, or ``None`` where it
/// ran no round.
pub(crate) fn solve_to_py<'py>(
    py: Python<'py>,
    out: BundleAdjustment,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    pts: &[[f64; 3]],
) -> PyResult<Bound<'py, PyDict>> {
    let kept = out.final_round.as_ref().map(|f| indexes_to_py(py, &f.kept));
    let d = adjustment_to_py(py, out, quats, trans, pts)?;
    d.set_item("kept", kept)?;
    Ok(d)
}

/// One robust Levenberg–Marquardt solve over the observations ``included``
/// marks (``specs/core/geometry/bundle-adjustment.md`` § "The plain solve"),
/// for images taken through one or more cameras.
///
/// Jointly refines world-to-camera poses, world points, and optionally each
/// camera's focal length, distortion and principal point and each image's
/// intrinsic adjustment, by minimizing soft-L1 pixel reprojection error
/// (canonical frame; the camera looks along −Z). Every observation is read
/// through the camera of its own image. The solve runs at a soft-L1 loss
/// scale of ``loss_scale_sigmas * sigma_px`` pixels. It trims nothing, drops
/// no point for a short track and re-triangulates nothing. Its one inclusion
/// decision is the guard: an included observation whose residual at the
/// start is at or over ``guard_sigmas * sigma_px`` is left out (none with the
/// default +inf). An observation with no valid residual at the start is left
/// out.
///
/// Args:
///     cameras: Sequence of ``CameraIntrinsics``, one per camera (each
///         carries its own initial focal). Must not be empty.
///     image_camera: (n_img,) uint32 index into ``cameras`` of the camera that
///         took each image.
///     quaternions_wxyz: (n_img, 4) world-to-camera rotations (WXYZ).
///     translations: (n_img, 3) world-to-camera translations.
///     points: (n_pt, 3) world points; NaN rows are allowed.
///     uv: (n_obs, 2) observed pixels.
///     obs_image: (n_obs,) uint32 image index per observation.
///     obs_point: (n_obs,) uint32 point index per observation.
///     included: (n_obs,) bool, the observations to solve over, such as
///         ``Inclusion.included_observations(obs_point)``.
///     sigma_px: The noise level the loss scale and the guard are read in,
///         px; positive and finite.
///     loss_scale_sigmas: The soft-L1 loss scale in units of ``sigma_px``;
///         positive and finite.
///     point_at_infinity: Optional (n_pt,) bool mask; a marked row of
///         ``points`` is a world-frame direction. Absent and all-``False``
///         agree bit for bit.
///     held: Optional (n_pt,) bool mask of held points, whose coordinates
///         come back exactly as they went in.
///     distance: Optional (n_pt,) float64 distances of ranged points: a
///         strictly positive world-unit distance, ``+inf`` for a direction,
///         ``NaN`` where the point is not ranged. Held and ranged are
///         exclusive on one point.
///     distance_from: Optional (n_pt,) sequence; each entry is an image index,
///         or a sequence of image indices whose camera centres are averaged,
///         with ``-1`` (or an empty sequence) for none. A finite ``distance``
///         requires one; ``+inf`` and ``NaN`` rows ignore it.
///     free_points_cross: Let each free point come back as a position or a
///         direction, whichever the solve decides (default True). ``False``
///         keeps each free point in the representation it is handed in.
///     protected: Optional (n_obs,) bool mask of protected observations,
///         which pass the guard where they are included and take the loss
///         scale ``protected_loss_scale`` times the solve's.
///     protected_loss_scale: Multiplier on the solve's loss scale for
///         protected observations (default 3.0; positive and finite).
///     opt_f: Release each camera's focal. Every camera must be
///         SIMPLE_PINHOLE, SIMPLE_FISHEYE, SIMPLE_RADIAL_FISHEYE,
///         SFMTOOL_FISHEYE or SFMTOOL_PINHOLE.
///     opt_k1: Release each camera's radial coefficient. Every camera must be
///         SIMPLE_RADIAL_FISHEYE.
///     opt_bspline: Release each camera's radial spline coefficients. Every
///         camera must be SFMTOOL_FISHEYE or SFMTOOL_PINHOLE with a defined
///         spline (at least two coefficients and a positive
///         ``bspline_theta_max`` / ``bspline_rho_max``). Exclusive with
///         ``opt_k1``.
///     opt_pp: Release each camera's principal point, on any model.
///     opt_image_f: Release each image's focal scale, on the models ``opt_f``
///         admits. The images' mean scale, the geometric mean of
///         ``1 + focal``, is moved into the camera's focal after the solve.
///     opt_image_pp: Release each image's principal-point offset, on any
///         model. The images' mean offset is moved into the camera's
///         principal point after the solve.
///     opt_image_radial_bspline: Release each image's radial correction.
///         Every camera must be SFMTOOL_PINHOLE with a positive, finite
///         ``bspline_rho_max`` and a spline that is empty or has at least two
///         coefficients. The images' mean correction is moved into the
///         camera's spline after the solve.
///     opt_image_rolling_shutter: Release each image's rolling-shutter rates.
///         Every camera must be SFMTOOL_PINHOLE and have a
///         ``rolling_shutter_scanlines`` entry. The mean of the camera's
///         images' rates keeps its starting value.
///     image_adjustments: Optional (n_img, 3) float64 array of each image's
///         intrinsic adjustment, ``[focal, a_x, a_y]``: the focal scale (the
///         image's focal is the camera's times ``1 + focal``) and the
///         principal-point offset in units of the image's short side. Held
///         unless a per-image release moves it; absent is every image read
///         through its camera exactly.
///     image_radial_bspline_adjustments: Optional (n_img, 2) float64 array of
///         each image's radial correction ``[e_0, e_1]``, the coefficients of
///         the two-coefficient basis on its camera's spline domain, in units of
///         the normalized radius; absent is zero for every image. Held unless
///         ``opt_image_radial_bspline`` moves it.
///     image_rolling_shutter_rates: Optional (n_img, 3) float64 array of each
///         image's rolling-shutter rates ``[wx, wy, wz]``, in radians per
///         short side of readout; absent is zero for every image. Held unless
///         ``opt_image_rolling_shutter`` moves it.
///     rolling_shutter_scanlines: Optional sequence with one entry per camera,
///         ``"ROWS"``, ``"COLUMNS"`` or ``None``: what each camera's images'
///         rates are read on. A camera whose images have non-zero rates, or
///         that releases them, needs one; for any other camera it is not
///         read.
///     bspline_trend: The support weight ``κ`` of the trend regularization of
///         a released spline (positive and finite, default ``0.01``); ``None``
///         turns it off.
///     bspline_trend_cubic: Whether the trend carries the ``τ³`` term (default
///         ``True``); read only with ``bspline_trend``.
///     image_prior: Optional dict choosing the widths of the prior on a
///         per-image release: ``loose`` and ``floor`` (each a dict of
///         ``focal``, ``principal_point``, ``radial_bspline`` and
///         ``rolling_shutter``, defaults 0.1, 0.1, 0.01 and 0.01 loose and
///         0.001, 0.001, 1e-4 and 1e-4 floor; the focal's of
///         ``log(1 + focal)``, read as a fraction), ``fixed`` (such a
///         dict, or ``None`` to derive the widths from the solve, the
///         default), and ``bound`` (such a dict, defaults 0.1, 0.05, 0.05 and
///         0.1): how far each component of a released adjustment may be
///         from its camera's shared value at the start of a round, on either
///         side, positive, or ``inf`` for no bound. An adjustment outside its
///         interval when a round starts is moved to the nearer end, and the
///         image's pose with it so that its points project where they did.
///     guard_spared: Optional (n_obs,) bool; an included observation it marks
///         passes the guard, and is left out only where it cannot take part:
///         its residual is not valid, or its point is not finite, does not
///         project or is under the in-front floor. It is solved at the same
///         loss scale as the others.
///     guard_sigmas: The guard in units of ``sigma_px``; positive, +inf (the
///         default) is no guard.
///     max_iters: The LM iteration budget (default 60).
///     min_obs: With fewer observations to solve over the solve exits
///         degenerate: the state passes through and every residual norm is
///         +inf (default 12).
///     progress: A ``sfmtool.progress.Progress`` that receives the solve's
///         round, its values and iteration count. Cancelling it stops the
///         call. The GIL is released while it runs.
///
/// Returns:
///     A dict ``{"cameras", "quaternions_wxyz" (n_img, 4), "translations"
///     (n_img, 3), "points" (n_pt, 3), "residual_norms" (n_obs,),
///     "point_at_infinity" (n_pt,), "free_point_decision", "image_adjustments"
///     (n_img, 3), "image_priors", "images_at_bound", "rounds", "kept"}``. ``cameras`` holds one
///     ``CameraIntrinsics`` per input camera, in order, with its released
///     parameters replaced by the solved ones. ``point_at_infinity`` is
///     ``True`` where the returned row is a direction and ``False`` where it
///     is a position. ``free_point_decision`` is ``None`` with
///     ``free_points_cross=False`` or on a degenerate exit, and otherwise a
///     dict with keys ``sigma_px`` (or ``None``), ``observation_count``,
///     ``outlier_count``, ``decided``, ``converged``, ``to_finite``,
///     ``to_direction`` and ``unscored``. ``residual_norms`` are unweighted
///     reprojection norms at the final state for every observation, included
///     or not, ``+inf`` where the point is non-finite, behind the camera or
///     outside the model domain.
///     ``image_adjustments`` (n_img, 3), ``image_radial_bspline_adjustments``
///     (n_img, 2) and ``image_rolling_shutter_rates`` (n_img, 3) are every
///     image's adjustment after the solve, in the inputs' layouts.
///     ``image_priors`` holds one entry per camera: ``None`` where the camera
///     released nothing per image, and otherwise a dict of ``widths`` (the
///     widths the final round ran under, ``NaN`` for a parameter not released
///     per image), ``derived`` and ``spread`` (the last derivation's spread
///     before it was clamped, ``NaN`` where nothing was derived), each widths
///     dict holding ``focal``, ``principal_point``, ``radial_bspline`` and
///     ``rolling_shutter``. ``images_at_bound`` lists the components of the
///     released adjustments that the solve ended at their bounds, each a
///     dict of ``image``, ``parameter`` (``"focal"``, ``"principal_point"``,
///     ``"radial_bspline"`` or ``"rolling_shutter"``), ``component`` (which of
///     the parameter's, 0 for the focal) and ``side`` (``"upper"`` or
///     ``"lower"``); such an image's pose is more likely wrong than its lens to
///     have moved that far. ``rounds`` holds one dict per round that ran, in
///     order (one, or two where a per-image prior is derived, which runs the
///     round a second time under the derived widths): ``end``, how it ended (``"converged"``,
///     ``"settled_at_guard"``, the poses and points settled with a camera's
///     distortion held at its step guard, or ``"stopped"``, the iteration
///     budget ran out), ``kept_observations``, the observations it solved
///     over, ``sigma_px``, the noise level it weighed its per-image prior
///     at in px (``None`` where no camera releases a per-image parameter),
///     and ``start_cost`` and ``cost``, the cost its damping ladder compared
///     before its first iteration and at its end, in px² (the robust data
///     cost over the kept observations at the round's loss scale, with the
///     per-image prior and the splines' penalty).
///     ``kept`` holds the observations the solve ran over, the given set less
///     the guard's and those with no valid residual, as int64 indexes in
///     increasing order, or ``None`` where it ran no round. No argument is
///     changed.
///
/// Raises:
///     ValueError: On a shape mismatch, an empty ``cameras``,
///         an index out of range in ``image_camera``, ``obs_image`` or
///         ``obs_point``, a malformed ``distance_from`` entry, a release some
///         camera's model does not admit, ``opt_k1`` with ``opt_bspline``,
///         ``image_adjustments``, ``image_radial_bspline_adjustments`` or
///         ``image_rolling_shutter_rates`` of the wrong shape,
///         ``rolling_shutter_scanlines`` of the wrong length or with an entry
///         other than ``"ROWS"``, ``"COLUMNS"`` or ``None``, an image
///         correction its camera cannot take (non-finite, on another model,
///         or rates on a camera with no scanlines setting), an ``image_prior`` with an
///         unknown key, a width that is not positive and finite or a bound
///         that is not positive, a
///         ``protected_loss_scale`` that is not positive and finite, or
///         a point constraint the kernel refuses (held and ranged together, a
///         non-positive distance, a finite distance with no origin, an origin
///         past the image set), an ``included`` or ``guard_spared`` not as
///         long as ``obs_image``, a ``sigma_px`` or ``loss_scale_sigmas`` that
///         is not positive and finite, or a ``guard_sigmas`` that is not
///         positive.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[pyo3(signature = (
    cameras,
    image_camera,
    quaternions_wxyz,
    translations,
    points,
    uv,
    obs_image,
    obs_point,
    included,
    sigma_px,
    loss_scale_sigmas,
    *,
    point_at_infinity = None,
    held = None,
    distance = None,
    distance_from = None,
    free_points_cross = FreePointPolicy::default().cross,
    protected = None,
    protected_loss_scale = DEFAULT_PROTECTED_LOSS_SCALE,
    guard_spared = None,
    opt_f = false,
    opt_k1 = false,
    opt_bspline = false,
    opt_pp = false,
    opt_image_f = false,
    opt_image_pp = false,
    opt_image_radial_bspline = false,
    opt_image_rolling_shutter = false,
    image_adjustments = None,
    image_radial_bspline_adjustments = None,
    image_rolling_shutter_rates = None,
    rolling_shutter_scanlines = None,
    image_prior = None,
    bspline_trend = Some(SplineTrendOptions::default().support_weight),
    bspline_trend_cubic = SplineTrendOptions::default().cubic,
    guard_sigmas = BundleSolveOptions::new(1.0).guard_sigmas,
    max_iters = BundleSolveOptions::new(1.0).max_iters,
    min_obs = BundleSolveOptions::new(1.0).min_obs,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_solve<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    included: PyReadonlyArray1<'py, bool>,
    sigma_px: f64,
    loss_scale_sigmas: f64,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    held: Option<PyReadonlyArray1<'py, bool>>,
    distance: Option<PyReadonlyArray1<'py, f64>>,
    distance_from: Option<Bound<'py, PyAny>>,
    free_points_cross: bool,
    protected: Option<PyReadonlyArray1<'py, bool>>,
    protected_loss_scale: f64,
    guard_spared: Option<PyReadonlyArray1<'py, bool>>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    image_prior: Option<Bound<'py, PyDict>>,
    bspline_trend: Option<f64>,
    bspline_trend_cubic: bool,
    guard_sigmas: f64,
    max_iters: usize,
    min_obs: usize,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let SceneArgs {
        mut quats,
        mut trans,
        points: mut pts,
        uv: uv_rows,
        obs_image: oi,
        obs_point: op,
    } = read_scene(
        &quaternions_wxyz,
        &translations,
        &points,
        &uv,
        &obs_image,
        &obs_point,
    )?;
    let releases = Releases {
        f: opt_f,
        k1: opt_k1,
        bspline: opt_bspline,
        pp: opt_pp,
        image_f: opt_image_f,
        image_pp: opt_image_pp,
        image_radial_bspline: opt_image_radial_bspline,
        image_rolling_shutter: opt_image_rolling_shutter,
    };
    let cams = read_cameras(
        &cameras,
        &image_camera,
        image_adjustments.as_ref(),
        image_radial_bspline_adjustments.as_ref(),
        image_rolling_shutter_rates.as_ref(),
        rolling_shutter_scanlines.as_deref(),
        quats.len(),
        Some(&releases),
    )?;
    let prior = image_prior_from_py(image_prior.as_ref())?;
    let point_args = read_points(
        pts.len(),
        quats.len(),
        oi.len(),
        point_at_infinity.as_ref(),
        held.as_ref(),
        distance.as_ref(),
        distance_from.as_ref(),
        protected.as_ref(),
        protected_loss_scale,
    )?;
    let guard_spared = read_mask(guard_spared.as_ref(), "guard_spared", "n_obs", oi.len())?;
    let included = to_contiguous!(included).into_owned();
    let trend = spline_trend(bspline_trend, bspline_trend_cubic);
    let options = BundleSolveOptions {
        loss_scale_sigmas,
        guard_sigmas,
        max_iters,
        min_obs,
    };

    let (out, cancelled) = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        let out = core_bundle_adjust_solve(
            &cams.ba_cameras(trend),
            &mut quats,
            &mut trans,
            &mut pts,
            &uv_rows,
            &oi,
            &op,
            point_args.point_at_infinity.as_deref(),
            &included,
            sigma_px,
            point_args.constraints.as_ref(),
            FreePointPolicy {
                cross: free_points_cross,
            },
            point_args.protected.as_deref(),
            protected_loss_scale,
            guard_spared.as_deref(),
            releases.f,
            releases.k1,
            releases.bspline,
            releases.pp,
            releases.image_f,
            releases.image_pp,
            releases.image_radial_bspline,
            releases.image_rolling_shutter,
            Some(&prior),
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let out = out.map_err(value_err)?;
    if cancelled {
        return Err(cancelled_err(Cancelled));
    }
    solve_to_py(py, out, &quats, &trans, &pts)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInclusion>()?;
    m.add_class::<PyMedianNoise>()?;
    // The name of each code of an `Inclusion`'s arrays, in code order, so a
    // caller labels a code, or builds an array, without hard-coding the
    // numbering.
    m.add(
        "OBSERVATION_INCLUSION_NAMES",
        PyTuple::new(m.py(), OBSERVATION_INCLUSION_NAMES)?,
    )?;
    m.add(
        "POINT_INCLUSION_NAMES",
        PyTuple::new(m.py(), POINT_INCLUSION_NAMES)?,
    )?;
    m.add(
        "IMAGE_CLASS_NAMES",
        PyTuple::new(m.py(), IMAGE_CLASS_NAMES)?,
    )?;
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust_solve, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(median_noise, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(classify_images, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(decide_mismatches, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(decide_tracks, m)?)?;
    Ok(())
}
