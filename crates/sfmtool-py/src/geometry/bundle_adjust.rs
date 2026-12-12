// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the staged bundle adjustment
//! ([`sfmtool_core::geometry::bundle_adjust()`]).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::camera::{
    CameraIntrinsics, CameraModel, IntrinsicAdjustment, RollingShutterScanlines,
};
use sfmtool_core::geometry::{
    bundle_adjust as core_bundle_adjust, BaCameras, BaSchedule, DistanceReference,
    FreePointDecision, FreePointPolicy, ImagePrior, ImagePriorOptions, ImagePriorWidths,
    PointConstraints, RoundEnd, SplineTrendOptions,
};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::bundle_adjust::focal_is_releasable;

use crate::geometry::camera_intrinsics::parse_scanlines;
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;

/// Read the `distance_from` argument into one optional reference per point.
///
/// The argument is a sequence of `n_pt` entries, each an image index or a
/// sequence of image indices whose camera centres are averaged; a negative index
/// (the documented `-1`) is "no origin". One iteration covers every accepted
/// form, because a numpy integer array yields scalars that convert to an index
/// and a list of lists yields sequences -- so the caller can pass the flat array
/// that covers the common single-image case without the binding growing a second
/// path for it.
fn parse_distance_from(
    obj: &Bound<'_, PyAny>,
    n_pt: usize,
) -> PyResult<Vec<Option<DistanceReference>>> {
    let mut out: Vec<Option<DistanceReference>> = Vec::with_capacity(n_pt);
    for (p, item) in obj.try_iter()?.enumerate() {
        let item = item?;
        if let Ok(k) = item.extract::<i64>() {
            out.push((k >= 0).then_some(DistanceReference::Image(k as u32)));
            continue;
        }
        let ks: Vec<i64> = item.extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "distance_from[{p}] must be an image index or a sequence of image \
                 indices, got {}",
                item.get_type()
                    .qualname()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "an unknown type".to_string())
            ))
        })?;
        let kept: Vec<u32> = ks.iter().filter(|&&k| k >= 0).map(|&k| k as u32).collect();
        if kept.len() != ks.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "distance_from[{p}] mixes a negative index into a set of images; \
                 a set is averaged, so every member has to be a real image"
            )));
        }
        out.push((!kept.is_empty()).then_some(DistanceReference::ImageMean(kept)));
    }
    if out.len() != n_pt {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "distance_from must have one entry per point: {} given for {n_pt} points",
            out.len()
        )));
    }
    Ok(out)
}

/// Build the kernel's point constraints from the three per-point arguments,
/// or `None` when the caller owns no point -- which is the off position the
/// parity requirement is stated against.
///
/// The rules are [`PointConstraints::from_arrays`]'s, so this binding and the
/// reconstruction-level adjustment that reads the same statements out of a
/// file's constraint columns cannot disagree about what they mean; what is left
/// here is the exception type.
fn build_constraints(
    held: Option<&[bool]>,
    distance: Option<&[f64]>,
    origins: &[Option<DistanceReference>],
    n_pt: usize,
    n_img: usize,
) -> PyResult<Option<PointConstraints>> {
    PointConstraints::from_arrays(held, distance, origins, n_pt, n_img).map_err(value_err)
}

/// The release gates the binding holds every camera to: each requested
/// release must be one the camera's model admits, or the call raises rather
/// than letting the kernel hold that camera's parameter fixed behind the
/// caller's back.
#[allow(clippy::too_many_arguments)]
fn check_releases(
    cameras: &[CameraIntrinsics],
    scanlines: &[Option<RollingShutterScanlines>],
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_image_f: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
) -> PyResult<()> {
    // The two distortion rungs live on different models, so no camera could
    // ever satisfy both releases — reject the combination up front with the
    // real reason rather than whichever model gate happens to fire first.
    if opt_k1 && opt_bspline {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "opt_k1 and opt_bspline are mutually exclusive (no camera model \
             carries both a radial coefficient and a spline)",
        ));
    }
    for (j, camera) in cameras.iter().enumerate() {
        let model = camera.model_name();
        // The kernel's focal column `∂(u, v)/∂f = (u − cx)/f` is exact only on
        // the models `focal_is_releasable` admits; the message below names the
        // same five.
        if opt_f && !focal_is_releasable(camera) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "opt_f requires every camera to be SIMPLE_PINHOLE, EQUIDISTANT_FISHEYE, \
                 SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE or SFMTOOL_PINHOLE; camera {j} \
                 is {model}"
            )));
        }
        // Each image's log-focal-scale column `u − cx_i` is exact on the same
        // five models.
        if opt_image_f && !focal_is_releasable(camera) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "opt_image_f requires every camera to be SIMPLE_PINHOLE, \
                 EQUIDISTANT_FISHEYE, SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE or \
                 SFMTOOL_PINHOLE; camera {j} is {model}"
            )));
        }
        // The per-image corrections exist on `SFMTOOL_PINHOLE` alone; the
        // radial correction also needs a spline domain to live on and a
        // spline the two-coefficient basis inserts into, and the rates the
        // camera's scanlines setting to be read on.
        let pinhole = matches!(camera.model, CameraModel::SfmtoolPinhole { .. });
        if opt_image_radial_bspline {
            let domain = camera
                .model
                .radial_spline()
                .is_some_and(|(bspline, d_max, _)| {
                    bspline.len() != 1 && d_max.is_finite() && d_max > 0.0
                });
            if !pinhole {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "opt_image_radial_bspline requires every camera to be SFMTOOL_PINHOLE; \
                     camera {j} is {model}"
                )));
            }
            if !domain {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "opt_image_radial_bspline requires a positive, finite bspline_rho_max and \
                     a spline that is empty or has at least two coefficients; camera {j}'s \
                     is not"
                )));
            }
        }
        if opt_image_rolling_shutter {
            if !pinhole {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "opt_image_rolling_shutter requires every camera to be SFMTOOL_PINHOLE; \
                     camera {j} is {model}"
                )));
            }
            if scanlines[j].is_none() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "opt_image_rolling_shutter requires every camera's \
                     rolling_shutter_scanlines, \"ROWS\" or \"COLUMNS\"; camera {j} has none"
                )));
            }
        }
        // The curvature rung exists on exactly one model — no other camera has
        // a single radial coefficient acting on `θ` for `f·θ³·û` to be its
        // exact derivative.
        if opt_k1 && !matches!(camera.model, CameraModel::SimpleRadialFisheye { .. }) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "opt_k1 requires every camera to be SIMPLE_RADIAL_FISHEYE; camera {j} \
                 is {model}"
            )));
        }
        // The spline rung exists on the two models that carry a spline, whose
        // dimensionless coefficients act on the ray's own radial coordinate —
        // and the spline must be defined for there to be anything to release.
        if opt_bspline {
            match camera.model.radial_spline() {
                Some((bspline, d_max, _)) => {
                    if bspline.len() < 2 || !(d_max.is_finite() && d_max > 0.0) {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "opt_bspline requires a defined spline (at least two \
                             coefficients on a positive bspline_theta_max / \
                             bspline_rho_max); camera {j}'s is not"
                        )));
                    }
                }
                None => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "opt_bspline requires every camera to be SFMTOOL_FISHEYE or \
                         SFMTOOL_PINHOLE; camera {j} is {model}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Staged bundle adjustment for images taken through one or more cameras.
///
/// Jointly refines world-to-camera poses, world points, and optionally each
/// camera's focal length, distortion and principal point by minimizing soft-L1 pixel
/// reprojection error over a trim schedule with inter-round retriangulation
/// (canonical frame; the camera looks along −Z). Every observation is read
/// through the camera of its own image. The algorithm, and the reasons behind
/// each option, are in ``specs/core/geometry/bundle-adjustment.md``.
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
///     free_points_cross: Solve free points in inverse depth and decide at the
///         end of the solve whether each is stored as a position or a
///         direction (default True). ``False`` keeps each free point in the
///         representation it is handed in.
///     protected: Optional (n_obs,) bool mask of protected observations, which
///         no trim gate removes and which take the loss scale
///         ``protected_loss_scale * loss_scale``.
///     protected_loss_scale: Multiplier on each stage's loss scale for
///         protected observations (default 3.0; positive and finite).
///     opt_f: Release each camera's focal. Every camera must be
///         SIMPLE_PINHOLE, EQUIDISTANT_FISHEYE, SIMPLE_RADIAL_FISHEYE,
///         SFMTOOL_FISHEYE or SFMTOOL_PINHOLE.
///     opt_k1: Release each camera's radial coefficient. Every camera must be
///         SIMPLE_RADIAL_FISHEYE.
///     opt_bspline: Release each camera's radial spline coefficients. Every
///         camera must be SFMTOOL_FISHEYE or SFMTOOL_PINHOLE with a defined
///         spline (at least two coefficients and a positive
///         ``bspline_theta_max`` / ``bspline_rho_max``). Exclusive with
///         ``opt_k1``.
///     opt_pp: Release each camera's principal point, on any model; it needs
///         no focal release beside it. A candidate step that would put a
///         principal point outside its image is rejected.
///     opt_image_f: Release each image's focal scale, on the models ``opt_f``
///         admits. The camera's focal is held in the solve and takes the
///         images' mean after every round. The scale is solved, held and
///         re-centred as its log ``log(1 + focal)``, so that mean is the
///         geometric mean of ``1 + focal``.
///     opt_image_pp: Release each image's principal-point offset, on any
///         model. The camera's principal point is held in the solve and takes
///         the images' mean after every round.
///     opt_image_radial_bspline: Release each image's radial correction.
///         Every camera must be SFMTOOL_PINHOLE with a positive, finite
///         ``bspline_rho_max`` and a spline that is empty or has at least two
///         coefficients. The mean of the camera's images' corrections is held
///         through each round and moved into the camera's spline after it.
///     opt_image_rolling_shutter: Release each image's rolling-shutter rates.
///         Every camera must be SFMTOOL_PINHOLE and have a
///         ``rolling_shutter_scanlines`` entry. The mean of the camera's
///         images' rates is held at its value when the solve starts.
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
///     bspline_trend: The support weight ``κ`` (positive and finite, default
///         ``0.01``) of the trend regularization of a released spline: a
///         coefficient with much less data than ``κ`` of the camera's
///         best-supported one is placed by a global ``a·τ² + b·τ³`` trend that
///         the well-supported coefficients decide, and an ``SFMTOOL_FISHEYE``
///         step must keep the camera's farthest observation within reach.
///         ``None`` turns it off, leaving the second-difference penalty alone.
///     bspline_trend_cubic: Whether the trend carries the ``τ³`` term (default
///         ``True``); read only with ``bspline_trend``.
///     image_prior: Optional dict choosing the widths of the prior on a
///         per-image release: ``loose`` and ``floor`` (each a dict of
///         ``focal``, ``principal_point``, ``radial_bspline`` and
///         ``rolling_shutter``, defaults 0.1, 0.1, 0.01 and 0.01 loose and
///         0.001, 0.001, 1e-4 and 1e-4 floor; the focal's of
///         ``log(1 + focal)``, read as a fraction), and ``fixed`` (such a
///         dict, or ``None`` to derive the widths from the solve, the
///         default).
///     schedule: [(trim_px, loss_scale), ...] staged rounds
///         (default [(50, 5), (12, 2), (4, 1)]); must not be empty.
///     max_iters: LM iteration budget per round (default 60).
///     min_track: Trim survivors a point needs to stay in a solve (default 2).
///     min_obs: Below this many trim survivors the round exits degenerate:
///         state passes through, all residual norms +inf (default 12).
///
/// Returns:
///     A dict ``{"cameras", "quaternions_wxyz" (n_img, 4), "translations"
///     (n_img, 3), "points" (n_pt, 3), "residual_norms" (n_obs,),
///     "point_at_infinity" (n_pt,), "free_point_decision", "image_adjustments"
///     (n_img, 3), "image_priors", "round_ends"}``. ``cameras`` holds one
///     ``CameraIntrinsics`` per input camera, in order, with its released
///     parameters replaced by the solved ones. ``point_at_infinity`` is
///     ``True`` where the returned row is a direction and ``False`` where it
///     is a position. ``free_point_decision`` is ``None`` with
///     ``free_points_cross=False`` or on a degenerate exit, and otherwise a
///     dict with keys ``sigma_px`` (or ``None``), ``observation_count``,
///     ``outlier_count``, ``decided``, ``converged``, ``to_finite``,
///     ``to_direction`` and ``unscored``. ``residual_norms`` are unweighted
///     reprojection norms at the final state, ``+inf`` where the point is
///     non-finite, behind the camera or outside the model domain.
///     ``image_adjustments`` (n_img, 3), ``image_radial_bspline_adjustments``
///     (n_img, 2) and ``image_rolling_shutter_rates`` (n_img, 3) are every
///     image's adjustment after the solve, in the inputs' layouts.
///     ``image_priors`` holds one entry per camera: ``None`` where the camera
///     released nothing per image, and otherwise a dict of ``widths`` (the
///     widths the final round ran under, ``NaN`` for a parameter not released
///     per image), ``derived`` and ``spread`` (the last derivation's spread
///     before it was clamped, ``NaN`` where nothing was derived), each widths
///     dict holding ``focal``, ``principal_point``, ``radial_bspline`` and
///     ``rolling_shutter``. ``round_ends`` holds how each round that ran its
///     solve ended, in schedule order: ``"converged"``,
///     ``"settled_at_guard"`` (the poses and points settled with a camera's
///     distortion held at its step guard) or ``"stopped"`` (the iteration
///     budget ran out).
///
/// Raises:
///     ValueError: On a shape mismatch, an empty ``cameras`` or ``schedule``,
///         an index out of range in ``image_camera``, ``obs_image`` or
///         ``obs_point``, a malformed ``distance_from`` entry, a release some
///         camera's model does not admit, ``opt_k1`` with ``opt_bspline``,
///         ``image_adjustments``, ``image_radial_bspline_adjustments`` or
///         ``image_rolling_shutter_rates`` of the wrong shape,
///         ``rolling_shutter_scanlines`` of the wrong length or with an entry
///         other than ``"ROWS"``, ``"COLUMNS"`` or ``None``, an image
///         correction its camera cannot take (non-finite, on another model,
///         or rates on a camera with no scanlines setting), an ``image_prior`` with an
///         unknown key or a width that is not positive and finite, a
///         ``protected_loss_scale`` that is not positive and finite, or
///         a point constraint the kernel refuses (held and ranged together, a
///         non-positive distance, a finite distance with no origin, an origin
///         past the image set).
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
    point_at_infinity=None,
    held=None,
    distance=None,
    distance_from=None,
    free_points_cross=true,
    protected=None,
    protected_loss_scale=3.0,
    opt_f=false,
    opt_k1=false,
    opt_bspline=false,
    opt_pp=false,
    opt_image_f=false,
    opt_image_pp=false,
    image_adjustments=None,
    image_prior=None,
    schedule=vec![(50.0, 5.0), (12.0, 2.0), (4.0, 1.0)],
    max_iters=60,
    min_track=2,
    min_obs=12,
    opt_image_radial_bspline=false,
    opt_image_rolling_shutter=false,
    image_radial_bspline_adjustments=None,
    image_rolling_shutter_rates=None,
    rolling_shutter_scanlines=None,
    bspline_trend=Some(SplineTrendOptions::default().support_weight),
    bspline_trend_cubic=true,
))]
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'_, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    held: Option<PyReadonlyArray1<'py, bool>>,
    distance: Option<PyReadonlyArray1<'py, f64>>,
    distance_from: Option<Bound<'py, PyAny>>,
    free_points_cross: bool,
    protected: Option<PyReadonlyArray1<'py, bool>>,
    protected_loss_scale: f64,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_prior: Option<Bound<'py, PyDict>>,
    schedule: Vec<(f64, f64)>,
    max_iters: usize,
    min_track: usize,
    min_obs: usize,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    bspline_trend: Option<f64>,
    bspline_trend_cubic: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if quaternions_wxyz.shape()[1] != 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "quaternions_wxyz must have shape (n_img, 4)",
        ));
    }
    if translations.shape()[1] != 3 || points.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "translations and points must have shape (n, 3)",
        ));
    }
    if translations.shape()[0] != quaternions_wxyz.shape()[0] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "quaternions_wxyz and translations must share n_img",
        ));
    }
    if uv.shape()[1] != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "uv must have shape (n_obs, 2)",
        ));
    }
    if obs_image.shape()[0] != obs_point.shape()[0] || obs_image.shape()[0] != uv.shape()[0] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "obs_image, obs_point, and uv must share the same length",
        ));
    }
    if schedule.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "schedule must have at least one (trim_px, loss_scale) round",
        ));
    }
    let cams: Vec<CameraIntrinsics> = cameras.iter().map(|c| c.inner.clone()).collect();
    if cams.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "cameras must hold at least one CameraIntrinsics",
        ));
    }
    let scanlines: Vec<Option<RollingShutterScanlines>> = match rolling_shutter_scanlines {
        Some(entries) => {
            if entries.len() != cams.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "rolling_shutter_scanlines must have one entry per camera: {} given for \
                     {} cameras",
                    entries.len(),
                    cams.len()
                )));
            }
            entries
                .iter()
                .map(|e| e.as_deref().map(parse_scanlines).transpose())
                .collect::<PyResult<_>>()?
        }
        None => vec![None; cams.len()],
    };
    // Every requested release must be one each camera's model admits; the
    // binding raises rather than letting the kernel degrade it.
    check_releases(
        &cams,
        &scanlines,
        opt_f,
        opt_k1,
        opt_bspline,
        opt_image_f,
        opt_image_radial_bspline,
        opt_image_rolling_shutter,
    )?;
    let prior = image_prior_from_py(image_prior.as_ref())?;

    let n_img = quaternions_wxyz.shape()[0];
    let image_camera: Vec<u32> = to_contiguous!(image_camera).into_owned();
    if image_camera.len() != n_img {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "image_camera must have shape (n_img,): {} given for {n_img} images",
            image_camera.len()
        )));
    }
    if let Some(&bad) = image_camera.iter().find(|&&j| j as usize >= cams.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "image_camera index {bad} out of range ({} cameras)",
            cams.len()
        )));
    }
    // Each image's adjustment, from the three arrays that hold its parts;
    // `None` where the caller gave none of them.
    let rows_of = |name: &str,
                   a: Option<PyReadonlyArray2<'py, f64>>,
                   width: usize|
     -> PyResult<Option<Vec<f64>>> {
        let Some(a) = a else {
            return Ok(None);
        };
        if a.shape() != [n_img, width] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} must have shape (n_img, {width}): {:?} given for {n_img} images",
                a.shape()
            )));
        }
        Ok(Some(to_contiguous!(a).into_owned()))
    };
    let adjustment_rows = rows_of("image_adjustments", image_adjustments, 3)?;
    let radial_rows = rows_of(
        "image_radial_bspline_adjustments",
        image_radial_bspline_adjustments,
        2,
    )?;
    let rate_rows = rows_of(
        "image_rolling_shutter_rates",
        image_rolling_shutter_rates,
        3,
    )?;
    let adjustments: Option<Vec<IntrinsicAdjustment>> = if adjustment_rows.is_none()
        && radial_rows.is_none()
        && rate_rows.is_none()
    {
        None
    } else {
        let at = |rows: &Option<Vec<f64>>, i: usize, k: usize, width: usize| {
            rows.as_ref().map_or(0.0, |r| r[i * width + k])
        };
        Some(
            (0..n_img)
                .map(|i| IntrinsicAdjustment {
                    focal: at(&adjustment_rows, i, 0, 3),
                    principal_point: [at(&adjustment_rows, i, 1, 3), at(&adjustment_rows, i, 2, 3)],
                    radial_bspline: [at(&radial_rows, i, 0, 2), at(&radial_rows, i, 1, 2)],
                    rolling_shutter: [
                        at(&rate_rows, i, 0, 3),
                        at(&rate_rows, i, 1, 3),
                        at(&rate_rows, i, 2, 3),
                    ],
                })
                .collect(),
        )
    };
    // An image correction its camera cannot take raises here, naming the
    // image, rather than in the kernel's own check.
    if let Some(adjustments) = &adjustments {
        for (i, (a, &j)) in adjustments.iter().zip(&image_camera).enumerate() {
            cams[j as usize]
                .check_adjustment(a, scanlines[j as usize])
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("image {i}: {e}")))?;
        }
    }
    let n_pt = points.shape()[0];
    if let Some(ref mask) = point_at_infinity {
        if mask.shape()[0] != n_pt {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "point_at_infinity must have shape (n_pt,)",
            ));
        }
    }
    if let Some(ref mask) = held {
        if mask.shape()[0] != n_pt {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "held must have shape (n_pt,)",
            ));
        }
    }
    if let Some(ref r) = distance {
        if r.shape()[0] != n_pt {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "distance must have shape (n_pt,)",
            ));
        }
    }
    if let Some(ref mask) = protected {
        if mask.shape()[0] != uv.shape()[0] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "protected must have shape (n_obs,)",
            ));
        }
    }
    if !(protected_loss_scale.is_finite() && protected_loss_scale > 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "protected_loss_scale must be positive and finite",
        ));
    }
    let held_mask: Option<Vec<bool>> = held.map(|m| to_contiguous!(m).into_owned());
    let distance_values: Option<Vec<f64>> = distance.map(|r| to_contiguous!(r).into_owned());
    let origins = match &distance_from {
        Some(obj) => parse_distance_from(obj, n_pt)?,
        None => vec![None; n_pt],
    };
    let constraints = build_constraints(
        held_mask.as_deref(),
        distance_values.as_deref(),
        &origins,
        n_pt,
        n_img,
    )?;
    let free_points = FreePointPolicy {
        cross: free_points_cross,
    };
    let q_in = to_contiguous!(quaternions_wxyz);
    let t_in = to_contiguous!(translations);
    let p_in = to_contiguous!(points);
    let uv_in = to_contiguous!(uv);
    let oi = to_contiguous!(obs_image);
    let op = to_contiguous!(obs_point);
    if let Some(&bad) = oi.iter().find(|&&i| i as usize >= n_img) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "obs_image index {bad} out of range ({n_img} images)"
        )));
    }
    if let Some(&bad) = op.iter().find(|&&p| p as usize >= n_pt) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "obs_point index {bad} out of range ({n_pt} points)"
        )));
    }

    let mut quats: Vec<UnitQuaternion<f64>> = (0..n_img)
        .map(|i| {
            UnitQuaternion::from_quaternion(Quaternion::new(
                q_in[i * 4],
                q_in[i * 4 + 1],
                q_in[i * 4 + 2],
                q_in[i * 4 + 3],
            ))
        })
        .collect();
    let mut trans: Vec<Vector3<f64>> = (0..n_img)
        .map(|i| Vector3::new(t_in[i * 3], t_in[i * 3 + 1], t_in[i * 3 + 2]))
        .collect();
    let mut pts: Vec<[f64; 3]> = (0..n_pt)
        .map(|p| [p_in[p * 3], p_in[p * 3 + 1], p_in[p * 3 + 2]])
        .collect();
    let uv_rows: Vec<[f64; 2]> = uv_in
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| [c[0], c[1]])
        .collect();
    let stages: Vec<BaSchedule> = schedule
        .iter()
        .map(|&(trim_px, loss_scale)| BaSchedule {
            trim_px,
            loss_scale,
        })
        .collect();

    let inf_mask: Option<Vec<bool>> =
        point_at_infinity.map(|mask| to_contiguous!(mask).into_owned());
    let prot_mask: Option<Vec<bool>> = protected.map(|mask| to_contiguous!(mask).into_owned());

    let (out, quats, trans, pts) = py.detach(move || {
        let out = core_bundle_adjust(
            &BaCameras {
                cameras: &cams,
                image_camera: image_camera.as_slice().into(),
                releases: None,
                image_adjustments: adjustments.map(Into::into),
                rolling_shutter_scanlines: Some(&scanlines),
                bspline_trend: bspline_trend.map(|support_weight| SplineTrendOptions {
                    support_weight,
                    cubic: bspline_trend_cubic,
                }),
            },
            &mut quats,
            &mut trans,
            &mut pts,
            &uv_rows,
            &oi,
            &op,
            inf_mask.as_deref(),
            constraints.as_ref(),
            free_points,
            prot_mask.as_deref(),
            protected_loss_scale,
            opt_f,
            opt_k1,
            opt_bspline,
            opt_pp,
            opt_image_f,
            opt_image_pp,
            opt_image_radial_bspline,
            opt_image_rolling_shutter,
            Some(&prior),
            &stages,
            max_iters,
            min_track,
            min_obs,
            &Progress::none(),
        );
        (out, quats, trans, pts)
    });
    let out = out.map_err(value_err)?;

    let q_rows: Vec<Vec<f64>> = quats
        .iter()
        .map(|q| {
            let q = q.into_inner();
            vec![q.w, q.i, q.j, q.k]
        })
        .collect();
    let t_rows: Vec<Vec<f64>> = trans.iter().map(|t| vec![t.x, t.y, t.z]).collect();
    let p_rows: Vec<Vec<f64>> = pts.iter().map(|p| p.to_vec()).collect();

    let d = PyDict::new(py);
    let solved: Vec<PyCameraIntrinsics> = out
        .cameras
        .into_iter()
        .map(|inner| PyCameraIntrinsics { inner })
        .collect();
    d.set_item("cameras", solved)?;
    d.set_item(
        "quaternions_wxyz",
        PyArray2::from_vec2(py, &q_rows).map_err(value_err)?,
    )?;
    d.set_item(
        "translations",
        PyArray2::from_vec2(py, &t_rows).map_err(value_err)?,
    )?;
    d.set_item(
        "points",
        PyArray2::from_vec2(py, &p_rows).map_err(value_err)?,
    )?;
    d.set_item("residual_norms", PyArray1::from_vec(py, out.residual_norms))?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_vec(py, out.point_at_infinity),
    )?;
    d.set_item(
        "free_point_decision",
        free_point_decision_to_py(py, out.free_point_decision.as_ref())?,
    )?;
    let adjustment_rows: Vec<[f64; 3]> = out
        .image_adjustments
        .iter()
        .map(|a| [a.focal, a.principal_point[0], a.principal_point[1]])
        .collect();
    d.set_item(
        "image_adjustments",
        numpy::ndarray::Array2::from_shape_vec(
            (adjustment_rows.len(), 3),
            adjustment_rows.into_iter().flatten().collect(),
        )
        .map_err(value_err)?
        .into_pyarray(py),
    )?;
    let n_out = out.image_adjustments.len();
    d.set_item(
        "image_radial_bspline_adjustments",
        numpy::ndarray::Array2::from_shape_vec(
            (n_out, 2),
            out.image_adjustments
                .iter()
                .flat_map(|a| a.radial_bspline)
                .collect(),
        )
        .map_err(value_err)?
        .into_pyarray(py),
    )?;
    d.set_item(
        "image_rolling_shutter_rates",
        numpy::ndarray::Array2::from_shape_vec(
            (n_out, 3),
            out.image_adjustments
                .iter()
                .flat_map(|a| a.rolling_shutter)
                .collect(),
        )
        .map_err(value_err)?
        .into_pyarray(py),
    )?;
    let priors = pyo3::types::PyList::empty(py);
    for prior in &out.image_priors {
        priors.append(image_prior_to_py(py, prior.as_ref())?)?;
    }
    d.set_item("image_priors", priors)?;
    let ends: Vec<&str> = out.round_ends.iter().map(|&e| round_end_name(e)).collect();
    d.set_item("round_ends", ends)?;
    Ok(d)
}

/// The name a round's ending is reported under: ``converged``,
/// ``settled_at_guard`` or ``stopped``.
pub(crate) fn round_end_name(end: RoundEnd) -> &'static str {
    match end {
        RoundEnd::Converged => "converged",
        RoundEnd::SettledAtGuard => "settled_at_guard",
        RoundEnd::Stopped => "stopped",
    }
}

/// One camera's prior widths as the dict every binding reports them in:
/// ``focal``, ``principal_point``, ``radial_bspline`` and ``rolling_shutter``.
pub(crate) fn widths_to_py<'py>(
    py: Python<'py>,
    widths: &ImagePriorWidths,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("focal", widths.focal)?;
    d.set_item("principal_point", widths.principal_point)?;
    d.set_item("radial_bspline", widths.radial_bspline)?;
    d.set_item("rolling_shutter", widths.rolling_shutter)?;
    Ok(d)
}

/// The kernel's report of one camera's per-image prior as a dict of
/// ``widths``, ``derived`` and ``spread``, or ``None`` where the camera
/// released nothing per image.
fn image_prior_to_py<'py>(
    py: Python<'py>,
    prior: Option<&ImagePrior>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(prior) = prior else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("widths", widths_to_py(py, &prior.widths)?)?;
    d.set_item("derived", prior.derived)?;
    d.set_item("spread", widths_to_py(py, &prior.spread)?)?;
    Ok(d.into_any())
}

/// Read one widths dict of an ``image_prior`` argument, starting from
/// `default`: ``focal``, ``principal_point``, ``radial_bspline`` and
/// ``rolling_shutter``, each a positive finite number, any other key refused.
fn widths_from_py(
    what: &str,
    obj: &Bound<'_, PyAny>,
    default: ImagePriorWidths,
) -> PyResult<ImagePriorWidths> {
    let keys = "'focal', 'principal_point', 'radial_bspline' and 'rolling_shutter'";
    let dict = obj.cast::<PyDict>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "image_prior['{what}'] must be a dict of {keys}"
        ))
    })?;
    let mut widths = default;
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        let width: f64 = value.extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "image_prior['{what}']['{key}'] must be a number"
            ))
        })?;
        match key.as_str() {
            "focal" => widths.focal = width,
            "principal_point" => widths.principal_point = width,
            "radial_bspline" => widths.radial_bspline = width,
            "rolling_shutter" => widths.rolling_shutter = width,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "image_prior['{what}'] has no key '{key}'; its keys are {keys}"
                )))
            }
        }
        if !(width.is_finite() && width > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "image_prior['{what}']['{key}'] is {width}; a prior width is a positive \
                 finite number"
            )));
        }
    }
    Ok(widths)
}

/// Read an ``image_prior`` argument: a dict of ``loose``, ``floor`` and
/// ``fixed`` (each a widths dict, ``fixed`` also ``None``), each missing key at
/// its default, any other key refused. `None` is the default options.
pub(crate) fn image_prior_from_py(obj: Option<&Bound<'_, PyDict>>) -> PyResult<ImagePriorOptions> {
    let mut options = ImagePriorOptions::default();
    let Some(dict) = obj else {
        return Ok(options);
    };
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "loose" => options.loose = widths_from_py("loose", &value, options.loose)?,
            "floor" => options.floor = widths_from_py("floor", &value, options.floor)?,
            "fixed" => {
                options.fixed = if value.is_none() {
                    None
                } else {
                    Some(widths_from_py("fixed", &value, options.loose)?)
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "image_prior has no key '{key}'; its keys are 'loose', 'floor' and 'fixed'"
                )))
            }
        }
    }
    Ok(options)
}

/// The storage decision as the dict both adjustment bindings report it in, or
/// `None` where there was none: `sigma_px` (or `None`), `observation_count`,
/// `outlier_count`, `decided`, `converged`, `to_finite`, `to_direction` and
/// `unscored`.
pub(crate) fn free_point_decision_to_py<'py>(
    py: Python<'py>,
    decision: Option<&FreePointDecision>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(c) = decision else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("sigma_px", c.sigma_px)?;
    d.set_item("observation_count", c.observation_count)?;
    d.set_item("outlier_count", c.outlier_count)?;
    d.set_item("decided", c.decided)?;
    d.set_item("converged", c.converged)?;
    d.set_item("to_finite", c.to_finite)?;
    d.set_item("to_direction", c.to_direction)?;
    d.set_item("unscored", c.unscored)?;
    Ok(d.into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust, m)?)?;
    Ok(())
}
