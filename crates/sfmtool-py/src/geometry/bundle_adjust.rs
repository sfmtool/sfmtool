// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The readers of a bundle adjustment's arguments and the writer of its
//! result, which the bindings of the plain solve and the passes share
//! (`bundle_adjust_inclusion.rs`, `bundle_adjust_in_passes.rs`).

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::camera::{
    CameraIntrinsics, CameraModel, IntrinsicAdjustment, RollingShutterScanlines,
};
use sfmtool_core::geometry::{
    BaCameras, BundleAdjustment, DistanceReference, FreePointDecision, ImageAtBound, ImagePrior,
    ImagePriorOptions, ImagePriorWidths, PointConstraints, RoundEnd, RoundReport,
    SplineTrendOptions,
};
use sfmtool_core::reconstruction::bundle_adjust::focal_is_releasable;

use crate::geometry::camera_intrinsics::parse_scanlines;
use crate::geometry::reconstruction_growth::rows_to_py;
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

/// The eight `opt_*` arguments of an adjustment binding: what the solve may
/// move of every camera and every image.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Releases {
    pub(crate) f: bool,
    pub(crate) k1: bool,
    pub(crate) bspline: bool,
    pub(crate) pp: bool,
    pub(crate) image_f: bool,
    pub(crate) image_pp: bool,
    pub(crate) image_radial_bspline: bool,
    pub(crate) image_rolling_shutter: bool,
}

/// The release gates the binding holds every camera to: each requested
/// release must be one the camera's model admits, or the call raises rather
/// than letting the kernel hold that camera's parameter fixed behind the
/// caller's back.
fn check_releases(
    cameras: &[CameraIntrinsics],
    scanlines: &[Option<RollingShutterScanlines>],
    releases: &Releases,
) -> PyResult<()> {
    let Releases {
        f: opt_f,
        k1: opt_k1,
        bspline: opt_bspline,
        image_f: opt_image_f,
        image_radial_bspline: opt_image_radial_bspline,
        image_rolling_shutter: opt_image_rolling_shutter,
        ..
    } = *releases;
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
                "opt_f requires every camera to be SIMPLE_PINHOLE, SIMPLE_FISHEYE, \
                 SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE or SFMTOOL_PINHOLE; camera {j} \
                 is {model}"
            )));
        }
        // Each image's log-focal-scale column `u − cx_i` is exact on the same
        // five models.
        if opt_image_f && !focal_is_releasable(camera) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "opt_image_f requires every camera to be SIMPLE_PINHOLE, \
                 SIMPLE_FISHEYE, SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE or \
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

/// The poses, points and observations an adjustment binding takes, read from
/// their arrays: one row per image, point and observation.
pub(crate) struct SceneArgs {
    pub(crate) quats: Vec<UnitQuaternion<f64>>,
    pub(crate) trans: Vec<Vector3<f64>>,
    pub(crate) points: Vec<[f64; 3]>,
    pub(crate) uv: Vec<[f64; 2]>,
    pub(crate) obs_image: Vec<u32>,
    pub(crate) obs_point: Vec<u32>,
}

/// Read the pose, point and observation arrays of an adjustment binding,
/// checking their shapes and that every observation names an image and a
/// point of the arrays. Each rotation is normalised before use.
pub(crate) fn read_scene(
    quaternions_wxyz: &PyReadonlyArray2<'_, f64>,
    translations: &PyReadonlyArray2<'_, f64>,
    points: &PyReadonlyArray2<'_, f64>,
    uv: &PyReadonlyArray2<'_, f64>,
    obs_image: &PyReadonlyArray1<'_, u32>,
    obs_point: &PyReadonlyArray1<'_, u32>,
) -> PyResult<SceneArgs> {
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
    let (n_img, n_pt) = (quaternions_wxyz.shape()[0], points.shape()[0]);
    let obs_image = to_contiguous!(obs_image).into_owned();
    let obs_point = to_contiguous!(obs_point).into_owned();
    if let Some(&bad) = obs_image.iter().find(|&&i| i as usize >= n_img) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "obs_image index {bad} out of range ({n_img} images)"
        )));
    }
    if let Some(&bad) = obs_point.iter().find(|&&p| p as usize >= n_pt) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "obs_point index {bad} out of range ({n_pt} points)"
        )));
    }
    let q_in = to_contiguous!(quaternions_wxyz);
    let t_in = to_contiguous!(translations);
    let p_in = to_contiguous!(points);
    let uv_in = to_contiguous!(uv);
    Ok(SceneArgs {
        quats: q_in
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3])))
            .collect(),
        trans: t_in
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| Vector3::new(t[0], t[1], t[2]))
            .collect(),
        points: p_in.as_chunks::<3>().0.to_vec(),
        uv: uv_in.as_chunks::<2>().0.to_vec(),
        obs_image,
        obs_point,
    })
}

/// The cameras an adjustment binding takes, read from its camera arguments:
/// the cameras, which camera took each image, each image's adjustment and
/// each camera's scanlines setting.
pub(crate) struct CameraArgs {
    pub(crate) cameras: Vec<CameraIntrinsics>,
    pub(crate) image_camera: Vec<u32>,
    pub(crate) adjustments: Option<Vec<IntrinsicAdjustment>>,
    pub(crate) scanlines: Vec<Option<RollingShutterScanlines>>,
}

impl CameraArgs {
    /// The kernel's view of these cameras, with no per-camera release list
    /// and the given trend regularization.
    pub(crate) fn ba_cameras(&self, bspline_trend: Option<SplineTrendOptions>) -> BaCameras<'_> {
        BaCameras {
            cameras: &self.cameras,
            image_camera: self.image_camera.as_slice().into(),
            releases: None,
            image_adjustments: self.adjustments.as_deref().map(Into::into),
            rolling_shutter_scanlines: Some(&self.scanlines),
            bspline_trend,
        }
    }
}

/// Read the camera arguments of an adjustment binding for `n_img` images,
/// holding every camera to each release in `releases` where one is given
/// ([`check_releases`]) and every image correction to what its camera can
/// take.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_cameras(
    cameras: &[PyRef<'_, PyCameraIntrinsics>],
    image_camera: &PyReadonlyArray1<'_, u32>,
    image_adjustments: Option<&PyReadonlyArray2<'_, f64>>,
    image_radial_bspline_adjustments: Option<&PyReadonlyArray2<'_, f64>>,
    image_rolling_shutter_rates: Option<&PyReadonlyArray2<'_, f64>>,
    rolling_shutter_scanlines: Option<&[Option<String>]>,
    n_img: usize,
    releases: Option<&Releases>,
) -> PyResult<CameraArgs> {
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
    if let Some(releases) = releases {
        check_releases(&cams, &scanlines, releases)?;
    }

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
                   a: Option<&PyReadonlyArray2<'_, f64>>,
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
    Ok(CameraArgs {
        cameras: cams,
        image_camera,
        adjustments,
        scanlines,
    })
}

/// A `(n,)` bool mask argument, checked to hold `n` entries.
pub(crate) fn read_mask(
    mask: Option<&PyReadonlyArray1<'_, bool>>,
    name: &str,
    shape: &str,
    n: usize,
) -> PyResult<Option<Vec<bool>>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    if mask.shape()[0] != n {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape ({shape},)"
        )));
    }
    Ok(Some(to_contiguous!(mask).into_owned()))
}

/// The per-point and per-observation arguments of an adjustment binding,
/// read and checked: the points that are directions, the point constraints,
/// and the protected observations.
pub(crate) struct PointArgs {
    pub(crate) point_at_infinity: Option<Vec<bool>>,
    pub(crate) constraints: Option<PointConstraints>,
    pub(crate) protected: Option<Vec<bool>>,
}

/// Read `point_at_infinity`, `held`, `distance`, `distance_from` and
/// `protected` for `n_pt` points, `n_img` images and `n_obs` observations,
/// and check `protected_loss_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_points(
    n_pt: usize,
    n_img: usize,
    n_obs: usize,
    point_at_infinity: Option<&PyReadonlyArray1<'_, bool>>,
    held: Option<&PyReadonlyArray1<'_, bool>>,
    distance: Option<&PyReadonlyArray1<'_, f64>>,
    distance_from: Option<&Bound<'_, PyAny>>,
    protected: Option<&PyReadonlyArray1<'_, bool>>,
    protected_loss_scale: f64,
) -> PyResult<PointArgs> {
    let point_at_infinity = read_mask(point_at_infinity, "point_at_infinity", "n_pt", n_pt)?;
    let held = read_mask(held, "held", "n_pt", n_pt)?;
    if let Some(r) = distance {
        if r.shape()[0] != n_pt {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "distance must have shape (n_pt,)",
            ));
        }
    }
    let protected = read_mask(protected, "protected", "n_obs", n_obs)?;
    if !(protected_loss_scale.is_finite() && protected_loss_scale > 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "protected_loss_scale must be positive and finite",
        ));
    }
    let distance: Option<Vec<f64>> = distance.map(|r| to_contiguous!(r).into_owned());
    let origins = match distance_from {
        Some(obj) => parse_distance_from(obj, n_pt)?,
        None => vec![None; n_pt],
    };
    let constraints =
        build_constraints(held.as_deref(), distance.as_deref(), &origins, n_pt, n_img)?;
    Ok(PointArgs {
        point_at_infinity,
        constraints,
        protected,
    })
}

/// The trend regularization the `bspline_trend` and `bspline_trend_cubic`
/// arguments state: `None` for none.
pub(crate) fn spline_trend(support_weight: Option<f64>, cubic: bool) -> Option<SplineTrendOptions> {
    support_weight.map(|support_weight| SplineTrendOptions {
        support_weight,
        cubic,
    })
}

/// The dict the kernel binding, the plain solve's and the passes' return for
/// one solve: its cameras, the poses and points it ended at, and the kernel's
/// `BundleAdjustment` fields `cameras`, `residual_norms`, `point_at_infinity`,
/// `free_point_decision`, the three image-adjustment arrays, `image_priors`,
/// `images_at_bound` and `rounds`.
pub(crate) fn adjustment_to_py<'py>(
    py: Python<'py>,
    out: BundleAdjustment,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    pts: &[[f64; 3]],
) -> PyResult<Bound<'py, PyDict>> {
    let q_rows: Vec<[f64; 4]> = quats
        .iter()
        .map(|q| {
            let q = q.into_inner();
            [q.w, q.i, q.j, q.k]
        })
        .collect();
    let t_rows: Vec<[f64; 3]> = trans.iter().map(|t| [t.x, t.y, t.z]).collect();

    let d = PyDict::new(py);
    let solved: Vec<PyCameraIntrinsics> = out
        .cameras
        .into_iter()
        .map(|inner| PyCameraIntrinsics { inner })
        .collect();
    d.set_item("cameras", solved)?;
    d.set_item("quaternions_wxyz", rows_to_py(py, &q_rows)?)?;
    d.set_item("translations", rows_to_py(py, &t_rows)?)?;
    d.set_item("points", rows_to_py(py, pts)?)?;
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
    d.set_item("image_adjustments", rows_to_py(py, &adjustment_rows)?)?;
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
    d.set_item(
        "images_at_bound",
        images_at_bound_to_py(py, &out.images_at_bound)?,
    )?;
    d.set_item("rounds", rounds_to_py(py, &out.rounds)?)?;
    Ok(d)
}

/// The rounds of a solve as the list of dicts every binding reports them in:
/// ``end`` (by [`round_end_name`]), ``kept_observations``, ``sigma_px`` (or
/// ``None``), ``start_cost`` and ``cost``.
pub(crate) fn rounds_to_py<'py>(
    py: Python<'py>,
    rounds: &[RoundReport],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let list = pyo3::types::PyList::empty(py);
    for round in rounds {
        let d = PyDict::new(py);
        d.set_item("end", round_end_name(round.end))?;
        d.set_item("kept_observations", round.kept_observations)?;
        d.set_item("sigma_px", round.sigma_px)?;
        d.set_item("start_cost", round.start_cost)?;
        d.set_item("cost", round.cost)?;
        list.append(d)?;
    }
    Ok(list)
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

/// The components of the images' adjustments a solve ended at their bounds, as
/// the list of dicts every binding reports them in: ``image``, ``parameter``
/// (``"focal"``, ``"principal_point"``, ``"radial_bspline"`` or
/// ``"rolling_shutter"``), ``component`` and ``side`` (``"upper"`` or
/// ``"lower"``).
pub(crate) fn images_at_bound_to_py<'py>(
    py: Python<'py>,
    at_bound: &[ImageAtBound],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let list = pyo3::types::PyList::empty(py);
    for a in at_bound {
        let d = PyDict::new(py);
        d.set_item("image", a.image)?;
        d.set_item("parameter", a.parameter.name())?;
        d.set_item("component", a.component)?;
        d.set_item("side", if a.upper { "upper" } else { "lower" })?;
        list.append(d)?;
    }
    Ok(list)
}

/// Read one widths dict of an ``image_prior`` argument, starting from
/// `default`: ``focal``, ``principal_point``, ``radial_bspline`` and
/// ``rolling_shutter``, each a positive finite number, any other key refused.
/// The ``bound`` dict's entries may also be infinite, for no bound.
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
        if what == "bound" {
            if width.is_nan() || width <= 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "image_prior['bound']['{key}'] is {width}; a bound is a positive number, \
                     or infinity for no bound"
                )));
            }
        } else if !(width.is_finite() && width > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "image_prior['{what}']['{key}'] is {width}; a prior width is a positive \
                 finite number"
            )));
        }
    }
    Ok(widths)
}

/// Read an ``image_prior`` argument: a dict of ``loose``, ``floor``, ``fixed``
/// and ``bound`` (each a widths dict, ``fixed`` also ``None``), each missing key
/// at its default, any other key refused. `None` is the default options.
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
            "bound" => options.bound = widths_from_py("bound", &value, options.bound)?,
            "fixed" => {
                options.fixed = if value.is_none() {
                    None
                } else {
                    Some(widths_from_py("fixed", &value, options.loose)?)
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "image_prior has no key '{key}'; its keys are 'loose', 'floor', 'fixed' and \
                     'bound'"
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
