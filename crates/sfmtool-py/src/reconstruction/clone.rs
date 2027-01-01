// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Implementation of `SfmrReconstruction.clone_with_changes`.
//!
//! Pulled out of the `#[pymethods]` block in `sfmr_reconstruction.rs`: this
//! is the one large, self-contained kwargs-driven editor that hand-extracts
//! every mutable reconstruction field and rebuilds the derived caches. Its
//! Python signature lives on the thin wrapper method there; everything else is
//! here.

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::{UnitQuaternion, Vector3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::camera::RollingShutterScanlines;
use sfmtool_core::progress::Progress;
use sfmtool_core::{SfmrReconstruction, SiftKeypointFill};

use crate::helpers::{extract_cameras_as_sfmr, extract_rig_frame_data, py_to_u128_bytes};

/// Extract a typed numpy array from a Python value, producing a descriptive
/// `TypeError` (reporting the actual Python type and dtype) on mismatch.
///
/// `$arr_ty` is the target `numpy::PyReadonlyArrayN<$elem>`; `$shape` describes
/// the expected array shape and `$dtype` the expected dtype, both for the error
/// message. `extract_array1!`/`extract_array2!` below are the ergonomic
/// 1D/2D wrappers.
macro_rules! extract_ndarray {
    ($value:expr, $param:expr, $arr_ty:ty, $shape:expr, $dtype:expr) => {
        $value.extract::<$arr_ty>().map_err(|_| {
            let actual_type = $value
                .get_type()
                .qualname()
                .map(|s| s.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            let actual_dtype =
                $crate::helpers::dtype_name(&$value).unwrap_or_else(|_| "unknown".to_string());
            pyo3::exceptions::PyTypeError::new_err(format!(
                "clone_with_changes(): '{}' must be {} with dtype {}, got {} with dtype {}",
                $param, $shape, $dtype, actual_type, actual_dtype
            ))
        })
    };
}

macro_rules! extract_array1 {
    ($value:expr, $param:expr, $ty:ty) => {
        extract_ndarray!(
            $value,
            $param,
            PyReadonlyArray1<$ty>,
            "a contiguous ndarray",
            stringify!($ty)
        )
    };
}

macro_rules! extract_array2 {
    ($value:expr, $param:expr, $ty:ty) => {
        extract_ndarray!(
            $value,
            $param,
            PyReadonlyArray2<$ty>,
            "a 2D contiguous ndarray",
            stringify!($ty)
        )
    };
}

/// Create a copy of `inner` with some fields replaced from `kwargs`.
///
/// See `PySfmrReconstruction::clone_with_changes` for the public docstring and
/// the list of supported fields.
///
/// The work runs in two passes. The first visits the keyword arguments in the
/// order the caller passed them and hands each key to the applicator for its
/// data family: [`apply_point_field`], [`apply_image_field`] or
/// [`apply_observation_field`]. A key whose value can be applied on its own is
/// applied there; a key that depends on another key, or on a count that a later
/// key may still change, is recorded in [`DeferredChanges`]. The second pass,
/// [`finalize`], applies the recorded values in a fixed order. Because the
/// first pass follows the caller's order, a check that compares against a
/// count (for example `colors` against the point count) sees the count as the
/// keys before it left it, and when several keys fail a first-pass check the
/// first one passed raises the error. A first-pass error comes before any
/// error from [`finalize`], whose checks run in its own fixed order.
pub(crate) fn clone_with_changes(
    inner: &SfmrReconstruction,
    py: Python<'_>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<SfmrReconstruction> {
    // With no change the copy is still the file the source was read from, so
    // it keeps that file's hashes; with any change it is not, and carries none
    // (the rule on `SfmrReconstruction::content_hash`).
    let Some(kw) = kwargs.filter(|kw| !kw.is_empty()) else {
        return Ok(inner.clone());
    };
    let mut recon = inner.clone_for_edit();

    let old_point_count = recon.point_set.points.len();
    // Any one of the three track arrays marks the tracks as replaced in this
    // call; `rebuild_tracks` refuses a call that passes only some of them.
    let replacing_tracks = kw.contains("track_image_indexes")?
        || kw.contains("track_feature_indexes")?
        || kw.contains("track_point_indexes")?;
    let mut deferred = DeferredChanges::default();

    for (key, value) in kw.iter() {
        let key_str: String = key.extract()?;
        let key = key_str.as_str();
        let handled = apply_point_field(&mut recon, &mut deferred, key, &value)?
            || apply_image_field(&mut recon, &mut deferred, py, key, &value)?
            || apply_observation_field(&mut recon, &mut deferred, replacing_tracks, key, &value)?;
        if !handled {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "clone_with_changes() got unexpected keyword argument: '{key}'"
            )));
        }
    }

    finalize(
        inner,
        recon,
        kw,
        deferred,
        old_point_count,
        replacing_tracks,
    )
}

/// Values read in the first pass of `clone_with_changes` whose application
/// waits for [`finalize`], because they depend on a count or on another key
/// that a later keyword argument may still change.
#[derive(Default)]
struct DeferredChanges {
    /// `image_names`, applied first in [`finalize`]; it can change the image
    /// count.
    image_names: Option<Vec<String>>,
    /// `camera_indexes`, checked against the image count once `image_names`
    /// has settled it.
    camera_indexes: Option<Vec<u32>>,
    // Observation-source columns, recombined into the `ObservationSource`
    // enum after the image count is settled, and the keypoint column whose
    // presence that mode decides.
    feature_tool_hashes: Option<Vec<[u8; 16]>>,
    sift_content_hashes: Option<Vec<[u8; 16]>>,
    image_file_hashes: Option<Vec<[u8; 16]>>,
    keypoints_xy: Option<ndarray::Array2<f32>>,
    feature_source: Option<String>,
    /// Whether `keypoints_xy` was passed with an array.
    keypoints_given: bool,
    // The constraint triple, applied once the point count is settled. The
    // outer `Option` is "was the kwarg passed", the inner one "with an array,
    // or with `None` to drop the set".
    point_constraints: Option<Option<Vec<u8>>>,
    constraint_distances: Option<Option<Vec<f64>>>,
    constraint_reference_images: Option<Option<Vec<u32>>>,
    /// `reference_observations`, settled after the tracks: the outer `Option`
    /// is "was the kwarg passed", the inner one "with an array, or with `None`
    /// to drop the column".
    reference_observations: Option<Option<Vec<i32>>>,
    /// `patch_parent_point_indexes`, settled after the patch surface: the outer
    /// `Option` is "was the kwarg passed", the inner one "with an array, or with
    /// `None`".
    patch_parent_point_indexes: Option<Option<Vec<u32>>>,
    /// `observation_readings`, settled after the tracks and the references:
    /// the outer `Option` is "was the kwarg passed", the inner one "with a
    /// dict, or with `None` to drop the columns".
    observation_readings: Option<Option<sfmtool_core::reconstruction::ObservationReadings>>,
    /// `patch_height_codes_y_x`, `patch_visibility_y_x_bits` and
    /// `patch_surface_status`, settled last of the point and observation
    /// columns: the outer `Option` is "was the kwarg passed", the inner one
    /// "with an array, or with `None` to drop the patch surface".
    patch_height_codes_y_x: Option<Option<ndarray::Array3<i8>>>,
    patch_visibility_y_x_bits: Option<Option<ndarray::Array2<u8>>>,
    patch_surface_status: Option<Option<ndarray::Array1<u8>>>,
    /// `source_point_indexes`, one per point of the result: the point of the
    /// input each one is, `-1` for one that is none of them. Read by
    /// [`settle_patch_surface`] once the point count is settled.
    source_point_indexes: Option<Vec<i64>>,
    /// `focal_adjustments`, applied once the image count is settled: the
    /// outer `Option` is "was the kwarg passed", the inner one "with an
    /// array, or with `None` for every scale zero".
    focal_adjustments: Option<Option<Vec<f64>>>,
    /// `principal_point_adjustments_xy`, applied with `focal_adjustments`.
    principal_point_adjustments_xy: Option<Option<Vec<[f64; 2]>>>,
    /// `radial_bspline_adjustments`, applied with `focal_adjustments`.
    radial_bspline_adjustments: Option<Option<Vec<[f64; 2]>>>,
    /// `rolling_shutter_rates_xyz`, applied with `focal_adjustments`.
    rolling_shutter_rates_xyz: Option<Option<Vec<[f64; 3]>>>,
    /// `rolling_shutter_scanlines`, one setting per camera, applied after
    /// `per_image_adjustments`: the outer `Option` is "was the kwarg passed",
    /// the inner one "with a list, or with `None` for no camera's setting".
    rolling_shutter_scanlines: Option<Option<Vec<Option<RollingShutterScanlines>>>>,
    /// `per_image_adjustments`, one list of names per camera, checked against
    /// the camera count once `cameras` has settled it.
    per_image_adjustments: Option<Vec<sfmtool_core::reconstruction::PerImageAdjustments>>,
    /// `image_to_gray`, `sharpness` and `gradient_structure_tensors_xx_yy_xy`,
    /// applied together once the image count is settled: the outer `Option`
    /// is "was the kwarg passed", the inner one "with a value, or with `None`
    /// to drop the readings".
    image_to_gray: Option<Option<serde_json::Value>>,
    sharpness: Option<Option<Vec<f32>>>,
    gradient_structure_tensors_xx_yy_xy: Option<Option<Vec<[f32; 3]>>>,
    /// `annotations`, applied and validated once `cameras`, `image_names` and
    /// `camera_indexes` are settled: the outer `Option` is "was the kwarg
    /// passed" and the value what it was passed with, every kind `None` for
    /// `None`, which drops them.
    annotations: Option<sfmtool_core::AnnotationsData>,
    /// `colour_model`, applied last, once every image and camera is settled:
    /// the outer `Option` is "was the kwarg passed", the inner one "with a
    /// dict, or with `None` for the identity model".
    colour_model: Option<Option<sfmtool_sfmr_format::ColourModelColumns>>,
    /// `point_view_direction_coefficients` and `point_view_direction_status`,
    /// applied after `colour_model`, whose figures they are checked against:
    /// the outer `Option` is "was the kwarg passed", the inner one "with an
    /// array, or with `None` to drop the terms".
    point_view_direction_coefficients: Option<Option<ndarray::Array2<f32>>>,
    point_view_direction_status: Option<Option<ndarray::Array1<u8>>>,
}

/// Apply one per-point keyword argument (positions, colors,
/// rms_reprojection_errors, normals, their confidence, the constraint triple
/// and the patch columns).
///
/// Returns `Ok(false)` when `key` is not a per-point key.
fn apply_point_field(
    recon: &mut SfmrReconstruction,
    deferred: &mut DeferredChanges,
    key: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "positions" => {
            let arr = extract_array2!(value, "positions", f64)?;
            let s = to_contiguous!(arr);
            let cols = arr.shape()[1];
            if cols != 3 && cols != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'positions' must have shape (N, 3) \
                     [Euclidean] or (N, 4) [homogeneous], got shape ({}, {})",
                    arr.shape()[0],
                    cols
                )));
            }
            // Allow changing number of points
            let n = arr.shape()[0];
            recon.point_set.points.resize(
                n,
                sfmtool_core::Point3D {
                    position: nalgebra::Point3::origin(),
                    w: 1.0,
                    color: [0, 0, 0],
                    rms_reprojection_error: 0.0,
                    normal: Vector3::zeros(),
                },
            );
            // (N, 3) input is Euclidean (w = 1). (N, 4) input is
            // homogeneous; normalise into the ergonomic form — a finite
            // point stores its Euclidean position with w = 1, a point
            // at infinity stores a unit-length direction with w = 0.
            for (i, pt) in recon.point_set.points.iter_mut().enumerate() {
                let off = i * cols;
                let (x, y, z) = (s[off], s[off + 1], s[off + 2]);
                let w = if cols == 4 { s[off + 3] } else { 1.0 };
                if w != 0.0 {
                    pt.position = nalgebra::Point3::new(x / w, y / w, z / w);
                    pt.w = 1.0;
                } else {
                    let dir = Vector3::new(x, y, z);
                    let norm = dir.norm();
                    if norm == 0.0 {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "clone_with_changes(): 'positions' row {i} is the \
                             all-zero homogeneous coordinate (0, 0, 0, 0), which \
                             denotes no point; a point at infinity (w = 0) needs \
                             a non-zero direction"
                        )));
                    }
                    pt.position = nalgebra::Point3::from(dir / norm);
                    pt.w = 0.0;
                }
            }
        }
        "colors" => {
            let arr = extract_array2!(value, "colors", u8)?;
            let s = to_contiguous!(arr);
            if arr.shape()[1] != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'colors' must have shape (N, 3), \
                     got shape ({}, {})",
                    arr.shape()[0],
                    arr.shape()[1]
                )));
            }
            if arr.shape()[0] != recon.point_set.points.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'colors' length ({}) must match point count ({}). \
                     Hint: pass 'positions' first if changing point count.",
                    arr.shape()[0],
                    recon.point_set.points.len()
                )));
            }
            for (i, pt) in recon.point_set.points.iter_mut().enumerate() {
                let off = i * 3;
                pt.color = [s[off], s[off + 1], s[off + 2]];
            }
        }
        "rms_reprojection_errors" => {
            let arr = extract_array1!(value, "rms_reprojection_errors", f32)?;
            let s = to_contiguous!(arr);
            if s.len() != recon.point_set.points.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'rms_reprojection_errors' length ({}) must match \
                     point count ({}). Hint: pass 'positions' first if changing point count.",
                    s.len(),
                    recon.point_set.points.len()
                )));
            }
            for (i, pt) in recon.point_set.points.iter_mut().enumerate() {
                pt.rms_reprojection_error = s[i];
            }
        }
        "normals" => {
            if value.is_none() {
                // Opt out of normals entirely (no normals_xyz written).
                recon.point_set.has_normals = false;
                for pt in recon.point_set.points.iter_mut() {
                    pt.normal = Vector3::zeros();
                }
            } else {
                let arr = extract_array2!(value, "normals", f32)?;
                let s = to_contiguous!(arr);
                if arr.shape()[1] != 3 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "clone_with_changes(): 'normals' must have shape (N, 3), \
                         got shape ({}, {})",
                        arr.shape()[0],
                        arr.shape()[1]
                    )));
                }
                if arr.shape()[0] != recon.point_set.points.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "clone_with_changes(): 'normals' length ({}) must match point count ({})",
                        arr.shape()[0],
                        recon.point_set.points.len()
                    )));
                }
                recon.point_set.has_normals = true;
                for (i, pt) in recon.point_set.points.iter_mut().enumerate() {
                    let off = i * 3;
                    pt.normal = Vector3::new(s[off], s[off + 1], s[off + 2]);
                }
            }
        }
        "normal_confidence" => {
            // Matches the `normals` convention above: `None` clears the
            // column outright (nothing is written), an array replaces it,
            // and omitting the kwarg preserves whatever the source carried.
            if value.is_none() {
                recon.point_set.normal_confidence = None;
            } else {
                let arr = extract_array1!(value, "normal_confidence", u8)?;
                let s = to_contiguous!(arr);
                if s.len() != recon.point_set.points.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "clone_with_changes(): 'normal_confidence' length ({}) must match \
                         point count ({})",
                        s.len(),
                        recon.point_set.points.len()
                    )));
                }
                recon.point_set.normal_confidence = Some(s.into_owned());
            }
        }
        // The constraint triple. Each is recorded rather than applied here:
        // the three columns are one statement and the point count may still
        // be changing in this same call, so they are settled together after
        // the loop.
        "point_constraints" => {
            deferred.point_constraints = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "point_constraints", u8)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "constraint_distances" => {
            deferred.constraint_distances = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "constraint_distances", f64)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "constraint_reference_images" => {
            deferred.constraint_reference_images = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "constraint_reference_images", u32)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "patches" | "patch_bitmaps" => {
            // Deferred to after the loop: `patches` sizes the frame by the
            // point count, which `positions` may still change in this call,
            // and `patch_bitmaps` runs after `patches`, which clears any
            // bitmaps, whatever order the two were passed in.
        }
        "reference_observations" => {
            deferred.reference_observations = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "reference_observations", i32)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "patch_parent_point_indexes" => {
            deferred.patch_parent_point_indexes = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "patch_parent_point_indexes", u32)?;
                Some(arr.as_array().to_vec())
            });
        }
        "patch_height_codes_y_x" => {
            deferred.patch_height_codes_y_x = Some(if value.is_none() {
                None
            } else {
                let arr = extract_ndarray!(
                    value,
                    "patch_height_codes_y_x",
                    numpy::PyReadonlyArray3<i8>,
                    "a 3D contiguous ndarray",
                    "int8 and shape (N, R, R)"
                )?;
                Some(arr.as_array().as_standard_layout().into_owned())
            });
        }
        "source_point_indexes" => {
            let arr = extract_array1!(value, "source_point_indexes", i64)?;
            deferred.source_point_indexes = Some(arr.as_array().to_vec());
        }
        "patch_visibility_y_x_bits" => {
            deferred.patch_visibility_y_x_bits = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array2!(value, "patch_visibility_y_x_bits", u8)?;
                Some(arr.as_array().as_standard_layout().into_owned())
            });
        }
        "point_view_direction_coefficients" => {
            deferred.point_view_direction_coefficients = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array2!(value, "point_view_direction_coefficients", f32)?;
                Some(arr.as_array().to_owned())
            });
        }
        "point_view_direction_status" => {
            deferred.point_view_direction_status = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "point_view_direction_status", u8)?;
                Some(arr.as_array().to_owned())
            });
        }
        "patch_surface_status" => {
            deferred.patch_surface_status = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "patch_surface_status", u8)?;
                Some(arr.as_array().as_standard_layout().into_owned())
            });
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Apply one per-image keyword argument (poses, names, camera assignments,
/// cameras, thumbnails and rig frames), or the reconstruction-level
/// `world_space_unit`.
///
/// Returns `Ok(false)` when `key` is not one of these keys.
fn apply_image_field(
    recon: &mut SfmrReconstruction,
    deferred: &mut DeferredChanges,
    py: Python<'_>,
    key: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "quaternions_wxyz" => {
            let arr = extract_array2!(value, "quaternions_wxyz", f64)?;
            let s = to_contiguous!(arr);
            if arr.shape()[1] != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'quaternions_wxyz' must have shape (N, 4), \
                     got shape ({}, {})",
                    arr.shape()[0],
                    arr.shape()[1]
                )));
            }
            let n = arr.shape()[0];
            // Resize images if needed (when combined with image_names)
            while recon.image_set.images.len() < n {
                recon.image_set.images.push(sfmtool_core::SfmrImage {
                    name: String::new(),
                    camera_index: 0,
                    quaternion_wxyz: UnitQuaternion::identity(),
                    translation_xyz: Vector3::zeros(),
                    intrinsic_adjustment: Default::default(),
                    readings: None,
                });
            }
            recon.image_set.images.truncate(n);
            for (i, im) in recon.image_set.images.iter_mut().enumerate() {
                let off = i * 4;
                // Bit-preserving for already-unit inputs, so cloning a
                // reconstruction with its own accessor arrays round-trips
                // the poses exactly (see the helper's docs).
                im.quaternion_wxyz = sfmtool_core::reconstruction::unit_quaternion_preserving(
                    s[off],
                    s[off + 1],
                    s[off + 2],
                    s[off + 3],
                );
            }
        }
        "translations" => {
            let arr = extract_array2!(value, "translations", f64)?;
            let s = to_contiguous!(arr);
            if arr.shape()[1] != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'translations' must have shape (N, 3), \
                     got shape ({}, {})",
                    arr.shape()[0],
                    arr.shape()[1]
                )));
            }
            if arr.shape()[0] != recon.image_set.images.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'translations' length ({}) must match image count ({}). \
                     Hint: pass 'quaternions_wxyz' or 'image_names' first to resize.",
                    arr.shape()[0],
                    recon.image_set.images.len()
                )));
            }
            for (i, im) in recon.image_set.images.iter_mut().enumerate() {
                let off = i * 3;
                im.translation_xyz = Vector3::new(s[off], s[off + 1], s[off + 2]);
            }
        }
        "image_names" => {
            deferred.image_names = Some(value.extract()?);
        }
        "camera_indexes" => {
            let arr = extract_array1!(value, "camera_indexes", u32)?;
            deferred.camera_indexes = Some(to_contiguous!(arr).into_owned());
        }
        "cameras" => {
            use sfmtool_core::CameraIntrinsics;
            let sfmr_cameras = extract_cameras_as_sfmr(value)?;
            recon.image_set.cameras = sfmr_cameras
                .iter()
                .map(|sc| {
                    CameraIntrinsics::try_from(sc).map_err(|e| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "clone_with_changes(): failed to convert camera: {e}"
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            // Keep the per-camera flags in step with the cameras. Camera `c`
            // keeps its flags while it is still there, and a camera past the
            // old count varies nothing. A caller that renumbers the cameras
            // passes `camera_indexes` too, and an image left with an
            // adjustment its new camera does not vary is refused on save.
            let count = recon.image_set.cameras.len();
            let flags = &mut recon.image_set.per_image_adjustments;
            if !flags.is_empty() {
                flags.resize(count, Default::default());
                if !flags.iter().any(|f| f.is_set()) {
                    flags.clear();
                }
            }
        }
        "thumbnails_y_x_rgb" if value.is_none() => {
            // Drop the column: every row of everything else is kept.
            recon.image_set.thumbnails_y_x_rgb = None;
        }
        "thumbnails_y_x_rgb" => {
            // The `$dtype` slot also carries the shape suffix here so the
            // rendered message reproduces the legacy thumbnails wording.
            let s = sfmtool_core::THUMBNAIL_SIZE;
            let arr = extract_ndarray!(
                value,
                "thumbnails_y_x_rgb",
                numpy::PyReadonlyArray4<u8>,
                "a 4D contiguous ndarray",
                format!("uint8 and shape (N, {s}, {s}, 3)")
            )?;
            let shape = arr.shape();
            if shape[1] != s || shape[2] != s || shape[3] != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'thumbnails_y_x_rgb' must have shape \
                     (N, {s}, {s}, 3), got shape {shape:?}"
                )));
            }
            recon.image_set.thumbnails_y_x_rgb =
                Some(Arc::new(arr.as_array().as_standard_layout().into_owned()));
        }
        "rig_frame_data" => {
            if value.is_none() {
                recon.image_set.rig_frame_data = None;
            } else {
                // Wrap in a temporary dict for extract_rig_frame_data
                let tmp = PyDict::new(py);
                tmp.set_item("rig_frame_data", value)?;
                recon.image_set.rig_frame_data = extract_rig_frame_data(py, &tmp)?;
            }
        }
        "annotations" => {
            deferred.annotations = Some(crate::annotations::annotations_from_py(value)?);
        }
        "colour_model" => {
            deferred.colour_model = Some(crate::colour_model::colour_model_from_py(py, value)?);
        }
        "world_space_unit" => {
            if value.is_none() {
                recon.metadata.world_space_unit = None;
            } else {
                recon.metadata.world_space_unit = Some(value.extract()?);
            }
        }
        "image_to_gray" => {
            deferred.image_to_gray = Some(if value.is_none() {
                None
            } else {
                Some(crate::helpers::py_to_serde(py, value)?)
            });
        }
        "sharpness" => {
            deferred.sharpness = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "sharpness", f32)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "gradient_structure_tensors_xx_yy_xy" => {
            deferred.gradient_structure_tensors_xx_yy_xy = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array2!(value, "gradient_structure_tensors_xx_yy_xy", f32)?;
                if arr.shape()[1] != 3 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "clone_with_changes(): 'gradient_structure_tensors_xx_yy_xy' must have \
                         shape (N, 3), got shape ({}, {})",
                        arr.shape()[0],
                        arr.shape()[1]
                    )));
                }
                let flat = to_contiguous!(arr);
                Some(flat.as_chunks::<3>().0.to_vec())
            });
        }
        "focal_adjustments" => {
            deferred.focal_adjustments = Some(if value.is_none() {
                None
            } else {
                let arr = extract_array1!(value, "focal_adjustments", f64)?;
                Some(to_contiguous!(arr).into_owned())
            });
        }
        "principal_point_adjustments_xy" => {
            deferred.principal_point_adjustments_xy =
                Some(extract_rows(value, "principal_point_adjustments_xy")?);
        }
        "radial_bspline_adjustments" => {
            deferred.radial_bspline_adjustments =
                Some(extract_rows(value, "radial_bspline_adjustments")?);
        }
        "rolling_shutter_rates_xyz" => {
            deferred.rolling_shutter_rates_xyz =
                Some(extract_rows(value, "rolling_shutter_rates_xyz")?);
        }
        "rolling_shutter_scanlines" => {
            deferred.rolling_shutter_scanlines = Some(if value.is_none() {
                None
            } else {
                let settings: Vec<Option<String>> = value.extract()?;
                let parsed = settings
                    .iter()
                    .enumerate()
                    .map(|(c, setting)| {
                        setting
                            .as_deref()
                            .map(RollingShutterScanlines::parse)
                            .transpose()
                            .map_err(|e| {
                                pyo3::exceptions::PyValueError::new_err(format!(
                                    "clone_with_changes(): 'rolling_shutter_scanlines' \
                                     camera {c}: {e}"
                                ))
                            })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                Some(parsed)
            });
        }
        "per_image_adjustments" => {
            let lists: Vec<Vec<String>> = if value.is_none() {
                Vec::new()
            } else {
                value.extract()?
            };
            let flags = lists
                .iter()
                .enumerate()
                .map(|(c, names)| {
                    sfmtool_core::reconstruction::PerImageAdjustments::from_names(names).map_err(
                        |e| {
                            pyo3::exceptions::PyValueError::new_err(format!(
                                "clone_with_changes(): 'per_image_adjustments' camera {c}: {e}"
                            ))
                        },
                    )
                })
                .collect::<PyResult<Vec<_>>>()?;
            deferred.per_image_adjustments = Some(flags);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// A per-image `(N, K)` float64 column of `clone_with_changes` as its rows, or
/// `None` for a value of `None`.
fn extract_rows<const K: usize>(
    value: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<Vec<[f64; K]>>> {
    if value.is_none() {
        return Ok(None);
    }
    let arr = extract_array2!(value, name, f64)?;
    if arr.shape()[1] != K {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "clone_with_changes(): '{name}' must have shape (N, {K}), got shape ({}, {})",
            arr.shape()[0],
            arr.shape()[1]
        )));
    }
    let flat = to_contiguous!(arr);
    Ok(Some(flat.as_chunks::<K>().0.to_vec()))
}

/// Apply one keyword argument of the tracks and the observation source (the
/// track arrays, per-point observation counts, per-observation columns, and
/// the per-image hashes that name where the observations come from).
///
/// `replacing_tracks` says whether the call also replaces the tracks, in which
/// case a per-observation column's row count is checked only at the end.
/// Returns `Ok(false)` when `key` is not one of these keys.
fn apply_observation_field(
    recon: &mut SfmrReconstruction,
    deferred: &mut DeferredChanges,
    replacing_tracks: bool,
    key: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    match key {
        "track_image_indexes" | "track_feature_indexes" | "track_point_indexes" => {
            // These must all be set together to rebuild tracks
            // Defer to after the loop
        }
        "observation_counts" => {
            let arr = extract_array1!(value, "observation_counts", u32)?;
            recon.point_set.observation_counts = to_contiguous!(arr).into_owned();
        }
        "feature_tool_hashes" => {
            deferred.feature_tool_hashes = Some(py_to_u128_bytes(value)?);
        }
        "sift_content_hashes" => {
            deferred.sift_content_hashes = Some(py_to_u128_bytes(value)?);
        }
        "feature_source" => {
            deferred.feature_source = Some(value.extract()?);
        }
        "observation_confidence" => {
            // Matches the `normal_confidence` convention: `None` clears the
            // column outright, an array replaces it, and omitting the kwarg
            // preserves whatever the source carried. The row count is checked
            // eagerly only when the tracks are not also being replaced in
            // this call -- when they are, the observation count is not known
            // until they are rebuilt, so the final
            // `validate_observation_columns` is what catches a desync.
            if value.is_none() {
                recon.point_set.observation_confidence = None;
            } else {
                let arr = extract_array1!(value, "observation_confidence", u8)?;
                let s = to_contiguous!(arr);
                if !replacing_tracks && s.len() != recon.point_set.tracks.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "clone_with_changes(): 'observation_confidence' length ({}) \
                         must match observation count ({})",
                        s.len(),
                        recon.point_set.tracks.len()
                    )));
                }
                recon.point_set.observation_confidence = Some(s.into_owned());
            }
        }
        "observation_readings" => {
            // `None` drops the columns, a dict replaces them, and omitting the
            // kwarg carries the rows ([`settle_observation_readings`]). The row
            // count is checked once the tracks are settled.
            deferred.observation_readings = Some(crate::readings::readings_from_py(value, None)?);
        }
        "keypoints_xy" if value.is_none() => {
            // An `embedded_patches` value's keypoints are its observations,
            // and a `.sfmr` file stores them for a `sift_files` value too.
            return Err(pyo3::exceptions::PyValueError::new_err(
                "clone_with_changes(): keypoints_xy cannot be None, since a .sfmr \
                 file stores every observation's pixel",
            ));
        }
        "keypoints_xy" => {
            let arr = extract_array2!(value, "keypoints_xy", f32)?;
            if arr.shape()[1] != 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'keypoints_xy' must have shape (K, 2), \
                     got shape {:?}",
                    arr.shape()
                )));
            }
            // Validate the row count eagerly only when the tracks are not
            // also being replaced in this call (in which case the count is
            // fixed). When tracks change too, the observation count isn't
            // known until they're rebuilt, so defer to the final
            // `validate_observation_columns`.
            if !replacing_tracks && arr.shape()[0] != recon.point_set.tracks.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'keypoints_xy' must have shape (K, 2) with \
                     K = observation count ({}), got shape {:?}",
                    recon.point_set.tracks.len(),
                    arr.shape()
                )));
            }
            deferred.keypoints_xy = Some(arr.as_array().as_standard_layout().into_owned());
            deferred.keypoints_given = true;
        }
        "image_file_hashes" => {
            if !value.is_none() {
                deferred.image_file_hashes = Some(py_to_u128_bytes(value)?);
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Apply the deferred changes and rebuild the derived fields, in this order:
///
/// 1. `image_names`, then `camera_indexes`: the names can change the image
///    count, and the camera indexes are checked against the result; then the
///    check that no two images share a name; then the intrinsic adjustments,
///    checked against the image and camera counts.
/// 2. The observation source, whose per-image hash columns are checked against
///    the settled image count.
/// 3. The depth histogram, reset when the image count changed.
/// 4. `patches`, at the point count the first pass settled, then
///    `patch_bitmaps`, which wins over the clear that `patches` does, whatever
///    order the two were passed in.
/// 5. The tracks, which also recompute `observation_counts` and so override an
///    `observation_counts` value passed in the same call.
/// 6. The constraint triple, checked against the settled point count.
/// 7. The observation counts of points `positions` added or dropped, then the
///    check that every track row names an image of the settled image set.
/// 8. The patch frames' and bitmaps' row counts, checked against the settled
///    point count ([`check_patch_rows`]) before the tracks and the references
///    are, so a call that changed the point count and kept the old frames is
///    refused for that.
/// 9. The check that every track row is one of its point's rows, then
///    `rebuild_derived_fields`, which indexes the image set by the rows' images.
/// 10. The inline keypoint column of a `sift_files` value whose tracks were
///     replaced, which reads image names and the rebuilt tracks.
/// 11. The reference observations, which read the rebuilt tracks
///     ([`settle_reference_observations`]).
/// 12. The patch surface, with the view-direction terms and the patches'
///     parents carried by the same points, and then the parents passed.
/// 13. The checks that every per-observation and per-point column, and the
///     thumbnails, match their count.
/// 14. The colour model, and then the view-direction terms, which are checked
///     against its calibration record.
fn finalize(
    inner: &SfmrReconstruction,
    mut recon: SfmrReconstruction,
    kw: &Bound<'_, PyDict>,
    deferred: DeferredChanges,
    old_point_count: usize,
    replacing_tracks: bool,
) -> PyResult<SfmrReconstruction> {
    let DeferredChanges {
        image_names,
        camera_indexes,
        feature_tool_hashes,
        sift_content_hashes,
        image_file_hashes,
        keypoints_xy,
        feature_source,
        keypoints_given,
        point_constraints,
        constraint_distances,
        constraint_reference_images,
        reference_observations,
        patch_parent_point_indexes,
        observation_readings,
        patch_height_codes_y_x,
        patch_visibility_y_x_bits,
        patch_surface_status,
        source_point_indexes,
        focal_adjustments,
        principal_point_adjustments_xy,
        radial_bspline_adjustments,
        rolling_shutter_rates_xyz,
        per_image_adjustments,
        rolling_shutter_scanlines,
        image_to_gray,
        sharpness,
        gradient_structure_tensors_xx_yy_xy,
        annotations,
        colour_model,
        point_view_direction_coefficients,
        point_view_direction_status,
    } = deferred;

    apply_image_count_changes(&mut recon, image_names, camera_indexes)?;
    // The readings and the colour model follow each image by its name, so a
    // repeated name is refused before either is settled.
    recon.image_set.check_unique_image_names().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    })?;
    settle_image_readings(
        inner,
        &mut recon,
        image_to_gray,
        sharpness,
        gradient_structure_tensors_xx_yy_xy,
    )?;
    apply_intrinsic_adjustments(
        &mut recon,
        focal_adjustments,
        principal_point_adjustments_xy,
        radial_bspline_adjustments,
        rolling_shutter_rates_xyz,
        per_image_adjustments,
        rolling_shutter_scanlines,
    )?;
    // The cameras, the camera column, the adjustments and the flags have all
    // been applied, any of which can pair an image with a camera that cannot
    // take its adjustment, so every image is checked before anything reads
    // one through its intrinsics.
    recon.image_set.check_image_intrinsics().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    })?;

    // Apply `annotations` (if passed) and validate them against the settled
    // cameras and image camera assignments, whether replaced or kept from
    // `inner`, so shrinking `image_names` or changing `cameras` /
    // `camera_indexes` cannot leave an invalid distance or edge behind.
    if let Some(new_annotations) = annotations {
        recon.image_set.annotations = new_annotations;
    }
    if !recon.image_set.annotations.is_empty() {
        let img_cam_indexes: Vec<u32> = recon
            .image_set
            .images
            .iter()
            .map(|im| im.camera_index)
            .collect();
        let sfmr_cameras: Vec<sfmtool_sfmr_format::SfmrCamera> = recon
            .image_set
            .cameras
            .iter()
            .map(sfmtool_sfmr_format::SfmrCamera::from)
            .collect();
        sfmtool_sfmr_format::validate_annotations(
            &recon.image_set.annotations,
            &img_cam_indexes,
            &sfmr_cameras,
        )
        .map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
        })?;
    }
    recon
        .image_set
        .annotations
        .set_metadata_counts(&mut recon.metadata);

    // Recombine the observation-source columns into the enum once the image
    // count is settled. Any column not supplied falls back to the current value.
    rebuild_observation_source(
        &mut recon,
        feature_source,
        feature_tool_hashes,
        sift_content_hashes,
        image_file_hashes,
        keypoints_xy,
    )?;

    // Resize depth_histogram_counts to match the (possibly new) image count.
    // When the image count changes, histogram data becomes stale so we reset it.
    if recon.image_set.depth_histogram_counts.len() != recon.image_set.images.len() {
        let num_buckets = recon.image_set.depth_statistics.num_histogram_buckets as usize;
        recon.image_set.depth_histogram_counts =
            vec![vec![0u32; num_buckets]; recon.image_set.images.len()];
    }

    apply_patches(&mut recon, kw)?;
    apply_patch_bitmaps(&mut recon, kw)?;

    if replacing_tracks {
        rebuild_tracks(&mut recon, kw)?;
    }

    apply_point_constraints(
        &mut recon,
        old_point_count,
        point_constraints,
        constraint_distances,
        constraint_reference_images,
    )?;

    // Points added by a longer `positions` have no observation yet, and points
    // a shorter one drops take their counts with them; the check below refuses
    // the latter where a kept track row still names one.
    if !replacing_tracks && !kw.contains("observation_counts")? {
        let point_count = recon.point_set.points.len();
        recon.point_set.observation_counts.resize(point_count, 0);
    }

    // Every track row must name an image of the settled image set before the
    // per-image maps are rebuilt from the rows, since the rebuild and
    // `carry_sift_keypoints` index the image set by each row's image, and be one
    // of its point's rows before anything below reads a point's observations.
    // This covers replaced tracks and counts, and kept tracks under a shortened
    // `image_names` or `positions`, alike. The patch rows come between the two:
    // where `positions` alone changed the point count, their message says what
    // to pass.
    let to_value_error =
        |e: String| pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"));
    recon
        .point_set
        .validate_track_image_indexes(recon.image_count())
        .map_err(to_value_error)?;
    check_patch_rows(&recon)?;
    recon
        .point_set
        .validate_track_points()
        .map_err(to_value_error)?;

    // Recompute derived fields
    recon.rebuild_derived_fields();

    // A `sift_files` value whose tracks were replaced without a keypoint
    // column of their own gets one rebuilt for the new tracks.
    if replacing_tracks && !keypoints_given {
        carry_sift_keypoints(inner, &mut recon);
    }

    settle_reference_observations(
        inner,
        &mut recon,
        old_point_count,
        replacing_tracks,
        reference_observations,
    )?;
    settle_observation_readings(
        inner,
        &mut recon,
        old_point_count,
        replacing_tracks,
        observation_readings,
    )?;
    settle_patch_surface(
        inner,
        &mut recon,
        old_point_count,
        replacing_tracks,
        (
            patch_height_codes_y_x,
            patch_visibility_y_x_bits,
            patch_surface_status,
        ),
        source_point_indexes,
    )?;
    settle_patch_parents(&mut recon, patch_parent_point_indexes)?;

    // The track arrays and the observation-source columns can be supplied in the
    // same call (and are applied in separate passes), so guard against leaving a
    // per-observation column out of step with the new track count — e.g.
    // replacing the tracks of an embedded_patches recon without also passing a
    // matching `keypoints_xy`.
    recon.validate_observation_columns().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    })?;
    // The same guard on the point axis: the constraint columns can be replaced
    // in the same call that replaces the images a distance references.
    recon.validate_point_columns().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    })?;

    recon.image_set.validate_thumbnail_column().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    })?;

    match colour_model {
        Some(given) => set_colour_model(&mut recon, given)?,
        None => settle_colour_model(inner, &mut recon)?,
    }
    set_view_direction_terms(
        &mut recon,
        point_view_direction_coefficients,
        point_view_direction_status,
    )?;

    Ok(recon)
}

/// Carry `inner`'s colour model to the images and cameras `recon` has once
/// every keyword argument is applied.
///
/// A calibrated image's correction is its own record with the vignetting
/// curve and the response of the camera it was fitted with, so the rule
/// keeps each image with those curves or resets it:
///
/// - An image is **carried by name** where `inner` holds an image of its
///   name, the one image of that name, since neither holds a name twice.
/// - A camera of `recon` takes the vignetting curve, covered radius and
///   response of a camera of `inner` where at least one image carried by
///   name uses it, every such image used that one camera of `inner`, and
///   the two cameras have the same width and height. The indexes of the two
///   cameras play no part, so a call that renumbers the cameras moves each
///   curve with its images. Any other camera has no vignetting curve and
///   the identity response: one no carried image uses, one whose carried
///   images come from two cameras of `inner`, and one of another size. The
///   response does not depend on the size, but it goes with the vignetting,
///   which does, so a camera has all of its curves or none.
/// - An image carried by name keeps its record, with its standard error and
///   its connected set, where its camera took its curves, which are then the
///   curves its record was fitted with. Every other image is not calibrated.
///
/// So a subset, a reorder or a merge built on `inner` moves the records
/// with their images, and the images a merge brings from another
/// reconstruction are not calibrated.
fn settle_colour_model(inner: &SfmrReconstruction, recon: &mut SfmrReconstruction) -> PyResult<()> {
    /// The cameras of `inner` that the carried images of one camera of
    /// `recon` used.
    #[derive(Clone, Copy)]
    enum Source {
        NoImage,
        One(usize),
        Several,
    }
    let old_model = inner.image_set.colour_model_in_step();
    let model_images = old_model.model().images().len();
    let model_cameras = old_model.model().vignetting().len();

    let mut by_name: HashMap<&str, usize> = HashMap::new();
    for (i, image) in inner.image_set.images.iter().enumerate() {
        by_name.entry(image.name.as_str()).or_insert(i);
    }
    let mut taken = vec![false; inner.image_set.images.len()];
    let carried: Vec<Option<usize>> = recon
        .image_set
        .images
        .iter()
        .map(|image| {
            let &i = by_name.get(image.name.as_str())?;
            (i < model_images && !std::mem::replace(&mut taken[i], true)).then_some(i)
        })
        .collect();

    let mut sources = vec![Source::NoImage; recon.image_set.cameras.len()];
    for (image, source) in recon.image_set.images.iter().zip(&carried) {
        let (Some(i), Some(slot)) = (source, sources.get_mut(image.camera_index as usize)) else {
            continue;
        };
        let old = inner.image_set.images[*i].camera_index as usize;
        *slot = match *slot {
            Source::NoImage => Source::One(old),
            Source::One(camera) if camera == old => Source::One(camera),
            _ => Source::Several,
        };
    }
    let cameras: Vec<Option<usize>> = recon
        .image_set
        .cameras
        .iter()
        .zip(&sources)
        .map(|(camera, source)| match *source {
            Source::One(old) if old < model_cameras => inner
                .image_set
                .cameras
                .get(old)
                .filter(|was| was.width == camera.width && was.height == camera.height)
                .map(|_| old),
            _ => None,
        })
        .collect();
    let images: Vec<Option<usize>> = recon
        .image_set
        .images
        .iter()
        .zip(&carried)
        .map(|(image, source)| {
            source.filter(|_| {
                cameras
                    .get(image.camera_index as usize)
                    .copied()
                    .flatten()
                    .is_some()
            })
        })
        .collect();
    let error = |e: sfmtool_core::reconstruction::colour_model::ColourModelError| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
    };
    let model = old_model.rearranged(&images, &cameras).map_err(error)?;
    recon.set_colour_model(model).map_err(error)
}

/// Set the colour model `clone_with_changes(colour_model=...)` was passed:
/// `None` is the identity model of `recon`'s images and cameras, and a dict
/// is checked by the format's rules against them
/// ([`StoredColourModel::from_columns`](sfmtool_core::reconstruction::colour_model::StoredColourModel::from_columns)),
/// so columns of other counts, an identity model's among them, are refused
/// with `ValueError`.
fn set_colour_model(
    recon: &mut SfmrReconstruction,
    given: Option<sfmtool_sfmr_format::ColourModelColumns>,
) -> PyResult<()> {
    use sfmtool_core::reconstruction::colour_model::StoredColourModel;

    let (images, cameras) = (recon.image_count(), recon.camera_count());
    let error = |e: sfmtool_core::reconstruction::colour_model::ColourModelError| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): colour_model: {e}"))
    };
    let model = match given {
        None => StoredColourModel::identity(images, cameras),
        Some(columns) => {
            StoredColourModel::from_columns(&columns, images, cameras).map_err(error)?
        }
    };
    recon.set_colour_model(model).map_err(error)
}

/// Set the view-direction terms `clone_with_changes` was passed: two arrays
/// replace them, checked by the format's rules against `recon`'s points,
/// patch frames and calibration record, two `None`s drop them, and one
/// without the other is refused with `ValueError`.
fn set_view_direction_terms(
    recon: &mut SfmrReconstruction,
    coefficients: Option<Option<ndarray::Array2<f32>>>,
    status: Option<Option<ndarray::Array1<u8>>>,
) -> PyResult<()> {
    match (coefficients, status) {
        (None, None) => Ok(()),
        (Some(None), Some(None)) => {
            recon.point_set.view_direction_terms = None;
            Ok(())
        }
        (Some(Some(coefficients)), Some(Some(status))) => recon
            .set_view_direction_terms(&sfmtool_sfmr_format::ViewDirectionTermColumns {
                coefficients,
                status,
            })
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {e}"))
            }),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): 'point_view_direction_coefficients' and \
             'point_view_direction_status' are passed together, each an array or each None",
        )),
    }
}

/// Apply `image_names`, which may change the image count, then check
/// `camera_indexes` against the resulting count and apply it.
fn apply_image_count_changes(
    recon: &mut SfmrReconstruction,
    image_names: Option<Vec<String>>,
    camera_indexes: Option<Vec<u32>>,
) -> PyResult<()> {
    if let Some(names) = image_names {
        let n = names.len();
        // Resize images vec to match
        while recon.image_set.images.len() < n {
            recon.image_set.images.push(sfmtool_core::SfmrImage {
                name: String::new(),
                camera_index: 0,
                quaternion_wxyz: UnitQuaternion::identity(),
                translation_xyz: Vector3::zeros(),
                intrinsic_adjustment: Default::default(),
                readings: None,
            });
        }
        recon.image_set.images.truncate(n);
        for (i, im) in recon.image_set.images.iter_mut().enumerate() {
            im.name.clone_from(&names[i]);
        }
    }
    if let Some(ref indexes) = camera_indexes {
        if indexes.len() != recon.image_set.images.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): 'camera_indexes' length ({}) must match image count ({})",
                indexes.len(),
                recon.image_set.images.len()
            )));
        }
        for (i, im) in recon.image_set.images.iter_mut().enumerate() {
            im.camera_index = indexes[i];
        }
    }
    Ok(())
}

/// Settle each image's readings once the image count and the names are
/// settled.
///
/// Passed together, `image_to_gray`, `sharpness` and
/// `gradient_structure_tensors_xx_yy_xy` replace every image's row and the
/// conversion, checked as the format checks them, or, passed as `None`, drop
/// them. Otherwise each image keeps the row of the image of the same name in
/// `inner`, so a subset, a reorder or a merge built on `inner` moves the rows
/// with their images, and an image `inner` does not hold has none (a save
/// gathers it from the image's `.sift` or its photograph).
fn settle_image_readings(
    inner: &SfmrReconstruction,
    recon: &mut SfmrReconstruction,
    image_to_gray: Option<Option<serde_json::Value>>,
    sharpness: Option<Option<Vec<f32>>>,
    tensors: Option<Option<Vec<[f32; 3]>>>,
) -> PyResult<()> {
    use sfmtool_core::features::sift::{ImageReadings, ImageToGray};
    let error = |message: String| {
        pyo3::exceptions::PyValueError::new_err(format!("clone_with_changes(): {message}"))
    };
    match (image_to_gray, sharpness, tensors) {
        (None, None, None) => {
            let by_name: HashMap<&str, Option<ImageReadings>> = inner
                .image_set
                .images
                .iter()
                .map(|im| (im.name.as_str(), im.readings))
                .collect();
            for image in &mut recon.image_set.images {
                image.readings = by_name.get(image.name.as_str()).copied().flatten();
            }
            Ok(())
        }
        (Some(None), Some(None), Some(None)) => {
            recon.image_set.image_to_gray = None;
            for image in &mut recon.image_set.images {
                image.readings = None;
            }
            Ok(())
        }
        (Some(Some(image_to_gray)), Some(Some(sharpness)), Some(Some(tensors))) => {
            let image_count = recon.image_set.images.len();
            let columns = sfmtool_sfmr_format::ImageReadingColumns {
                image_to_gray,
                sharpness: ndarray::Array1::from_vec(sharpness),
                gradient_structure_tensors_xx_yy_xy: ndarray::Array2::from_shape_fn(
                    (tensors.len(), 3),
                    |(i, k)| tensors[i][k],
                ),
            };
            sfmtool_sfmr_format::validate_image_readings(&columns, image_count).map_err(error)?;
            let conversion = ImageToGray::from_json(&columns.image_to_gray)
                .map_err(|e| error(format!("'image_to_gray': {e}")))?;
            for (i, image) in recon.image_set.images.iter_mut().enumerate() {
                image.readings = Some(ImageReadings {
                    sharpness: columns.sharpness[i],
                    gradient_structure_tensor_xx_yy_xy: tensors[i],
                });
            }
            recon.image_set.image_to_gray = Some(conversion);
            Ok(())
        }
        _ => Err(error(
            "'image_to_gray', 'sharpness' and 'gradient_structure_tensors_xx_yy_xy' are passed \
             together, all with values or all None"
                .to_string(),
        )),
    }
}

/// Apply the four per-image adjustment columns, `per_image_adjustments` and
/// `rolling_shutter_scanlines` once the image count and the cameras are
/// settled. A column passed as `None` sets every image's value of it to zero,
/// an empty or `None` `per_image_adjustments` lets no camera vary anything,
/// and a `None` `rolling_shutter_scanlines` leaves no camera a setting. A
/// camera keeps its scanlines setting by index unless
/// `rolling_shutter_scanlines` is passed. An image left with a non-zero value
/// its camera does not vary, or a camera that varies the rolling shutter with
/// no scanlines setting, is refused on save, as the format requires.
fn apply_intrinsic_adjustments(
    recon: &mut SfmrReconstruction,
    focal_adjustments: Option<Option<Vec<f64>>>,
    principal_point_adjustments_xy: Option<Option<Vec<[f64; 2]>>>,
    radial_bspline_adjustments: Option<Option<Vec<[f64; 2]>>>,
    rolling_shutter_rates_xyz: Option<Option<Vec<[f64; 3]>>>,
    per_image_adjustments: Option<Vec<sfmtool_core::reconstruction::PerImageAdjustments>>,
    rolling_shutter_scanlines: Option<Option<Vec<Option<RollingShutterScanlines>>>>,
) -> PyResult<()> {
    use sfmtool_core::IntrinsicAdjustment;

    /// Set one part of every image's adjustment from `rows`, or to `zero`
    /// where `rows` is `None`.
    fn set_column<T: Copy>(
        recon: &mut SfmrReconstruction,
        name: &str,
        rows: Option<Option<Vec<T>>>,
        zero: T,
        part: impl Fn(&mut IntrinsicAdjustment) -> &mut T,
    ) -> PyResult<()> {
        let Some(rows) = rows else {
            return Ok(());
        };
        let image_count = recon.image_set.images.len();
        if let Some(rows) = &rows {
            if rows.len() != image_count {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): '{name}' length ({}) must match image count \
                     ({image_count})",
                    rows.len()
                )));
            }
        }
        for (i, im) in recon.image_set.images.iter_mut().enumerate() {
            *part(&mut im.intrinsic_adjustment) = rows.as_ref().map_or(zero, |r| r[i]);
        }
        Ok(())
    }

    set_column(recon, "focal_adjustments", focal_adjustments, 0.0, |a| {
        &mut a.focal
    })?;
    set_column(
        recon,
        "principal_point_adjustments_xy",
        principal_point_adjustments_xy,
        [0.0; 2],
        |a| &mut a.principal_point,
    )?;
    set_column(
        recon,
        "radial_bspline_adjustments",
        radial_bspline_adjustments,
        [0.0; 2],
        |a| &mut a.radial_bspline,
    )?;
    set_column(
        recon,
        "rolling_shutter_rates_xyz",
        rolling_shutter_rates_xyz,
        [0.0; 3],
        |a| &mut a.rolling_shutter,
    )?;

    let camera_count = recon.image_set.cameras.len();
    if per_image_adjustments.is_none() && rolling_shutter_scanlines.is_none() {
        return Ok(());
    }
    // One entry per camera: the flags passed, or each camera's own, each with
    // the camera's scanlines setting by index.
    let mut flags: Vec<_> = (0..camera_count)
        .map(|c| recon.image_set.camera_per_image_adjustments(c))
        .collect();
    if let Some(passed) = per_image_adjustments {
        if !passed.is_empty() && passed.len() != camera_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): 'per_image_adjustments' has {} entries, one per \
                 camera is {camera_count}",
                passed.len()
            )));
        }
        // An empty list is no camera varying anything.
        for (c, entry) in flags.iter_mut().enumerate() {
            let f = passed.get(c).copied().unwrap_or_default();
            *entry = sfmtool_core::reconstruction::PerImageAdjustments {
                rolling_shutter_scanlines: entry.rolling_shutter_scanlines,
                ..f
            };
        }
    }
    if let Some(settings) = rolling_shutter_scanlines {
        if let Some(settings) = &settings {
            if settings.len() != camera_count {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'rolling_shutter_scanlines' has {} entries, one \
                     per camera is {camera_count}",
                    settings.len()
                )));
            }
        }
        for (c, entry) in flags.iter_mut().enumerate() {
            entry.rolling_shutter_scanlines = settings.as_ref().and_then(|s| s[c]);
        }
    }
    recon.image_set.per_image_adjustments = if flags.iter().any(|f| f.is_set()) {
        flags
    } else {
        Vec::new()
    };
    Ok(())
}

/// Apply a `patches` keyword argument. It runs after the first pass so the
/// frame is sized by the point count that `positions` settled, whatever order
/// the two were passed in.
fn apply_patches(recon: &mut SfmrReconstruction, kw: &Bound<'_, PyDict>) -> PyResult<()> {
    let Some(value) = kw.get_item("patches")? else {
        return Ok(());
    };
    if value.is_none() {
        recon.point_set.patch_u_halfvec_xyz = None;
        recon.point_set.patch_v_halfvec_xyz = None;
        recon.point_set.drop_patch_bitmaps();
    } else {
        let cloud: PyRef<crate::PyPatchCloud> = value.extract().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "clone_with_changes(): 'patches' must be a PatchCloud or None",
            )
        })?;
        let (u, v) = cloud.inner.to_halfvec_arrays(recon.point_set.points.len());
        recon.point_set.patch_u_halfvec_xyz = Some(u);
        recon.point_set.patch_v_halfvec_xyz = Some(v);
        // The cloud carries geometry only; clear any stale bitmaps, keeping
        // the references they are to be rendered from again.
        recon.point_set.drop_patch_bitmaps();
    }
    Ok(())
}

/// Apply a `patch_bitmaps` keyword argument. It runs after [`apply_patches`]
/// so that it wins over the clear that `patches` does, and so that a patch frame
/// attached by `patches` in the same call is present when it is checked.
fn apply_patch_bitmaps(recon: &mut SfmrReconstruction, kw: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(value) = kw.get_item("patch_bitmaps")? {
        // Either way the old column goes, and with it any pick only a display
        // render made; the references stay.
        recon.point_set.drop_patch_bitmaps();
        if !value.is_none() {
            let arr = extract_ndarray!(
                value,
                "patch_bitmaps",
                numpy::PyReadonlyArray4<u8>,
                "a 4D contiguous ndarray",
                "uint8 and shape (N, R, R, 4)"
            )?;
            let shape = arr.shape();
            let npoints = recon.point_set.points.len();
            if shape[0] != npoints || shape[1] != shape[2] || shape[3] != 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): 'patch_bitmaps' must have shape (N, R, R, 4) with \
                     N = point count ({npoints}), got shape {shape:?}"
                )));
            }
            if recon.point_set.patch_u_halfvec_xyz.is_none() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "clone_with_changes(): 'patch_bitmaps' requires the patch frame; pass \
                     'patches=<cloud>' in the same call (or on a reconstruction that already \
                     carries one)",
                ));
            }
            // A column handed in is the reconstruction's own.
            recon.point_set.patch_bitmaps_y_x_rgba =
                Some(Arc::new(arr.as_array().as_standard_layout().into_owned()));
        }
    }
    Ok(())
}

/// Refuse patch frames or patch bitmaps whose row count is not `recon`'s point
/// count: a call that changes the point count and passes no `patches` keeps the
/// input's frames, which no longer describe the points.
fn check_patch_rows(recon: &SfmrReconstruction) -> PyResult<()> {
    let set = &recon.point_set;
    let point_count = set.points.len();
    let rows = [
        (
            "patch frames",
            set.patch_u_halfvec_xyz.as_ref().map(|a| a.nrows()),
        ),
        (
            "patch frames",
            set.patch_v_halfvec_xyz.as_ref().map(|a| a.nrows()),
        ),
        (
            "patch bitmaps",
            set.patch_bitmaps_y_x_rgba.as_ref().map(|a| a.shape()[0]),
        ),
    ];
    for (what, n) in rows {
        if let Some(n) = n.filter(|&n| n != point_count) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): the {what} have {n} rows but the result has \
                 {point_count} points; pass patches (and patch_bitmaps) for the new \
                 points, or patches=None to drop them"
            )));
        }
    }
    Ok(())
}

/// Settle `recon`'s reference observations once its points and tracks are
/// final, `given` the `reference_observations` keyword argument (outer `None`
/// when it was not passed).
///
/// A value passed in is taken as it is (and checked with the other point
/// columns); `None` drops the column. Either is refused where it would leave
/// the column present without patch frames or absent with them, which a save
/// would otherwise drop or fill with `-1` without a word. Otherwise the column
/// follows the patch frame: a value with no patch frame carries none, and one with
/// a patch frame carries one.
///
/// A reference names the observation the point's bitmap is, or is to be,
/// rendered from, so the column `inner` carried comes across whether or not
/// the bitmaps do -- through new bitmaps passed without references, a new
/// patch frame for the same points, and dropped bitmaps alike -- wherever the
/// points are the same points: unchanged where the tracks are, and where the
/// tracks were replaced, each point's reference moves to the observation of
/// the same image in its new track, `-1` where there is none. The same image
/// is the one at the same index when the image set is unchanged (the same
/// names in the same order), and otherwise the one with the same name, so
/// images appended or reordered around it carry it. Every row is `-1` for a
/// frame that is new.
///
/// Two changes leave no way to carry a reference, and are refused when the
/// input names any reference (a row `>= 0`) and the result has patch frames
/// without a `reference_observations` value: a changed point count, since
/// there is no mapping from the old points to the new, and replaced tracks,
/// with a changed image set, where no image of the result has the name of an
/// image a reference is in, since a reference is then carried by its image's
/// name (each name is on one image, which `finalize` has checked). Resetting every row to `-1` there would cut
/// each stored bitmap from its observation without a word, so the caller
/// passes the remapped column (or `-1` rows) instead.
fn settle_reference_observations(
    inner: &SfmrReconstruction,
    recon: &mut SfmrReconstruction,
    old_point_count: usize,
    replacing_tracks: bool,
    given: Option<Option<Vec<i32>>>,
) -> PyResult<()> {
    use sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION;

    let framed = recon.point_set.patch_u_halfvec_xyz.is_some();
    if let Some(given) = given {
        if given.is_some() != framed {
            return Err(pyo3::exceptions::PyValueError::new_err(if framed {
                "clone_with_changes(): a reconstruction with patch frames carries \
                 reference_observations; pass -1 for a point with none rather than None"
            } else {
                "clone_with_changes(): reference_observations requires patch frames, \
                 and this reconstruction has none"
            }));
        }
        recon.point_set.reference_observations = given;
        return Ok(());
    }
    let point_count = recon.point_set.points.len();
    if !framed {
        recon.point_set.reference_observations = None;
        return Ok(());
    }
    let carried = inner.point_set.reference_observations.as_ref();
    let names_any = carried.is_some_and(|old| old.iter().any(|&r| r >= 0));
    if names_any && point_count != old_point_count {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): the point count changed and the result has patch \
             frames, but reference_observations was not passed; the input's references \
             cannot be mapped to the new points, so pass the remapped column (-1 for a \
             point with no reference observation)",
        ));
    }
    // Across replaced tracks a reference stays on its image. Where the image
    // set is unchanged (the same names in the same order) that is the same
    // index, whatever the names are. Otherwise it follows its image by name,
    // so images appended, reordered or renamed around it carry it; an image
    // name the result no longer holds carries nothing. `finalize` has
    // refused a repeated name, so each name is one image.
    let same_images = inner.image_set.images.len() == recon.image_set.images.len()
        && inner
            .image_set
            .images
            .iter()
            .zip(&recon.image_set.images)
            .all(|(a, b)| a.name == b.name);
    let new_index: HashMap<&str, u32> = if same_images {
        HashMap::new()
    } else {
        (recon.image_set.images.iter().enumerate())
            .map(|(i, image)| (image.name.as_str(), i as u32))
            .collect()
    };
    let referenced_image = |p: usize| -> Option<Option<u32>> {
        let row = inner.point_set.reference_observation_row(p)?;
        let image = inner.point_set.tracks[row].image_index;
        if same_images {
            return Some(Some(image));
        }
        let name = &inner.image_set.images[image as usize].name;
        Some(new_index.get(name.as_str()).copied())
    };
    if names_any && replacing_tracks && (0..point_count).any(|p| referenced_image(p) == Some(None))
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): the tracks were replaced and the result has patch \
             frames, but reference_observations was not passed, and an image a reference \
             observation is in is no longer in image_names; the input's \
             references are carried across new tracks by image name, so pass the remapped \
             column (-1 for a point with no reference observation)",
        ));
    }
    let carried = carried.filter(|_| point_count == old_point_count);
    recon.point_set.reference_observations = Some(match carried {
        None => vec![NO_REFERENCE_OBSERVATION; point_count],
        Some(old) if !replacing_tracks => old.clone(),
        Some(_) => (0..point_count)
            .map(|p| {
                let Some(Some(image)) = referenced_image(p) else {
                    return NO_REFERENCE_OBSERVATION;
                };
                recon
                    .point_set
                    .observations_for_point(p)
                    .expect("p runs over the point set")
                    .iter()
                    .position(|o| o.image_index == image)
                    .map_or(NO_REFERENCE_OBSERVATION, |k| k as i32)
            })
            .collect(),
    });
    // A point left with a zero frame keeps its reference: the frame is the
    // point's geometry, and the reference observation is still in its track,
    // so a later render that gives the point a frame renders from it.
    Ok(())
}

/// Put the `patch_parent_point_indexes` keyword argument, where `given` (outer
/// `None` when it was not passed), in place of the parents
/// [`settle_patch_surface`] carried from the input. It is refused where it would
/// leave the column present without patch frames or absent with them, and its
/// rows are checked with the other point columns.
fn settle_patch_parents(
    recon: &mut SfmrReconstruction,
    given: Option<Option<Vec<u32>>>,
) -> PyResult<()> {
    let Some(given) = given else {
        return Ok(());
    };
    let framed = recon.point_set.patch_u_halfvec_xyz.is_some();
    if given.is_some() != framed {
        return Err(pyo3::exceptions::PyValueError::new_err(if framed {
            "clone_with_changes(): a reconstruction with patch frames carries \
             patch_parent_point_indexes; pass 4294967295 for a patch with no parent rather \
             than None"
        } else {
            "clone_with_changes(): patch_parent_point_indexes requires patch frames, and \
             this reconstruction has none"
        }));
    }
    recon.point_set.patch_parent_point_indexes = given;
    Ok(())
}

/// The deferred `patch_height_codes_y_x`, `patch_visibility_y_x_bits` and
/// `patch_surface_status` kwargs, in that order.
type DeferredPatchSurface = (
    Option<Option<ndarray::Array3<i8>>>,
    Option<Option<ndarray::Array2<u8>>>,
    Option<Option<ndarray::Array1<u8>>>,
);

/// Settle the patch surface once the points, the patch frames, the bitmaps
/// and the tracks are.
///
/// Passed, `patch_height_codes_y_x`, `patch_visibility_y_x_bits` and
/// `patch_surface_status` go together: three arrays replace the surface,
/// checked against the format's rules for the settled columns, and three
/// `None`s drop it. Otherwise `inner`'s surface is
/// carried by the one rule every edit follows
/// ([`sfmtool_core::PointSet::carry_patch_surface`]): with the point count
/// unchanged, point `p` is `inner`'s point `p`; with the tracks kept, each
/// observation is `inner`'s in its place; with the tracks replaced and the
/// point count unchanged, each new observation is the observation of `inner`
/// with the same point index and the same image name (each matched once), and
/// any other is new. Each measured patch is kept, resampled into its new
/// frame or left unmeasured by the rule, and an unmeasured one stays
/// unmeasured; where the point count changed, no point can be matched, and
/// every patch is unmeasured. A new observation of a kept or resampled patch
/// gets the default row.
///
/// `source_point_indexes`, where passed, names the input's point each point
/// of the result is (`-1` for none), so a call that drops, reorders or adds
/// points keeps the rows of each point it names: its observations are then
/// matched to the named point's by image name.
///
/// The view-direction terms go with the same points, turned into the new
/// patch frames or dropped by [`sfmtool_core::PointSet::carry_view_direction_terms`],
/// whether or not a surface is passed, and so do the patches' parents, by
/// [`sfmtool_core::PointSet::carry_patch_parents`].
fn settle_patch_surface(
    inner: &SfmrReconstruction,
    recon: &mut SfmrReconstruction,
    old_point_count: usize,
    replacing_tracks: bool,
    (heights, bits, status): DeferredPatchSurface,
    source_point_indexes: Option<Vec<i64>>,
) -> PyResult<()> {
    use sfmtool_core::reconstruction::PatchFrameEdit;
    let err = |message: String| pyo3::exceptions::PyValueError::new_err(message);
    // Checked first, so a bad column is refused whether or not there is a
    // surface to carry.
    let point_count = recon.point_set.points.len();
    let point_rows: Vec<Option<usize>> = match &source_point_indexes {
        Some(sources) => {
            if sources.len() != point_count {
                return Err(err(format!(
                    "clone_with_changes(): 'source_point_indexes' has {} entries, one per \
                     point of the result is {point_count}",
                    sources.len()
                )));
            }
            sources
                .iter()
                .map(|&s| match s {
                    -1 => Ok(None),
                    s if s >= 0 && (s as usize) < old_point_count => Ok(Some(s as usize)),
                    s => Err(err(format!(
                        "clone_with_changes(): 'source_point_indexes' names point {s}, \
                         which is neither -1 nor one of the {old_point_count} points"
                    ))),
                })
                .collect::<PyResult<_>>()?
        }
        None => {
            let same_points = point_count == old_point_count;
            (0..point_count).map(|p| same_points.then_some(p)).collect()
        }
    };
    // The view-direction terms follow the same points by the same rule
    // whatever becomes of the surface.
    (recon.point_set).carry_view_direction_terms(
        &inner.point_set,
        &point_rows,
        PatchFrameEdit::Compared,
    );
    // So do the patches' parents.
    (recon.point_set).carry_patch_parents(&inner.point_set, &point_rows);
    match (heights, bits, status) {
        (None, None, None) => {}
        (Some(None), Some(None), Some(None)) => {
            recon.point_set.patch_surface = None;
            return Ok(());
        }
        (Some(Some(height_codes_y_x)), Some(Some(visibility_y_x_bits)), Some(Some(status))) => {
            let shape = height_codes_y_x.shape().to_vec();
            if shape[1] != shape[2] || shape[1] == 0 {
                return Err(err(format!(
                    "clone_with_changes(): 'patch_height_codes_y_x' must have shape (N, R, R) with \
                     R at least 1, got shape {shape:?}"
                )));
            }
            recon.point_set.patch_surface =
                Some(Arc::new(sfmtool_sfmr_format::PatchSurfaceColumns {
                    resolution: shape[1],
                    height_codes_y_x,
                    visibility_y_x_bits,
                    status,
                }));
            recon
                .point_set
                .validate_patch_columns()
                .and_then(|()| recon.point_set.validate_patch_surface())
                .map_err(|e| err(format!("clone_with_changes(): {e}")))?;
            return Ok(());
        }
        (heights, bits, status) => {
            // Which were passed, and which of those as arrays.
            let given = [
                ("patch_height_codes_y_x", heights.map(|h| h.is_some())),
                ("patch_visibility_y_x_bits", bits.map(|b| b.is_some())),
                ("patch_surface_status", status.map(|s| s.is_some())),
            ];
            let list = |keep: &dyn Fn(Option<bool>) -> bool| {
                given
                    .iter()
                    .filter(|(_, g)| keep(*g))
                    .map(|(n, _)| format!("'{n}'"))
                    .collect::<Vec<_>>()
                    .join(" and ")
            };
            let detail = if given.iter().all(|(_, g)| g.is_some()) {
                format!(
                    "{} passed as arrays and {} as None",
                    list(&|g| g == Some(true)),
                    list(&|g| g == Some(false))
                )
            } else {
                format!(
                    "{} passed without {}",
                    list(&|g| g.is_some()),
                    list(&|g| g.is_none())
                )
            };
            return Err(err(format!(
                "clone_with_changes(): 'patch_height_codes_y_x', 'patch_visibility_y_x_bits' and \
                 'patch_surface_status' are passed together, each an array or each None; \
                 {detail}"
            )));
        }
    }
    if inner.point_set.patch_surface.is_none() {
        recon.point_set.patch_surface = None;
        return Ok(());
    }
    let observation_rows: Vec<Option<usize>> = if !replacing_tracks {
        (0..recon.point_set.tracks.len())
            .map(|k| (k < inner.point_set.tracks.len()).then_some(k))
            .collect()
    } else {
        // Each key's rows, last first, so a pop hands them out in track order.
        let mut by_key: HashMap<(u32, &str), Vec<usize>> = HashMap::new();
        for (j, t) in inner.point_set.tracks.iter().enumerate().rev() {
            let name = inner.image_set.images[t.image_index as usize].name.as_str();
            by_key.entry((t.point_index, name)).or_default().push(j);
        }
        recon
            .point_set
            .tracks
            .iter()
            .map(|t| {
                let source = point_rows.get(t.point_index as usize).copied().flatten()?;
                let name = recon.image_set.images[t.image_index as usize].name.as_str();
                by_key.get_mut(&(source as u32, name)).and_then(Vec::pop)
            })
            .collect()
    };
    // The pass stops only for a cancelled progress, and `Progress::none()` is
    // never cancelled.
    let _ = recon.point_set.carry_patch_surface(
        &inner.point_set,
        &point_rows,
        &observation_rows,
        PatchFrameEdit::Compared,
        &sfmtool_core::progress::Progress::none(),
    );
    Ok(())
}

/// Settle the observation readings once the tracks and the references are.
///
/// A passed value replaces them (`None` drops them); its row count is checked
/// with the other per-observation columns, and a value taken at another
/// resolution than the stored bitmaps' is refused. Otherwise the rows travel with
/// their observations. Where the tracks are replaced and the point count is
/// unchanged, each new observation takes the row of the observation of
/// `inner` with the same point index and the same image name, and an
/// observation `inner` does not have is not measured; where the point count
/// changed, no observation can be matched, and the columns are dropped. Where
/// the tracks are kept, every row is kept. Then, in either case, the columns
/// are dropped where the value now stores bitmaps at another resolution than
/// the readings were taken at, and a point whose reference observation is
/// another observation than before has its scores cleared, since they were
/// read against the bitmap of another reference.
fn settle_observation_readings(
    inner: &SfmrReconstruction,
    recon: &mut SfmrReconstruction,
    old_point_count: usize,
    replacing_tracks: bool,
    passed: Option<Option<sfmtool_core::reconstruction::ObservationReadings>>,
) -> PyResult<()> {
    use sfmtool_core::reconstruction::{ObservationReading, ObservationReadings};
    let bitmap_resolution = |recon: &SfmrReconstruction| {
        recon
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .filter(|_| !recon.point_set.patch_bitmaps_for_display)
            .map(|b| b.shape()[1] as u32)
    };
    if let Some(passed) = passed {
        // Passed readings describe renders at their resolution, so they must
        // be the stored bitmaps' resolution where there are bitmaps.
        if let (Some(readings), Some(r)) = (passed.as_ref(), bitmap_resolution(recon)) {
            if readings.options.resolution != r {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "clone_with_changes(): observation_readings were taken at resolution {} \
                     but the patch bitmaps are {r}x{r}; read them again at {r}, or pass \
                     observation_readings=None",
                    readings.options.resolution
                )));
            }
        }
        recon.point_set.observation_readings = passed;
        return Ok(());
    }
    let Some(old) = inner.point_set.observation_readings.as_ref() else {
        return Ok(());
    };
    if replacing_tracks {
        if recon.point_set.points.len() != old_point_count {
            recon.point_set.observation_readings = None;
            return Ok(());
        }
        let name = |r: &SfmrReconstruction, image: u32| -> String {
            r.image_set.images[image as usize].name.clone()
        };
        let by_key: HashMap<(u32, String), ObservationReading> = inner
            .point_set
            .tracks
            .iter()
            .zip(&old.rows)
            .map(|(t, &row)| ((t.point_index, name(inner, t.image_index)), row))
            .collect();
        let rows = recon
            .point_set
            .tracks
            .iter()
            .map(|t| {
                by_key
                    .get(&(t.point_index, name(recon, t.image_index)))
                    .copied()
                    .unwrap_or(ObservationReading::NOT_MEASURED)
            })
            .collect();
        recon.point_set.observation_readings = Some(ObservationReadings {
            rows,
            options: old.options,
        });
    }
    // Every row describes a render at the readings' resolution; bitmaps now
    // stored at another one say the renders the file names are at that R, so
    // no row describes them, and the columns are dropped.
    if bitmap_resolution(recon).is_some_and(|r| r != old.options.resolution) {
        recon.point_set.observation_readings = None;
        return Ok(());
    }
    // A point whose reference observation is another observation than before
    // (by image name, so it holds when the tracks were replaced too) has its
    // scores cleared: they were read against the bitmap of the old reference.
    // With the tracks and the references both as they were, no reference
    // moved, so nothing is compared (and a renamed image clears nothing).
    let references_moved = replacing_tracks
        || inner.point_set.reference_observations != recon.point_set.reference_observations;
    if references_moved && recon.point_set.points.len() == old_point_count {
        let reference_image = |r: &SfmrReconstruction, p: usize| -> Option<String> {
            r.point_set.reference_observation_row(p).map(|row| {
                r.image_set.images[r.point_set.tracks[row].image_index as usize]
                    .name
                    .clone()
            })
        };
        for p in 0..old_point_count {
            if reference_image(inner, p) != reference_image(recon, p) {
                recon.point_set.clear_observation_scores(p);
            }
        }
    }
    Ok(())
}

/// Replace the tracks from the three track arrays, which must all be passed,
/// and recompute `observation_counts` from them.
fn rebuild_tracks(recon: &mut SfmrReconstruction, kw: &Bound<'_, PyDict>) -> PyResult<()> {
    let img_idx = kw.get_item("track_image_indexes")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): track_image_indexes, track_feature_indexes, and \
             track_point_indexes must all be provided together",
        )
    })?;
    let img_idx: PyReadonlyArray1<u32> = extract_array1!(img_idx, "track_image_indexes", u32)?;

    let feat_idx = kw.get_item("track_feature_indexes")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): track_image_indexes, track_feature_indexes, and \
             track_point_indexes must all be provided together",
        )
    })?;
    let feat_idx: PyReadonlyArray1<u32> = extract_array1!(feat_idx, "track_feature_indexes", u32)?;

    let pt_idx = kw.get_item("track_point_indexes")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): track_image_indexes, track_feature_indexes, and \
             track_point_indexes must all be provided together",
        )
    })?;
    let pt_idx: PyReadonlyArray1<u32> = extract_array1!(pt_idx, "track_point_indexes", u32)?;

    let img_s = to_contiguous!(img_idx);
    let feat_s = to_contiguous!(feat_idx);
    let pt_s = to_contiguous!(pt_idx);

    if img_s.len() != feat_s.len() || img_s.len() != pt_s.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "clone_with_changes(): track arrays must all have the same length, \
             got track_image_indexes={}, track_feature_indexes={}, track_point_indexes={}",
            img_s.len(),
            feat_s.len(),
            pt_s.len()
        )));
    }

    recon.point_set.tracks = (0..img_s.len())
        .map(|i| sfmtool_core::TrackObservation {
            image_index: img_s[i],
            point_index: pt_s[i],
        })
        .collect();
    // Per-observation feature indices live in the observation source for
    // sift_files reconstructions; keep them in step with the new tracks.
    // (embedded_patches has no feature indices — its per-observation data
    // is keypoints_xy, updated via the 'keypoints_xy' kwarg, which is also
    // how a sift_files recon keeps its keypoints_xy column in step.)
    if let sfmtool_core::ObservationSource::SiftFiles {
        feature_indexes, ..
    } = &mut recon.point_set.observations
    {
        *feature_indexes = feat_s.to_vec();
    }

    // Derive observation_counts from the new tracks (which are grouped by
    // point) so the per-point counts/offsets don't go stale relative to the
    // replaced tracks. This overrides any 'observation_counts' kwarg, since
    // the tracks are authoritative.
    let point_count = recon.point_set.points.len();
    let mut new_counts = vec![0u32; point_count];
    for t in &recon.point_set.tracks {
        let p = t.point_index as usize;
        if p >= point_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): 'track_point_indexes' contains point index {p} \
                 out of range (point count {point_count})"
            )));
        }
        new_counts[p] += 1;
    }
    recon.point_set.observation_counts = new_counts;
    Ok(())
}

/// Rebuild the inline keypoint column of a `sift_files` `recon` whose tracks
/// replaced those of `source`.
///
/// An observation is its image and feature, so each new row whose image name
/// and feature index `source` also observes takes `source`'s pixel for it,
/// which keeps a coordinate a producer refined past the detection. Rows
/// `source` did not have are read from the `.sift` files
/// ([`SfmrReconstruction::fill_keypoints_from_sift`]). When those files cannot
/// supply them the result carries no column, and
/// [`SfmrReconstruction::save`] refuses to write it.
fn carry_sift_keypoints(source: &SfmrReconstruction, recon: &mut SfmrReconstruction) {
    use sfmtool_core::ObservationSource;

    let ObservationSource::SiftFiles {
        feature_indexes, ..
    } = &recon.point_set.observations
    else {
        return;
    };
    recon.point_set.keypoints_xy = None;

    let mut known = std::collections::HashMap::new();
    if let (Some(old_xy), Some(old_features)) = (source.keypoints_xy(), source.feature_indexes()) {
        for (row, (obs, &feature)) in source.point_set.tracks.iter().zip(old_features).enumerate() {
            let name = source.image_set.images[obs.image_index as usize]
                .name
                .as_str();
            known.insert((name, feature), [old_xy[[row, 0]], old_xy[[row, 1]]]);
        }
    }
    let carried: Vec<Option<[f32; 2]>> = recon
        .point_set
        .tracks
        .iter()
        .zip(feature_indexes.iter())
        .map(|(obs, &feature)| {
            let name = recon.image_set.images[obs.image_index as usize]
                .name
                .as_str();
            known.get(&(name, feature)).copied()
        })
        .collect();

    if carried.iter().any(Option::is_none)
        && recon.fill_keypoints_from_sift(&Progress::none()) != SiftKeypointFill::Filled
    {
        return;
    }
    let mut column = recon
        .keypoints_xy()
        .cloned()
        .unwrap_or_else(|| ndarray::Array2::<f32>::zeros((carried.len(), 2)));
    for (row, xy) in carried.iter().enumerate() {
        if let Some([x, y]) = xy {
            column[[row, 0]] = *x;
            column[[row, 1]] = *y;
        }
    }
    recon.point_set.keypoints_xy = Some(column);
}

/// Settle the per-point constraint triple once the point count is final.
///
/// The three columns are one statement, so they are replaced together or
/// dropped together; passing one of them alone is refused rather than merged
/// into whatever the source carried, which would leave a constraint describing a
/// distance the caller never wrote.
///
/// A call that changes the point count without supplying new constraints drops
/// whatever the source carried: those rows described points this reconstruction
/// no longer has, and there is no mapping from the old point set to the new one
/// for the columns to follow. Dropping them is every point free, which is what a
/// freshly rebuilt point set is.
fn apply_point_constraints(
    recon: &mut SfmrReconstruction,
    old_point_count: usize,
    point_constraints: Option<Option<Vec<u8>>>,
    constraint_distances: Option<Option<Vec<f64>>>,
    constraint_reference_images: Option<Option<Vec<u32>>>,
) -> PyResult<()> {
    let given = [
        point_constraints.is_some(),
        constraint_distances.is_some(),
        constraint_reference_images.is_some(),
    ];
    if given.iter().all(|&g| !g) {
        if recon.point_set.points.len() != old_point_count {
            recon.point_set.point_constraints = None;
        }
        return Ok(());
    }
    if !given.iter().all(|&g| g) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "clone_with_changes(): 'point_constraints', 'constraint_distances' and \
             'constraint_reference_images' are one statement and must be passed together",
        ));
    }
    let (point_constraints, constraint_distances, constraint_reference_images) = (
        point_constraints.unwrap(),
        constraint_distances.unwrap(),
        constraint_reference_images.unwrap(),
    );
    let (Some(point_constraints), Some(constraint_distances), Some(constraint_reference_images)) = (
        point_constraints,
        constraint_distances,
        constraint_reference_images,
    ) else {
        recon.point_set.point_constraints = None;
        return Ok(());
    };
    let n_pt = recon.point_set.points.len();
    for (name, len) in [
        ("point_constraints", point_constraints.len()),
        ("constraint_distances", constraint_distances.len()),
        (
            "constraint_reference_images",
            constraint_reference_images.len(),
        ),
    ] {
        if len != n_pt {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): '{name}' length ({len}) must match point count ({n_pt})"
            )));
        }
    }
    recon.point_set.point_constraints = Some(sfmtool_core::PointConstraintColumns {
        point_constraints,
        constraint_distances,
        constraint_reference_images,
    });
    Ok(())
}

/// Recombine the (optionally updated) observation-source columns into the
/// `ObservationSource` enum, and set the keypoint column beside it, falling
/// back to the reconstruction's current values for any column not supplied.
/// The target mode is `feature_source` if given, else the current one.
fn rebuild_observation_source(
    recon: &mut SfmrReconstruction,
    new_feature_source: Option<String>,
    new_feature_tool_hashes: Option<Vec<[u8; 16]>>,
    new_sift_content_hashes: Option<Vec<[u8; 16]>>,
    new_image_file_hashes: Option<Vec<[u8; 16]>>,
    new_keypoints_xy: Option<ndarray::Array2<f32>>,
) -> PyResult<()> {
    use sfmtool_core::ObservationSource;

    // Nothing to do when no observation-source kwarg was passed.
    if new_feature_source.is_none()
        && new_feature_tool_hashes.is_none()
        && new_sift_content_hashes.is_none()
        && new_image_file_hashes.is_none()
        && new_keypoints_xy.is_none()
    {
        return Ok(());
    }

    let n_img = recon.image_set.images.len();
    let require_img_len = |name: &str, len: usize| -> PyResult<()> {
        if len != n_img {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): '{name}' length ({len}) must match image count ({n_img})"
            )));
        }
        Ok(())
    };

    let target = new_feature_source.unwrap_or_else(|| recon.feature_source().to_string());

    let (observations, keypoints_xy) = match target.as_str() {
        "sift_files" => {
            let feature_indexes = recon.feature_indexes().map(|f| f.to_vec()).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "clone_with_changes(): converting to sift_files is not supported \
                     (feature indices cannot be supplied)",
                )
            })?;
            let feature_tool_hashes = new_feature_tool_hashes
                .or_else(|| recon.feature_tool_hashes().map(|h| h.to_vec()))
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "clone_with_changes(): sift_files requires feature_tool_hashes",
                    )
                })?;
            require_img_len("feature_tool_hashes", feature_tool_hashes.len())?;
            let sift_content_hashes = new_sift_content_hashes
                .or_else(|| recon.sift_content_hashes().map(|h| h.to_vec()))
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "clone_with_changes(): sift_files requires sift_content_hashes",
                    )
                })?;
            require_img_len("sift_content_hashes", sift_content_hashes.len())?;
            // A supplied inline keypoint column replaces the source's, and
            // otherwise whatever the source carried rides along. Its row count is checked by the caller's final
            // `validate_observation_columns`.
            let keypoints_xy = new_keypoints_xy.or_else(|| recon.keypoints_xy().cloned());
            (
                ObservationSource::SiftFiles {
                    feature_indexes,
                    feature_tool_hashes,
                    sift_content_hashes,
                },
                keypoints_xy,
            )
        }
        "embedded_patches" => {
            let keypoints_xy = new_keypoints_xy
                .or_else(|| recon.keypoints_xy().cloned())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "clone_with_changes(): embedded_patches requires keypoints_xy",
                    )
                })?;
            let image_file_hashes = new_image_file_hashes
                .or_else(|| recon.image_file_hashes().map(|h| h.to_vec()))
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "clone_with_changes(): embedded_patches requires image_file_hashes",
                    )
                })?;
            require_img_len("image_file_hashes", image_file_hashes.len())?;
            (
                ObservationSource::EmbeddedPatches { image_file_hashes },
                Some(keypoints_xy),
            )
        }
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "clone_with_changes(): unknown feature_source {other:?}"
            )));
        }
    };

    recon.metadata.feature_source = target;
    recon.point_set.observations = observations;
    recon.point_set.keypoints_xy = keypoints_xy;
    Ok(())
}
