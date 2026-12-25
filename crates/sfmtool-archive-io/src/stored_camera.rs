// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two camera models whose stored form changed, which the `.sfmr` and
//! `.camrig` formats share: `SIMPLE_FISHEYE`, named `EQUIDISTANT_FISHEYE` in
//! the versions of both formats that sfmtool 0.4.1 and older releases wrote,
//! and `EQUIRECTANGULAR`, which had four parameters in those versions and has
//! none now. The formats differ only in the version at which the two changed,
//! which each holds. [`validate_stored_cameras`] checks a file's cameras in
//! their current form.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use crate::camera_model::{check_camera_parameters, EQUIRECTANGULAR};

/// The stored name of the distortion-free equidistant fisheye camera model,
/// `θ = r / f`.
const SIMPLE_FISHEYE: &str = "SIMPLE_FISHEYE";

/// The name [`SIMPLE_FISHEYE`] has in a file of an older format version.
const SIMPLE_FISHEYE_FORMER_NAME: &str = "EQUIDISTANT_FISHEYE";

/// The parameters [`EQUIRECTANGULAR`] has in a file of an older format
/// version: the pixel scales `fx`, `fy` in pixels per radian of longitude and
/// latitude, and the pixel `cx`, `cy` of longitude and latitude zero.
const EQUIRECTANGULAR_FORMER_PARAMETERS: [&str; 4] = [
    "focal_length_x",
    "focal_length_y",
    "principal_point_x",
    "principal_point_y",
];

/// How far, in pixels, an older file's panorama may put any pixel of its image
/// from where the full panorama of the same size puts it, and still be read as
/// that full panorama. It is far above the rounding of the four values, however
/// they were computed or printed, and far below any real difference in what the
/// image covers.
const FULL_PANORAMA_TOLERANCE_PX: f64 = 0.01;

/// Convert a camera read from a file of an older format version to its current
/// form, in place.
///
/// `EQUIDISTANT_FISHEYE` becomes `SIMPLE_FISHEYE`, with its parameters as they
/// are. An `EQUIRECTANGULAR` camera whose four parameters describe the full
/// panorama of its image size loses them. Every other camera stays as it is.
///
/// # Errors
///
/// A message naming `camera`, the camera's index in the file, when an
/// `EQUIRECTANGULAR` camera lacks one of the four parameters, or they describe
/// anything but the full panorama: the current form cannot hold it.
pub fn convert_former_camera(
    camera: usize,
    model: &mut String,
    width: u32,
    height: u32,
    parameters: &mut BTreeMap<String, f64>,
) -> Result<(), String> {
    if model == SIMPLE_FISHEYE_FORMER_NAME {
        *model = SIMPLE_FISHEYE.to_string();
    }
    if model != EQUIRECTANGULAR {
        return Ok(());
    }
    let mut stored = [0.0; 4];
    for (value, name) in stored.iter_mut().zip(EQUIRECTANGULAR_FORMER_PARAMETERS) {
        *value = *parameters
            .get(name)
            .ok_or_else(|| format!("camera {camera} is EQUIRECTANGULAR and has no {name}"))?;
    }
    let [fx, fy, cx, cy] = stored;
    let (w, h) = (f64::from(width), f64::from(height));
    // The farthest either axis moves a pixel is at the edge of the sphere, at
    // ±π of longitude and ±π/2 of latitude. Written so that NaN is not full.
    let off_x = (fx - w / TAU).abs() * PI + (cx - w / 2.0).abs();
    let off_y = (fy - h / PI).abs() * PI / 2.0 + (cy - h / 2.0).abs();
    if !(off_x <= FULL_PANORAMA_TOLERANCE_PX && off_y <= FULL_PANORAMA_TOLERANCE_PX) {
        return Err(format!(
            "camera {camera} is a partial EQUIRECTANGULAR panorama (focal lengths {fx}, {fy} and \
             principal point {cx}, {cy} on a {width}x{height} image), and partial panoramas are \
             no longer supported: an EQUIRECTANGULAR camera is always the full 360° × 180° \
             panorama of its image, which for this size has focal lengths {}, {} and principal \
             point {}, {}",
            w / TAU,
            h / PI,
            w / 2.0,
            h / 2.0,
        ));
    }
    parameters.clear();
    Ok(())
}

/// Check that every one of `cameras`, the model name, image width and height and
/// parameters of each of a file's cameras in order, is one the current format
/// versions store. The error names the camera by its index.
///
/// A camera in a form only an older version uses, the name
/// `EQUIDISTANT_FISHEYE` or any parameter of an `EQUIRECTANGULAR` camera, is
/// refused with the current form, and any other by the rule of
/// [`check_camera_parameters`].
pub fn validate_stored_cameras<'a>(
    cameras: impl IntoIterator<Item = (&'a str, u32, u32, &'a BTreeMap<String, f64>)>,
) -> Result<(), String> {
    for (camera, (model, width, height, parameters)) in cameras.into_iter().enumerate() {
        if model == SIMPLE_FISHEYE_FORMER_NAME {
            return Err(format!(
                "camera {camera} has the model {SIMPLE_FISHEYE_FORMER_NAME}, a name only older \
                 format versions use; this version names the same model {SIMPLE_FISHEYE}"
            ));
        }
        if model == EQUIRECTANGULAR {
            if let Some(name) = parameters.keys().next() {
                return Err(format!(
                    "camera {camera} is EQUIRECTANGULAR and has the parameter {name}; the model \
                     has no parameters in this format version, since it is always the full 360° \
                     × 180° panorama of its image size"
                ));
            }
        }
        check_camera_parameters(model, width, height, parameters)
            .map_err(|e| format!("camera {camera}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
