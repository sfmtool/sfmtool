// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The camera models and the rule a camera's parameters obey, which the
//! `.sfmr` and `.camrig` formats and the camera type of `sfmtool-core` share.
//!
//! [`with_camera_models!`](crate::with_camera_models) holds the one table of
//! models. `sfmtool-core` expands it against its `CameraModel` enum, so the
//! compiler checks the names here against that enum's fields, and this module
//! expands it into the tables [`check_camera_parameters`] reads. See
//! `specs/core/camera/camera-model-registry.md`.

use std::collections::BTreeMap;
use std::fmt;

/// Expand `$callback! { fixed_arity { … } custom { … } }` with the table of
/// every camera model.
///
/// - `fixed_arity`: `Variant => "MODEL_NAME" { field, … }`, a model whose
///   parameters are a fixed list, in declaration order. `Variant` and `field`
///   are the identifiers of `sfmtool-core`'s `CameraModel` enum, and a
///   parameter's stored name is its field's identifier.
/// - `custom`: `Variant => "MODEL_NAME" as CONST_NAME, "domain_end_name"`, a
///   model with a radial B-spline, whose parameters are `focal_length`,
///   `principal_point_x`, `principal_point_y`, the end of the spline's domain
///   under the given name, `bspline_coeff_count` and that many `bspline_c{i}`.
#[macro_export]
macro_rules! with_camera_models {
    ($callback:ident) => {
        $callback! {
            fixed_arity {
                Pinhole => "PINHOLE" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                },
                SimplePinhole => "SIMPLE_PINHOLE" {
                    focal_length, principal_point_x, principal_point_y,
                },
                SimpleRadial => "SIMPLE_RADIAL" {
                    focal_length, principal_point_x, principal_point_y, radial_distortion_k1,
                },
                Radial => "RADIAL" {
                    focal_length, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                },
                OpenCV => "OPENCV" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                    tangential_distortion_p1, tangential_distortion_p2,
                },
                OpenCVFisheye => "OPENCV_FISHEYE" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                    radial_distortion_k3, radial_distortion_k4,
                },
                SimpleRadialFisheye => "SIMPLE_RADIAL_FISHEYE" {
                    focal_length, principal_point_x, principal_point_y, radial_distortion_k1,
                },
                RadialFisheye => "RADIAL_FISHEYE" {
                    focal_length, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                },
                ThinPrismFisheye => "THIN_PRISM_FISHEYE" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                    tangential_distortion_p1, tangential_distortion_p2,
                    radial_distortion_k3, radial_distortion_k4,
                    thin_prism_sx1, thin_prism_sy1,
                },
                RadTanThinPrismFisheye => "RAD_TAN_THIN_PRISM_FISHEYE" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                    radial_distortion_k0, radial_distortion_k1, radial_distortion_k2,
                    radial_distortion_k3, radial_distortion_k4, radial_distortion_k5,
                    tangential_distortion_p0, tangential_distortion_p1,
                    thin_prism_s0, thin_prism_s1, thin_prism_s2, thin_prism_s3,
                },
                FullOpenCV => "FULL_OPENCV" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                    radial_distortion_k1, radial_distortion_k2,
                    tangential_distortion_p1, tangential_distortion_p2,
                    radial_distortion_k3, radial_distortion_k4,
                    radial_distortion_k5, radial_distortion_k6,
                },
                Equirectangular => "EQUIRECTANGULAR" {},
                SimpleFisheye => "SIMPLE_FISHEYE" {
                    focal_length, principal_point_x, principal_point_y,
                },
                Fisheye => "FISHEYE" {
                    focal_length_x, focal_length_y, principal_point_x, principal_point_y,
                },
            }
            custom {
                SfmtoolFisheye => "SFMTOOL_FISHEYE" as SFMTOOL_FISHEYE, "bspline_theta_max",
                SfmtoolPinhole => "SFMTOOL_PINHOLE" as SFMTOOL_PINHOLE, "bspline_rho_max",
            }
        }
    };
}

/// Turn the table into the two lists the check reads.
macro_rules! model_lists {
    (
        fixed_arity {
            $( $fx_variant:ident => $fx_name:literal { $( $field:ident ),* $(,)? } ),+ $(,)?
        }
        custom {
            $( $cu_variant:ident => $cu_name:literal as $cu_const:ident, $cu_end:literal ),+ $(,)?
        }
    ) => {
        /// Every camera model whose parameters are a fixed list, as its
        /// model-name string and its parameter names in declaration order, in
        /// the order the table declares the models.
        ///
        /// The two spline models are not in it: their parameter names depend on
        /// a camera's coefficient count.
        pub const FIXED_ARITY_CAMERA_MODELS: &[(&str, &[&str])] = &[
            $( ($fx_name, &[$( stringify!($field) ),*]), )+
        ];

        /// Each spline model's name and the name of its domain end.
        const SPLINE_CAMERA_MODELS: &[(&str, &str)] = &[ $( ($cu_name, $cu_end), )+ ];
    };
}

with_camera_models!(model_lists);

/// The name of the model that has no parameters: a full 360° × 180° panorama
/// of its image size.
pub(crate) const EQUIRECTANGULAR: &str = "EQUIRECTANGULAR";

/// The least coefficient count a camera's radial B-spline has, other than none:
/// `N` coefficients span a clamped cubic basis of `N + 2` functions, and a cubic
/// basis needs at least 4.
pub const MIN_BSPLINE_COEFFS: usize = 2;

/// Why a camera's parameters are refused ([`check_camera_parameters`]).
#[derive(Debug, Clone, PartialEq)]
pub enum CameraParameterError {
    /// No camera model has this name.
    UnknownModel(String),
    /// A parameter the model has is not given.
    MissingParameter { model: String, parameter: String },
    /// A parameter is given that the model does not have.
    UnknownParameter { model: String, parameter: String },
    /// A parameter holds a value the model cannot use.
    InvalidParameter {
        model: String,
        parameter: String,
        value: f64,
        /// What the value is not, to follow "is not".
        requirement: &'static str,
    },
    /// An `EQUIRECTANGULAR` camera is given a parameter, and it has none.
    PanoramaParameter { parameter: String },
    /// An `EQUIRECTANGULAR` camera has a zero width or height, from which its
    /// projection is defined.
    PanoramaSize { width: u32, height: u32 },
}

impl fmt::Display for CameraParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModel(name) => write!(f, "unknown camera model: {name}"),
            Self::MissingParameter { model, parameter } => write!(
                f,
                "missing parameter '{parameter}' for camera model '{model}'"
            ),
            Self::UnknownParameter { model, parameter } => write!(
                f,
                "unknown parameter '{parameter}' for camera model '{model}'"
            ),
            Self::InvalidParameter {
                model,
                parameter,
                value,
                requirement,
            } => write!(
                f,
                "invalid parameter '{parameter}' for camera model '{model}': {value} is not \
                 {requirement}"
            ),
            Self::PanoramaParameter { parameter } => write!(
                f,
                "camera model 'EQUIRECTANGULAR' takes no parameters, but '{parameter}' was \
                 given: it is always a full 360° × 180° panorama, set by the image width and \
                 height, so give it an empty parameter map. A panorama of part of the sphere is \
                 not supported"
            ),
            Self::PanoramaSize { width, height } => write!(
                f,
                "camera model 'EQUIRECTANGULAR' needs a positive image width and height, not \
                 {width}x{height}"
            ),
        }
    }
}

impl std::error::Error for CameraParameterError {}

/// Check that `parameters` holds exactly the parameters of `model`, each with a
/// value the model can use.
///
/// Every value is finite, and a focal length is positive. A spline model's
/// `bspline_coeff_count` is 0 or a whole number of at least
/// [`MIN_BSPLINE_COEFFS`], its coefficients are `bspline_c0` to
/// `bspline_c{count − 1}`, and the end of its spline's domain is positive. The
/// principal point may lie anywhere, outside the image included.
///
/// An `EQUIRECTANGULAR` camera has no parameters, and its `width` and `height`
/// are positive. The image size of any other camera is not checked.
pub fn check_camera_parameters(
    model: &str,
    width: u32,
    height: u32,
    parameters: &BTreeMap<String, f64>,
) -> Result<(), CameraParameterError> {
    let missing = |name: &str| CameraParameterError::MissingParameter {
        model: model.to_string(),
        parameter: name.to_string(),
    };
    let invalid = |name: &str, value: f64, requirement| CameraParameterError::InvalidParameter {
        model: model.to_string(),
        parameter: name.to_string(),
        value,
        requirement,
    };
    let require = |name: &str| parameters.get(name).copied().ok_or_else(|| missing(name));

    let fixed = FIXED_ARITY_CAMERA_MODELS.iter().find(|(m, _)| *m == model);
    let spline = SPLINE_CAMERA_MODELS.iter().find(|(m, _)| *m == model);
    // The names the model has whatever its values are, and how many spline
    // coefficients come after them.
    let (names, coefficients): (Vec<&str>, usize) = match (fixed, spline) {
        (Some((_, names)), _) => (names.to_vec(), 0),
        (None, Some((_, domain_end))) => {
            let count = require("bspline_coeff_count")?;
            let whole = count.is_finite() && count.fract() == 0.0;
            if !(whole && (count == 0.0 || count >= MIN_BSPLINE_COEFFS as f64)) {
                return Err(invalid(
                    "bspline_coeff_count",
                    count,
                    "0 or a whole number of at least 2",
                ));
            }
            let names = vec![
                "focal_length",
                "principal_point_x",
                "principal_point_y",
                domain_end,
                "bspline_coeff_count",
            ];
            (names, count as usize)
        }
        (None, None) => return Err(CameraParameterError::UnknownModel(model.to_string())),
    };

    for name in &names {
        require(name)?;
    }
    // The count is whatever the caller gave, but the first coefficient the map
    // lacks ends the loop, so it runs no longer than the map.
    for i in 0..coefficients {
        require(&format!("bspline_c{i}"))?;
    }

    // An index is a coefficient only in the spelling the loop above reads:
    // `bspline_c01` or `bspline_c+1` is another key.
    let is_coefficient = |key: &str| {
        key.strip_prefix("bspline_c")
            .and_then(|i| i.parse::<usize>().ok().filter(|j| j.to_string() == i))
            .is_some_and(|i| i < coefficients)
    };
    for (key, &value) in parameters {
        if !names.contains(&key.as_str()) && !is_coefficient(key) {
            return Err(if model == EQUIRECTANGULAR {
                CameraParameterError::PanoramaParameter {
                    parameter: key.clone(),
                }
            } else {
                CameraParameterError::UnknownParameter {
                    model: model.to_string(),
                    parameter: key.clone(),
                }
            });
        }
        let positive = key.starts_with("focal_length")
            || spline.is_some_and(|(_, domain_end)| key == domain_end);
        if positive && !(value > 0.0 && value.is_finite()) {
            return Err(invalid(key, value, "positive and finite"));
        }
        if !value.is_finite() {
            return Err(invalid(key, value, "finite"));
        }
    }
    if model == EQUIRECTANGULAR && (width == 0 || height == 0) {
        return Err(CameraParameterError::PanoramaSize { width, height });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
