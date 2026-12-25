// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Every model with parameters it accepts, a spline model with two
/// coefficients.
fn cameras() -> Vec<(&'static str, BTreeMap<String, f64>)> {
    let filled = |names: &[&str]| -> BTreeMap<String, f64> {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.to_string(), 1.5 + i as f64))
            .collect()
    };
    let mut cameras: Vec<_> = FIXED_ARITY_CAMERA_MODELS
        .iter()
        .map(|(model, names)| (*model, filled(names)))
        .collect();
    for (model, domain_end) in SPLINE_CAMERA_MODELS {
        let mut parameters = filled(&[
            "focal_length",
            "principal_point_x",
            "principal_point_y",
            domain_end,
            "bspline_c0",
            "bspline_c1",
        ]);
        parameters.insert("bspline_coeff_count".to_string(), 2.0);
        cameras.push((*model, parameters));
    }
    cameras
}

fn check(model: &str, parameters: &BTreeMap<String, f64>) -> Result<(), CameraParameterError> {
    check_camera_parameters(model, 640, 480, parameters)
}

fn with(parameters: &BTreeMap<String, f64>, name: &str, value: f64) -> BTreeMap<String, f64> {
    let mut parameters = parameters.clone();
    parameters.insert(name.to_string(), value);
    parameters
}

/// Every model needs each of its parameters and takes no other.
#[test]
fn a_camera_holds_exactly_the_parameters_of_its_model() {
    let cameras = cameras();
    assert_eq!(cameras.len(), 16);
    for (model, parameters) in &cameras {
        assert_eq!(check(model, parameters), Ok(()), "{model}");
        for name in parameters.keys() {
            let mut fewer = parameters.clone();
            fewer.remove(name);
            assert_eq!(
                check(model, &fewer),
                Err(CameraParameterError::MissingParameter {
                    model: model.to_string(),
                    parameter: name.clone()
                })
            );
        }
        let error = check(model, &with(parameters, "skew", 0.0)).unwrap_err();
        assert_eq!(
            matches!(error, CameraParameterError::PanoramaParameter { .. }),
            parameters.is_empty(),
            "{model}: {error}"
        );
        assert!(error.to_string().contains("'skew'"), "{error}");
    }
    assert_eq!(
        check("PINHOLE_2", &BTreeMap::new()),
        Err(CameraParameterError::UnknownModel("PINHOLE_2".to_string()))
    );
}

/// No parameter may be NaN or infinite, and a focal length or the end of a
/// spline's domain may not be zero or negative either. Everything else may be,
/// a principal point outside the image included.
#[test]
fn a_parameter_value_is_finite_and_a_focal_length_positive() {
    for (model, parameters) in cameras() {
        for name in parameters.keys().filter(|n| *n != "bspline_coeff_count") {
            let positive = name.starts_with("focal_length") || name.ends_with("_max");
            for (value, accepted) in [
                (f64::NAN, false),
                (f64::INFINITY, false),
                (f64::NEG_INFINITY, false),
                (0.0, !positive),
                (-5000.0, !positive),
                (5000.0, true),
            ] {
                let result = check(model, &with(&parameters, name, value));
                assert_eq!(result.is_ok(), accepted, "{model} {name} = {value}");
                if let Err(error) = result {
                    let requirement = if positive {
                        "positive and finite"
                    } else {
                        "finite"
                    };
                    assert_eq!(
                        error.to_string(),
                        format!(
                            "invalid parameter '{name}' for camera model '{model}': {value} is \
                             not {requirement}"
                        )
                    );
                }
            }
        }
    }
}

/// The declared count says which coefficients a spline has. A count too large
/// for any map ends at the first coefficient the map lacks.
#[test]
fn the_coefficient_count_is_checked_against_the_coefficients() {
    for (model, parameters) in cameras().into_iter().rev().take(2) {
        for bad in [1.0, 2.5, -2.0, f64::NAN, f64::INFINITY] {
            let error = check(model, &with(&parameters, "bspline_coeff_count", bad)).unwrap_err();
            assert!(
                error
                    .to_string()
                    .ends_with("0 or a whole number of at least 2"),
                "{error}"
            );
        }
        for (count, named) in [
            (0.0, "unknown parameter 'bspline_c0'"),
            (3.0, "missing parameter 'bspline_c2'"),
            (1e300, "missing parameter 'bspline_c2'"),
        ] {
            let error = check(model, &with(&parameters, "bspline_coeff_count", count)).unwrap_err();
            assert!(error.to_string().starts_with(named), "{count}: {error}");
        }
        for key in ["bspline_c2", "bspline_c01", "bspline_c+1", "bspline_c"] {
            let error = check(model, &with(&parameters, key, 0.0)).unwrap_err();
            assert_eq!(
                error,
                CameraParameterError::UnknownParameter {
                    model: model.to_string(),
                    parameter: key.to_string()
                }
            );
        }
        let mut none = with(&parameters, "bspline_coeff_count", 0.0);
        none.retain(|key, _| key != "bspline_c0" && key != "bspline_c1");
        assert_eq!(check(model, &none), Ok(()));
    }
}

/// The image size is what an `EQUIRECTANGULAR` camera is made of, and is not
/// checked for any other model.
#[test]
fn a_panorama_needs_a_positive_size() {
    for (model, parameters) in cameras() {
        for (width, height) in [(0, 480), (640, 0)] {
            let expected = if model == EQUIRECTANGULAR {
                Err(CameraParameterError::PanoramaSize { width, height })
            } else {
                Ok(())
            };
            assert_eq!(
                check_camera_parameters(model, width, height, &parameters),
                expected
            );
        }
    }
}
