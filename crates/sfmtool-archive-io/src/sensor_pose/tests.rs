// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use ndarray::{arr2, Array2};

use super::*;

fn label(i: usize) -> String {
    format!("sensor {i}")
}

fn second_rotation(q: [f64; 4]) -> Array2<f64> {
    arr2(&[[1.0, 0.0, 0.0, 0.0], q])
}

#[test]
fn a_unit_quaternion_passes_to_the_tolerance_on_either_side() {
    let rotation = |w: f64| second_rotation([w, 0.0, 0.0, 0.0]);
    for w in [1.0, -1.0, 1.0 + 0.9e-6, 1.0 - 0.9e-6] {
        validate_sensor_quaternions(rotation(w).view(), label).unwrap();
    }
    // A quaternion normalized in single precision is unit.
    let single = [0.1_f32, 0.2, 0.3, 0.4];
    let norm = single.iter().map(|v| v * v).sum::<f32>().sqrt();
    let q = single.map(|v| f64::from(v / norm));
    validate_sensor_quaternions(second_rotation(q).view(), label).unwrap();

    for w in [1.0 + 1.1e-6, 1.0 - 1.1e-6, 0.0, 2.0, 1e200] {
        let err = validate_sensor_quaternions(rotation(w).view(), label).unwrap_err();
        assert!(
            err.starts_with("sensor 1 quaternion is not unit length (norm "),
            "{w}: {err}"
        );
    }
}

#[test]
fn a_component_that_is_not_finite_is_refused_with_the_sensor_and_field_named() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for column in 0..4 {
            let mut q = [0.0; 4];
            q[column] = bad;
            let err = validate_sensor_quaternions(second_rotation(q).view(), label).unwrap_err();
            assert!(
                err.starts_with("sensor 1 quaternion is not finite: ["),
                "{err}"
            );
        }
        for column in 0..3 {
            let mut t = arr2(&[[0.0; 3], [1e300, -5.0, 0.0]]);
            validate_sensor_translations(t.view(), label).unwrap();
            t[[1, column]] = bad;
            let err = validate_sensor_translations(t.view(), label).unwrap_err();
            assert!(
                err.starts_with("sensor 1 translation is not finite: ["),
                "{err}"
            );
        }
    }
}
