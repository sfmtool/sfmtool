// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule for a rig's `sensor_from_rig` poses, which the `.sfmr` and
//! `.camrig` formats share: every component is finite and every rotation
//! quaternion is of unit length.

use ndarray::ArrayView2;

/// How far the Euclidean norm of a stored quaternion may be from 1. It is far
/// above the rounding of a quaternion normalized in `f32` or `f64`.
const UNIT_NORM_TOLERANCE: f64 = 1e-6;

/// Check that every row of `quaternions_wxyz`, one sensor's rotation each, is
/// finite and has a norm within `1e-6` of 1.
///
/// # Errors
///
/// A message naming the first sensor that breaks the rule, as `sensor` names
/// the sensor of a row, and the values or the norm it has.
pub fn validate_sensor_quaternions(
    quaternions_wxyz: ArrayView2<'_, f64>,
    sensor: impl Fn(usize) -> String,
) -> Result<(), String> {
    for (i, q) in quaternions_wxyz.rows().into_iter().enumerate() {
        if q.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{} quaternion is not finite: {:?}",
                sensor(i),
                q.to_vec()
            ));
        }
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        if (norm - 1.0).abs() > UNIT_NORM_TOLERANCE {
            return Err(format!(
                "{} quaternion is not unit length (norm {norm})",
                sensor(i)
            ));
        }
    }
    Ok(())
}

/// Check that every row of `translations_xyz`, one sensor's translation each,
/// is finite.
///
/// # Errors
///
/// A message naming the first sensor that breaks the rule, as `sensor` names
/// the sensor of a row, and the values it has.
pub fn validate_sensor_translations(
    translations_xyz: ArrayView2<'_, f64>,
    sensor: impl Fn(usize) -> String,
) -> Result<(), String> {
    for (i, t) in translations_xyz.rows().into_iter().enumerate() {
        if t.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{} translation is not finite: {:?}",
                sensor(i),
                t.to_vec()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
