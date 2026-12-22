// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The forms in which the bench's reports write `nalgebra` values: the
//! functions their `#[value(with = …)]` attributes name, since
//! `sfmtool-params` knows no `nalgebra` type.

use nalgebra::{Point3, Vector3};

/// A vector as `[x, y, z]`.
pub(crate) fn vector3(v: &Vector3<f64>) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// A point as `[x, y, z]`, or `None`.
pub(crate) fn optional_point3(p: &Option<Point3<f64>>) -> Option<[f64; 3]> {
    p.map(|p| [p.x, p.y, p.z])
}
