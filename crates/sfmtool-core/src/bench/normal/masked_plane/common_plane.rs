// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The plane one round renders its views on, and the grid its crops share.

use nalgebra::Vector3;

/// The round's plane through the point and the grid the crops share on it.
///
/// A sample at grid coordinates `(x, y)`, in grid samples from the crop's
/// centre, is the world point `point + spacing · (x · x_axis + y · y_axis)`.
/// `x` counts the crop's columns and `y` its rows, as
/// [`WarpMap::from_patch`](crate::camera::WarpMap::from_patch) lays them
/// out: `x_axis` is the crop's `u` and `y_axis` its `-v`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CommonPlane {
    /// The point `X` the plane passes through, at the crop's centre.
    pub(super) point: Vector3<f64>,
    /// The plane's unit normal.
    pub(super) normal: Vector3<f64>,
    /// The unit in-plane direction of the grid's columns.
    pub(super) x_axis: Vector3<f64>,
    /// The unit in-plane direction of the grid's rows.
    pub(super) y_axis: Vector3<f64>,
    /// Scene units per grid sample.
    pub(super) spacing: f64,
}

impl CommonPlane {
    /// The world point at grid coordinates `q`.
    pub(super) fn world(&self, q: [f64; 2]) -> Vector3<f64> {
        self.point + (self.x_axis * q[0] + self.y_axis * q[1]) * self.spacing
    }

    /// The grid coordinates of the world point `p`, which is taken to lie on
    /// the plane.
    pub(super) fn grid(&self, p: Vector3<f64>) -> [f64; 2] {
        let d = p - self.point;
        [
            d.dot(&self.x_axis) / self.spacing,
            d.dot(&self.y_axis) / self.spacing,
        ]
    }
}
