// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The diagonal that the bundle adjuster and the pose refinements scale their
//! Levenberg–Marquardt damping by.
//!
//! A solve adds `λ·D` to its normal equations `JᵀJ`, where `D` is the diagonal
//! of `JᵀJ` with each entry held at or above a floor, so that a parameter the
//! residuals barely read still gets a pivot. The entry of a parameter that is a
//! length is in px² per squared scene unit, and the unit of a reconstruction is
//! arbitrary, so its floor is a fraction of the trace of the block of like
//! parameters it belongs to, which scales as the entry does. An inverse depth's
//! entry is in px² times a squared scene unit, and its floor is a fraction of
//! its point's direction entries times the squared spread of the solve's camera
//! centres. An entry that carries no scene length, a rotation's or a
//! direction's, has a fixed floor.
//! See `specs/core/geometry/bundle-adjustment.md` § "The solve".

use nalgebra::{Matrix3, Matrix6, Vector3};

/// The floor of an entry that carries no scene length, in the entry's own
/// unit.
pub(crate) const UNITLESS_FLOOR: f64 = 1e-12;

/// The floor of a length's entry, as a fraction of the trace of its block, and
/// of an inverse depth's, as a fraction of what a baseline of the spread of the
/// camera centres would give it.
const LENGTH_FLOOR_FRACTION: f64 = 1e-12;

/// The rounding error of a camera centre computed from its pose, as a share of
/// the length of its translation: a few units in the last place for the
/// quaternion's norm, and as many for the rotation, at each step of the solves
/// that turned the camera about that centre. The errors of the steps add up as
/// a random walk does, to some tens of units after a thousand steps.
const CENTRE_ROUNDING: f64 = 256.0 * f64::EPSILON;

/// The floor of the three entries `diag` of one position or translation.
///
/// A block of zeros gives 1: its gradient is zero too, so any pivot gives the
/// same zero step, and the system needs one that is not zero.
pub(crate) fn length_floor(diag: [f64; 3]) -> f64 {
    let trace = diag[0] + diag[1] + diag[2];
    if trace > 0.0 {
        LENGTH_FLOOR_FRACTION * trace
    } else {
        1.0
    }
}

/// `jtj + λ·D` for one pose's normal equations, the rotation in the first
/// three slots and the translation in the last three.
pub(crate) fn damp_pose(jtj: &Matrix6<f64>, lambda: f64) -> Matrix6<f64> {
    let translation = length_floor([jtj[(3, 3)], jtj[(4, 4)], jtj[(5, 5)]]);
    let mut damped = *jtj;
    for d in 0..6 {
        let floor = if d < 3 { UNITLESS_FLOOR } else { translation };
        damped[(d, d)] += lambda * jtj[(d, d)].max(floor);
    }
    damped
}

/// The mean squared distance of the camera `centres` from their mean, in
/// squared scene units. Zero where every centre lies within the rounding of the
/// centres of the first, as one camera's does.
pub(crate) fn centre_spread_sq(centres: &[Vector3<f64>]) -> f64 {
    let Some(first) = centres.first() else {
        return 0.0;
    };
    let farthest = centres.iter().map(|c| c.norm()).fold(0.0, f64::max);
    // Taken from the first centre, so that a scene far from its origin loses
    // no digits of its extent.
    let offsets: Vec<Vector3<f64>> = centres.iter().map(|c| c - first).collect();
    if offsets
        .iter()
        .all(|o| o.norm() <= CENTRE_ROUNDING * farthest)
    {
        return 0.0;
    }
    let n = centres.len() as f64;
    let mean = offsets.iter().sum::<Vector3<f64>>() / n;
    offsets
        .iter()
        .map(|o| (o - mean).norm_squared())
        .sum::<f64>()
        / n
}

/// What the three slots of a point's block hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PointSlots {
    /// The three coordinates of a position.
    Position,
    /// Two tangent slots of a unit direction. The third slot is unused: its row
    /// and column are zero, and it takes a pivot of 1.
    Direction,
    /// Two tangent slots of a unit direction from an anchor, and the inverse
    /// depth along it.
    InverseDepth {
        /// The solve's [`centre_spread_sq`].
        spread_sq: f64,
    },
}

/// `v + λ·D` for one point's normal equations.
///
/// The column of an inverse depth about the anchor `a` is `J·R·(a − C)` for a
/// camera at `C`, where the two tangent slots' are `J·R` times a unit vector, so
/// its entry is about theirs times the squared distance of the camera from the
/// anchor. Its floor is a fraction of their sum times `spread_sq`. A point one
/// image observes has its anchor on that image's centre, and an entry that is
/// rounding alone: damped by its own size, such an entry would let a step of
/// any length through.
pub(crate) fn damp_point(v: &Matrix3<f64>, slots: PointSlots, lambda: f64) -> Matrix3<f64> {
    let floors = match slots {
        PointSlots::Position => [length_floor([v[(0, 0)], v[(1, 1)], v[(2, 2)]]); 3],
        PointSlots::Direction => [UNITLESS_FLOOR; 3],
        PointSlots::InverseDepth { spread_sq } => {
            let floor = LENGTH_FLOOR_FRACTION * (v[(0, 0)] + v[(1, 1)]) * spread_sq;
            let inverse_depth = if floor > 0.0 { floor } else { 1.0 };
            [UNITLESS_FLOOR, UNITLESS_FLOOR, inverse_depth]
        }
    };
    let mut damped = *v;
    for (d, floor) in floors.into_iter().enumerate() {
        damped[(d, d)] += lambda * v[(d, d)].max(floor);
    }
    if slots == PointSlots::Direction {
        damped[(2, 2)] = 1.0;
    }
    damped
}

#[cfg(test)]
mod tests;
