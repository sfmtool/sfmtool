// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The damped blocks scale as the undamped ones when the scene's unit changes,
//! and a block of zeros can still be solved, with a zero step.

use nalgebra::{UnitQuaternion, Vector3, Vector6};

use super::*;
use crate::geometry::pose_refine::step_pose;

/// Powers of two, so that restating a length changes no rounding. The largest
/// put every length's entry below under an absolute floor of `1e-12`.
const UNITS: [f64; 5] = [
    1.0 / (1u64 << 40) as f64,
    1.0 / 1024.0,
    2.0,
    1024.0,
    (1u64 << 40) as f64,
];

const LAMBDA: f64 = 1e-3;

/// A symmetric positive definite `N × N` matrix whose slot 2 the rows read
/// 1e-9 times as strongly as the others.
fn normal_matrix<const N: usize>() -> nalgebra::SMatrix<f64, N, N> {
    let j = nalgebra::SMatrix::<f64, 9, N>::from_fn(|r, c| {
        let weight = if c == 2 { 1e-9 } else { 1.0 };
        weight * ((3 * r + 5 * c + r * c) % 7) as f64 - weight * 3.0
    });
    j.transpose() * j
}

/// `m` restated with each slot `d` multiplied by `by[d]`.
fn restated<const N: usize>(
    m: &nalgebra::SMatrix<f64, N, N>,
    by: [f64; N],
) -> nalgebra::SMatrix<f64, N, N> {
    nalgebra::SMatrix::from_fn(|r, c| m[(r, c)] * by[r] * by[c])
}

#[test]
fn a_damped_block_scales_with_the_scene_unit() {
    let pose = normal_matrix::<6>();
    let point = normal_matrix::<3>();
    for unit in UNITS {
        let per = 1.0 / unit;
        let by = [1.0, 1.0, 1.0, per, per, per];
        assert_eq!(
            damp_pose(&restated(&pose, by), LAMBDA),
            restated(&damp_pose(&pose, LAMBDA), by),
            "a pose at unit {unit}"
        );
        // The scene's camera centres spread over 3 of its units.
        let inverse_depth = |unit: f64| PointSlots::InverseDepth {
            spread_sq: (3.0 * unit).powi(2),
        };
        for (slots, slots_there, by) in [
            (PointSlots::Position, PointSlots::Position, [per; 3]),
            (inverse_depth(1.0), inverse_depth(unit), [1.0, 1.0, unit]),
        ] {
            assert_eq!(
                damp_point(&restated(&point, by), slots_there, LAMBDA),
                restated(&damp_point(&point, slots, LAMBDA), by),
                "{slots:?} at unit {unit}"
            );
        }
    }
}

#[test]
fn a_weak_coordinate_is_floored_by_its_block() {
    let v = Matrix3::from_diagonal(&Vector3::new(3.0, 1.0, 1e-30));
    let damped = damp_point(&v, PointSlots::Position, LAMBDA);
    assert_eq!(damped[(0, 0)], 3.0 + LAMBDA * 3.0);
    assert_eq!(damped[(2, 2)], 1e-30 + LAMBDA * (1e-12 * 4.0));
    // An inverse depth's floor is what the direction entries would give it at
    // the spread of the camera centres.
    let slots = PointSlots::InverseDepth { spread_sq: 25.0 };
    let damped = damp_point(&v, slots, LAMBDA);
    assert_eq!(damped[(2, 2)], 1e-30 + LAMBDA * (1e-12 * 4.0 * 25.0));
}

#[test]
fn an_inverse_depth_only_rounding_reads_takes_a_bounded_step() {
    // The block and gradient of a point one image observes, whose anchor is on
    // that image's centre up to rounding: with no floor its step in inverse
    // depth is about 1e15 per unit.
    let v = Matrix3::from_diagonal(&Vector3::new(1.3e5, 1.3e5, 5.5e-27));
    let gradient = Vector3::new(0.0, 0.0, -4e-12);
    let slots = PointSlots::InverseDepth { spread_sq: 9.0 };
    let step = damp_point(&v, slots, LAMBDA).try_inverse().unwrap() * gradient;
    assert!(step[2].abs() < 0.01, "a step of {}", step[2]);
}

#[test]
fn the_spread_of_the_centres_is_their_rms_distance_from_their_mean() {
    let far = Vector3::new(1e6, -2e6, 3e6);
    let square = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
        .map(|(x, y)| far + Vector3::new(x, y, 0.0));
    assert_eq!(centre_spread_sq(&square), 2.0);
    for unit in UNITS {
        let there = square.map(|c| c * unit);
        assert_eq!(centre_spread_sq(&there), 2.0 * unit * unit);
    }
}

#[test]
fn centres_that_differ_by_rounding_alone_have_no_spread() {
    assert_eq!(centre_spread_sq(&[]), 0.0);
    let centre = Vector3::new(3.0, -7.0, 2.0);
    assert_eq!(centre_spread_sq(&[centre]), 0.0);
    // One centre read back from the translations of cameras turned about it.
    let turned: Vec<Vector3<f64>> = (0..50)
        .map(|i| {
            let q = UnitQuaternion::from_euler_angles(0.1 * i as f64, 0.7, -0.3 * i as f64);
            -(q.inverse() * -(q * centre))
        })
        .collect();
    assert!(turned.iter().any(|c| *c != turned[0]));
    assert_eq!(centre_spread_sq(&turned), 0.0);
}

#[test]
fn cameras_a_solve_turns_about_one_centre_have_no_spread() {
    let centre = Vector3::new(4.8e5, -6.0e5, 6.4e5);
    let turned: Vec<Vector3<f64>> = (0..50)
        .map(|i| {
            let mut q = UnitQuaternion::from_euler_angles(0.1 * i as f64, 0.7, -0.3 * i as f64);
            let mut t = -(q * centre);
            for k in 0..60 {
                let turn = 1e-3 * Vector3::new(k as f64, (i * k % 7) as f64, 3.0 - i as f64);
                let step = Vector6::new(turn.x, turn.y, turn.z, 0.0, 0.0, 0.0);
                (q, t) = step_pose(&q, &t, &step);
            }
            -(q.inverse() * t)
        })
        .collect();
    assert!(turned.iter().any(|c| *c != turned[0]));
    assert_eq!(centre_spread_sq(&turned), 0.0);
}

#[test]
fn a_block_of_zeros_takes_a_zero_step() {
    // A camera that reads directions alone: rotation curvature, and no
    // translation column.
    let mut jtj = normal_matrix::<6>();
    jtj[(2, 2)] += 1.0;
    jtj.fixed_view_mut::<6, 3>(0, 3).fill(0.0);
    jtj.fixed_view_mut::<3, 6>(3, 0).fill(0.0);
    let g = Vector6::new(1.0, -2.0, 0.5, 0.0, 0.0, 0.0);
    let step = damp_pose(&jtj, LAMBDA)
        .cholesky()
        .expect("positive definite")
        .solve(&g);
    assert!(step.fixed_rows::<3>(0).norm() > 0.0);
    assert_eq!(step.fixed_rows::<3>(3).into_owned(), Vector3::zeros());

    for slots in [
        PointSlots::Position,
        PointSlots::Direction,
        PointSlots::InverseDepth { spread_sq: 9.0 },
        PointSlots::InverseDepth { spread_sq: 0.0 },
    ] {
        let inverse = damp_point(&Matrix3::zeros(), slots, LAMBDA)
            .try_inverse()
            .unwrap_or_else(|| panic!("{slots:?} is singular"));
        assert_eq!(inverse * Vector3::zeros(), Vector3::zeros());
    }
}
