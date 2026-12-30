// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A solve does not depend on the unit the scene is stated in: restated in
//! another unit, it takes the same steps and gives the same residuals, with
//! every length multiplied by the unit's ratio.

use super::*;

/// The scene of these tests: a cloud, and a last point whose rays diverge, so
/// that every finite place for it costs more than a farther one. It starts at a
/// finite place.
fn runaway_scene() -> Scene {
    let mut s = make_scene(5, 24);
    // Where the point would be at an inverse depth of −1/400 of a unit along
    // `d`: the ray of the camera at `c` is `d + c / 400`.
    let d = Vector3::new(0.0, 0.0, -1.0);
    let p = s.points.len() as u32;
    let start: Vector3<f64> = 60.0 * d;
    s.points.push([start.x, start.y, start.z]);
    for i in 0..s.quats.len() {
        let centre = -(s.quats[i].inverse() * s.trans[i]);
        let ray = s.quats[i] * (d + centre / 400.0);
        let (u, v) = s.cam.ray_to_pixel([ray.x, ray.y, ray.z]).unwrap();
        s.uv.push([u, v]);
        s.obs_img.push(i as u32);
        s.obs_pt.push(p);
    }
    for i in 1..s.quats.len() {
        let turn = 0.01 * Vector3::new(jitter(i, 21), jitter(i, 22), jitter(i, 23));
        s.quats[i] = UnitQuaternion::from_scaled_axis(turn) * s.quats[i];
        s.trans[i] += 0.05 * Vector3::new(jitter(i, 24), jitter(i, 25), jitter(i, 26));
    }
    s
}

/// What a solve of the scene restated at `unit` gives, its lengths divided by
/// `unit` again. The poses, the points, which points are at infinity, the
/// residuals and the round's costs.
#[derive(Debug, PartialEq)]
struct Solved {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    at_infinity: Vec<bool>,
    residuals: Vec<f64>,
    cost: f64,
}

fn solve_at(scene: &Scene, unit: f64, free_points: FreePointPolicy) -> Solved {
    let mut s = scene.clone();
    for x in &mut s.points {
        *x = x.map(|c| c * unit);
    }
    for t in &mut s.trans {
        *t *= unit;
    }
    let mask = vec![false; s.points.len()];
    let out = run_masked_with(&mut s, &mask, free_points, false, &settings(), 0);
    let at_infinity = out.point_at_infinity.clone();
    Solved {
        quats: s.quats,
        trans: s.trans.iter().map(|t| t / unit).collect(),
        points: s
            .points
            .iter()
            .zip(&at_infinity)
            .map(|(x, &dir)| if dir { *x } else { x.map(|c| c / unit) })
            .collect(),
        at_infinity,
        residuals: out.residual_norms.clone(),
        cost: out.rounds.last().unwrap().cost,
    }
}

/// Powers of two, so that restating a length changes no rounding. At the
/// largest, every translation entry of the normal equations is under `1e-12`.
const UNIT_POWERS: [i32; 6] = [1, 10, -10, -20, 40, -40];

#[test]
fn a_position_running_to_infinity_solves_alike_in_every_unit() {
    let scene = runaway_scene();
    let one = solve_at(&scene, 1.0, FreePointPolicy::NO_CROSS);
    let runaway = Vector3::from(*one.points.last().unwrap()).norm();
    assert!(runaway > 1e7, "the point stopped at {runaway}");
    for power in UNIT_POWERS {
        let other = solve_at(&scene, 2f64.powi(power), FreePointPolicy::NO_CROSS);
        assert_eq!(other, one, "at a unit of 2^{power}");
    }
}

#[test]
fn points_in_inverse_depth_solve_alike_in_every_unit() {
    let scene = runaway_scene();
    let one = solve_at(&scene, 1.0, FreePointPolicy::CROSS);
    assert_eq!(one.at_infinity.last(), Some(&true));
    assert!(one.at_infinity.iter().filter(|&&dir| !dir).count() >= 20);
    for power in UNIT_POWERS {
        let other = solve_at(&scene, 2f64.powi(power), FreePointPolicy::CROSS);
        assert_eq!(other, one, "at a unit of 2^{power}");
    }
}

/// How far each point of `s` is from the camera centre of image `i`.
fn distances(s: &Scene, i: usize) -> Vec<f64> {
    let centre = -(s.quats[i].inverse() * s.trans[i]);
    s.points
        .iter()
        .map(|x| (Vector3::from(*x) - centre).norm())
        .collect()
}

#[test]
fn points_one_image_observes_do_not_stop_a_solve() {
    // The anchor of a point one image observes is that image's own centre, so
    // the entry of its inverse depth is rounding alone at the first
    // linearization. The cloud's pixels are exact and each such point can meet
    // its one pixel, so the cost has nothing to stop at above zero.
    let mut s = make_perturbed_scene();
    for i in 0..s.quats.len() {
        let centre = -(s.quats[i].inverse() * s.trans[i]);
        for k in 0..8 {
            let salt = 100 * (i as u64 + 1);
            let x = Vector3::new(jitter(k, salt), jitter(k, salt + 1), jitter(k, salt + 2));
            let ray = s.quats[i] * (x - centre);
            let (u, v) = s.cam.ray_to_pixel([ray.x, ray.y, ray.z]).unwrap();
            // Off its place by some pixels, so that its rows have a residual
            // to pull with.
            s.uv.push([u + 5.0 * jitter(k, 31), v + 5.0 * jitter(k, 32)]);
            s.obs_img.push(i as u32);
            s.obs_pt.push(s.points.len() as u32);
            s.points.push([x.x, x.y, x.z]);
        }
    }
    let mask = vec![false; s.points.len()];
    let out = run_masked_with(&mut s, &mask, FreePointPolicy::CROSS, false, &settings(), 0);
    let round = out.rounds.last().unwrap();
    assert!(
        round.cost < 1e-6 * round.start_cost,
        "the cost went from {} to {}",
        round.start_cost,
        round.cost
    );
}

#[test]
fn cameras_on_one_centre_read_no_depth() {
    // Images turned about one centre, whose centres differ by the rounding of
    // their poses alone, and one image by itself.
    let mut turning = make_scene(5, 24);
    let centre = -(turning.quats[2].inverse() * turning.trans[2]);
    let level = turning.quats[2];
    turning.uv.clear();
    turning.obs_img.clear();
    turning.obs_pt.clear();
    for i in 0..turning.quats.len() {
        let turn = 0.05 * Vector3::new(jitter(i, 41), jitter(i, 42), jitter(i, 43));
        let q = UnitQuaternion::from_scaled_axis(turn) * level;
        (turning.quats[i], turning.trans[i]) = (q, -(q * centre));
        for p in 0..turning.points.len() {
            let ray = q * Vector3::from(turning.points[p]) + turning.trans[i];
            let (u, v) = turning.cam.ray_to_pixel([ray.x, ray.y, ray.z]).unwrap();
            let k = p + 100 * i;
            turning.uv.push([u + jitter(k, 44), v + jitter(k, 45)]);
            turning.obs_img.push(i as u32);
            turning.obs_pt.push(p as u32);
        }
    }
    let mut single = turning.clone();
    let of_first = single.obs_img.iter().filter(|&&i| i == 0).count();
    single.quats.truncate(1);
    single.trans.truncate(1);
    single.uv.truncate(of_first);
    single.obs_img.truncate(of_first);
    single.obs_pt.truncate(of_first);

    for start in [turning, single] {
        let mut s = start.clone();
        let mask = vec![false; s.points.len()];
        let out = run_masked_with(&mut s, &mask, FreePointPolicy::CROSS, false, &settings(), 0);
        let round = out.rounds.last().unwrap();
        assert!(round.cost.is_finite() && round.cost < round.start_cost);
        assert!(s.trans.iter().all(|t| t.iter().all(|v| v.is_finite())));
        assert!(s
            .quats
            .iter()
            .all(|q| q.coords.iter().all(|v| v.is_finite())));
        // A point stored as a position is as far from the anchor, the centre
        // the images start on, as it began.
        let before = distances(&start, 0);
        for (p, x) in s.points.iter().enumerate() {
            assert!(x.iter().all(|c| c.is_finite()));
            if !out.point_at_infinity[p] {
                let after = (Vector3::from(*x) - centre).norm();
                assert!(
                    (after / before[p] - 1.0).abs() < 1e-9,
                    "point {p}: {} from the centre, then {after}",
                    before[p]
                );
            }
        }
    }
}
