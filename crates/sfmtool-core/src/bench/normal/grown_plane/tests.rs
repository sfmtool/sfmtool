// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pieces of the grown plane normal that need no photograph: the robust
//! cell score, the residual's link to ZNCC, the window schedule, the
//! elimination of the shifts from the information, the fit itself on a
//! residual the test writes, and the information-weighted mean.

use std::cell::RefCell;

use nalgebra::{DMatrix, Matrix2, Vector3};

use crate::progress::Progress;

use super::combine::{covariance, distance, sigmas_deg, weighted_mean};
use super::render::{robust_score, zncc, Block, GradientRead, Samples};
use super::solve::{
    disc_of, forward_difference, maximise, schur_tilt, tilt_information, Iteration, Linearised,
    Objective, Rounds, DAMPING_TRIES, MAX_GROWN_TILT_STEP, MAX_SHIFT_STEP_PX, MAX_TILT_STEP,
    MIN_RELATIVE_GAIN,
};
use super::{window_radii, GrownPlaneNormalOptions};

/// Samples of `channels` channels, every one valid, from `values` laid out
/// sample by sample.
fn samples(values: &[f32], channels: usize) -> Samples {
    let n = values.len() / channels;
    Samples {
        channels,
        values: values.to_vec(),
        valid: vec![true; n],
    }
}

/// A deterministic sequence in `0 .. 255`.
fn pseudo(k: usize, seed: u64) -> f32 {
    let mut h = (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    h ^= h >> 29;
    h = h.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 32;
    (h % 256) as f32
}

#[test]
fn every_cell_agreeing_scores_their_mean() {
    let cells = [0.9, 0.8, 0.85, 0.9, 0.95, 0.8, 0.85, 0.9, 0.88].map(Some);
    let (score, weights) = robust_score(&cells);
    let mean = cells.iter().map(|c| c.unwrap()).sum::<f64>() / 9.0;
    // Nothing is past the cut: the lowest, 0.8, is 0.08 under the median 0.88
    // against a cut of 4.685 × 0.05 at least.
    assert!(weights.iter().all(|&w| w > 0.7), "{weights:?}");
    assert!((score - mean).abs() < 0.01, "{score} vs {mean}");
}

/// The top row of a view that does not see the reference's texture there:
/// dino 528's image 45, whose bottom two rows match at 0.67 to 0.81 and whose
/// top row reads 0.40, -0.06 and 0.06. The robust score is the bottom rows',
/// and an untextured cell is not counted.
#[test]
fn cells_that_do_not_match_are_discounted() {
    let cells = [
        Some(0.40),
        Some(-0.06),
        Some(0.06),
        Some(0.81),
        Some(0.75),
        Some(0.70),
        Some(0.67),
        None,
        Some(0.78),
    ];
    let (score, weights) = robust_score(&cells);
    assert_eq!(weights[7], 0.0, "an untextured cell has no weight");
    assert_eq!(weights[1], 0.0, "{weights:?}");
    assert_eq!(weights[2], 0.0, "{weights:?}");
    // The median is 0.685 and the upper cells' scale 0.119, so the cut is
    // 0.556: 0.40 is 0.285 under the median and keeps about half its weight.
    assert!(weights[0] > 0.4 && weights[0] < 0.6, "{weights:?}");
    let mean = cells.iter().flatten().sum::<f64>() / 8.0;
    assert!(score > 0.68 && score < 0.8, "{score}: {weights:?}");
    assert!(score > mean + 0.15, "{score} vs {mean}");
}

#[test]
fn no_live_cell_scores_minus_one() {
    assert_eq!(robust_score(&[None; 9]).0, -1.0);
}

/// A block's residual sum of squares is `2 · (1 − ZNCC)`, the identity that
/// lets the fit minimise a residual for the best ZNCC.
#[test]
fn a_blocks_residual_is_two_times_one_less_the_zncc() {
    for channels in [1, 3] {
        let n = 40;
        let a: Vec<f32> = (0..n * channels).map(|k| pseudo(k, 1)).collect();
        let b: Vec<f32> = (0..n * channels)
            .map(|k| 0.6 * a[k] + 0.4 * pseudo(k, 7) + 10.0)
            .collect();
        let (ra, rb) = (samples(&a, channels), samples(&b, channels));
        let rows: Vec<usize> = (0..n).collect();
        let z = zncc(&ra, &rb, &rows, 0.6);
        assert!(z > 0.3 && z < 0.99, "{z}");
        for weight in [1.0, 0.25] {
            let block = Block::freeze(&ra, &rb, &rows, weight, 0.6).expect("textured");
            let mut r = Vec::new();
            block.residuals(&rb, &mut r);
            let ss: f64 = r.iter().map(|v| v * v).sum();
            assert!(
                (ss - weight * 2.0 * (1.0 - z)).abs() < 1e-9,
                "{channels} channels, weight {weight}: {ss} vs {z}"
            );
        }
    }
}

#[test]
fn too_few_samples_on_the_photograph_score_minus_one() {
    let n = 20;
    let a: Vec<f32> = (0..n).map(|k| pseudo(k, 3)).collect();
    let ra = samples(&a, 1);
    let mut rb = samples(&a, 1);
    for k in 0..9 {
        rb.valid[k] = false;
    }
    let rows: Vec<usize> = (0..n).collect();
    // 11 of 20 is under 60%.
    assert_eq!(zncc(&ra, &rb, &rows, 0.6), -1.0);
    assert!(Block::freeze(&ra, &rb, &rows, 1.0, 0.6).is_none());
    rb.valid[0] = true;
    assert!((zncc(&ra, &rb, &rows, 0.6) - 1.0).abs() < 1e-9);
}

#[test]
fn a_flat_reference_channel_is_not_scored() {
    let n = 30;
    // Channel 0 textured, channel 1 flat in the reference.
    let mut a = Vec::new();
    let mut b = Vec::new();
    for k in 0..n {
        a.extend([pseudo(k, 5), 100.0]);
        b.extend([pseudo(k, 5), pseudo(k, 9)]);
    }
    let rows: Vec<usize> = (0..n).collect();
    let z = zncc(&samples(&a, 2), &samples(&b, 2), &rows, 0.6);
    assert!((z - 1.0).abs() < 1e-9, "only the textured channel: {z}");
}

#[test]
fn the_windows_follow_the_grid() {
    let options = GrownPlaneNormalOptions::default();
    assert_eq!(window_radii(48, &options), [3, 6, 10, 16, 24]);
    assert_eq!(window_radii(24, &options), [3, 5, 8, 12]);
    assert_eq!(window_radii(32, &options), [3, 4, 6, 11, 16]);
}

/// The shifts' elimination is the profile: for a quadratic score, minus its
/// Hessian in the tilt with the shifts fitted again at every tilt.
#[test]
fn eliminating_the_shifts_gives_the_profile_information() {
    // N = JᵀJ for a residual linear in (a, b, s, t).
    let j = DMatrix::from_row_slice(
        5,
        4,
        &[
            1.0, 0.2, 0.5, 0.0, //
            0.0, 1.0, 0.0, 0.5, //
            0.3, 0.1, 1.0, 0.2, //
            0.2, 0.4, 0.1, 1.0, //
            0.5, 0.5, 0.3, 0.3,
        ],
    );
    let n = j.transpose() * &j;
    let info = schur_tilt(&n);
    // Directly: minimise over (s, t) for tilt e_a, e_b; ‖J (δ, s)‖² is the
    // profile δᵀ I δ.
    let profile = |d: [f64; 2]| {
        let jt = j.columns(0, 2).into_owned();
        let js = j.columns(2, 2).into_owned();
        let rt = jt * nalgebra::Vector2::new(d[0], d[1]);
        let s = (js.transpose() * &js).try_inverse().unwrap() * (js.transpose() * &rt);
        (rt - js * s).norm_squared()
    };
    let e = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    for d in e {
        let v = nalgebra::Vector2::new(d[0], d[1]);
        let q = (v.transpose() * info * v)[(0, 0)];
        assert!((q - profile(d)).abs() < 1e-9, "{q} vs {}", profile(d));
    }
}

#[test]
fn sigma_reads_the_eigenvalues() {
    // λ = 2τ / σ² for σ of 1 and 2 degrees.
    let tau = 0.01;
    let lambda = |deg: f64| 2.0 * tau / deg.to_radians().powi(2);
    let info = Matrix2::new(lambda(2.0), 0.0, 0.0, lambda(1.0));
    let [weak, strong] = sigmas_deg(&info, tau);
    assert!((weak - 2.0).abs() < 1e-9 && (strong - 1.0).abs() < 1e-9);
}

/// A residual the test writes: `r = p − target`, scaled so that the score is
/// `1 − ½‖r‖²`, as a block's would be. Its parameters are a tilt and a shift,
/// `[a, b, sx, sy]`, or a shift alone, `[sx, sy]`, as a fit with the tilt held
/// has.
struct Quadratic {
    target: Vec<f64>,
    tilt_entries: usize,
}

impl Quadratic {
    /// A tilt and a shift, `[a, b, sx, sy]`.
    fn tilt_and_shift(target: Vec<f64>) -> Self {
        Quadratic {
            target,
            tilt_entries: 2,
        }
    }

    /// The forward-difference steps for its parameters.
    fn steps(&self) -> &'static [f64] {
        &STEPS[2 - self.tilt_entries..]
    }
}

impl Objective for Quadratic {
    type Frozen = ();

    fn tilt_entries(&self) -> usize {
        self.tilt_entries
    }

    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<()>>) {
        let mut r = Vec::new();
        self.residuals(&(), p, &mut r);
        let ss: f64 = r.iter().map(|v| v * v).sum();
        (1.0 - 0.5 * ss, Some(((), r)))
    }

    fn residuals(&self, _: &(), p: &[f64], out: &mut Vec<f64>) {
        out.extend(p.iter().zip(&self.target).map(|(a, b)| a - b));
    }

    fn jacobian(&self, frozen: &(), p: &[f64], r0: &[f64], _: GradientRead) -> DMatrix<f64> {
        forward_difference(self, frozen, p, r0, self.steps())
    }
}

/// Forward-difference steps for a residual the test writes, tilt then shift.
const STEPS: [f64; 4] = [1e-3, 1e-3, 0.05, 0.05];

fn iteration() -> Iteration {
    let o = GrownPlaneNormalOptions::default();
    Iteration {
        max_iterations: o.max_iterations,
        damping: o.initial_damping,
        min_improvement: o.min_improvement,
        disc: None,
    }
}

/// The fit reaches the target of a residual it can see, and its information
/// is the residual's.
#[test]
fn the_fit_reaches_the_optimum_of_a_quadratic() {
    let target = vec![0.35, -0.2, 5.0, -3.0];
    let objective = Quadratic::tilt_and_shift(target.clone());
    let (p, score, _) = maximise(&objective, &[0.0; 4], &iteration(), &Progress::none());
    for (a, b) in p.iter().zip(&target) {
        assert!((a - b).abs() < 1e-6, "{p:?}");
    }
    assert!((score - 1.0).abs() < 1e-9);
    // r = p − target has J = I, so the shifts are independent of the tilt
    // and the tilt's information is the identity.
    let info = tilt_information(&objective, &p);
    assert!((info - Matrix2::identity()).norm() < 1e-6, "{info}");
}

/// [`Quadratic`] with a log of the points it is read at: each `freeze` and
/// each `residuals` call stands for one render of a real objective.
struct Logged {
    inner: Quadratic,
    frozen_at: RefCell<Vec<Vec<f64>>>,
    read_at: RefCell<Vec<Vec<f64>>>,
}

impl Objective for Logged {
    type Frozen = ();

    fn tilt_entries(&self) -> usize {
        self.inner.tilt_entries
    }

    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<()>>) {
        self.frozen_at.borrow_mut().push(p.to_vec());
        self.inner.freeze(p)
    }

    fn residuals(&self, frozen: &(), p: &[f64], out: &mut Vec<f64>) {
        self.read_at.borrow_mut().push(p.to_vec());
        self.inner.residuals(frozen, p, out);
    }

    fn jacobian(&self, frozen: &(), p: &[f64], r0: &[f64], _: GradientRead) -> DMatrix<f64> {
        forward_difference(self, frozen, p, r0, self.inner.steps())
    }
}

/// The fit reads the residual at a point it has scored from that score's
/// render: every `residuals` call is a Jacobian column, at a point no
/// `freeze` was made at, so no point is rendered twice.
#[test]
fn the_fit_does_not_render_a_scored_point_again() {
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(vec![0.35, -0.2, 5.0, -3.0]),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let (_, _, taken) = maximise(&objective, &[0.0; 4], &iteration(), &Progress::none());
    assert!(taken >= 2, "{taken}");
    let frozen_at = objective.frozen_at.borrow();
    let read_at = objective.read_at.borrow();
    assert_eq!(read_at.len() % 4, 0, "{}", read_at.len());
    for q in read_at.iter() {
        assert!(!frozen_at.contains(q), "{q:?} rendered twice");
    }
}

/// A fit started at its optimum cannot rise: it builds one Jacobian, tries
/// [`DAMPING_TRIES`] damped steps, rendering each, keeps none and stops at
/// the start.
#[test]
fn a_fit_that_cannot_rise_stops_after_its_damping_tries() {
    let target = vec![0.35, -0.2, 5.0, -3.0];
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(target.clone()),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let (p, score, taken) = maximise(&objective, &target, &iteration(), &Progress::none());
    assert_eq!((p, score, taken), (target, 1.0, 0));
    assert_eq!(objective.read_at.borrow().len(), 4);
    assert_eq!(
        objective.frozen_at.borrow().len(),
        1 + DAMPING_TRIES as usize
    );
}

/// With no absolute floor, a fit stops after the first kept step that gains
/// less than [`MIN_RELATIVE_GAIN`] of its first step's gain. On a quadratic
/// whose target lies within one capped step, the first step reaches all but
/// `λ/(1 + λ)` of the target, so the second gains about a millionth of the
/// first, and the fit keeps it and stops there.
#[test]
fn a_fit_stops_once_a_step_gains_under_its_share_of_the_first() {
    let target = vec![0.09, -0.05, 1.9, -1.0];
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(target.clone()),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let it = Iteration {
        min_improvement: 0.0,
        ..iteration()
    };
    let (p, _, taken) = maximise(&objective, &[0.0; 4], &it, &Progress::none());
    assert_eq!(taken, 2);
    // Every step was kept on its first try: the start and the two kept
    // points are the only points scored, and the fit stops at the second.
    let frozen_at = objective.frozen_at.borrow();
    assert_eq!(frozen_at.len(), 3, "{frozen_at:?}");
    assert_eq!(frozen_at[2], p);
    let score = |q: &[f64]| objective.inner.freeze(q).0;
    let first = score(&frozen_at[1]) - score(&frozen_at[0]);
    let second = score(&frozen_at[2]) - score(&frozen_at[1]);
    assert!(second > 0.0 && second < MIN_RELATIVE_GAIN * first);
    // The absolute floor alone would not have stopped it: the second step's
    // gain is over the default `min_improvement`.
    assert!(second > iteration().min_improvement, "{second}");
}

/// A fit with the tilt held, whose parameters are a shift alone, caps its
/// steps at [`MAX_SHIFT_STEP_PX`], not at the tilt's cap: its first step to a
/// target 5 px away moves 2 px, and it reaches the target well within its
/// iterations, which 0.1 px steps could not.
#[test]
fn a_shift_alone_is_capped_as_a_shift() {
    let target = vec![5.0, -3.0];
    let objective = Logged {
        inner: Quadratic {
            target: target.clone(),
            tilt_entries: 0,
        },
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let (p, _, taken) = maximise(&objective, &[0.0; 2], &iteration(), &Progress::none());
    let first = objective.frozen_at.borrow()[1].clone();
    assert!((first[0] - MAX_SHIFT_STEP_PX).abs() < 1e-9, "{first:?}");
    for (a, b) in p.iter().zip(&target) {
        assert!((a - b).abs() < 1e-6, "{p:?} after {taken} steps");
    }
}

/// A fit that moves the tilt caps its tilt at [`MAX_TILT_STEP`] and its
/// shift at [`MAX_SHIFT_STEP_PX`]: the first step to a target 0.35 away in
/// the tilt and 5 px away in the shift is scaled back by the tilt's cap, which
/// binds first, so the tilt moves 0.1 and the shift less than 2 px.
#[test]
fn a_tilt_and_shift_cap_the_tilt_first() {
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(vec![0.35, -0.2, 5.0, -3.0]),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    maximise(&objective, &[0.0; 4], &iteration(), &Progress::none());
    let first = objective.frozen_at.borrow()[1].clone();
    assert!((first[0] - MAX_TILT_STEP).abs() < 1e-9, "{first:?}");
    assert!(first[2] > 1.0 && first[2] < MAX_SHIFT_STEP_PX, "{first:?}");
}

/// A fit whose Gauss–Newton step overshoots the tilt cap lets the cap grow:
/// on a quadratic whose tilt target lies 2.5 away, the first step is held to
/// [`MAX_TILT_STEP`], each later one may move the tilt twice as far as the one
/// before until the cap reaches [`MAX_GROWN_TILT_STEP`], and the fit reaches
/// the target in six steps, where the first cap alone would take 25.
#[test]
fn a_tilt_step_held_by_the_cap_lets_the_next_step_grow() {
    let target = vec![2.5, -0.3, 0.5, -0.5];
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(target.clone()),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let (p, _, taken) = maximise(&objective, &[0.0; 4], &iteration(), &Progress::none());
    for (a, b) in p.iter().zip(&target) {
        assert!((a - b).abs() < 1e-6, "{p:?}");
    }
    assert!(taken <= 6, "{taken}");
    // Every step was kept on its first try, so the scored points are the
    // start and the kept points in order.
    let frozen_at = objective.frozen_at.borrow();
    let tilt_step = |k: usize| (frozen_at[k + 1][0] - frozen_at[k][0]).abs();
    let expected = [
        MAX_TILT_STEP,
        2.0 * MAX_TILT_STEP,
        4.0 * MAX_TILT_STEP,
        MAX_GROWN_TILT_STEP,
        MAX_GROWN_TILT_STEP,
    ];
    for (k, want) in expected.iter().enumerate() {
        assert!((tilt_step(k) - want).abs() < 1e-12, "{k}: {frozen_at:?}");
    }
}

/// The information-weighted mean against a hand-computed case:
/// `I₁ = [[2, 1], [1, 2]]` at `t₁ = (1, 1)` and `I₂ = [[1, 0], [0, 3]]` at
/// `t₂ = (0, −1)` sum to `[[3, 1], [1, 5]]`, whose inverse is
/// `[[5, −1], [−1, 3]] / 14`, and `I₁t₁ + I₂t₂ = (3, 0)`, so the mean is
/// `(15, −3) / 14`. With diagonal information each axis is its own weighted
/// mean, one estimate's mean is itself, and the covariance `2τ·(Σ I)⁻¹`
/// gives the `σ` of the summed information.
#[test]
fn the_weighted_mean_matches_a_hand_computed_case() {
    let i1 = Matrix2::new(2.0, 1.0, 1.0, 2.0);
    let i2 = Matrix2::new(1.0, 0.0, 0.0, 3.0);
    let mean = weighted_mean(&[([1.0, 1.0], i1), ([0.0, -1.0], i2)]).expect("two estimates");
    assert!((mean[0] - 15.0 / 14.0).abs() < 1e-5, "{mean:?}");
    assert!((mean[1] + 3.0 / 14.0).abs() < 1e-5, "{mean:?}");

    let diagonal = weighted_mean(&[
        ([1.0, 0.0], Matrix2::new(4.0, 0.0, 0.0, 1.0)),
        ([0.0, 2.0], Matrix2::identity()),
    ])
    .expect("two estimates");
    assert!((diagonal[0] - 0.8).abs() < 1e-5 && (diagonal[1] - 1.0).abs() < 1e-5);

    // One estimate, informed along one axis only, is its own mean.
    let one = weighted_mean(&[([0.3, -0.2], Matrix2::new(5.0, 0.0, 0.0, 0.0))]).expect("one");
    assert!(
        (one[0] - 0.3).abs() < 1e-9 && (one[1] + 0.2).abs() < 1e-9,
        "{one:?}"
    );
    assert!(weighted_mean(&[]).is_none());

    let tau = 0.01;
    let sum = i1 + i2;
    let cov = covariance(&sum, tau);
    let expected = Matrix2::new(5.0, -1.0, -1.0, 3.0) * (2.0 * tau / 14.0);
    assert!((cov - expected).norm() < 1e-8, "{cov}");
    // Two estimates at the same plane are no distance apart; one the
    // summed covariance away along an axis is one apart.
    assert!(distance([0.1, 0.2], &i1, [0.1, 0.2], &i2, tau).abs() < 1e-12);
    let unit = Matrix2::identity() * (4.0 * tau);
    let d = distance([1.0, 0.0], &unit, [0.0, 0.0], &unit, tau);
    assert!((d - 1.0).abs() < 1e-4, "{d}");
}

/// A tilt and shift target outside the disc: the fit ends on the disc's edge
/// toward the target, with the shift reaching its own target, and no point it
/// scores lies outside the disc. Inside the disc it reaches the optimum as
/// with no disc.
#[test]
fn the_disc_keeps_every_trial_tilt_within_the_cap() {
    let radius = 12f64.to_radians().tan();
    let target = vec![0.5, -0.3, 1.5, -1.0];
    let objective = Logged {
        inner: Quadratic::tilt_and_shift(target.clone()),
        frozen_at: RefCell::new(Vec::new()),
        read_at: RefCell::new(Vec::new()),
    };
    let it = Iteration {
        disc: disc_of(12.0),
        ..iteration()
    };
    assert_eq!(it.disc, Some(radius));
    let (p, _, _) = maximise(&objective, &[0.0; 4], &it, &Progress::none());
    let length = p[0].hypot(p[1]);
    assert!((length - radius).abs() < 1e-3, "{p:?}");
    // On the edge toward the target's tilt.
    let along = (p[0] * target[0] + p[1] * target[1]) / (length * target[0].hypot(target[1]));
    assert!(along > 0.999, "{p:?}");
    assert!((p[2] - target[2]).abs() < 1e-3 && (p[3] - target[3]).abs() < 1e-3);
    for q in objective.frozen_at.borrow().iter() {
        assert!(q[0].hypot(q[1]) <= radius + 1e-12, "{q:?} outside the disc");
    }

    let inside = vec![0.1, -0.05, 1.5, -1.0];
    let free = maximise(
        &Quadratic::tilt_and_shift(inside.clone()),
        &[0.0; 4],
        &iteration(),
        &Progress::none(),
    );
    let capped = maximise(
        &Quadratic::tilt_and_shift(inside.clone()),
        &[0.0; 4],
        &it,
        &Progress::none(),
    );
    assert_eq!(free, capped);
    for (a, b) in capped.0.iter().zip(&inside) {
        assert!((a - b).abs() < 1e-6, "{capped:?}");
    }
    // No disc for an infinite cap, and a shift alone ignores the disc.
    assert_eq!(disc_of(f64::INFINITY), None);
    let shift = Quadratic {
        target: vec![5.0, -3.0],
        tilt_entries: 0,
    };
    assert_eq!(
        maximise(&shift, &[0.0; 2], &it, &Progress::none()),
        maximise(&shift, &[0.0; 2], &iteration(), &Progress::none())
    );
}

/// The whole-grid rounds' schedule on given turn vectors. Turns that keep one
/// direction keep the cap and stop at the round limit; turns that alternate
/// halve the cap from the second round on and stop once it would fall under
/// the floor; a round that turns under half the floor stops the rounds; one
/// round with an infinite cap and a limit of one is the step without the
/// turned support.
#[test]
fn the_rounds_halve_their_cap_on_a_reversal_and_stop_by_each_rule() {
    let along = Vector3::new(1.0, 0.0, 0.0);
    // One direction: 16 rounds at 12°.
    let mut rounds = Rounds::new(12.0, 0.5, 16);
    let mut caps = Vec::new();
    loop {
        caps.push(rounds.cap_deg());
        if !rounds.after(3.0, along) {
            break;
        }
    }
    assert_eq!(caps, vec![12.0; 16]);

    // Alternating: 12, 12 (the first round has nothing to reverse), 6, 3,
    // 1.5, 0.75, then 0.375 would be under 0.5, so the sixth round is the last.
    let mut rounds = Rounds::new(12.0, 0.5, 16);
    let mut caps = Vec::new();
    let mut sign = 1.0;
    loop {
        caps.push(rounds.cap_deg());
        let more = rounds.after(1.0, along * sign);
        sign = -sign;
        if !more {
            break;
        }
    }
    assert_eq!(caps, vec![12.0, 12.0, 6.0, 3.0, 1.5, 0.75]);

    // A turn at right angles to the one before is no reversal.
    let mut rounds = Rounds::new(12.0, 0.5, 16);
    assert!(rounds.after(2.0, along));
    assert!(rounds.after(2.0, Vector3::new(0.0, 1.0, 0.0)));
    assert_eq!(rounds.cap_deg(), 12.0);

    // A round that turns under a quarter of a degree, half the floor, stops
    // them; one at a quarter does not.
    let mut rounds = Rounds::new(12.0, 0.5, 16);
    assert!(rounds.after(0.25, along));
    assert!(!rounds.after(0.2499, along));
    let mut rounds = Rounds::new(12.0, 0.5, 16);
    assert!(!rounds.after(0.0, Vector3::zeros()));

    // The step without the turned support: one round, no cap.
    let mut rounds = Rounds::new(f64::INFINITY, 0.0, 1);
    assert_eq!(rounds.cap_deg(), f64::INFINITY);
    assert!(!rounds.after(30.0, along));
}
