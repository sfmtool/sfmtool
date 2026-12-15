// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The parallel Schur elimination ([`eliminate_points`]) against the serial
//! loop it replaces ([`eliminate_points_serial`]), and the cancellation points
//! inside an iteration of [`solve_lm`].

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::progress::Event;

/// A value in `[-1, 1]` scaled by a power of ten in `10⁻³..10³`, so that a sum
/// taken in another order rounds differently.
fn spread(i: usize, salt: u64) -> f64 {
    let e = (3.0 * jitter(i, salt ^ 0x5eed)).round();
    jitter(i, salt) * 10f64.powf(e)
}

/// The elimination inputs of a synthetic reduced system at observation-block
/// width `CAM_COLS`: two cameras, one with a released five-coefficient spline
/// whose active slots repeat, seven images, and 1,500 points of two to six
/// observations each, some two in one image, in an observation order that is
/// not the points' order, with every seventh point held.
struct Synthetic<const CAM_COLS: usize> {
    pt_obs: Vec<Vec<usize>>,
    img_pts: Vec<Vec<usize>>,
    cp_held: Vec<bool>,
    v_inv: Vec<Matrix3<f64>>,
    g_p: Vec<Vector3<f64>>,
    w_cp: Vec<SMatrix<f64, CAM_COLS, 3>>,
    blocks: Vec<ObsBlocks<CAM_COLS>>,
    obs_ci: Vec<usize>,
    n_shared: usize,
    s: DMatrix<f64>,
    g: DVector<f64>,
}

impl<const CAM_COLS: usize> Synthetic<CAM_COLS> {
    fn new() -> Self {
        let n_im = 7;
        let n_pt = 1500;
        let slot0 = [0, lens_block_width(0)];
        let n_coeffs = [0, 5];
        let n_shared = slot0[1] + lens_block_width(n_coeffs[1]);
        let img_cols = image_block_cols(CAM_COLS);
        let pose_c = CAM_COLS - img_cols;
        let d = n_shared + img_cols * n_im;
        // Observations, (point, image), then shuffled out of point order.
        let mut obs: Vec<(usize, usize)> = Vec::new();
        for p in 0..n_pt {
            let m = 2 + (jitter(p, 1).abs() * 4.99) as usize;
            for k in 0..m {
                obs.push((p, (jitter(7 * p + k, 2).abs() * 6.99) as usize));
            }
        }
        let mut order: Vec<usize> = (0..obs.len()).collect();
        order.sort_by_key(|&k| (jitter(k, 3) * 1e9) as i64);
        let obs: Vec<(usize, usize)> = order.iter().map(|&k| obs[k]).collect();
        let mut pt_obs: Vec<Vec<usize>> = vec![Vec::new(); n_pt];
        for (kk, &(p, _)) in obs.iter().enumerate() {
            pt_obs[p].push(kk);
        }
        let obs_ci: Vec<usize> = obs.iter().map(|&(_, ci)| ci).collect();
        let img_pts = image_points(&pt_obs, &obs_ci, n_im);
        let blocks: Vec<ObsBlocks<CAM_COLS>> = obs
            .iter()
            .enumerate()
            .map(|(kk, &(p, ci))| {
                // Lens columns as `observation_blocks` lays them out, the
                // spline slots of camera 1 on coefficients that repeat.
                let j = ci % 2;
                let mut idx = [slot0[j] + K1_SLOT; CAM_COLS];
                idx[F_SLOT] = slot0[j] + F_SLOT;
                if carries_pp_cols(CAM_COLS) {
                    idx[pose_c - 2] = slot0[j] + pp_slot(n_coeffs[j]);
                    idx[pose_c - 1] = slot0[j] + pp_slot(n_coeffs[j]) + 1;
                }
                if n_coeffs[j] > 0 {
                    for slot in idx.iter_mut().take(pose_c).skip(2) {
                        if *slot == slot0[j] + K1_SLOT {
                            let c = (jitter(kk, 4).abs() * 2.99) as usize;
                            *slot = slot0[j] + BSPLINE_SLOT0 + c;
                        }
                    }
                }
                for (jj, slot) in idx[pose_c..].iter_mut().enumerate() {
                    *slot = n_shared + img_cols * ci + jj;
                }
                ObsBlocks {
                    cp: p,
                    res: Vector2::zeros(),
                    cam_j: SMatrix::zeros(),
                    pt_j: SMatrix::zeros(),
                    idx,
                    ref_cols: Vec::new(),
                }
            })
            .collect();
        // Every fifth row of `W` exactly zero, as a column with no
        // derivative is.
        let w_cp = (0..obs.len())
            .map(|kk| {
                SMatrix::<f64, CAM_COLS, 3>::from_fn(|r, c| {
                    if (kk + r) % 5 == 0 {
                        0.0
                    } else {
                        spread(kk * 64 + r * 3 + c, 5)
                    }
                })
            })
            .collect();
        let v_inv = (0..n_pt)
            .map(|p| Matrix3::from_fn(|r, c| spread(p * 9 + r * 3 + c, 6)))
            .collect();
        let g_p = (0..n_pt)
            .map(|p| Vector3::from_fn(|r, _| spread(p * 3 + r, 7)))
            .collect();
        let cp_held = (0..n_pt).map(|p| p % 7 == 3).collect();
        let s = DMatrix::from_fn(d, d, |r, c| spread(r * d + c, 8));
        let g = DVector::from_fn(d, |r, _| spread(r, 9));
        Self {
            pt_obs,
            img_pts,
            cp_held,
            v_inv,
            g_p,
            w_cp,
            blocks,
            obs_ci,
            n_shared,
            s,
            g,
        }
    }

    fn elimination(&self) -> PointElimination<'_, CAM_COLS> {
        PointElimination {
            pt_obs: &self.pt_obs,
            img_pts: &self.img_pts,
            cp_held: &self.cp_held,
            v_inv: &self.v_inv,
            g_p: &self.g_p,
            w_cp: &self.w_cp,
            w_ref: &[],
            blocks: &self.blocks,
            obs_ci: &self.obs_ci,
            n_shared: self.n_shared,
        }
    }
}

/// The parallel elimination at width `CAM_COLS` writes every entry of the
/// reduced system and its gradient to the bit the serial loop writes, and
/// polls the cancel flag.
fn check_elimination<const CAM_COLS: usize>() {
    let syn = Synthetic::<CAM_COLS>::new();
    let e = syn.elimination();
    let (mut s_serial, mut g_serial) = (syn.s.clone(), syn.g.clone());
    eliminate_points_serial(&e, &mut s_serial, &mut g_serial, &Progress::none()).unwrap();
    let (mut s_par, mut g_par) = (syn.s.clone(), syn.g.clone());
    eliminate_points(&e, &mut s_par, &mut g_par, &Progress::none()).unwrap();
    let d = syn.s.nrows();
    let mut changed = 0;
    for c in 0..d {
        for r in 0..d {
            assert_eq!(
                s_par[(r, c)].to_bits(),
                s_serial[(r, c)].to_bits(),
                "CAM_COLS {CAM_COLS}: S[{r}, {c}] = {} in parallel, {} serially",
                s_par[(r, c)],
                s_serial[(r, c)]
            );
            if s_serial[(r, c)].to_bits() != syn.s[(r, c)].to_bits() {
                changed += 1;
            }
        }
        assert_eq!(
            g_par[c].to_bits(),
            g_serial[c].to_bits(),
            "CAM_COLS {CAM_COLS}: g[{c}]"
        );
    }
    // Every image sees every other through some point, so the elimination
    // reaches nearly all of `S`.
    assert!(changed > d * d / 2, "only {changed} of {} entries", d * d);

    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    let (mut s, mut g) = (syn.s.clone(), syn.g.clone());
    assert!(eliminate_points(&e, &mut s, &mut g, &cancelled).is_err());
    assert!(eliminate_points_serial(&e, &mut s, &mut g, &cancelled).is_err());
}

/// The parallel elimination equals the serial loop to the bit in the base
/// width and in the widest, which carries the spline, principal-point and
/// per-image columns.
#[test]
fn the_parallel_elimination_matches_the_serial_loop() {
    check_elimination::<BASE_CAM_COLS>();
    check_elimination::<BSPLINE_CORR_CAM_COLS>();
}

/// A cancellation that lands inside the damping ladder ends the solve at once
/// as stopped: no rung takes a step, the state comes back as it went in, the
/// iteration reports no cost, and the round is not read as a ladder that found
/// no downhill step.
#[test]
fn a_cancellation_inside_the_ladder_stops_the_round() {
    let mut s = make_scene(6, 40);
    for i in 1..s.quats.len() {
        s.quats[i] = UnitQuaternion::from_scaled_axis(Vector3::new(
            0.02 * jitter(i, 611),
            0.02 * jitter(i, 612),
            0.02 * jitter(i, 613),
        )) * s.quats[i];
    }
    let n_pt = s.points.len();
    let cons = Constraints::all_free(n_pt);
    let kept: Vec<usize> = (0..s.uv.len()).collect();
    let solve = |s: &mut Scene, progress: &Progress<'_>| {
        let mut lenses = vec![Lens::new(
            &s.cam, None, true, false, false, false, false, false, false, false,
        )];
        let mut is_dir = vec![false; n_pt];
        solve_lm::<BASE_CAM_COLS>(
            &mut lenses,
            &vec![0; s.quats.len()],
            &mut [],
            None,
            &mut s.quats,
            &mut s.trans,
            &mut s.points,
            &mut is_dir,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            &kept,
            &cons,
            None,
            1.0,
            60,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            progress,
        )
        .0
    };
    let bits = |s: &Scene| {
        let mut out: Vec<u64> = point_bits(&s.points).concat();
        for (q, t) in s.quats.iter().zip(&s.trans) {
            out.extend(q.coords.iter().chain(t.iter()).map(|v| v.to_bits()));
        }
        out
    };
    // Uncancelled, the solve moves the poses and converges.
    let mut free = s.clone();
    assert_eq!(solve(&mut free, &Progress::none()), RoundEnd::Converged);
    assert!(
        bits(&free) != bits(&s),
        "the uncancelled solve took no step"
    );

    // Cancelled as the first ladder opens.
    let flag = AtomicBool::new(false);
    let ladders = std::sync::atomic::AtomicUsize::new(0);
    let costs = std::sync::atomic::AtomicUsize::new(0);
    let sink = |event: Event<'_>| match event {
        Event::Enter {
            phase: "damping ladder",
            ..
        } => {
            ladders.fetch_add(1, Ordering::Relaxed);
            flag.store(true, Ordering::Relaxed);
        }
        Event::Value {
            name: COST_VALUE, ..
        } => {
            costs.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    };
    let progress = Progress::to(&sink).detailed(true).cancelled_by(&flag);
    let mut cancelled = s.clone();
    assert_eq!(solve(&mut cancelled, &progress), RoundEnd::Stopped);
    assert!(
        bits(&cancelled) == bits(&s),
        "a rung stepped after the cancel"
    );
    assert_eq!(ladders.load(Ordering::Relaxed), 1);
    assert_eq!(costs.load(Ordering::Relaxed), 1, "only the opening cost");
}
