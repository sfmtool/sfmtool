// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The reduced camera system of a rung ([`reduced_system`]): the parallel
//! normal equations against their serial loop, the one-triangle Schur
//! elimination against the full serial elimination it replaced, the blocked
//! Cholesky factorization against LU and its fallback to LU, each one's
//! independence of the thread count, and the cancellation points inside an
//! iteration of [`solve_lm`].

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::progress::Event;

/// A value in `[-1, 1]` scaled by a power of ten in `10⁻³..10³`, so that a sum
/// taken in another order rounds differently.
fn spread(i: usize, salt: u64) -> f64 {
    let e = (3.0 * jitter(i, salt ^ 0x5eed)).round();
    jitter(i, salt) * 10f64.powf(e)
}

/// `f` run on a rayon pool of `threads` threads.
fn on_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// The bits of every entry of `m`, column-major.
fn bits_of(m: &[f64]) -> Vec<u64> {
    m.iter().map(|v| v.to_bits()).collect()
}

/// The elimination inputs of a synthetic reduced system at observation-block
/// width `CAM_COLS`: two cameras, one with a released five-coefficient spline
/// whose active slots repeat, seven images, and 1,500 points of two to six
/// observations each, some two in one image, in an observation order that is
/// not the points' order, with every seventh point held. With `ranged`, every
/// fifth point is a ranged point whose observations carry reference rows on
/// the pose slots of a reference image, sometimes their own.
struct Synthetic<const CAM_COLS: usize> {
    pt_obs: Vec<Vec<usize>>,
    img_pts: Vec<Vec<usize>>,
    img_obs: Vec<Vec<usize>>,
    cp_held: Vec<bool>,
    v_inv: Vec<Matrix3<f64>>,
    g_p: Vec<Vector3<f64>>,
    w_cp: Vec<SMatrix<f64, CAM_COLS, 3>>,
    w_ref: Vec<Vec<(usize, Vector3<f64>)>>,
    blocks: Vec<ObsBlocks<CAM_COLS>>,
    obs_ci: Vec<usize>,
    n_shared: usize,
    s: DMatrix<f64>,
    g: DVector<f64>,
}

impl<const CAM_COLS: usize> Synthetic<CAM_COLS> {
    fn new(ranged: bool) -> Self {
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
        let mut img_obs: Vec<Vec<usize>> = vec![Vec::new(); n_im];
        for (kk, &ci) in obs_ci.iter().enumerate() {
            img_obs[ci].push(kk);
        }
        // A ranged point's reference image, its own observations' image for
        // every third.
        let reference = |p: usize, ci: usize| {
            (ranged && p % 5 == 1).then(|| if p.is_multiple_of(3) { ci } else { p % n_im })
        };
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
                let ref_cols = match reference(p, ci) {
                    Some(r) => (0..POSE_COLS)
                        .map(|jj| {
                            let i = kk * 16 + jj * 2;
                            let col = Vector2::new(spread(i, 11), spread(i + 1, 11));
                            (n_shared + img_cols * r + jj, col)
                        })
                        .collect(),
                    None => Vec::new(),
                };
                ObsBlocks {
                    res: Vector2::new(spread(2 * kk, 12), spread(2 * kk + 1, 12)),
                    cam_j: SMatrix::from_fn(|r, c| spread(kk * 64 + r * 32 + c, 13)),
                    pt_j: SMatrix::zeros(),
                    idx,
                    ref_cols,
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
        let w_ref = if ranged {
            blocks
                .iter()
                .enumerate()
                .map(|(kk, b)| {
                    b.ref_cols
                        .iter()
                        .enumerate()
                        .map(|(jj, &(slot, _))| {
                            let i = kk * 24 + jj * 3;
                            (slot, Vector3::from_fn(|r, _| spread(i + r, 14)))
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        // `V⁻¹` and `S` symmetric, as the solve's are, so that the full
        // elimination is symmetric to within its rounding.
        let v_inv = (0..n_pt)
            .map(|p| Matrix3::from_fn(|r, c| spread(p * 9 + r.max(c) * 3 + r.min(c), 6)))
            .collect();
        let g_p = (0..n_pt)
            .map(|p| Vector3::from_fn(|r, _| spread(p * 3 + r, 7)))
            .collect();
        let cp_held = (0..n_pt).map(|p| p % 7 == 3).collect();
        let s = DMatrix::from_fn(d, d, |r, c| spread(r.max(c) * d + r.min(c), 8));
        let g = DVector::from_fn(d, |r, _| spread(r, 9));
        Self {
            pt_obs,
            img_pts,
            img_obs,
            cp_held,
            v_inv,
            g_p,
            w_cp,
            w_ref,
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
            w_ref: &self.w_ref,
            blocks: &self.blocks,
            obs_ci: &self.obs_ci,
            n_shared: self.n_shared,
        }
    }
}

/// The Schur elimination as one loop over the points, every entry of `S` in
/// both triangles: `S −= W_a V⁻¹ W_bᵀ` for each pair of a point's
/// observations, and the reference rows' terms after them. The elimination
/// the solve ran before [`eliminate_points`] assembled one triangle, and the
/// reference the tests hold that to.
fn eliminate_points_serial<const CAM_COLS: usize>(
    e: &PointElimination<'_, CAM_COLS>,
    s: &mut DMatrix<f64>,
    g_red: &mut DVector<f64>,
) {
    let (v_inv, w_cp, w_ref, blocks) = (e.v_inv, e.w_cp, e.w_ref, e.blocks);
    let has_ranged = !w_ref.is_empty();
    for (p, obs) in e.pt_obs.iter().enumerate() {
        if e.cp_held[p] {
            continue;
        }
        let y = v_inv[p] * e.g_p[p];
        for &a in obs {
            let wa = &w_cp[a];
            let ia = &blocks[a].idx;
            let contrib = wa * y;
            for (r, &ir) in ia.iter().enumerate() {
                g_red[ir] -= contrib[r];
            }
            for &b in obs {
                let m = wa * v_inv[p] * w_cp[b].transpose();
                let ib = &blocks[b].idx;
                for (r, &ir) in ia.iter().enumerate() {
                    for (c, &ic) in ib.iter().enumerate() {
                        s[(ir, ic)] -= m[(r, c)];
                    }
                }
            }
        }
        if has_ranged {
            for &a in obs {
                for &(ir, ra) in &w_ref[a] {
                    let rv: Vector3<f64> = v_inv[p].transpose() * ra;
                    g_red[ir] -= ra.dot(&y);
                    for &b in obs {
                        let ib = &blocks[b].idx;
                        let m = w_cp[b] * rv;
                        for (c, &ic) in ib.iter().enumerate() {
                            s[(ir, ic)] -= m[c];
                        }
                        for &(jc, rb) in &w_ref[b] {
                            s[(ir, jc)] -= rv.dot(&rb);
                        }
                    }
                }
                let wa = &w_cp[a];
                let ia = &blocks[a].idx;
                for &b in obs {
                    for &(jc, rb) in &w_ref[b] {
                        let m = wa * (v_inv[p] * rb);
                        for (r, &ir) in ia.iter().enumerate() {
                            s[(ir, jc)] -= m[r];
                        }
                    }
                }
            }
        }
    }
}

/// The one-triangle elimination at width `CAM_COLS`, mirrored, equals the
/// full serial elimination to within its rounding; it leaves the strict upper
/// triangle as it was; it gives the same bits run to run and on one thread
/// as on many; and it polls the cancel flag.
fn check_elimination<const CAM_COLS: usize>(ranged: bool) {
    let syn = Synthetic::<CAM_COLS>::new(ranged);
    let e = syn.elimination();
    let d = syn.s.nrows();
    let (mut s_full, mut g_full) = (syn.s.clone(), syn.g.clone());
    eliminate_points_serial(&e, &mut s_full, &mut g_full);
    // The sum of the terms' magnitudes in each entry, the scale of its
    // rounding: the serial loop over every input's magnitude, with the point
    // blocks negated so that every term adds.
    let abs_v: Vec<Matrix3<f64>> = syn.v_inv.iter().map(|v| -v.abs()).collect();
    let abs_w: Vec<SMatrix<f64, CAM_COLS, 3>> = syn.w_cp.iter().map(|w| w.abs()).collect();
    let abs_r: Vec<Vec<(usize, Vector3<f64>)>> = syn
        .w_ref
        .iter()
        .map(|r| r.iter().map(|&(i, v)| (i, v.abs())).collect())
        .collect();
    let abs_g: Vec<Vector3<f64>> = syn.g_p.iter().map(|g| g.abs()).collect();
    let abs_e = PointElimination {
        v_inv: &abs_v,
        w_cp: &abs_w,
        w_ref: &abs_r,
        g_p: &abs_g,
        ..syn.elimination()
    };
    let (mut s_mag, mut g_mag) = (syn.s.abs(), syn.g.abs());
    eliminate_points_serial(&abs_e, &mut s_mag, &mut g_mag);

    let run = || {
        let (mut s, mut g) = (syn.s.clone(), syn.g.clone());
        eliminate_points(&e, &mut s, &mut g, &Progress::none()).unwrap();
        (s, g)
    };
    let (s_lower, g_lower) = run();
    // 64 roundings of the largest term an entry sums is far more than a
    // reordered sum of a few hundred terms accrues, and far less than any one
    // term left out or counted twice.
    let tol = |mag: f64| 64.0 * f64::EPSILON * mag;
    let mut mirrored = s_lower.clone();
    mirrored.fill_upper_triangle_with_lower_triangle();
    let mut changed = 0;
    for c in 0..d {
        for r in 0..d {
            if r < c {
                assert_eq!(
                    s_lower[(r, c)].to_bits(),
                    syn.s[(r, c)].to_bits(),
                    "CAM_COLS {CAM_COLS}, ranged {ranged}: upper S[{r}, {c}] was written"
                );
            }
            let diff = (mirrored[(r, c)] - s_full[(r, c)]).abs();
            assert!(
                diff <= tol(s_mag[(r, c)]),
                "CAM_COLS {CAM_COLS}, ranged {ranged}: S[{r}, {c}] = {} mirrored, {} in \
                 full, scale {}",
                mirrored[(r, c)],
                s_full[(r, c)],
                s_mag[(r, c)]
            );
            if s_full[(r, c)].to_bits() != syn.s[(r, c)].to_bits() {
                changed += 1;
            }
        }
        let diff = (g_lower[c] - g_full[c]).abs();
        assert!(
            diff <= tol(g_mag[c]),
            "CAM_COLS {CAM_COLS}, ranged {ranged}: g[{c}] = {} against {}",
            g_lower[c],
            g_full[c]
        );
    }
    // Every image sees every other through some point, so the elimination
    // reaches nearly all of `S`.
    assert!(changed > d * d / 2, "only {changed} of {} entries", d * d);

    // The same bits run to run, and on one thread as on several.
    let (s_again, g_again) = run();
    let (s_one, g_one) = on_threads(1, run);
    let (s_four, g_four) = on_threads(4, run);
    for (s, g) in [(&s_again, &g_again), (&s_one, &g_one), (&s_four, &g_four)] {
        assert!(bits_of(s.as_slice()) == bits_of(s_lower.as_slice()));
        assert!(bits_of(g.as_slice()) == bits_of(g_lower.as_slice()));
    }

    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    let (mut s, mut g) = (syn.s.clone(), syn.g.clone());
    assert!(eliminate_points(&e, &mut s, &mut g, &cancelled).is_err());
}

/// The one-triangle elimination matches the full serial one to rounding, in
/// the base width and in the widest, which carries the spline,
/// principal-point and per-image columns, and with ranged points' reference
/// rows.
#[test]
fn the_one_triangle_elimination_matches_the_full_serial_loop() {
    check_elimination::<BASE_CAM_COLS>(false);
    check_elimination::<BASE_CAM_COLS>(true);
    check_elimination::<BSPLINE_CORR_CAM_COLS>(true);
}

/// The normal equations' camera side as one loop over the observations,
/// the loop [`camera_normal_equations`] splits by columns.
fn normal_equations_serial<const CAM_COLS: usize>(
    blocks: &[ObsBlocks<CAM_COLS>],
    d: usize,
) -> (DMatrix<f64>, DVector<f64>) {
    let mut h_cc = DMatrix::<f64>::zeros(d, d);
    let mut g_c = DVector::<f64>::zeros(d);
    for b in blocks {
        let idx = &b.idx;
        for (a, &ia) in idx.iter().enumerate() {
            g_c[ia] += b.cam_j.column(a).dot(&b.res);
            for (c, &ic) in idx.iter().enumerate() {
                h_cc[(ia, ic)] += b.cam_j.column(a).dot(&b.cam_j.column(c));
            }
        }
        for &(ij, cj) in &b.ref_cols {
            g_c[ij] += cj.dot(&b.res);
            for (a, &ia) in idx.iter().enumerate() {
                let v = cj[0] * b.cam_j[(0, a)] + cj[1] * b.cam_j[(1, a)];
                h_cc[(ia, ij)] += v;
                h_cc[(ij, ia)] += v;
            }
            for &(il, cl) in &b.ref_cols {
                h_cc[(ij, il)] += cj.dot(&cl);
            }
        }
    }
    (h_cc, g_c)
}

/// The parallel normal equations equal the serial loop to the bit, with and
/// without reference columns, on one thread and on several.
fn check_normal_equations<const CAM_COLS: usize>(ranged: bool) {
    let syn = Synthetic::<CAM_COLS>::new(ranged);
    let d = syn.s.nrows();
    let (h_serial, g_serial) = normal_equations_serial(&syn.blocks, d);
    let run = || camera_normal_equations(&syn.blocks, &syn.img_obs, syn.n_shared, d);
    for (h, g) in [run(), on_threads(1, run), on_threads(4, run)] {
        assert!(
            bits_of(h.as_slice()) == bits_of(h_serial.as_slice()),
            "CAM_COLS {CAM_COLS}, ranged {ranged}: JᵀJ"
        );
        assert!(
            bits_of(g.as_slice()) == bits_of(g_serial.as_slice()),
            "CAM_COLS {CAM_COLS}, ranged {ranged}: Jᵀr"
        );
    }
    let nonzero = h_serial.iter().filter(|&&v| v != 0.0).count();
    assert!(nonzero > d * 2, "only {nonzero} entries of JᵀJ");
}

#[test]
fn the_parallel_normal_equations_match_the_serial_loop() {
    check_normal_equations::<BASE_CAM_COLS>(false);
    check_normal_equations::<BASE_CAM_COLS>(true);
    check_normal_equations::<BSPLINE_CORR_CAM_COLS>(true);
}

/// A symmetric positive definite matrix of `n` columns, `B Bᵀ / n + I` with
/// `B` uniform in `[-1, 1]`, mirrored so that it is symmetric to the bit; its
/// condition number is in the hundreds.
fn spd(n: usize) -> DMatrix<f64> {
    let b = DMatrix::from_fn(n, n, |r, c| jitter(r * n + c, 21));
    let mut s = &b * b.transpose() / n as f64 + DMatrix::identity(n, n);
    s.fill_upper_triangle_with_lower_triangle();
    s
}

/// `m` with its strict upper triangle overwritten by `garbage`, which a
/// solve that reads only the lower triangle never sees.
fn lower_only(m: &DMatrix<f64>, garbage: f64) -> DMatrix<f64> {
    DMatrix::from_fn(m.nrows(), m.ncols(), |r, c| {
        if r < c {
            garbage
        } else {
            m[(r, c)]
        }
    })
}

/// The blocked Cholesky solve of a positive definite system across three
/// tiles agrees with LU on the full matrix to within the system's rounding,
/// reads only the lower triangle, and gives the same bits on one thread as on
/// several.
#[test]
fn the_cholesky_solve_matches_lu_on_a_positive_definite_system() {
    let n = 2 * reduced_system::CHOLESKY_TILE + 44;
    let s = spd(n);
    let g = DVector::from_fn(n, |r, _| jitter(r, 22));
    let x_lu = s.clone().lu().solve(&(-&g)).unwrap();

    // The factor goes through the Cholesky path, and `L Lᵀ` is `S`.
    let mut l = lower_only(&s, f64::NAN);
    assert!(reduced_system::cholesky_in_place(&mut l, &Progress::none()).unwrap());
    let l = l.lower_triangle();
    let rebuilt = &l * l.transpose();
    let err = (&rebuilt - &s).amax() / s.amax();
    assert!(err < 1e-14, "‖L Lᵀ − S‖ / ‖S‖ = {err:e}");

    let solve = || solve_reduced(&lower_only(&s, f64::NAN), &g, &Progress::none());
    let x = solve().unwrap().unwrap();
    let rel = (&x - &x_lu).norm() / x_lu.norm();
    assert!(rel < 1e-13, "‖x − x_LU‖ / ‖x_LU‖ = {rel:e}");

    let x_one = on_threads(1, solve).unwrap().unwrap();
    let x_four = on_threads(4, solve).unwrap().unwrap();
    assert!(bits_of(x_one.as_slice()) == bits_of(x.as_slice()));
    assert!(bits_of(x_four.as_slice()) == bits_of(x.as_slice()));

    // A cancel lands before the first panel.
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    let mut a = s.clone();
    assert!(reduced_system::cholesky_in_place(&mut a, &cancelled).is_err());
    assert!(solve_reduced(&s, &g, &cancelled).is_err());
}

/// A symmetric matrix that is not positive definite, with a negative
/// eigenvalue that shows only in the second tile, fails the Cholesky
/// factorization, and the solve falls back to LU on the mirrored matrix,
/// which solves it.
#[test]
fn the_cholesky_solve_falls_back_to_lu_when_not_positive_definite() {
    let n = reduced_system::CHOLESKY_TILE + 40;
    let mut s = spd(n);
    let k = reduced_system::CHOLESKY_TILE + 7;
    s[(k, k)] = -3.0;
    let g = DVector::from_fn(n, |r, _| jitter(r, 23));
    let mut a = s.clone();
    assert!(!reduced_system::cholesky_in_place(&mut a, &Progress::none()).unwrap());

    let x = solve_reduced(&lower_only(&s, 1e300), &g, &Progress::none())
        .unwrap()
        .expect("the LU fallback solves an invertible system");
    let x_lu = s.clone().lu().solve(&(-&g)).unwrap();
    assert!(bits_of(x.as_slice()) == bits_of(x_lu.as_slice()));
    let residual = (&s * &x + &g).norm() / g.norm();
    assert!(residual < 1e-10, "‖S x + g‖ / ‖g‖ = {residual:e}");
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
    // Uncancelled, the solve moves the poses and converges, to the same bits
    // on one thread as on several.
    let mut free = s.clone();
    assert_eq!(solve(&mut free, &Progress::none()), RoundEnd::Converged);
    assert!(
        bits(&free) != bits(&s),
        "the uncancelled solve took no step"
    );
    let mut one = s.clone();
    assert_eq!(
        on_threads(1, || solve(&mut one, &Progress::none())),
        RoundEnd::Converged
    );
    assert!(bits(&one) == bits(&free), "one thread solved differently");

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
