// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Levenberg–Marquardt fit [`grown_plane_normal`](super::grown_plane_normal)
//! runs at every stage, the objectives it fits, and the information a fit
//! carries about the tilt.
//!
//! Every objective is a score to maximise, a ZNCC or a weighted mean of
//! ZNCCs, and a residual frozen at the current parameters whose sum of squares
//! is `2 · (1 − score)` there ([`Block`]): the samples, the channels and the
//! cells' robust weights are fixed at the linearisation point, and only the
//! view's samples move with the parameters (both views' in the pair fit, which
//! normalises both again at every evaluation). The Jacobian is analytic, read
//! at the render the residual was frozen at: a sample's value moves with an
//! image shift by its image gradient, and with the tilt by that gradient
//! times how its pixel moves as the plane turns, and both go through the
//! block's normalisation by the chain rule ([`Block::add_derivative`]), so a
//! Jacobian costs no render. The fit's steps and the information about the
//! tilt both read the gradient from the level's Sobel gradient images
//! ([`GradientRead::Sobel`]), which is continuous across pixel edges and is
//! the slope of the photograph averaged over about two pixels. A step is
//! kept only when the true score, read again from a fresh render, rises;
//! otherwise the damping grows and the step is tried again, and a stage that
//! cannot rise keeps the parameters it was given. The render that scores a
//! kept step also gives the residual the next iteration linearises at, so a
//! kept point is rendered once. A fit stops once a kept step raises the score
//! by less than `min_improvement`, or by less than [`MIN_RELATIVE_GAIN`] of
//! what its first kept step raised it.

use nalgebra::{DMatrix, DVector, Matrix2};

use crate::progress::Progress;

use super::render::{
    robust_score, textured, zncc, Block, GradientRead, Gradients, Samples, ViewRender,
};

/// The largest change of the tilt a fit's first step may make, tilt units: a
/// step past it is scaled back, so that the fit starts by moving the plane in
/// steps no larger than about six degrees and stays near the basin it started
/// in.
pub(super) const MAX_TILT_STEP: f64 = 0.1;

/// The largest the tilt cap of a fit whose tilt is free grows to, tilt units.
/// After a kept step that the tilt cap shortened, the cap doubles, up to this:
/// the Gauss–Newton step often overshoots the first cap many times over,
/// and a fit held to it walks towards the optimum at the cap, some to the
/// iteration limit. On the three ground truths the growing cap made 4.5% to 27%
/// fewer iterations and took 1% to 12% less time, with every mean error
/// unchanged or lower; a cap of 0.4 saved less work on all three and
/// raised the Seoul bull's mean error.
pub(super) const MAX_GROWN_TILT_STEP: f64 = 0.8;

/// The largest change of a shift one step may make, image px.
pub(super) const MAX_SHIFT_STEP_PX: f64 = 2.0;

/// How many damped steps one iteration tries before the fit gives up. More
/// than half of all fits end on an iteration that cannot rise, and each try
/// costs a render; three tries kept the quality that eight gave on the
/// ground-truth sweep.
pub(super) const DAMPING_TRIES: u32 = 3;

/// A fit stops once a kept step raises the score by less than this share of
/// what the fit's first kept step raised it. A step is kept only when the
/// score rises, so the first step's gain is positive, and the rule first
/// applies to the second step: a fit whose first step does nearly all the
/// work stops after its second. On the ground-truth sweep, run alone, it took
/// 9% less time than three damping tries without it and still had 55 of the
/// 63 judged points right, as they did.
pub(super) const MIN_RELATIVE_GAIN: f64 = 0.01;

/// How a fit iterates.
#[derive(Debug, Clone, Copy)]
pub(super) struct Iteration {
    pub(super) max_iterations: u32,
    pub(super) damping: f64,
    pub(super) min_improvement: f64,
    /// The radius, in tilt units, of the disc about `(0, 0)` every trial
    /// point's tilt is kept in: a trial tilt outside it is moved radially
    /// back onto its edge before it is rendered. `None` for no disc. A fit
    /// with the tilt held has no tilt entries and ignores it.
    pub(super) disc: Option<f64>,
}

/// The disc radius, in tilt units, that keeps a stage within `cap_deg` of
/// the plane it began at, `tan(cap)`; `None` for a cap that is not finite.
pub(super) fn disc_of(cap_deg: f64) -> Option<f64> {
    cap_deg.is_finite().then(|| cap_deg.to_radians().tan())
}

/// The angle between two unit normals, degrees, read as `atan2(|a × b|, a·b)`
/// so that a turn of a few nanoradians is not rounded to zero.
pub(in crate::bench::normal) fn angle_deg(
    a: nalgebra::Vector3<f64>,
    b: nalgebra::Vector3<f64>,
) -> f64 {
    a.cross(&b).norm().atan2(a.dot(&b)).to_degrees()
}

/// The cap of each whole-grid round of a growth or a pair, and when the
/// rounds stop: a pure function of the rounds' turns, so that it is tested
/// without a photograph.
///
/// The first round's cap is the one given. After each round from the second
/// on, the cap halves when the round's turn vector, the difference of the
/// normals it ended and began at, points against the previous round's
/// (`d_r · d_{r−1} < 0`). The rounds stop after a round when the next cap
/// would be under `min_cap_deg`, when the round turned less than half of
/// `min_cap_deg`, or when `max_rounds` rounds have run.
#[derive(Debug, Clone)]
pub(super) struct Rounds {
    cap_deg: f64,
    min_cap_deg: f64,
    max_rounds: u32,
    run: u32,
    last: Option<nalgebra::Vector3<f64>>,
}

impl Rounds {
    pub(super) fn new(cap_deg: f64, min_cap_deg: f64, max_rounds: u32) -> Self {
        Rounds {
            cap_deg,
            min_cap_deg,
            max_rounds,
            run: 0,
            last: None,
        }
    }

    /// The cap the next round is fitted under, degrees.
    pub(super) fn cap_deg(&self) -> f64 {
        self.cap_deg
    }

    /// Record a round that turned `turn_deg` degrees along the turn vector
    /// `turn`; whether another round runs.
    pub(super) fn after(&mut self, turn_deg: f64, turn: nalgebra::Vector3<f64>) -> bool {
        self.run += 1;
        if self.last.is_some_and(|last| turn.dot(&last) < 0.0) {
            self.cap_deg /= 2.0;
        }
        self.last = Some(turn);
        !(self.cap_deg < self.min_cap_deg
            || turn_deg.is_nan()
            || turn_deg < 0.5 * self.min_cap_deg
            || self.run >= self.max_rounds)
    }
}

/// A residual frozen at a point, and its value there.
pub(super) type Linearised<F> = (F, Vec<f64>);

/// An objective over a parameter vector whose first
/// [`tilt_entries`](Objective::tilt_entries) entries are a tilt and whose
/// others are shifts in image px.
pub(super) trait Objective {
    type Frozen;

    /// How many of the parameters are the tilt: two when the fit moves the
    /// plane, none when it holds the tilt and fits a shift alone. The step
    /// caps read it, so a shift is capped as a shift.
    fn tilt_entries(&self) -> usize;

    /// The score at `p`, higher better, the residual frozen there and that
    /// residual's value at `p`, read from the same render as the score; no
    /// frozen residual where nothing can be read. The value is the one
    /// `residuals`, a test-only method, gives at `p`, bit for bit.
    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<Self::Frozen>>);

    /// The frozen residual read at `p`, from a render of its own. The fit
    /// itself never calls it; it is what [`forward_difference`] differences.
    #[cfg(test)]
    fn residuals(&self, frozen: &Self::Frozen, p: &[f64], out: &mut Vec<f64>);

    /// The Jacobian of the frozen residual at `p`, the point it was frozen
    /// at, whose residual is `r0`, with each sample's image gradient read as
    /// `read` says: one row per entry of `r0`, one column per parameter.
    fn jacobian(
        &self,
        frozen: &Self::Frozen,
        p: &[f64],
        r0: &[f64],
        read: GradientRead,
    ) -> DMatrix<f64>;
}

/// The forward-difference Jacobian of `objective`'s frozen residual at `p`,
/// whose residual is `r0`, with step `steps[i]` for parameter `i`: one render
/// per parameter. The check the analytic Jacobians are tested against.
#[cfg(test)]
pub(super) fn forward_difference<O: Objective>(
    objective: &O,
    frozen: &O::Frozen,
    p: &[f64],
    r0: &[f64],
    steps: &[f64],
) -> DMatrix<f64> {
    let mut j = DMatrix::zeros(r0.len(), p.len());
    let mut r = Vec::with_capacity(r0.len());
    for (i, &h) in steps.iter().enumerate() {
        let mut q = p.to_vec();
        q[i] += h;
        r.clear();
        objective.residuals(frozen, &q, &mut r);
        for (row, (a, b)) in r.iter().zip(r0).enumerate() {
            j[(row, i)] = (a - b) / h;
        }
    }
    j
}

/// How sample `k`'s value in channel `c` of a view moves with the fit's
/// parameters, written to `out`: through `pixel`, how its pixel moves with
/// the tilt, into the first two entries when the tilt is free, then through
/// its gradient alone into the next two when the view's shift is free, since
/// a shift moves the pixel by itself.
fn value_derivative(
    gradients: &Gradients,
    pixel: Option<&[[[f64; 2]; 2]]>,
    shift_from: Option<usize>,
    k: usize,
    c: usize,
    out: &mut [f64],
) {
    let g = gradients.at(k, c);
    if let Some(pixel) = pixel {
        let m = pixel[k];
        out[0] = g[0] * m[0][0] + g[1] * m[1][0];
        out[1] = g[0] * m[0][1] + g[1] * m[1][1];
    }
    if let Some(i) = shift_from {
        out[i] = g[0];
        out[i + 1] = g[1];
    }
}

/// Fit `objective` from `p0`; the parameters reached, their score and how
/// many steps were taken. The score never falls below the start's. The fit
/// stops after a kept step that gains less than `it.min_improvement`, or less
/// than [`MIN_RELATIVE_GAIN`] of the first kept step's gain. A step is
/// scaled back to the tilt cap, which starts at [`MAX_TILT_STEP`] and, in a
/// fit whose tilt is free, doubles after each kept step it shortened, up to
/// [`MAX_GROWN_TILT_STEP`]. With a disc (`it.disc`), the point the capped
/// step reaches then has its tilt moved radially onto the disc's edge when
/// it lies outside, its shift left as the step put it; a step shortened by
/// the disc alone does not double the tilt cap. A cancel on `progress` ends
/// the fit where it is, and every caller looks for it before it returns.
pub(super) fn maximise<O: Objective>(
    objective: &O,
    p0: &[f64],
    it: &Iteration,
    progress: &Progress<'_>,
) -> (Vec<f64>, f64, u32) {
    let mut p = p0.to_vec();
    let (mut score, mut frozen) = objective.freeze(&p);
    let mut damping = it.damping;
    let mut taken = 0;
    let mut first_gain = None;
    // Only a fit whose tilt is free has tilt entries, and only its tilt cap
    // grows.
    let tilt_entries = objective.tilt_entries();
    let mut tilt_cap = MAX_TILT_STEP;
    for _ in 0..it.max_iterations {
        if progress.is_cancelled() {
            break;
        }
        let Some((fz, r0)) = frozen.as_ref() else {
            break;
        };
        if r0.is_empty() {
            break;
        }
        let j = objective.jacobian(fz, &p, r0, GradientRead::Sobel);
        if progress.is_cancelled() {
            break;
        }
        let a = j.tr_mul(&j);
        let g = j.tr_mul(&DVector::from_column_slice(r0));
        let mut accepted = None;
        for _ in 0..DAMPING_TRIES {
            if progress.is_cancelled() {
                break;
            }
            let Some(delta) = damped_step(&a, &g, damping) else {
                damping *= 10.0;
                continue;
            };
            let tilt_capped = delta.iter().take(tilt_entries).any(|d| d.abs() > tilt_cap);
            let mut q: Vec<f64> = p
                .iter()
                .zip(capped(delta, tilt_entries, tilt_cap).iter())
                .map(|(x, d)| x + d)
                .collect();
            if let (2, Some(radius)) = (tilt_entries, it.disc) {
                onto_disc(&mut q, radius);
            }
            let (s, f) = objective.freeze(&q);
            if s > score + 1e-12 {
                damping = (damping / 10.0).max(1e-9);
                if tilt_capped {
                    tilt_cap = (2.0 * tilt_cap).min(MAX_GROWN_TILT_STEP);
                }
                accepted = Some((q, s, f));
                break;
            }
            damping *= 10.0;
        }
        let Some((q, s, f)) = accepted else {
            break;
        };
        let gain = s - score;
        (p, score, frozen) = (q, s, f);
        taken += 1;
        let first = *first_gain.get_or_insert(gain);
        if gain < it.min_improvement || gain < MIN_RELATIVE_GAIN * first {
            break;
        }
    }
    (p, score, taken)
}

/// The Levenberg–Marquardt step `−(A + λ·diag(A))⁻¹ g`, with a small floor on
/// the diagonal so a parameter the residual does not see stays put.
fn damped_step(a: &DMatrix<f64>, g: &DVector<f64>, damping: f64) -> Option<DVector<f64>> {
    let mut m = a.clone();
    let scale = (0..a.nrows())
        .map(|i| a[(i, i)])
        .fold(0.0, f64::max)
        .max(1e-12);
    for i in 0..a.nrows() {
        m[(i, i)] += damping * a[(i, i)] + 1e-9 * scale;
    }
    let step = m.cholesky()?.solve(&(-g));
    step.iter().all(|v| v.is_finite()).then_some(step)
}

/// The tilt `(p[0], p[1])` moved radially onto the edge of the disc of
/// `radius` about `(0, 0)` where it lies outside it.
fn onto_disc(p: &mut [f64], radius: f64) {
    let length = p[0].hypot(p[1]);
    if length > radius {
        let factor = radius / length;
        p[0] *= factor;
        p[1] *= factor;
    }
}

/// `delta` scaled back so that no tilt entry, one of the first
/// `tilt_entries`, moves more than `tilt_cap` and no shift entry more than
/// [`MAX_SHIFT_STEP_PX`].
fn capped(delta: DVector<f64>, tilt_entries: usize, tilt_cap: f64) -> DVector<f64> {
    let mut factor: f64 = 1.0;
    for (i, d) in delta.iter().enumerate() {
        let cap = if i < tilt_entries {
            tilt_cap
        } else {
            MAX_SHIFT_STEP_PX
        };
        if d.abs() > cap {
            factor = factor.min(cap / d.abs());
        }
    }
    delta * factor
}

/// The information the objective carries about the tilt at `p`: the normal
/// matrix `JᵀJ` of its frozen residual with every shift eliminated (the
/// Schur complement), which is minus the Hessian of the score in the tilt
/// with the shifts fitted again; zero where nothing can be read.
pub(super) fn tilt_information<O: Objective>(objective: &O, p: &[f64]) -> Matrix2<f64> {
    normal_matrix(objective, p).map_or_else(Matrix2::zeros, |n| schur_tilt(&n))
}

/// The tilt block of `n` with the other parameters eliminated:
/// `N_tt − N_ts N_ss⁻¹ N_st`, symmetrised, its negative eigenvalues set to 0.
pub(in crate::bench::normal) fn schur_tilt(n: &DMatrix<f64>) -> Matrix2<f64> {
    let k = n.nrows();
    let ntt = Matrix2::new(n[(0, 0)], n[(0, 1)], n[(1, 0)], n[(1, 1)]);
    let info = if k > 2 {
        let nss = n.view((2, 2), (k - 2, k - 2)).into_owned();
        let nst = n.view((2, 0), (k - 2, 2)).into_owned();
        let scale = (0..k - 2)
            .map(|i| nss[(i, i)])
            .fold(0.0, f64::max)
            .max(1e-12);
        let mut reg = nss.clone();
        for i in 0..k - 2 {
            reg[(i, i)] += 1e-12 * scale;
        }
        match reg.cholesky() {
            Some(chol) => {
                let x = chol.solve(&nst);
                let t = nst.transpose() * x;
                ntt - Matrix2::new(t[(0, 0)], t[(0, 1)], t[(1, 0)], t[(1, 1)])
            }
            None => ntt,
        }
    } else {
        ntt
    };
    let sym = (info + info.transpose()) * 0.5;
    let eigen = sym.symmetric_eigen();
    let clipped = eigen.eigenvalues.map(|v| v.max(0.0));
    eigen.eigenvectors * Matrix2::from_diagonal(&clipped) * eigen.eigenvectors.transpose()
}

/// What one view's fit reads: a window's plain ZNCC, or the whole grid's
/// robust cell score.
#[derive(Clone)]
pub(super) enum Reading {
    /// The mean-channel ZNCC over these samples.
    Window(Vec<usize>),
    /// The robust score over the grid's live cells.
    Grid,
}

/// One view against the reference: parameters `[a, b, sx, sy]`, or
/// `[sx, sy]` with the tilt held at `held`.
pub(super) struct ViewFit<'r, 'g, 'a> {
    pub(super) render: &'r ViewRender<'g, 'a>,
    pub(super) reference: &'r Samples,
    /// Which reference cells are textured, for [`Reading::Grid`].
    pub(super) live: &'r [bool; 9],
    pub(super) reading: Reading,
    pub(super) held: Option<[f64; 2]>,
    pub(super) min_coverage: f64,
}

impl ViewFit<'_, '_, '_> {
    /// The tilt and shift `p` stands for.
    fn split(&self, p: &[f64]) -> ([f64; 2], [f64; 2]) {
        match self.held {
            Some(tilt) => (tilt, [p[0], p[1]]),
            None => ([p[0], p[1]], [p[2], p[3]]),
        }
    }

    /// The samples this fit renders.
    fn rows(&self) -> Vec<usize> {
        match &self.reading {
            Reading::Window(rows) => rows.clone(),
            Reading::Grid => self.render.grid.all(),
        }
    }

    /// The score at `tilt` and `shift`; `−1`, with no render, for a plane at
    /// or past 90° from the starting normal ([`Grid::faces_start`](super::render::Grid::faces_start)).
    pub(super) fn score_at(&self, tilt: [f64; 2], shift: [f64; 2]) -> f64 {
        if !self.render.grid.faces_start(tilt) {
            return -1.0;
        }
        let samples = self.render.render(tilt, shift, &self.rows());
        self.score_of(&samples).0
    }

    /// The score of `samples`, with each cell's robust weight for
    /// [`Reading::Grid`].
    fn score_of(&self, samples: &Samples) -> (f64, [f64; 9]) {
        match &self.reading {
            Reading::Window(rows) => (
                zncc(self.reference, samples, rows, self.min_coverage),
                [0.0; 9],
            ),
            Reading::Grid => {
                let cells = cell_znccs(
                    self.render,
                    self.reference,
                    self.live,
                    samples,
                    self.min_coverage,
                );
                robust_score(&cells)
            }
        }
    }
}

/// Each cell's ZNCC in `samples`, `None` for a cell the reference is flat in.
pub(super) fn cell_znccs(
    render: &ViewRender<'_, '_>,
    reference: &Samples,
    live: &[bool; 9],
    samples: &Samples,
    min_coverage: f64,
) -> [Option<f64>; 9] {
    std::array::from_fn(|k| {
        live[k].then(|| zncc(reference, samples, &render.grid.cells[k], min_coverage))
    })
}

/// Which of the grid's cells the reference is textured in.
pub(super) fn live_cells(render_cells: &[Vec<usize>; 9], reference: &Samples) -> [bool; 9] {
    std::array::from_fn(|k| textured(reference, &render_cells[k]))
}

/// A view's residual frozen at one render: its blocks, and the render's
/// samples, which the Jacobian there normalises through.
pub(super) struct ViewFrozen {
    blocks: Vec<Block>,
    samples: Samples,
}

impl Objective for ViewFit<'_, '_, '_> {
    type Frozen = ViewFrozen;

    fn tilt_entries(&self) -> usize {
        if self.held.is_some() {
            0
        } else {
            2
        }
    }

    /// A trial plane at or past 90° from the starting normal scores `−1`
    /// with nothing to linearise, so no step keeps it.
    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<ViewFrozen>>) {
        let (tilt, shift) = self.split(p);
        if !self.render.grid.faces_start(tilt) {
            return (-1.0, None);
        }
        let samples = self.render.render(tilt, shift, &self.rows());
        let (score, weights) = self.score_of(&samples);
        let blocks: Vec<Block> = match &self.reading {
            Reading::Window(rows) => {
                Block::freeze(self.reference, &samples, rows, 1.0, self.min_coverage)
                    .into_iter()
                    .collect()
            }
            Reading::Grid => {
                let total: f64 = weights.iter().sum();
                if total <= 0.0 {
                    Vec::new()
                } else {
                    (0..9)
                        .filter(|&k| weights[k] > 0.0)
                        .filter_map(|k| {
                            Block::freeze(
                                self.reference,
                                &samples,
                                &self.render.grid.cells[k],
                                weights[k] / total,
                                self.min_coverage,
                            )
                        })
                        .collect()
                }
            }
        };
        if blocks.is_empty() {
            return (score, None);
        }
        let mut r0 = Vec::new();
        for block in &blocks {
            block.residuals(&samples, &mut r0);
        }
        let frozen = ViewFrozen { blocks, samples };
        (score, Some((frozen, r0)))
    }

    #[cfg(test)]
    fn residuals(&self, frozen: &ViewFrozen, p: &[f64], out: &mut Vec<f64>) {
        let (tilt, shift) = self.split(p);
        let samples = self.render.render(tilt, shift, &self.rows());
        for block in &frozen.blocks {
            block.residuals(&samples, out);
        }
    }

    /// The view's samples move with the shift by their gradient and, when
    /// the tilt is free, with the tilt by their gradient through how their
    /// pixels move; the reference is fixed, so the residual moves as minus
    /// the view's normalised samples.
    fn jacobian(
        &self,
        frozen: &ViewFrozen,
        p: &[f64],
        r0: &[f64],
        read: GradientRead,
    ) -> DMatrix<f64> {
        let (tilt, shift) = self.split(p);
        let gradients = self.render.gradients(tilt, shift, &self.rows(), read);
        let pixel = self
            .held
            .is_none()
            .then(|| self.render.pixel_tilt_derivatives(tilt, &self.rows()));
        let shift_from = Some(if self.held.is_some() { 0 } else { 2 });
        let mut j = DMatrix::zeros(r0.len(), p.len());
        let mut row = 0;
        for block in &frozen.blocks {
            row += block.add_derivative(
                &frozen.samples,
                -1.0,
                |k, c, out| value_derivative(&gradients, pixel.as_deref(), shift_from, k, c, out),
                &mut j,
                row,
            );
        }
        j
    }
}

/// Two views against each other through one plane: parameters `[a, b, rx,
/// ry]`, the first view at its held shift and the second at its held shift
/// plus the relative shift `(rx, ry)`. The score is the robust cell score of
/// the ZNCC between the two renders over the cells the reference is textured
/// in. Both renders move with the tilt, so the residual normalises both sides
/// afresh at every evaluation; only the samples, channels and cell weights
/// are frozen.
pub(super) struct PairFit<'r, 'g, 'a> {
    pub(super) first: &'r ViewRender<'g, 'a>,
    pub(super) second: &'r ViewRender<'g, 'a>,
    pub(super) live: &'r [bool; 9],
    /// Each view's shift against the reference, held, image px.
    pub(super) shifts: [[f64; 2]; 2],
    pub(super) min_coverage: f64,
}

impl PairFit<'_, '_, '_> {
    /// The second view's shift at `p`: its held shift plus the relative
    /// shift.
    fn second_shift(&self, p: &[f64]) -> [f64; 2] {
        [self.shifts[1][0] + p[2], self.shifts[1][1] + p[3]]
    }

    /// Both views' renders over the whole grid at `p`.
    fn renders(&self, p: &[f64]) -> (Samples, Samples) {
        let tilt = [p[0], p[1]];
        let rows = self.first.grid.all();
        let a = self.first.render(tilt, self.shifts[0], &rows);
        let b = self.second.render(tilt, self.second_shift(p), &rows);
        (a, b)
    }

    /// The robust score of `a` against `b` and each cell's weight.
    fn score_of(&self, a: &Samples, b: &Samples) -> (f64, [f64; 9]) {
        let cells: [Option<f64>; 9] = std::array::from_fn(|k| {
            self.live[k].then(|| zncc(a, b, &self.first.grid.cells[k], self.min_coverage))
        });
        robust_score(&cells)
    }
}

/// A pair's residual frozen at one render of each view: its blocks, and each
/// render's samples.
pub(super) struct PairFrozen {
    blocks: Vec<Block>,
    first: Samples,
    second: Samples,
}

impl Objective for PairFit<'_, '_, '_> {
    type Frozen = PairFrozen;

    fn tilt_entries(&self) -> usize {
        2
    }

    /// A trial plane at or past 90° from the starting normal scores `−1`
    /// with nothing to linearise, so no step keeps it.
    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<PairFrozen>>) {
        if !self.first.grid.faces_start([p[0], p[1]]) {
            return (-1.0, None);
        }
        let (first, second) = self.renders(p);
        let (a, b) = (&first, &second);
        let (score, weights) = self.score_of(a, b);
        let total: f64 = weights.iter().sum();
        let blocks: Vec<Block> = if total <= 0.0 {
            Vec::new()
        } else {
            (0..9)
                .filter(|&k| weights[k] > 0.0)
                .filter_map(|k| {
                    Block::freeze(
                        a,
                        b,
                        &self.first.grid.cells[k],
                        weights[k] / total,
                        self.min_coverage,
                    )
                })
                .collect()
        };
        if blocks.is_empty() {
            return (score, None);
        }
        let mut r0 = Vec::new();
        for block in &blocks {
            block.pair_residuals(a, b, &mut r0);
        }
        let frozen = PairFrozen {
            blocks,
            first,
            second,
        };
        (score, Some((frozen, r0)))
    }

    #[cfg(test)]
    fn residuals(&self, frozen: &PairFrozen, p: &[f64], out: &mut Vec<f64>) {
        let (a, b) = self.renders(p);
        for block in &frozen.blocks {
            block.pair_residuals(&a, &b, out);
        }
    }

    /// Both renders move with the tilt and only the second with the
    /// relative shift; the residual is the first's normalised samples less
    /// the second's, each normalised over the block afresh.
    fn jacobian(
        &self,
        frozen: &PairFrozen,
        p: &[f64],
        r0: &[f64],
        read: GradientRead,
    ) -> DMatrix<f64> {
        let tilt = [p[0], p[1]];
        let rows = self.first.grid.all();
        let first_gradients = self.first.gradients(tilt, self.shifts[0], &rows, read);
        let second_gradients = self
            .second
            .gradients(tilt, self.second_shift(p), &rows, read);
        let first_pixel = self.first.pixel_tilt_derivatives(tilt, &rows);
        let second_pixel = self.second.pixel_tilt_derivatives(tilt, &rows);
        let mut j = DMatrix::zeros(r0.len(), p.len());
        let mut row = 0;
        for block in &frozen.blocks {
            block.add_derivative(
                &frozen.first,
                1.0,
                |k, c, out| value_derivative(&first_gradients, Some(&first_pixel), None, k, c, out),
                &mut j,
                row,
            );
            row += block.add_derivative(
                &frozen.second,
                -1.0,
                |k, c, out| {
                    value_derivative(&second_gradients, Some(&second_pixel), Some(2), k, c, out)
                },
                &mut j,
                row,
            );
        }
        j
    }
}

/// The normal matrix `JᵀJ` of `objective`'s frozen residual at `p`, over every
/// parameter, with the Sobel gradient the fit's steps use as each sample's
/// gradient ([`GradientRead::Sobel`]); `None` where nothing can be read.
pub(super) fn normal_matrix<O: Objective>(objective: &O, p: &[f64]) -> Option<DMatrix<f64>> {
    score_and_normal_matrix(objective, p).1
}

/// `objective`'s score at `p` and the normal matrix of its residual frozen
/// there ([`normal_matrix`]), both from one render.
pub(super) fn score_and_normal_matrix<O: Objective>(
    objective: &O,
    p: &[f64],
) -> (f64, Option<DMatrix<f64>>) {
    let (score, frozen) = objective.freeze(p);
    let Some((fz, r0)) = frozen else {
        return (score, None);
    };
    if r0.is_empty() {
        return (score, None);
    }
    let j = objective.jacobian(&fz, p, &r0, GradientRead::Sobel);
    (score, Some(j.tr_mul(&j)))
}

/// The information `information`, about the tilt of a grid's own frame,
/// carried into the starting frame's tilt by the chart's Jacobian `j`
/// ([`Grid::start_chart_jacobian`](super::render::Grid::start_chart_jacobian)): `J⁻ᵀ · I · J⁻¹`, the information a tilt
/// change `δ` of the starting chart carries to first order, since `δ` is
/// `J⁻¹ δ` in the grid's frame. Zero where `j` cannot be inverted.
pub(super) fn carried_information(information: &Matrix2<f64>, j: &Matrix2<f64>) -> Matrix2<f64> {
    match j.try_inverse() {
        Some(inverse) if inverse.iter().all(|v| v.is_finite()) => {
            let carried = inverse.transpose() * information * inverse;
            (carried + carried.transpose()) * 0.5
        }
        _ => Matrix2::zeros(),
    }
}

/// How the shifts of a fit whose normal matrix is `n`, over `[a, b, s…]`,
/// move when the tilt moves by `dt` and the shifts are fitted again:
/// `−N_ss⁻¹ N_st · dt`, the Gauss–Newton minimiser of the shifts at the new
/// tilt. Zero where `N_ss` cannot be inverted.
pub(super) fn shift_response(n: &DMatrix<f64>, dt: [f64; 2]) -> Vec<f64> {
    let k = n.nrows();
    if k <= 2 {
        return Vec::new();
    }
    let nss = n.view((2, 2), (k - 2, k - 2)).into_owned();
    let nst = n.view((2, 0), (k - 2, 2)).into_owned();
    let scale = (0..k - 2)
        .map(|i| nss[(i, i)])
        .fold(0.0, f64::max)
        .max(1e-12);
    let mut reg = nss;
    for i in 0..k - 2 {
        reg[(i, i)] += 1e-12 * scale;
    }
    match reg.cholesky() {
        Some(chol) => {
            let rhs = nst * DVector::from_column_slice(&dt);
            let x = chol.solve(&rhs);
            x.iter().map(|v| -v).collect()
        }
        None => vec![0.0; k - 2],
    }
}

/// Several views against the reference through one plane: parameters
/// `[a, b, s₀x, s₀y, s₁x, s₁y, …]`, the tilt and one shift per view, each
/// view's samples at its own shift. The score is the sum of the views'
/// scores against the reference, each read as [`ViewFit`] reads one view
/// (a window's ZNCC, or the robust cell score over the live cells with its
/// own cell weights), so the residual's sum of squares is
/// `Σ 2·(1 − scoreᵥ)` and the normal matrix is the views' summed. The views
/// are compared with the reference only, never with each other.
pub(super) struct JointFit<'r, 'g, 'a> {
    pub(super) views: Vec<&'r ViewRender<'g, 'a>>,
    pub(super) reference: &'r Samples,
    /// Which reference cells are textured, for [`Reading::Grid`].
    pub(super) live: &'r [bool; 9],
    pub(super) reading: Reading,
    pub(super) min_coverage: f64,
}

/// A joint fit's residual frozen at one render of each view: each block with
/// the view it belongs to, and each view's samples.
pub(super) struct JointFrozen {
    blocks: Vec<(usize, Block)>,
    samples: Vec<Samples>,
}

impl JointFit<'_, '_, '_> {
    /// The samples this fit renders.
    fn rows(&self) -> Vec<usize> {
        match &self.reading {
            Reading::Window(rows) => rows.clone(),
            Reading::Grid => self.views[0].grid.all(),
        }
    }

    /// View `q`'s shift in `p`.
    fn shift(p: &[f64], q: usize) -> [f64; 2] {
        [p[2 + 2 * q], p[3 + 2 * q]]
    }

    /// Every view's samples at `p`, one render each.
    fn renders(&self, p: &[f64]) -> Vec<Samples> {
        let rows = self.rows();
        self.views
            .iter()
            .enumerate()
            .map(|(q, view)| view.render([p[0], p[1]], Self::shift(p, q), &rows))
            .collect()
    }

    /// One view's score against the reference in `samples`, with each
    /// cell's robust weight for [`Reading::Grid`].
    fn score_of(&self, samples: &Samples) -> (f64, [f64; 9]) {
        match &self.reading {
            Reading::Window(rows) => (
                zncc(self.reference, samples, rows, self.min_coverage),
                [0.0; 9],
            ),
            Reading::Grid => {
                let cells = cell_znccs(
                    self.views[0],
                    self.reference,
                    self.live,
                    samples,
                    self.min_coverage,
                );
                robust_score(&cells)
            }
        }
    }
}

/// One view's normal matrix over `[a, b, sx, sy]` and gradient of its own
/// residual, in a joint fit.
pub(super) type ViewEquations = (DMatrix<f64>, DVector<f64>);

impl JointFit<'_, '_, '_> {
    /// The score at `p` and the normal matrix of the residual frozen there,
    /// as [`score_and_normal_matrix`] reads them, and from the same render and
    /// Jacobian each view's own normal matrix `JᵥᵀJᵥ` over `[a, b, sᵥx, sᵥy]`
    /// and gradient `Jᵥᵀrᵥ` of its own residual, read through the Sobel
    /// gradient; the last two `None` where nothing can be read.
    pub(super) fn score_and_normal_matrices(
        &self,
        p: &[f64],
    ) -> (f64, Option<DMatrix<f64>>, Option<Vec<ViewEquations>>) {
        let (score, frozen) = self.freeze(p);
        let Some((fz, r0)) = frozen else {
            return (score, None, None);
        };
        if r0.is_empty() {
            return (score, None, None);
        }
        let j = self.jacobian(&fz, p, &r0, GradientRead::Sobel);
        let normal = j.tr_mul(&j);
        let k = self.views.len();
        let mut out = vec![(DMatrix::zeros(4, 4), DVector::zeros(4)); k];
        let mut row = 0;
        let mut scratch = Vec::new();
        for (q, block) in &fz.blocks {
            scratch.clear();
            block.residuals(&fz.samples[*q], &mut scratch);
            let m = scratch.len();
            let cols = [0, 1, 2 + 2 * q, 3 + 2 * q];
            let (n, g) = &mut out[*q];
            for r in row..row + m {
                for (a, &ca) in cols.iter().enumerate() {
                    g[a] += j[(r, ca)] * r0[r];
                    for (b, &cb) in cols.iter().enumerate() {
                        n[(a, b)] += j[(r, ca)] * j[(r, cb)];
                    }
                }
            }
            row += m;
        }
        (score, Some(normal), Some(out))
    }
}

impl Objective for JointFit<'_, '_, '_> {
    type Frozen = JointFrozen;

    fn tilt_entries(&self) -> usize {
        2
    }

    /// A trial plane at or past 90° from the starting normal scores `−1`
    /// per view with nothing to linearise, so no step keeps it.
    fn freeze(&self, p: &[f64]) -> (f64, Option<Linearised<JointFrozen>>) {
        if !self.views[0].grid.faces_start([p[0], p[1]]) {
            return (-(self.views.len() as f64), None);
        }
        let samples = self.renders(p);
        let mut total = 0.0;
        let mut blocks = Vec::new();
        for (q, view) in samples.iter().enumerate() {
            let (score, weights) = self.score_of(view);
            total += score;
            match &self.reading {
                Reading::Window(rows) => {
                    if let Some(block) =
                        Block::freeze(self.reference, view, rows, 1.0, self.min_coverage)
                    {
                        blocks.push((q, block));
                    }
                }
                Reading::Grid => {
                    let sum: f64 = weights.iter().sum();
                    if sum > 0.0 {
                        for k in (0..9).filter(|&k| weights[k] > 0.0) {
                            if let Some(block) = Block::freeze(
                                self.reference,
                                view,
                                &self.views[0].grid.cells[k],
                                weights[k] / sum,
                                self.min_coverage,
                            ) {
                                blocks.push((q, block));
                            }
                        }
                    }
                }
            }
        }
        if blocks.is_empty() {
            return (total, None);
        }
        let mut r0 = Vec::new();
        for (q, block) in &blocks {
            block.residuals(&samples[*q], &mut r0);
        }
        (total, Some((JointFrozen { blocks, samples }, r0)))
    }

    #[cfg(test)]
    fn residuals(&self, frozen: &JointFrozen, p: &[f64], out: &mut Vec<f64>) {
        let samples = self.renders(p);
        for (q, block) in &frozen.blocks {
            block.residuals(&samples[*q], out);
        }
    }

    /// Each view's samples move with the tilt by their gradient through how
    /// their pixels move, and with that view's own shift by their gradient;
    /// the reference is fixed, so each block's residual moves as minus its
    /// view's normalised samples.
    fn jacobian(
        &self,
        frozen: &JointFrozen,
        p: &[f64],
        r0: &[f64],
        read: GradientRead,
    ) -> DMatrix<f64> {
        let tilt = [p[0], p[1]];
        let rows = self.rows();
        let gradients: Vec<Gradients> = (0..self.views.len())
            .map(|q| self.views[q].gradients(tilt, Self::shift(p, q), &rows, read))
            .collect();
        let pixels: Vec<Vec<[[f64; 2]; 2]>> = self
            .views
            .iter()
            .map(|view| view.pixel_tilt_derivatives(tilt, &rows))
            .collect();
        let mut j = DMatrix::zeros(r0.len(), p.len());
        let mut row = 0;
        for (q, block) in &frozen.blocks {
            let q = *q;
            row += block.add_derivative(
                &frozen.samples[q],
                -1.0,
                |k, c, out| {
                    value_derivative(&gradients[q], Some(&pixels[q]), Some(2 + 2 * q), k, c, out)
                },
                &mut j,
                row,
            );
        }
        j
    }
}
