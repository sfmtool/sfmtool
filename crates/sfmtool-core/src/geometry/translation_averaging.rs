// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Camera centres from pairwise baselines, with every rotation held.
//!
//! With the rotations known and the direction of each connected pair's baseline
//! read off correspondences ([`super::baseline_direction`]), the centres of the
//! whole graph are one linear problem: [`average_translations`] fits them to the
//! stated directions, and to the relative lengths wherever a caller supplies
//! them.
//!
//! Two further operations sit beside the solve, because they are consumed
//! separately: [`relative_lengths`] reads the lengths off the two-view depths
//! the pairs imply, and [`orientation_reading`] reads the one bit the
//! directions cannot, which of the two mirror-image constellations has the
//! structure in front of the cameras.
//!
//! See `specs/core/geometry/translation-averaging.md` for the design — the
//! objective and its gauges, why the constellation is the fitted form's own
//! null space rather than the solution of a linear system posed against it, and
//! what the census reports when the graph does not determine it.

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector, Matrix3, Point3, SymmetricEigen, Vector3};

use crate::numeric::{median, median_in_place};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::triangulation::points::smallest_pairwise_cosine;
use crate::reconstruction::triangulation::triangulate_batch;

mod part;

use part::part_to_solve;

/// Rounds of the centre solve's reweighting.
///
/// The reweighting has no convergence test: each round is one reading of the
/// graph's own residual distribution, and the count is what bounds the work.
pub const IRLS_ROUNDS: usize = 5;

/// Rounds of the length fit's row reweighting.
///
/// The rows here are individual depths rather than whole edges, so a wild
/// depth needs more rounds to be squeezed out than a wild edge does.
pub const LENGTH_IRLS_ROUNDS: usize = 8;

/// The most conjugate-gradient steps one length round takes.
///
/// It bounds the work and decides no outcome, because the fit is a
/// least-squares solve with one answer.
pub const CG_STEPS: usize = 200;

/// The relative residual the conjugate gradient stops at, measured against the
/// largest entry of the right-hand side. Like [`CG_STEPS`] it bounds the work
/// and decides no outcome.
pub const CG_TOL: f64 = 1e-12;

/// The fewest tied rows an edge needs before it states a length.
///
/// It is the baseline-direction operation's own floor: below three rows a
/// reading is the rows themselves rather than a fit of them.
pub const MIN_TIED_ROWS: usize = 3;

/// The most frames [`average_translations`] and [`direction_reading`] take.
///
/// The form is dense: `9 n^2` `f64`s, which is 1.2 GB at this bound, and its
/// decomposition holds two more matrices of that size and takes time in
/// `n^3`.
pub const MAX_AVERAGING_FRAMES: usize = 4096;

/// The most edges [`relative_lengths`] takes: every pair of
/// [`MAX_AVERAGING_FRAMES`] frames.
///
/// It allocates per edge, whether or not a row names the edge.
pub const MAX_LENGTH_EDGES: usize = MAX_AVERAGING_FRAMES * (MAX_AVERAGING_FRAMES - 1) / 2;

/// How far the norm of a direction or a ray may be from one. A direction comes
/// out of a null-space read and a ray out of a camera model, both in `f64`, so
/// they are unit to round-off; anything past this is a caller mistake rather
/// than arithmetic.
const UNIT_TOL: f64 = 1e-9;

/// Whether `norm` is that of a unit vector, to [`UNIT_TOL`]. False for NaN.
fn is_unit(norm: f64) -> bool {
    (norm - 1.0).abs() <= UNIT_TOL
}

/// How far an edge's baseline may turn from its direction, in radians, in a null
/// vector that does not resolve how long the edge is.
///
/// Where directions contradict each other, the null vector turns the edges
/// between their frames, usually by about as much as they contradict each other.
/// Where they agree, it turns an edge by a few times their noise, which is small
/// where the form has a null vector. The spec has the measurements.
const MAX_BEND: f64 = 0.003;

/// What the operations of this module refuse.
///
/// Not `Eq`: some variants hold the `f64` they refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum TranslationAveragingError {
    /// An array does not hold one entry per edge, row or ray.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// What it holds one entry for: `edge`, `row` or `ray`.
        per: &'static str,
        /// How many of those there are.
        expected: usize,
    },
    /// An array does not hold three components per edge or ray.
    TriplesLength {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// What it holds three components for: `edge` or `ray`.
        per: &'static str,
        /// How many of those there are.
        expected: usize,
    },
    /// The length of `centres` is not a multiple of three.
    CentresNotTriples {
        /// `centres.len()`.
        len: usize,
    },
    /// `n_frames` exceeds [`MAX_AVERAGING_FRAMES`].
    TooManyFrames {
        /// Its value.
        n_frames: usize,
    },
    /// `n_edges` exceeds [`MAX_LENGTH_EDGES`].
    TooManyEdges {
        /// Its value.
        n_edges: usize,
    },
    /// [`average_translations`] was asked for no rounds.
    NoRounds,
    /// An edge names a frame at or past `n_frames`.
    EdgeFrame {
        /// The first such edge.
        edge: usize,
        /// The frame it names.
        frame: u32,
        /// The number of frames.
        n_frames: usize,
    },
    /// An edge joins a frame to itself.
    SelfEdge {
        /// The first such edge.
        edge: usize,
        /// The frame.
        frame: u32,
    },
    /// A direction is not of unit length.
    DirectionNotUnit {
        /// The first such edge.
        edge: usize,
        /// The direction's norm.
        norm: f64,
    },
    /// A direction weight is negative, NaN or infinite.
    Weight {
        /// The first such edge.
        edge: usize,
        /// The weight.
        weight: f64,
    },
    /// A length that an edge states is negative or infinite.
    RelativeLength {
        /// The first such edge.
        edge: usize,
        /// The length.
        length: f64,
    },
    /// The weights, lengths or length weights are so large that the form built
    /// from them overflows.
    FormOverflow,
    /// The lengths or length weights are so small that the products that
    /// eliminate the scale from the form underflow, which would leave the form
    /// without the elimination. The length weights count as small here beside
    /// the largest weight of the part, whatever their own size.
    LengthsUnderflow,
    /// The form is finite, but its decomposition or the centres read off it are
    /// not: the weights, lengths and length weights are too large, too small
    /// or too far apart in size.
    SolveNotFinite,
    /// A depth row names an edge at or past `n_edges`.
    EdgeOfRow {
        /// The first such row.
        row: usize,
        /// The edge it names.
        edge: u32,
        /// The number of edges.
        n_edges: usize,
    },
    /// A depth is not finite and positive.
    Depth {
        /// The first such row.
        row: usize,
        /// The depth.
        depth: f64,
    },
    /// The relative length fitted to an edge is not a finite positive `f64`:
    /// its depths are too far in size from those of the other edges.
    LengthOutOfRange {
        /// The first such edge.
        edge: usize,
    },
    /// A ray names a frame that `centres` does not hold.
    FrameOfRay {
        /// The first such ray.
        ray: usize,
        /// The frame it names.
        frame: u32,
        /// The number of centres.
        n_frames: usize,
    },
    /// A ray of a point that two or more rays see is not of unit length.
    RayNotUnit {
        /// The ray.
        ray: usize,
        /// Its norm.
        norm: f64,
    },
    /// A ray of a point that two or more rays see comes from a frame whose
    /// centre has a coordinate that is NaN or infinite.
    NonFiniteCentre {
        /// The frame.
        frame: u32,
        /// The ray.
        ray: usize,
    },
    /// `angular_bound` is NaN.
    AngularBound,
    /// The [`Progress`] was cancelled.
    Cancelled,
}

impl std::fmt::Display for TranslationAveragingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length {
                array,
                len,
                per,
                expected,
            } => write!(
                f,
                "{array} must have one entry per {per}, got {len} for {expected} {per}s"
            ),
            Self::TriplesLength {
                array,
                len,
                per,
                expected,
            } => write!(
                f,
                "{array} must hold three components per {per}, got {len} values for \
                 {expected} {per}s"
            ),
            Self::CentresNotTriples { len } => write!(
                f,
                "centres must hold three components per frame, got {len} values"
            ),
            Self::TooManyFrames { n_frames } => write!(
                f,
                "n_frames = {n_frames} exceeds the {MAX_AVERAGING_FRAMES} frames the dense \
                 solve takes"
            ),
            Self::TooManyEdges { n_edges } => write!(
                f,
                "n_edges = {n_edges} exceeds {MAX_LENGTH_EDGES}, every pair of \
                 {MAX_AVERAGING_FRAMES} frames"
            ),
            Self::NoRounds => write!(f, "rounds must be at least one"),
            Self::EdgeFrame {
                edge,
                frame,
                n_frames,
            } => write!(
                f,
                "edge index {frame} at row {edge} is outside n_frames = {n_frames}"
            ),
            Self::SelfEdge { edge, frame } => {
                write!(f, "edge row {edge} joins frame {frame} to itself")
            }
            Self::DirectionNotUnit { edge, norm } => {
                write!(f, "direction row {edge} has norm {norm}, which is not unit")
            }
            Self::Weight { edge, weight } => {
                write!(f, "weights[{edge}] = {weight} is negative or not finite")
            }
            Self::RelativeLength { edge, length } => {
                write!(f, "lengths[{edge}] = {length} is negative or infinite")
            }
            Self::FormOverflow => write!(
                f,
                "the weights, lengths or length_weights are too large: the form built from \
                 them overflows"
            ),
            Self::LengthsUnderflow => write!(
                f,
                "the lengths or length_weights are too small: the products that eliminate \
                 the scale of the lengths underflow"
            ),
            Self::SolveNotFinite => write!(
                f,
                "the weights, lengths or length_weights are too large, too small or too far \
                 apart in size: the solve gives values that are not finite"
            ),
            Self::EdgeOfRow { row, edge, n_edges } => {
                write!(f, "edge_of_row[{row}] = {edge} is outside [0, {n_edges})")
            }
            Self::Depth { row, depth } => {
                write!(
                    f,
                    "depth_of_row[{row}] = {depth} is not finite and positive"
                )
            }
            Self::LengthOutOfRange { edge } => write!(
                f,
                "the depths of edge {edge} are too far in size from those of the other edges: \
                 its relative length is not a finite positive number"
            ),
            Self::FrameOfRay {
                ray,
                frame,
                n_frames,
            } => write!(
                f,
                "frame_of_ray[{ray}] = {frame} is outside [0, {n_frames})"
            ),
            Self::RayNotUnit { ray, norm } => {
                write!(f, "rays_world row {ray} has norm {norm}, which is not unit")
            }
            Self::NonFiniteCentre { frame, ray } => write!(
                f,
                "centres row {frame}, which ray {ray} is seen from, has a coordinate that is \
                 not finite"
            ),
            Self::AngularBound => write!(f, "angular_bound is NaN"),
            Self::Cancelled => write!(f, "the translation averaging was cancelled"),
        }
    }
}

impl std::error::Error for TranslationAveragingError {}

impl From<Cancelled> for TranslationAveragingError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Refuse an `array` that does not hold one entry for each of `expected`
/// things of the kind `per` names.
fn check_length(
    array: &'static str,
    len: usize,
    per: &'static str,
    expected: usize,
) -> Result<(), TranslationAveragingError> {
    if len != expected {
        return Err(TranslationAveragingError::Length {
            array,
            len,
            per,
            expected,
        });
    }
    Ok(())
}

/// Refuse an `array` that does not hold three components for each of
/// `expected` things of the kind `per` names.
fn check_triples(
    array: &'static str,
    len: usize,
    per: &'static str,
    expected: usize,
) -> Result<(), TranslationAveragingError> {
    if !len.is_multiple_of(3) || len / 3 != expected {
        return Err(TranslationAveragingError::TriplesLength {
            array,
            len,
            per,
            expected,
        });
    }
    Ok(())
}

/// What was read of the graph, whichever reading was taken.
///
/// The eigenvalues are those of the form of the part of the graph that was
/// solved. Where no part was, the largest is zero and the others are `NaN`.
#[derive(Debug, Clone, PartialEq)]
pub struct AveragingCensus {
    /// Largest eigenvalue of the form, which every other reading is relative
    /// to.
    pub lam_max: f64,
    /// Smallest eigenvalue over [`Self::lam_max`]; `NaN` where that is zero.
    pub lam1_rel: f64,
    /// Second-smallest eigenvalue over [`Self::lam_max`]; `NaN` where that is
    /// zero. A value far above what the noise of the directions contributes is
    /// good evidence that they fix the constellation: for `n` solved frames and
    /// directions off by about `sigma` radians, above `10 n sigma^2`. A lower
    /// value says nothing either way, and neither does a high one where some
    /// directions are off by much more than `sigma`.
    pub lam2_rel: f64,
    /// The smallest eigenvalue over the second-smallest. `NaN` where the second
    /// is not positive.
    pub gap: f64,
    /// Eigenvalues at or below the numerical rank tolerance.
    pub n_null: usize,
    /// How many frames are loose, the length of [`Self::loose_frames`].
    pub n_loose: usize,
    /// The frames that were not solved, ascending: those outside the part of
    /// the graph chosen, or every frame where there is no solution. Some of
    /// them may be fixed by the graph all the same.
    pub loose_frames: Vec<u32>,
    /// Null dimensions beyond the constellation's own scale: the numbers the
    /// part leaves free, such as the spacings of a colinear path.
    pub n_free: usize,
    /// Whether the constellation is in the null space rather than in the range
    /// solution. False when there is none.
    pub read_off_null: bool,
    /// Edges that stated a length.
    pub n_lengths: usize,
    /// Whether the solve produced centres. Always false from
    /// [`direction_reading`], which makes none.
    ///
    /// Where the directions agree to round-off, that of `f32` included, true
    /// says that the graph fixes the frames that are not loose. Noise hides a
    /// motion that needs directions to agree, such as the free spacing of a
    /// straight path, and such a graph is solved with wrong centres;
    /// [`Self::lam2_rel`] is what to read then.
    pub solved: bool,
}

impl AveragingCensus {
    /// The census of `n` frames of which none is solved.
    fn unsolved(n: usize) -> Self {
        Self {
            lam_max: 0.0,
            lam1_rel: f64::NAN,
            lam2_rel: f64::NAN,
            gap: f64::NAN,
            n_null: 0,
            n_loose: n,
            loose_frames: (0..n as u32).collect(),
            n_free: 0,
            read_off_null: false,
            n_lengths: 0,
            solved: false,
        }
    }
}

/// The centres, what each edge did at them, and the census.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslationAveraging {
    /// One centre per frame, at the gauge scale, with the mean of the solved
    /// ones at the origin. `NaN` for the [`AveragingCensus::loose_frames`].
    /// Empty when the solve returned nothing.
    pub centres: Vec<[f64; 3]>,
    /// Projected baseline length `d_ij . (c_j - c_i)` per edge. A negative
    /// entry is an edge the constellation placed backwards. `NaN` for an edge
    /// to a loose frame. Empty when the solve returned nothing.
    pub lambda: Vec<f64>,
    /// Direction residual per edge: the length of the part of its baseline the
    /// direction says should not be there. `NaN` for an edge to a loose frame.
    /// Empty when the solve returned nothing.
    pub residual: Vec<f64>,
    /// What was read of the graph.
    pub census: AveragingCensus,
}

/// The pairwise readings one averaging is posed on.
#[derive(Debug, Clone, Copy)]
pub struct TranslationGraph<'a> {
    /// First frame index of each edge, `n_edge` entries.
    pub edge_i: &'a [u32],
    /// Second frame index of each edge, `n_edge` entries.
    pub edge_j: &'a [u32],
    /// Unit direction from the first centre to the second, three components
    /// per edge.
    pub directions: &'a [f64],
    /// How far each direction is trusted, `n_edge` entries, each finite and not
    /// negative.
    pub weights: &'a [f64],
    /// Relative baseline length per edge on one common scale, `NaN` where the
    /// edge states none. One with a positive length weight is not negative and
    /// not infinite. `None` is no length anywhere.
    pub lengths: Option<&'a [f64]>,
    /// How far each length is trusted; an entry that is NaN, or at or below
    /// zero, states no length. `None` is no length anywhere.
    pub length_weights: Option<&'a [f64]>,
    /// How many frames the edge indices address, at most
    /// [`MAX_AVERAGING_FRAMES`].
    pub n_frames: usize,
}

impl TranslationGraph<'_> {
    /// How many edges the graph carries.
    fn n_edges(&self) -> usize {
        self.edge_i.len()
    }

    /// The per-edge directions as vectors, once the frame count, the edges,
    /// the directions and the weights pass the checks both callers share.
    fn unpack(&self) -> Result<Vec<Vector3<f64>>, TranslationAveragingError> {
        let n_frames = self.n_frames;
        if n_frames > MAX_AVERAGING_FRAMES {
            return Err(TranslationAveragingError::TooManyFrames { n_frames });
        }
        let m = self.n_edges();
        check_length("edge_j", self.edge_j.len(), "edge", m)?;
        check_triples("directions", self.directions.len(), "edge", m)?;
        check_length("weights", self.weights.len(), "edge", m)?;
        let mut out = Vec::with_capacity(m);
        for (edge, (&i, &j)) in self.edge_i.iter().zip(self.edge_j).enumerate() {
            for frame in [i, j] {
                if frame as usize >= n_frames {
                    return Err(TranslationAveragingError::EdgeFrame {
                        edge,
                        frame,
                        n_frames,
                    });
                }
            }
            if i == j {
                return Err(TranslationAveragingError::SelfEdge { edge, frame: i });
            }
            let d = Vector3::new(
                self.directions[3 * edge],
                self.directions[3 * edge + 1],
                self.directions[3 * edge + 2],
            );
            let norm = d.norm();
            if !is_unit(norm) {
                return Err(TranslationAveragingError::DirectionNotUnit { edge, norm });
            }
            let weight = self.weights[edge];
            if !weight.is_finite() || weight < 0.0 {
                return Err(TranslationAveragingError::Weight { edge, weight });
            }
            out.push(d);
        }
        Ok(out)
    }

    /// Refuse lengths or length weights that are not one per edge.
    fn check_lengths(&self) -> Result<(), TranslationAveragingError> {
        for (array, values) in [
            ("lengths", self.lengths),
            ("length_weights", self.length_weights),
        ] {
            if let Some(v) = values {
                check_length(array, v.len(), "edge", self.n_edges())?;
            }
        }
        Ok(())
    }

    /// The lengths and their weights, both zero where an edge states none; the
    /// weight of a stated one is positive. A stated length that is negative or
    /// infinite is refused.
    fn stated_lengths(&self) -> Result<(Vec<f64>, Vec<f64>), TranslationAveragingError> {
        let m = self.n_edges();
        let mut ell = vec![0.0; m];
        let mut a = vec![0.0; m];
        for e in 0..m {
            let l = self.lengths.map_or(f64::NAN, |v| v[e]);
            let w = self.length_weights.map_or(0.0, |v| v[e]);
            if !l.is_nan() && w > 0.0 {
                if l < 0.0 || l.is_infinite() {
                    return Err(TranslationAveragingError::RelativeLength { edge: e, length: l });
                }
                ell[e] = l;
                a[e] = w;
            }
        }
        Ok((ell, a))
    }
}

/// Camera centres from pairwise baselines, by weighted linear averaging.
///
/// One part of the graph is solved, from its own edges alone, and the other
/// frames are loose ([`AveragingCensus::loose_frames`]). The part is the largest
/// set of frames that stay connected when any one of them is taken away; sets
/// that share a frame count as one where each states a length. Edges with no
/// direction weight do not connect frames. It has at least three frames, or both
/// of a graph of two.
///
/// It is solved where its directions and lengths leave nothing free but shift
/// and scale. Otherwise nothing is, also where they do fix some of its frames:
/// where one frame can slide between two others, where a straight path states
/// only some of its lengths, where directions that agree exactly meet others
/// that contradict each other, or where two frames are so close together that
/// little noise turns the edge between them.
///
/// The scale gauge is `sum_ij w_ij d_ij . (c_j - c_i) = sum_ij w_ij` over the
/// part's edges, with the weights of the last round (the centres are scaled so
/// the weighted mean baseline projects to one), and the shift gauge is
/// `sum_j c_j = 0` over its frames. Both are exactly the freedoms the pairwise
/// readings cannot see, so fixing them adds nothing.
///
/// `rounds` rounds of reweighting follow the solve, each charging every edge's
/// direction residual and length slip against the median of that half over the
/// part, so an edge stops carrying the solve when it is worse than the
/// constellation's own typical edge. Reweighting never raises a weight above the
/// one the caller passed.
///
/// Only the ratios of the direction weights and length weights to each other
/// matter: multiplying all of them by one factor multiplies
/// [`AveragingCensus::lam_max`] by it and changes nothing else but the rounding.
///
/// Each round decomposes a dense matrix of `3n` rows for the `n` frames of the
/// part, in time that grows with `n^3`. `progress` receives the count of
/// finished rounds in the unit `rounds` and is checked for cancellation before
/// each round; a round that has started runs to its end.
///
/// # Errors
///
/// [`TranslationAveragingError`]: `TooManyFrames`; `Length` or `TriplesLength`
/// when an array does not match `edge_i`; `EdgeFrame`, `SelfEdge`,
/// `DirectionNotUnit`, `Weight` or `RelativeLength` for the first edge that has
/// one; `NoRounds` when `rounds` is zero; `Cancelled` when `progress` was
/// cancelled; and `FormOverflow`, `LengthsUnderflow` or
/// `SolveNotFinite` for magnitudes in the part that the arithmetic cannot carry.
/// A graph with no solution is not an error: it comes back with
/// [`AveragingCensus::solved`] false.
pub fn average_translations(
    graph: TranslationGraph<'_>,
    rounds: usize,
    progress: &Progress<'_>,
) -> Result<TranslationAveraging, TranslationAveragingError> {
    let directions = graph.unpack()?;
    graph.check_lengths()?;
    if rounds == 0 {
        return Err(TranslationAveragingError::NoRounds);
    }
    let (n, m) = (graph.n_frames, graph.n_edges());
    let (lengths, length_weights) = graph.stated_lengths()?;
    let n_lengths = length_weights.iter().filter(|&&a| a > 0.0).count();
    let unsolved = |census| TranslationAveraging {
        centres: Vec::new(),
        lambda: Vec::new(),
        residual: Vec::new(),
        census: AveragingCensus {
            n_lengths,
            ..census
        },
    };
    let Some(part) = Part::of(&graph, &directions, &lengths, &length_weights) else {
        return Ok(unsolved(AveragingCensus::unsolved(n)));
    };
    let Part { edges, ends, d, .. } = &part;
    let (mut w, mut a) = (part.w.clone(), part.a.clone());
    let mut centres = Vec::new();
    let mut lambda = vec![0.0f64; edges.len()];
    let mut residual = vec![0.0f64; edges.len()];
    let mut census = AveragingCensus::unsolved(n);

    progress.count(0, Some(rounds as u64), "rounds");
    for round in 0..rounds {
        progress.check_cancel()?;
        let (solution, read) = part.solve(&w, &a)?;
        let Some((x, along)) = solution else {
            return Ok(unsolved(read));
        };
        census = read;
        // The gauge scale, then the shift gauge: the centres are mean-centred.
        let k = w.iter().sum::<f64>() / along;
        centres = x.iter().map(|v| v * k).collect::<Vec<_>>();
        let mean = centres.iter().sum::<Vector3<f64>>() / centres.len() as f64;
        for centre in &mut centres {
            *centre -= mean;
        }
        for (e, &(i, j)) in ends.iter().enumerate() {
            let baseline = centres[j] - centres[i];
            lambda[e] = baseline.dot(&d[e]);
            residual[e] = (baseline - d[e] * lambda[e]).norm();
        }
        let mut read = centres.iter().flatten().chain(&lambda).chain(&residual);
        if !read.all(|v| v.is_finite()) {
            return Err(TranslationAveragingError::SolveNotFinite);
        }

        let floor = median_floor(&residual);
        for (e, w) in w.iter_mut().enumerate() {
            *w = part.w[e] / (1.0 + residual[e] / floor);
        }
        let scale = part.length_scale(&lambda);
        let slip = |e: usize| (lambda[e] - scale * part.lengths[e]).abs();
        let of_stated = (0..a.len()).filter(|&e| part.a[e] > 0.0);
        let floor = median_floor(&of_stated.map(slip).collect::<Vec<_>>());
        for (e, a) in a.iter_mut().enumerate() {
            *a = part.a[e] / (1.0 + slip(e) / floor);
        }
        progress.count(round as u64 + 1, Some(rounds as u64), "rounds");
    }

    // What was not solved states nothing.
    let mut out = TranslationAveraging {
        centres: vec![[f64::NAN; 3]; n],
        lambda: vec![f64::NAN; m],
        residual: vec![f64::NAN; m],
        census: AveragingCensus {
            n_lengths,
            solved: true,
            ..census
        },
    };
    for (&f, centre) in part.frames.iter().zip(&centres) {
        out.centres[f] = (*centre).into();
    }
    for (k, &e) in edges.iter().enumerate() {
        out.lambda[e] = lambda[k];
        out.residual[e] = residual[k];
    }
    Ok(out)
}

/// What the DIRECTIONS alone determine, before any length is read in.
///
/// The census of [`average_translations`] without the lengths the graph carries,
/// at the weights the edges came with, decomposed once and not reweighted. It
/// states what the graph's geometry determines on its own, which is a property
/// of the capture rather than of a solve. [`AveragingCensus::loose_frames`]
/// lists the frames the average would not solve without lengths. That is every
/// frame of a colinear path only where its directions agree to round-off: noise
/// hides that its spacing is free.
///
/// The decomposition is the one of a round of [`average_translations`].
/// `progress` receives it as the phase `decompose` and is checked for
/// cancellation before it; once started, it runs to its end.
///
/// # Errors
///
/// As [`average_translations`], apart from the lengths and the rounds.
pub fn direction_reading(
    graph: TranslationGraph<'_>,
    progress: &Progress<'_>,
) -> Result<AveragingCensus, TranslationAveragingError> {
    let directions = graph.unpack()?;
    let none = vec![0.0; graph.n_edges()];
    match Part::of(&graph, &directions, &none, &none) {
        Some(part) => {
            progress.check_cancel()?;
            let _phase = progress.phase("decompose");
            Ok(part.solve(&part.w, &part.a)?.1)
        }
        None => Ok(AveragingCensus::unsolved(graph.n_frames)),
    }
}

/// The graph's own scale for a reweighting: the median of the residuals, or
/// one where they have no positive median.
fn median_floor(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 1.0;
    }
    let med = median(values);
    if med > 0.0 {
        med
    } else {
        1.0
    }
}

/// The centres of a [`Part`] at a scale of their own, and the sum of the
/// projected baselines at the weights of the solve.
type Solution = (Vec<Vector3<f64>>, f64);

/// The power of two that the weights of a part are divided by, `largest` being
/// the largest of them: the one at or below `largest`, which brings it into
/// `1..2`, or the smallest normal `f64` where `largest` is below that.
///
/// Dividing by a power of two rounds nothing unless the quotient is below the
/// normal range, so the solve gives the bits that the weights as they are would
/// give, where nothing overflows or underflows in either.
fn weight_unit(largest: f64) -> f64 {
    // The exponent bits alone.
    f64::from_bits(largest.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

/// The part of a graph that is solved, with its frames and edges numbered on
/// their own.
struct Part {
    /// How many frames the graph has.
    n_frames: usize,
    /// The part's frames, ascending.
    frames: Vec<usize>,
    /// The graph's edges between them.
    edges: Vec<usize>,
    /// First and second frame of each edge, as indices into [`Self::frames`].
    ends: Vec<(usize, usize)>,
    /// Unit direction of each edge.
    d: Vec<Vector3<f64>>,
    /// What the caller's direction weights and length weights are divided by,
    /// the [`weight_unit`] of them all: only their ratios matter, and products
    /// of tiny or huge weights would underflow or overflow.
    unit: f64,
    /// The caller's direction weight of each edge, over [`Self::unit`].
    w: Vec<f64>,
    /// The caller's length weight of each edge, over [`Self::unit`]; zero where
    /// it states no length.
    a: Vec<f64>,
    /// Relative length of each edge, zero where it states none.
    lengths: Vec<f64>,
}

impl Part {
    /// The part of `graph` to solve, or `None` where [`part_to_solve`] finds
    /// none.
    fn of(
        graph: &TranslationGraph<'_>,
        directions: &[Vector3<f64>],
        lengths: &[f64],
        length_weights: &[f64],
    ) -> Option<Self> {
        let of_edge = |e: usize| (graph.edge_i[e] as usize, graph.edge_j[e] as usize);
        let mut neighbours = vec![Vec::new(); graph.n_frames];
        for e in (0..graph.n_edges()).filter(|&e| graph.weights[e] > 0.0) {
            let (i, j) = of_edge(e);
            neighbours[i].push((j, length_weights[e] > 0.0));
            neighbours[j].push((i, length_weights[e] > 0.0));
        }
        let frames = part_to_solve(&neighbours)?;
        let mut place = vec![None; graph.n_frames];
        for (at, &f) in frames.iter().enumerate() {
            place[f] = Some(at);
        }
        let (edges, ends): (Vec<usize>, Vec<_>) = (0..graph.n_edges())
            .filter_map(|e| {
                let (i, j) = of_edge(e);
                Some((e, (place[i]?, place[j]?)))
            })
            .unzip();
        let largest = edges
            .iter()
            .map(|&e| graph.weights[e].max(length_weights[e]))
            .fold(0.0, f64::max);
        let unit = weight_unit(largest);
        Some(Self {
            n_frames: graph.n_frames,
            d: edges.iter().map(|&e| directions[e]).collect(),
            unit,
            w: edges.iter().map(|&e| graph.weights[e] / unit).collect(),
            // A stated length stays stated: a weight that vanishes beside the
            // largest is refused by `assemble`, not dropped.
            a: edges
                .iter()
                .map(|&e| match length_weights[e] {
                    a if a > 0.0 => (a / unit).max(f64::from_bits(1)),
                    _ => 0.0,
                })
                .collect(),
            lengths: edges.iter().map(|&e| lengths[e]).collect(),
            frames,
            edges,
            ends,
        })
    }

    /// The matrix of the form at the direction weights `w` and the length
    /// weights `a`.
    ///
    /// The block for an edge is `w P + a d d^T`: the part of the baseline
    /// perpendicular to its direction, weighted by how much the direction is
    /// trusted, plus the part along it, weighted by how much the length is. The
    /// length statements are RELATIVE, so the scale that turns them into distances
    /// is eliminated here, which leaves the form homogeneous and the overall scale
    /// still a gauge. The shift gauge is applied by lifting the three translation
    /// directions out of the spectrum, so the null space read off it is never the
    /// trivial one.
    ///
    /// A form that is not finite is refused, since its decomposition would read as
    /// a graph that states nothing. So are products of the elimination that leave
    /// the range of a normal `f64`: an infinite or vanished `quad` would drop the
    /// elimination from a form that is itself finite.
    fn assemble(&self, w: &[f64], a: &[f64]) -> Result<DMatrix<f64>, TranslationAveragingError> {
        let (d, lengths) = (&self.d, &self.lengths);
        let dim = 3 * self.frames.len();
        let mut big = DMatrix::<f64>::zeros(dim, dim);
        let mut row = DVector::<f64>::zeros(dim);
        let identity = Matrix3::<f64>::identity();
        for (e, &(i, j)) in self.ends.iter().enumerate() {
            let de = d[e];
            let dd = de * de.transpose();
            let blk = (identity - dd) * w[e] + dd * a[e];
            let (si, sj) = (3 * i, 3 * j);
            for r in 0..3 {
                for c in 0..3 {
                    big[(si + r, si + c)] += blk[(r, c)];
                    big[(sj + r, sj + c)] += blk[(r, c)];
                    big[(si + r, sj + c)] -= blk[(r, c)];
                    big[(sj + r, si + c)] -= blk[(r, c)];
                }
            }
            let al = a[e] * lengths[e];
            for c in 0..3 {
                row[si + c] -= al * de[c];
                row[sj + c] += al * de[c];
            }
        }
        let quad: f64 = (0..d.len()).map(|e| a[e] * (lengths[e] * lengths[e])).sum();
        if !quad.is_finite() {
            return Err(TranslationAveragingError::FormOverflow);
        }
        let widest = (0..d.len())
            .map(|e| (a[e] * lengths[e]).abs())
            .fold(0.0f64, f64::max);
        let some_length = (0..d.len()).any(|e| a[e] > 0.0 && lengths[e] != 0.0);
        if some_length && quad.min(widest * widest) < f64::MIN_POSITIVE {
            return Err(TranslationAveragingError::LengthsUnderflow);
        }
        if quad > 0.0 {
            for p in 0..dim {
                for q in 0..dim {
                    big[(p, q)] -= row[p] * row[q] / quad;
                }
            }
        }
        // The shift gauge: `gauge` has one row per translation direction, so
        // `gauge^T gauge` is one where two coordinates share an axis. Lifting it by
        // the form's own mean diagonal keeps it out of the null space.
        let lift = big.trace() / dim.max(1) as f64;
        for p in 0..dim {
            for q in 0..dim {
                if p % 3 == q % 3 {
                    big[(p, q)] += lift;
                }
            }
        }
        if !big.iter().all(|v| v.is_finite()) {
            return Err(TranslationAveragingError::FormOverflow);
        }
        Ok(big)
    }

    /// The factor from the stated lengths to the projected baselines `lambda`,
    /// by least squares at the length weights. Zero where no length is
    /// stated.
    fn length_scale(&self, lambda: &[f64]) -> f64 {
        let (mut quad, mut cross) = (0.0, 0.0);
        for ((a, l), lambda) in self.a.iter().zip(&self.lengths).zip(lambda) {
            quad += a * (l * l);
            cross += a * (l * lambda);
        }
        if quad > 0.0 {
            cross / quad
        } else {
            0.0
        }
    }

    /// The solution at the direction weights `w` and the length weights `a`,
    /// both over [`Self::unit`], which the census's `lam_max` is multiplied by.
    /// `None` where the part leaves more than its scale free, or its one null
    /// vector is the scale of only some of its frames.
    ///
    /// The solve is `argmin x^T B x` under the scale gauge. Where the form has a
    /// null vector, that is the answer, and a linear solve against the form
    /// would leave it out; where it has none, the two are the same.
    fn solve(
        &self,
        w: &[f64],
        a: &[f64],
    ) -> Result<(Option<Solution>, AveragingCensus), TranslationAveragingError> {
        let big = self.assemble(w, a)?;
        let dim = big.nrows();
        let eig = SymmetricEigen::new(big);
        // A finite form whose entries are far apart in size can have a
        // decomposition that is not finite.
        let mut parts = eig.eigenvalues.iter().chain(eig.eigenvectors.iter());
        if !parts.all(|v| v.is_finite()) {
            return Err(TranslationAveragingError::SolveNotFinite);
        }
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&p, &q| {
            eig.eigenvalues[p]
                .total_cmp(&eig.eigenvalues[q])
                .then(p.cmp(&q))
        });
        let lam: Vec<f64> = order.iter().map(|&k| eig.eigenvalues[k]).collect();
        let lam_max = lam[dim - 1].max(0.0);
        let tol = f64::EPSILON * dim as f64 * lam_max;
        let n_null = lam.iter().filter(|&&v| v <= tol).count();
        // The largest eigenvalue at the caller's own weights.
        let lam_max_unscaled = lam_max * self.unit;
        if !lam_max_unscaled.is_finite() {
            return Err(TranslationAveragingError::FormOverflow);
        }
        let mut census = AveragingCensus {
            lam_max: lam_max_unscaled,
            lam1_rel: lam[0] / lam_max,
            lam2_rel: lam[1] / lam_max,
            gap: if lam[1] > 0.0 {
                lam[0] / lam[1]
            } else {
                f64::NAN
            },
            n_null,
            n_free: n_null.saturating_sub(1),
            ..AveragingCensus::unsolved(self.n_frames)
        };
        if n_null > 1 {
            return Ok((None, census));
        }

        // The gradient of the scale gauge.
        let mut gauge = DVector::<f64>::zeros(dim);
        for (e, &(i, j)) in self.ends.iter().enumerate() {
            for c in 0..3 {
                gauge[3 * i + c] -= w[e] * self.d[e][c];
                gauge[3 * j + c] += w[e] * self.d[e][c];
            }
        }
        let mut x = DVector::<f64>::zeros(dim);
        if n_null == 1 {
            // As it is, not times its product with the gauge: heavy edges can
            // cancel in the gauge, and the square of what is left can underflow.
            x += eig.eigenvectors.column(order[0]);
        } else {
            for k in 0..dim {
                let column = eig.eigenvectors.column(order[k]);
                x += column * (column.dot(&gauge) / lam[k]);
            }
        }
        let along = gauge.dot(&x);
        if !along.is_finite() {
            return Err(TranslationAveragingError::SolveNotFinite);
        }
        let centres: Vec<_> = (0..self.frames.len())
            .map(|f| x.fixed_rows::<3>(3 * f).into())
            .collect();
        if along == 0.0 || n_null == 1 && !self.resolves(&centres, w, lam[1]) {
            return Ok((None, census));
        }
        census.read_off_null = n_null == 1;
        let mut solved = vec![false; self.n_frames];
        for &f in &self.frames {
            solved[f] = true;
        }
        census.loose_frames.retain(|&f| !solved[f as usize]);
        census.n_loose = census.loose_frames.len();
        Ok((Some((centres, along)), census))
    }

    /// Whether a null vector of the form, as `centres`, is the scale of all the
    /// frames, `lam_next` being the next eigenvalue at the weights `w`.
    ///
    /// Where the directions among some of the frames contradict each other and
    /// those among the others agree, the null vector is the scale of the others,
    /// and it has the first at one place. An edge between those is only as long
    /// as the null vector is inexact, and does not lie along its direction. A
    /// vector that is off by `e` costs at least `lam_next e^2`, and has two frames
    /// that should be at one place at most `sqrt(2) e` apart. An edge that is no
    /// longer than that is not wrong by itself: the bound takes the noise of the
    /// whole graph to be in one edge, so on a long path every edge can be below it.
    fn resolves(&self, centres: &[Vector3<f64>], w: &[f64], lam_next: f64) -> bool {
        let mut cost = 0.0;
        let mut edges = Vec::with_capacity(self.ends.len());
        for (e, &(i, j)) in self.ends.iter().enumerate() {
            let baseline = centres[j] - centres[i];
            let off = (baseline - self.d[e] * baseline.dot(&self.d[e])).norm();
            cost += w[e] * (off * off);
            edges.push((baseline.norm(), off));
        }
        let inexact = (2.0 * cost / lam_next).sqrt();
        // Both are false for a baseline that is zero or not a number.
        edges
            .iter()
            .all(|&(length, off)| length > inexact || off < MAX_BEND * length)
    }
}

// ── Relative lengths ──────────────────────────────────────────────────────

/// One depth per `(edge, frame, point)`, flattened.
///
/// A pair's direction fixes its geometry up to how long its baseline is, so
/// the two-view depths that come out of the pair are in units of THAT
/// baseline. A point two edges both see from the same frame therefore has two
/// depths for one world distance, and their ratio is the ratio of the two
/// baselines. Only rows with positive depth on both rays belong here; the
/// caller supplies them already filtered.
#[derive(Debug, Clone, Copy)]
pub struct DepthRows<'a> {
    /// Which edge each row came from, below `n_edges`.
    pub edge_of_row: &'a [u32],
    /// Which frame each row's depth was read from.
    pub frame_of_row: &'a [u32],
    /// Which point each row saw.
    pub point_of_row: &'a [u32],
    /// The depth itself, in units of its own edge's baseline: finite and
    /// positive.
    pub depth_of_row: &'a [f64],
    /// How many edges the rows index, at most [`MAX_LENGTH_EDGES`].
    pub n_edges: usize,
}

/// One relative length per edge, with the scatter and the tie count behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct RelativeLengths {
    /// The relative baseline length of each edge, gauged to a median log
    /// length of zero. `NaN` for an edge that states none.
    pub lengths: Vec<f64>,
    /// Median absolute log residual of the edge's own rows. `NaN` for an edge
    /// with no row in the fit.
    pub scatter: Vec<f64>,
    /// How many of the edge's rows another edge also saw.
    pub n_tied: Vec<i64>,
}

/// The eliminated system in the edges alone, at one set of row weights.
///
/// Each point's world depth is at its own weighted mean over the rows that saw
/// it, so it never enters the solve; what is left is the residual of every row
/// against that mean, summed onto the edge it came from. The operator is
/// therefore a pass over the rows and never a matrix.
struct Fit<'a> {
    ee: &'a [usize],
    gid: &'a [usize],
    n_edge: usize,
    n_group: usize,
    ww: &'a [f64],
    /// Weight sum per group, floored at one so an empty group never divides.
    gsum: Vec<f64>,
    /// The diagonal of the operator, which preconditions the solve.
    diag: Vec<f64>,
}

impl<'a> Fit<'a> {
    fn new(
        ee: &'a [usize],
        gid: &'a [usize],
        n_edge: usize,
        n_group: usize,
        ww: &'a [f64],
    ) -> Self {
        let mut gsum = vec![0.0; n_group];
        for (r, &g) in gid.iter().enumerate() {
            gsum[g] += ww[r];
        }
        for v in gsum.iter_mut() {
            if *v <= 0.0 {
                *v = 1.0;
            }
        }
        let mut diag = vec![0.0; n_edge];
        for (r, &e) in ee.iter().enumerate() {
            let share = ww[r] / gsum[gid[r]];
            diag[e] += ww[r] * (1.0 - share);
        }
        for v in diag.iter_mut() {
            if *v <= 0.0 {
                *v = 1.0;
            }
        }
        Fit {
            ee,
            gid,
            n_edge,
            n_group,
            ww,
            gsum,
            diag,
        }
    }

    /// Each row less its own point's weighted mean over the rows.
    fn centred(&self, row: &[f64], out: &mut [f64]) {
        let mut mean = vec![0.0; self.n_group];
        for (r, &g) in self.gid.iter().enumerate() {
            mean[g] += self.ww[r] * row[r];
        }
        for (g, v) in mean.iter_mut().enumerate() {
            *v /= self.gsum[g];
        }
        for (r, &g) in self.gid.iter().enumerate() {
            out[r] = row[r] - mean[g];
        }
    }

    /// The operator: spread onto rows, centre, weight, gather back.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let spread: Vec<f64> = self.ee.iter().map(|&e| x[e]).collect();
        let mut centred = vec![0.0; spread.len()];
        self.centred(&spread, &mut centred);
        let mut out = vec![0.0; self.n_edge];
        for (r, &e) in self.ee.iter().enumerate() {
            out[e] += self.ww[r] * centred[r];
        }
        out
    }

    /// What the depths themselves put on the right-hand side.
    fn rhs(&self, vv: &[f64]) -> Vec<f64> {
        let mut centred = vec![0.0; vv.len()];
        self.centred(vv, &mut centred);
        let mut out = vec![0.0; self.n_edge];
        for (r, &e) in self.ee.iter().enumerate() {
            out[e] -= self.ww[r] * centred[r];
        }
        out
    }

    /// Per row, what the fit leaves of `x_edge + log z - log depth`.
    fn residual(&self, x: &[f64], vv: &[f64]) -> Vec<f64> {
        let sum: Vec<f64> = self
            .ee
            .iter()
            .enumerate()
            .map(|(r, &e)| x[e] + vv[r])
            .collect();
        let mut out = vec![0.0; sum.len()];
        self.centred(&sum, &mut out);
        out
    }
}

/// The least-squares lengths, by preconditioned conjugate gradient.
///
/// The operator is positive semi-definite with the constant vector in its null
/// space, which is the one freedom a set of RELATIVE lengths does not have;
/// the right-hand side is orthogonal to it, so the iteration never leaves the
/// complement. The result is gauged to a median log length of zero.
fn conjugate_gradient(
    fit: &Fit<'_>,
    rhs: &[f64],
    steps: usize,
    tol: f64,
    start: &[f64],
) -> Vec<f64> {
    let mut x = start.to_vec();
    let ax = fit.apply(&x);
    let mut r: Vec<f64> = (0..fit.n_edge).map(|e| rhs[e] - ax[e]).collect();
    let mut z: Vec<f64> = (0..fit.n_edge).map(|e| r[e] / fit.diag[e]).collect();
    let mut p = z.clone();
    let mut rz: f64 = (0..fit.n_edge).map(|e| r[e] * z[e]).sum();
    let rhs_max = rhs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let bar = tol * if rhs_max == 0.0 { 1.0 } else { rhs_max };
    for _step in 0..steps {
        let r_max = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if r_max <= bar || rz <= 0.0 {
            break;
        }
        let ap = fit.apply(&p);
        let denom: f64 = (0..fit.n_edge).map(|e| p[e] * ap[e]).sum();
        if denom <= 0.0 {
            break;
        }
        let alpha = rz / denom;
        for e in 0..fit.n_edge {
            x[e] += alpha * p[e];
            r[e] -= alpha * ap[e];
            z[e] = r[e] / fit.diag[e];
        }
        let rz_next: f64 = (0..fit.n_edge).map(|e| r[e] * z[e]).sum();
        let beta = rz_next / rz;
        for e in 0..fit.n_edge {
            p[e] = z[e] + beta * p[e];
        }
        rz = rz_next;
    }
    let med = median(&x);
    for v in x.iter_mut() {
        *v -= med;
    }
    x
}

/// Relative baseline lengths, from the depths each pair's own solve implies.
///
/// The whole graph is one fit of
/// `log z(edge, frame, point) = D(frame, point) - x(edge)`, with `x` the log
/// baseline length and `D` the log world depth.
/// The `D` are eliminated rather than solved for, so the operator is a pass
/// over the rows and never a matrix.
///
/// A row is TIED when another edge saw the same point from the same frame;
/// only tied rows relate one baseline to another. An edge needs `min_tied`
/// tied rows before it states a length, and an edge without them comes back
/// `NaN` so that a centre solve constrains its direction only. Rows are
/// reweighted by their own absolute residual against the graph's median for
/// `rounds` rounds, so a wild depth stops carrying the fit.
///
/// # Errors
///
/// [`TranslationAveragingError`]: `TooManyEdges`; `Length` when an array does
/// not match `edge_of_row`; `EdgeOfRow` or `Depth` for the first row that has
/// one; and `LengthOutOfRange` for the first edge whose length no positive
/// `f64` holds, as between depths at the two ends of the `f64` range.
pub fn relative_lengths(
    rows: DepthRows<'_>,
    rounds: usize,
    min_tied: usize,
) -> Result<RelativeLengths, TranslationAveragingError> {
    let n_row = rows.edge_of_row.len();
    let n_edge = rows.n_edges;
    if n_edge > MAX_LENGTH_EDGES {
        return Err(TranslationAveragingError::TooManyEdges { n_edges: n_edge });
    }
    check_length("frame_of_row", rows.frame_of_row.len(), "row", n_row)?;
    check_length("point_of_row", rows.point_of_row.len(), "row", n_row)?;
    check_length("depth_of_row", rows.depth_of_row.len(), "row", n_row)?;
    for (row, (&edge, &depth)) in rows.edge_of_row.iter().zip(rows.depth_of_row).enumerate() {
        if edge as usize >= n_edge {
            return Err(TranslationAveragingError::EdgeOfRow {
                row,
                edge,
                n_edges: n_edge,
            });
        }
        if !depth.is_finite() || depth <= 0.0 {
            return Err(TranslationAveragingError::Depth { row, depth });
        }
    }
    let mut out = RelativeLengths {
        lengths: vec![f64::NAN; n_edge],
        scatter: vec![f64::NAN; n_edge],
        n_tied: vec![0i64; n_edge],
    };
    if n_row == 0 {
        return Ok(out);
    }

    let ee_all: Vec<usize> = rows.edge_of_row.iter().map(|&v| v as usize).collect();
    let vv_all: Vec<f64> = rows.depth_of_row.iter().map(|&z| z.ln()).collect();

    // Groups are `(frame, point)` pairs. Their labels never enter the
    // arithmetic (every reduction runs in row order), so they are handed out
    // in first-appearance order.
    let mut label: HashMap<(u32, u32), usize> = HashMap::new();
    let mut gid_all: Vec<usize> = Vec::with_capacity(n_row);
    for r in 0..n_row {
        let key = (rows.frame_of_row[r], rows.point_of_row[r]);
        let next = label.len();
        gid_all.push(*label.entry(key).or_insert(next));
    }
    let mut group_rows = vec![0usize; label.len()];
    for &g in &gid_all {
        group_rows[g] += 1;
    }

    // A row is tied when another edge saw the same point from the same frame.
    for r in 0..n_row {
        if group_rows[gid_all[r]] > 1 {
            out.n_tied[ee_all[r]] += 1;
        }
    }
    let has: Vec<bool> = out.n_tied.iter().map(|&t| t as usize >= min_tied).collect();
    if !ee_all.iter().any(|&e| has[e]) {
        return Ok(out);
    }

    let mut ee: Vec<usize> = Vec::new();
    let mut vv: Vec<f64> = Vec::new();
    let mut gid: Vec<usize> = Vec::new();
    let mut relabel: HashMap<usize, usize> = HashMap::new();
    for r in 0..n_row {
        if !has[ee_all[r]] {
            continue;
        }
        ee.push(ee_all[r]);
        vv.push(vv_all[r]);
        let next = relabel.len();
        gid.push(*relabel.entry(gid_all[r]).or_insert(next));
    }
    let n_group = relabel.len();

    let mut ww = vec![1.0; ee.len()];
    let mut x = vec![0.0; n_edge];
    let mut resid = vec![0.0; ee.len()];
    for _round in 0..rounds.max(1) {
        let fit = Fit::new(&ee, &gid, n_edge, n_group, &ww);
        let rhs = fit.rhs(&vv);
        x = conjugate_gradient(&fit, &rhs, CG_STEPS, CG_TOL, &x);
        resid = fit.residual(&x, &vv).iter().map(|v| v.abs()).collect();
        let med = median_floor(&resid);
        for (r, w) in ww.iter_mut().enumerate() {
            *w = 1.0 / (1.0 + resid[r] / med);
        }
    }

    // The scatter is each edge's own median absolute residual.
    let mut by_edge: Vec<Vec<f64>> = vec![Vec::new(); n_edge];
    for (r, &e) in ee.iter().enumerate() {
        by_edge[e].push(resid[r]);
    }
    for (e, rs) in by_edge.iter_mut().enumerate() {
        if !rs.is_empty() {
            out.scatter[e] = median_in_place(rs);
        }
    }
    for e in 0..n_edge {
        if has[e] {
            let length = x[e].exp();
            if !length.is_finite() || length <= 0.0 {
                return Err(TranslationAveragingError::LengthOutOfRange { edge: e });
            }
            out.lengths[e] = length;
        }
    }
    Ok(out)
}

// ── Orientation ───────────────────────────────────────────────────────────

/// One world ray per observation, with the frame it was seen from and the
/// point it saw.
#[derive(Debug, Clone, Copy)]
pub struct OrientationRays<'a> {
    /// Camera centres, three components per frame.
    pub centres: &'a [f64],
    /// Unit world rays, three components per observation.
    pub rays_world: &'a [f64],
    /// Which point each ray saw.
    pub point_of_ray: &'a [u32],
    /// Which frame each ray was seen from.
    pub frame_of_ray: &'a [u32],
}

/// The orientation reading of one constellation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientationReading {
    /// The parallax-weighted front-minus-behind vote, in radians. Negative
    /// says the constellation should be reflected.
    pub angw: f64,
    /// Observations seeing their point in front.
    pub obs_front: usize,
    /// Observations of every point the reading solved.
    pub obs_total: usize,
    /// [`Self::obs_front`] over [`Self::obs_total`].
    pub obs_frac: f64,
    /// [`Self::angw`] over [`Self::obs_total`].
    pub angw_per_obs: f64,
    /// How far [`Self::obs_frac`] sits from one half, doubled.
    pub margin_frac: f64,
    /// Points in front of every camera that saw them.
    pub points: usize,
    /// Points whose widest ray pair is inside the caller's angular bound.
    pub thin: usize,
    /// Points behind at least one camera that saw them.
    pub behind: usize,
}

/// The one bit the directions cannot state: which of the two mirror-image
/// constellations has the structure in front of the cameras.
///
/// Pairwise directions determine the constellation only up to the point
/// reflection `c -> -c`, because the form the averaging builds is quadratic in
/// the centres and does not contain them. For every point with two or more
/// observations the point is solved at the given centres by the least-squares
/// midpoint over its rays and each observation's depth along its own ray is
/// read; the reading is the parallax-weighted vote
/// `sum_points theta_widest * (n_front - n_behind)`. A point's cheirality
/// statement is worth exactly the parallax it was measured with: a point
/// inside `angular_bound` is a bearing whose depth sign is a coin toss, and it
/// contributes nothing beyond its own small angle.
///
/// The reading is exactly antisymmetric under `c -> -c`, so one pass describes
/// both orientations.
///
/// # Errors
///
/// [`TranslationAveragingError`]: `Length` or `TriplesLength` when an array
/// does not match `point_of_ray`; `CentresNotTriples`; `FrameOfRay` for the
/// first ray whose frame has no centre; `AngularBound`; and `RayNotUnit` or
/// `NonFiniteCentre` among the rays the reading uses, those of the points two
/// or more rays see.
pub fn orientation_reading(
    rays: OrientationRays<'_>,
    angular_bound: f64,
) -> Result<OrientationReading, TranslationAveragingError> {
    let n_ray = rays.point_of_ray.len();
    check_length("frame_of_ray", rays.frame_of_ray.len(), "ray", n_ray)?;
    check_triples("rays_world", rays.rays_world.len(), "ray", n_ray)?;
    if !rays.centres.len().is_multiple_of(3) {
        return Err(TranslationAveragingError::CentresNotTriples {
            len: rays.centres.len(),
        });
    }
    let n_frames = rays.centres.len() / 3;
    for (ray, &frame) in rays.frame_of_ray.iter().enumerate() {
        if frame as usize >= n_frames {
            return Err(TranslationAveragingError::FrameOfRay {
                ray,
                frame,
                n_frames,
            });
        }
    }
    if angular_bound.is_nan() {
        return Err(TranslationAveragingError::AngularBound);
    }

    // Points are grouped in first-appearance order, and each point's rays keep
    // the caller's own row order, so every reduction is sequential in it.
    let mut label: HashMap<u32, usize> = HashMap::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for r in 0..n_ray {
        let next = label.len();
        let slot = *label.entry(rays.point_of_ray[r]).or_insert(next);
        if slot == members.len() {
            members.push(Vec::new());
        }
        members[slot].push(r);
    }

    let mut dirs: Vec<Vector3<f64>> = Vec::new();
    let mut cs: Vec<Point3<f64>> = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    for rowset in &members {
        if rowset.len() < 2 {
            continue;
        }
        offsets.push(dirs.len());
        for &r in rowset {
            let dir = Vector3::new(
                rays.rays_world[3 * r],
                rays.rays_world[3 * r + 1],
                rays.rays_world[3 * r + 2],
            );
            let norm = dir.norm();
            if !is_unit(norm) {
                return Err(TranslationAveragingError::RayNotUnit { ray: r, norm });
            }
            let frame = rays.frame_of_ray[r];
            let f = frame as usize;
            let centre = Point3::new(
                rays.centres[3 * f],
                rays.centres[3 * f + 1],
                rays.centres[3 * f + 2],
            );
            if !centre.iter().all(|v| v.is_finite()) {
                return Err(TranslationAveragingError::NonFiniteCentre { frame, ray: r });
            }
            dirs.push(dir);
            cs.push(centre);
        }
    }
    offsets.push(dirs.len());
    let tris = triangulate_batch(&dirs, &cs, &offsets)
        .expect("a direction and a centre pushed together, offsets ascending over them");

    let mut angw = 0.0f64;
    let mut obs_front = 0usize;
    let mut obs_total = 0usize;
    let (mut points, mut thin, mut behind) = (0usize, 0usize, 0usize);
    for (k, tri) in tris.iter().enumerate() {
        let (lo, hi) = (offsets[k], offsets[k + 1]);
        let widest = smallest_pairwise_cosine(&dirs[lo..hi])
            .clamp(-1.0, 1.0)
            .acos();
        let p = tri.point.coords;
        let mut front = 0usize;
        for r in lo..hi {
            if (p - cs[r].coords).dot(&dirs[r]) > 0.0 {
                front += 1;
            }
        }
        let total = hi - lo;
        obs_front += front;
        obs_total += total;
        angw += widest * (front as f64 - (total - front) as f64);
        if widest <= angular_bound {
            thin += 1;
        } else if front < total {
            behind += 1;
        } else {
            points += 1;
        }
    }
    let obs_frac = obs_front as f64 / obs_total.max(1) as f64;
    Ok(OrientationReading {
        angw,
        obs_front,
        obs_total,
        obs_frac,
        angw_per_obs: angw / obs_total.max(1) as f64,
        margin_frac: (2.0 * obs_frac - 1.0).abs(),
        points,
        thin,
        behind,
    })
}

#[cfg(test)]
mod tests;
