// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pairwise-flow normal, [`pairwise_flow_normal`]: the bench normal step
//! that renders every observation's photograph onto one plane through the
//! point, computes dense optical flow between the renders of pairs of
//! observations, fits the plane through the point to each pair's flow over
//! discs of several radii, and turns the patch to the combined normal at the
//! largest radius where the pairs agree within their own precision.
//! `specs/core/bench/pairwise-flow-normal.md` is the design.
//!
//! The step runs in rounds, each rendering on the plane the last found. Its
//! pieces each do one part of a round, for one round's plane and one pair:
//!
//! - `crops`: the grid every view of a round shares, the views left out as
//!   too oblique, each remaining view's crop rendered on that grid through
//!   its camera model, the Gaussian pyramid of each crop, and the level a pair
//!   is read at;
//! - `model`: the flow a candidate plane through the point predicts from one
//!   crop to another, by exact ray-plane geometry, and its derivative;
//! - `flow`: the DIS flow between two crops at a pair's level;
//! - `texture`: how much each sample's flow is worth, from the two crops'
//!   structure tensors significant against noise, the photometric residual
//!   and the floor on the flow's precision;
//! - `fit`: the robust weighted fit of one pair's normal and offset over a
//!   disc, and its two σ;
//! - `support`: the pairs combined at each radius, the support rule and a
//!   round's answer;
//! - `rounds`: one round composed from the pieces, and its report;
//! - `report`: the report's public types.

use std::sync::Mutex;

use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::edited::EditedReconstruction;

use super::super::evaluate::{check_observation_views, check_views};
use super::super::track::EditableTrack;
use super::working_memory::grid_bytes;
use super::{
    check_ranges, in_views_once, mean_view_direction, normal_preconditions, patch_frame_of,
    turn_and_read, view_directions, NormalError, NormalEstimate, NormalReport, TurnSurface,
    DEFAULT_RESOLUTION,
};

pub(super) mod crops;
mod fit;
mod flow;
pub(super) mod model;
mod report;
mod rounds;
mod support;
pub(super) mod texture;

#[cfg(test)]
mod scene;
#[cfg(test)]
mod tests;

pub use report::{
    PairwiseFlowCrop, PairwiseFlowFit, PairwiseFlowOutcome, PairwiseFlowPair, PairwiseFlowRadius,
    PairwiseFlowRound, PairwiseFlowRounds,
};

/// How many rounds the step runs, each rendering on the plane the last found,
/// the first on the given normal. A point with two observations the step
/// renders, one pair, runs one round. Measured on real points up to 3 rounds,
/// not beyond.
const ROUNDS: u32 = 3;
/// A view more than this from the round's plane normal, at the point, is left
/// out of that round, degrees. The prototype's.
const MAX_VIEW_ANGLE_DEG: f64 = 80.0;
/// A normal more than this from the mean viewing direction of the point's
/// views is no answer, degrees: the views cannot see such a plane. The
/// prototype's.
const MAX_NORMAL_FROM_MEAN_VIEW_DEG: f64 = 80.0;
/// The least samples along one side of the patch. The grid is otherwise one
/// sample per photograph pixel of the finest view. The prototype's bound.
const MIN_SAMPLES_PER_PATCH: u32 = 24;
/// The most samples along one side of the patch the grid takes. The
/// prototype's bound.
const MAX_SAMPLES_PER_PATCH: u32 = 128;
/// The crop's half-width in the world, in patch half-extents.
const CROP_HALF_EXTENTS: f64 = 3.0;
/// The least crop half-width, in photograph pixels of the point's finest
/// view.
const MIN_CROP_HALF_WIDTH_PX: f64 = 48.0;
/// The most samples along one side of a rendered crop; past it the grid is
/// coarsened, which happens only for a patch under about 4.5 px across in its
/// finest view. It bounds the memory of a render and of a pair's flow.
pub(super) const MAX_CROP_SAMPLES: u32 = 512;
/// The radii of the discs the planes are fitted over, in patch half-extents,
/// ascending.
const RADII: [f64; 10] = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
/// The index in [`RADII`], 1 half-extent, of the radius whose combined
/// normal, over the pairs with a finite `σ`, is the next round's plane when a
/// round has no answer. The prototype's choice.
const FALLBACK_RADIUS: usize = 2;
/// The index in [`RADII`], 1 half-extent, of the radius a point with only two
/// observations the step renders is read at, where there is no agreement to
/// test.
const SINGLE_PAIR_RADIUS: usize = 2;
/// The most pairs a round reads. A round with more pairs of rendered crops
/// reads this many, chosen by a shuffle with a fixed seed, the same choice
/// for the same number of crops. The prototype's cap.
pub(super) const MAX_PAIRS: usize = 10;
/// The largest tilt of the coarse grid of normals each pair's fit starts
/// from, degrees.
const MAX_GRID_TILT_DEG: f64 = 85.0;
/// The step between the coarse grid's tilts, degrees.
const GRID_TILT_STEP_DEG: f64 = 10.0;
/// The step between the coarse grid's azimuths, degrees.
const GRID_AZIMUTH_STEP_DEG: f64 = 30.0;
/// Tukey's constant for the pair fit's robust weights, in units of the
/// whitened residuals' robust scale: the usual one of 95% efficiency.
const TUKEY_C: f64 = 4.685;
/// How far apart two flow errors are before they are independent, in pixels
/// of the pair's coarser view as its crop reads them (one sample per pixel
/// for a view read through its image pyramid). It is also the side of the
/// square the crops' structure tensors are summed over.
const CORRELATION_LENGTH_PX: f64 = 8.0;
/// The share of windows of pure noise whose larger structure-tensor
/// eigenvalue may pass the significance threshold.
const NOISE_FALSE_ALARM: f64 = 0.001;
/// A floor on the precision of one correlated square's flow, in pixels of the
/// pair's coarser view as its crop reads them: its covariance is the
/// texture's plus this squared. On synthetic scenes 0.02 left the error 1 to
/// 2 times `σ`, and 0.05 under `σ`.
const FLOW_FLOOR_PX: f64 = 0.03;
/// The largest `σ` a normal may have and still be a determined answer,
/// degrees: a pair's fit, a radius's combined normal, or a single pair's.
const MAX_SIGMA_DEG: f64 = 10.0;
/// A pair joins the combined normal at a radius when its normal is within
/// this many times its `σ`, plus [`AGREEMENT_MARGIN_DEG`], of the pairs'
/// medoid, the pair normal nearest all the others.
const AGREEMENT_SIGMAS: f64 = 3.0;
/// The margin added to [`AGREEMENT_SIGMAS`] times a pair's `σ`, degrees.
const AGREEMENT_MARGIN_DEG: f64 = 5.0;
/// The pairs agree at a radius when their mean χ² is at most this. On real
/// points 2 turned more points than 1, at about the same angle.
const MAX_MEAN_CHI2: f64 = 2.0;

/// The settings of the pairwise-flow normal.
///
/// Everything else the step reads is a constant of this module;
/// `specs/core/bench/pairwise-flow-normal.md` § "Constants" gives each value
/// and where it comes from.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct PairwiseFlowNormalOptions {
    /// Samples along one side of the patch bitmap the step renders and of the
    /// tiles it reads the turned patch back on, where the reconstruction
    /// stores no patch bitmaps. One that stores them is rendered and read at
    /// their resolution. The normal does not depend on it.
    #[param(range = 2..=1024)]
    pub resolution: u32,
}

impl Default for PairwiseFlowNormalOptions {
    fn default() -> Self {
        Self {
            resolution: DEFAULT_RESOLUTION,
        }
    }
}

/// The bytes one pair being read holds on the largest crop. Its flow holds
/// about 115 a sample, and then its samples and their fits about 280. While a
/// thread waits in one pair's flow it can start another pair, which the larger
/// of the two leaves room for.
pub(super) const PAIR_BYTES: u64 = grid_bytes(MAX_CROP_SAMPLES, 280);

impl PairwiseFlowNormalOptions {
    /// Whether the resolution is within the range its schema states, 2 to
    /// 1024; otherwise [`NormalError::BadPairwiseFlowOption`] names it.
    pub fn check(&self) -> Result<(), NormalError> {
        check_ranges(self).map_err(NormalError::BadPairwiseFlowOption)
    }
}

/// Turn the track's patch to the plane on which dense optical flow between
/// pairs of its observations agrees, at the largest support where it agrees.
///
/// In each round every `in` observation's photograph is rendered onto one
/// plane through the patch's centre, on one grid all the views share; a view
/// more than `MAX_VIEW_ANGLE_DEG` from the
/// plane's normal is left out. For every pair of rendered crops, or
/// `MAX_PAIRS` of them, the DIS flow from one to
/// the other is computed at the pyramid level of the pair's coarser view, and
/// the plane through the point with a free 2D offset is fitted to that flow
/// over a disc at each of `RADII`, with a σ from
/// the crops' texture and one from the fit's residuals. At each radius the
/// determined pairs (σ at most `MAX_SIGMA_DEG`)
/// are combined, and the round's answer is the combined normal at the
/// largest radius where at least two are determined and their mean χ² is at
/// most `MAX_MEAN_CHI2`.
///
/// The first round renders on the given normal, each later round on the
/// answer of the round before, or where it had none on its fallback, the
/// combination at `FALLBACK_RADIUS` over every
/// pair with a finite σ. A point with two observations the step renders runs
/// one round and reads its one pair at
/// `SINGLE_PAIR_RADIUS`. An answer more than
/// `MAX_NORMAL_FROM_MEAN_VIEW_DEG` from the mean
/// viewing direction ends the step as [`PairwiseFlowOutcome::Unstable`].
///
/// Only [`PairwiseFlowOutcome::Turned`] and
/// [`PairwiseFlowOutcome::SinglePair`] move the normal; under
/// [`PairwiseFlowOutcome::Undetermined`] and
/// [`PairwiseFlowOutcome::Unstable`] the track is read back at the normal it
/// was given. The step reads no keypoint and moves no keypoint and not the
/// centre, and ends as the other normal steps do: the track is turned with
/// [`tilt_patch`](crate::bench::tilt_patch) and read back, its bitmap
/// rendered.
///
/// Refused, as every normal step refuses them, for a track at the cluster
/// stage, one with no patch, one at infinity, one with fewer than two `in`
/// observations, too few views, and settings
/// [`PairwiseFlowNormalOptions::check`] refuses; an observation naming an
/// image `images` holds no view for is refused as
/// [`EvaluateError::NoView`](crate::bench::EvaluateError::NoView); a refusal
/// of the flow is [`NormalError::Flow`]. Cancelled
/// through `progress` between pairs and between radii, as
/// [`NormalError::Cancelled`].
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{pairwise_flow_normal, PairwiseFlowNormalOptions};
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     track: &sfmtool_core::bench::EditableTrack,
/// #     edited: &sfmtool_core::EditedReconstruction,
/// #     images: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (turned, report) = pairwise_flow_normal(
///     track,
///     edited,
///     images,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &PairwiseFlowNormalOptions::default(),
///     &Progress::none(),
/// )?;
/// println!("{report}"); // "3 rounds; 10 of 10 pairs agree at 1.5 half-extents (χ² 1.4), σ 1.83°, …"
/// # let _ = turned;
/// # Ok(())
/// # }
/// ```
pub fn pairwise_flow_normal(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &PairwiseFlowNormalOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError> {
    check_views(edited, images)?;
    normal_preconditions(track)?;
    check_observation_views(track, images)?;
    options.check()?;
    let patch = patch_frame_of(track);
    let given = patch.normal();
    let attempted = in_views_once(track);
    let views: Vec<ProjectedImage<'_>> = attempted
        .iter()
        .map(|&(_, image)| images[image as usize])
        .collect();
    let point = patch.center;
    let mean_view = mean_view_direction(&view_directions(point, &views), given);
    let state = rounds::Point {
        point,
        axes: [patch.u_axis, patch.v_axis],
        half_extent: patch.half_extent[0],
        observations: track.observations.len(),
        attempted,
        regions: views
            .iter()
            .map(|view| Mutex::new(ViewRegions::new(view.source, pool)))
            .collect(),
        views,
        mean_view,
    };
    let count = if state.single_pair() { 1 } else { ROUNDS };
    // The plane has no sign; it is rendered facing the views.
    let mut plane = if given.dot(&mean_view) < 0.0 {
        -given
    } else {
        given
    };
    let mut rounds = Vec::new();
    let mut last = None;
    {
        let phase = progress.phase("pairwise flow normal");
        for k in 0..count {
            let round_phase = phase.phase("round");
            let (round, decision) = state.round(plane, k + 1 < count, &round_phase)?;
            rounds.push(round);
            let next = decision.next_plane;
            last = Some(decision);
            match next {
                Some(n) => plane = n,
                None => break,
            }
        }
    }
    let decision = last.expect("at least one round runs");
    // Keep the face the patch showed.
    let answer = decision
        .normal
        .map(|n| if n.dot(&given) < 0.0 { -n } else { n });
    let report = PairwiseFlowRounds {
        rounds,
        outcome: decision.outcome,
        chosen_radius: answer.and(decision.chosen.map(|k| RADII[k])),
        normal: answer.map(Into::into),
        sigma_deg: answer.and(decision.sigma_deg),
        turn_deg: answer.map(|n| support::angle_deg(given, n)),
    };
    turn_and_read(
        track,
        edited,
        images,
        pool,
        answer.unwrap_or(given),
        NormalEstimate::PairwiseFlow(Box::new(report)),
        options.resolution,
        TurnSurface::Flat,
        progress,
    )
}
