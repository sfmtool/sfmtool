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
use crate::features::optical_flow::DisFlowParams;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::edited::EditedReconstruction;

use super::super::evaluate::{check_observation_views, check_views};
use super::super::fit::FitOptions;
use super::super::track::EditableTrack;
use super::working_memory::{grid_bytes, MAX_POINT_WORKING_BYTES};
use super::{
    check_ranges, in_views_once, mean_view_direction, normal_preconditions, patch_frame_of,
    turn_and_read, under, view_directions, NormalError, NormalEstimate, NormalReport, TurnSurface,
    MAX_LIST_LEN,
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

/// The most work one pair's flow may be, in the sample reads
/// [`PairwiseFlowNormalOptions::flow_work`] counts: about 40 times
/// that of the default flow on a crop of 1,024 samples a side, the largest
/// [`PairwiseFlowNormalOptions::max_crop_samples`]. Each of the flow's settings
/// is accepted at its largest value on a default crop or on a smaller one; what
/// is refused is several large ones together, which would run one pair for
/// minutes.
const MAX_FLOW_WORK: f64 = 1.0e11;

/// The most normals the coarse grid each pair's fit starts from may hold,
/// about 42 times the default grid's 97: each is scored on up to 4,096 of a
/// disc's samples, for every pair at every radius.
const MAX_GRID_NORMALS: f64 = 4096.0;

/// How the pairwise-flow normal renders its crops, computes its flows, fits
/// its planes and chooses its support.
///
/// The defaults and where each comes from are in
/// `specs/core/bench/pairwise-flow-normal.md` § "Parameters"; [`Self::check`]
/// says which values the step takes.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct PairwiseFlowNormalOptions {
    /// How many rounds the step runs, each rendering on the plane the last
    /// found, the first on the given normal. A point with two observations the
    /// step renders, one pair, runs one round.
    #[param(range = 1..=1000)]
    pub rounds: u32,
    /// A view more than this from the round's plane normal, at the point, is
    /// left out of that round.
    #[param(label = "Max view angle", range = 0.0..=90.0, unit = "deg")]
    pub max_view_angle_deg: f64,
    /// A normal more than this from the mean viewing direction of the point's
    /// views is no answer: the views cannot see such a plane.
    #[param(label = "Max normal from mean view", range = 0.0..=90.0, unit = "deg")]
    pub max_normal_from_mean_view_deg: f64,
    /// The radius whose combined normal, over the pairs with a finite `σ`, is
    /// the next round's plane when a round has no answer, in patch
    /// half-extents. One of `radii`.
    #[param(range = 0.0..)]
    pub fallback_radius: f64,
    /// The least samples along one side of the patch. The grid is otherwise
    /// one sample per photograph pixel of the finest view.
    #[param(range = 2..)]
    pub min_samples_per_patch: u32,
    /// The most samples along one side of the patch the grid takes.
    pub max_samples_per_patch: u32,
    /// The crop's half-width in the world, in patch half-extents.
    #[param(range = 1.0..)]
    pub crop_half_extents: f64,
    /// The least crop half-width, in photograph pixels of the point's finest
    /// view.
    #[param(label = "Min crop half width", range = 0.0.., unit = "px")]
    pub min_crop_half_width_px: f64,
    /// The most samples along one side of a rendered crop; past it the grid is
    /// coarsened. At most 1024: every pair being read holds its flow and its
    /// samples on a crop of that side, up to 280 MiB at this limit.
    #[param(range = ..=1024)]
    pub max_crop_samples: u32,
    /// The radii of the discs the planes are fitted over, in patch
    /// half-extents, ascending, at most 64 of them.
    #[param(range = 0.0..)]
    pub radii: Vec<f64>,
    /// The most pairs a round reads. A round with more pairs of rendered crops
    /// reads this many, chosen by a shuffle with a fixed seed, the same choice
    /// for the same number of crops.
    #[param(range = 2..)]
    pub max_pairs: usize,
    /// The optical flow between two crops. By default it is the high-quality
    /// preset, solved down to full resolution (`finest_scale` 0) with a patch
    /// at every pixel (`patch_stride` 1).
    // The preset is `DisFlowParams::high_quality`.
    pub flow: DisFlowParams,
    /// The largest tilt of the coarse grid of normals each pair's fit starts
    /// from.
    #[param(label = "Max grid tilt", range = 0.0..90.0, unit = "deg")]
    pub max_grid_tilt_deg: f64,
    /// The step between the coarse grid's tilts.
    #[param(label = "Grid tilt step", range = 0.0.., unit = "deg")]
    pub grid_tilt_step_deg: f64,
    /// The step between the coarse grid's azimuths.
    #[param(label = "Grid azimuth step", range = 0.0..=360.0, unit = "deg")]
    pub grid_azimuth_step_deg: f64,
    /// Tukey's constant for the pair fit's robust weights, in units of the
    /// whitened residuals' robust scale.
    #[param(label = "Tukey constant", range = 0.0..)]
    pub tukey_c: f64,
    /// How far apart two flow errors are before they are independent, in
    /// pixels of the pair's coarser view as its crop reads them (one sample
    /// per pixel for a view read through its image pyramid). It is also the
    /// side of the square the crops' structure tensors are summed over.
    #[param(label = "Correlation length", range = 0.0..=16.0, unit = "px")]
    pub correlation_length_px: f64,
    /// The share of windows of pure noise whose larger structure-tensor
    /// eigenvalue may pass the significance threshold.
    #[param(range = 0.0..1.0)]
    pub noise_false_alarm: f64,
    /// A floor on the precision of one correlated square's flow, in pixels of
    /// the pair's coarser view as its crop reads them: its covariance is the
    /// texture's plus this squared.
    #[param(label = "Flow floor", range = 0.0.., unit = "px")]
    pub flow_floor_px: f64,
    /// The largest `σ` a normal may have and still be a determined answer: a
    /// pair's fit, a radius's combined normal, or a single pair's.
    #[param(label = "Max sigma", range = 0.0.., allow_non_finite, unit = "deg")]
    pub max_sigma_deg: f64,
    /// A pair joins the combined normal at a radius when its normal is within
    /// this many times its `σ`, plus `agreement_margin_deg`, of the pairs'
    /// medoid, the pair normal nearest all the others.
    #[param(range = 0.0..)]
    pub agreement_sigmas: f64,
    /// The margin added to `agreement_sigmas` times a pair's `σ`.
    #[param(label = "Agreement margin", range = 0.0.., unit = "deg")]
    pub agreement_margin_deg: f64,
    /// The pairs agree at a radius when their mean χ² is at most this.
    #[param(label = "Max mean χ²", range = 0.0.., allow_non_finite)]
    pub max_mean_chi2: f64,
    /// The radius a point with only two observations the step renders is read
    /// at, where there is no agreement to test, in patch half-extents. One of
    /// `radii`.
    #[param(range = 0.0..)]
    pub single_pair_radius: f64,
    /// The reading the step ends with, as for the other normal steps.
    pub fit: FitOptions,
}

impl Default for PairwiseFlowNormalOptions {
    fn default() -> Self {
        Self {
            rounds: 3,
            max_view_angle_deg: 80.0,
            max_normal_from_mean_view_deg: 80.0,
            fallback_radius: 1.0,
            min_samples_per_patch: 24,
            max_samples_per_patch: 128,
            crop_half_extents: 3.0,
            min_crop_half_width_px: 48.0,
            max_crop_samples: 512,
            radii: vec![0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0],
            max_pairs: 10,
            flow: flow::default_flow(),
            max_grid_tilt_deg: 85.0,
            grid_tilt_step_deg: 10.0,
            grid_azimuth_step_deg: 30.0,
            tukey_c: 4.685,
            correlation_length_px: 8.0,
            noise_false_alarm: 0.001,
            flow_floor_px: 0.03,
            max_sigma_deg: 10.0,
            agreement_sigmas: 3.0,
            agreement_margin_deg: 5.0,
            max_mean_chi2: 2.0,
            single_pair_radius: 1.0,
            fit: FitOptions::default(),
        }
    }
}

/// What the pairs of one point being read together may hold, half of what one
/// point's step may: 29 pairs at the default crop, 7 at the largest.
const PAIRS_BYTES: u64 = MAX_POINT_WORKING_BYTES / 2;

impl PairwiseFlowNormalOptions {
    /// The bytes one pair being read holds on the largest crop. Its flow holds
    /// about 115 a sample, and then its samples and their fits about 280.
    /// While a thread waits in one pair's flow it can start another pair, which
    /// the larger of the two leaves room for.
    pub(super) fn pair_bytes(&self) -> u64 {
        grid_bytes(self.max_crop_samples, 280)
    }

    /// The most pairs of one point read at a time. It changes no answer.
    pub(super) fn pairs_at_once(&self) -> usize {
        (PAIRS_BYTES / self.pair_bytes().max(1)).max(1) as usize
    }

    /// Whether the settings are ones the step takes, naming the first that
    /// fails as [`NormalError::BadPairwiseFlowOption`] by its key path: every
    /// setting within the range its schema states; view and normal angles
    /// above 0°; radii above zero (`radii` non-empty, at most 64 and strictly
    /// ascending, and `fallback_radius` and `single_pair_radius` each one of
    /// its entries); `min_samples_per_patch` at most `max_samples_per_patch`;
    /// `max_crop_samples` of at least twice `min_samples_per_patch`; a grid of
    /// tilts in steps above 0, at azimuth steps above 0°, holding at most
    /// 4,096 normals (a grid whose tilts alone pass that is refused as
    /// `grid_tilt_step_deg`, any other as `grid_azimuth_step_deg`); a positive
    /// `tukey_c`; a `correlation_length_px` above 0, so with its range the
    /// correlated square is at most 32 samples a side at a pair's level;
    /// `noise_false_alarm` above 0; `max_sigma_deg` and `max_mean_chi2` above
    /// 0 (infinite allowed); the work of one pair's flow, its iterations over
    /// a crop of `max_crop_samples`, within a bound, refused as `flow`; and a
    /// [`Self::fit`] whose sizes the kernels can hold together.
    ///
    /// The flow's scales are checked as the flow checks them, except against
    /// an image's size, and refused as [`NormalError::Flow`]. A pair whose
    /// crops at its level are narrower than the flow's `patch_size` is not
    /// refused here: it has no flow and no fits.
    pub fn check(&self) -> Result<(), NormalError> {
        check_ranges(self).map_err(NormalError::BadPairwiseFlowOption)?;
        let bad = |name: &str| Err(NormalError::BadPairwiseFlowOption(name.to_owned()));
        let positive = |v: f64| v > 0.0;
        if !positive(self.max_view_angle_deg) {
            return bad("max_view_angle_deg");
        }
        if !positive(self.max_normal_from_mean_view_deg) {
            return bad("max_normal_from_mean_view_deg");
        }
        if self.min_samples_per_patch > self.max_samples_per_patch {
            return bad("min_samples_per_patch");
        }
        // Widened, so a `min_samples_per_patch` of 2^31 or more does not wrap.
        if u64::from(self.max_crop_samples) < 2 * u64::from(self.min_samples_per_patch) {
            return bad("max_crop_samples");
        }
        if self.radii.is_empty()
            || self.radii.len() > MAX_LIST_LEN
            || !self.radii.iter().all(|&r| positive(r))
            || !self.radii.windows(2).all(|w| w[0] < w[1])
        {
            return bad("radii");
        }
        if !self.radii.contains(&self.fallback_radius) {
            return bad("fallback_radius");
        }
        if !self.radii.contains(&self.single_pair_radius) {
            return bad("single_pair_radius");
        }
        self.flow.check_fields().map_err(NormalError::Flow)?;
        if self.flow_work() > MAX_FLOW_WORK {
            return bad("flow");
        }
        if !positive(self.grid_tilt_step_deg) {
            return bad("grid_tilt_step_deg");
        }
        if !positive(self.grid_azimuth_step_deg) {
            return bad("grid_azimuth_step_deg");
        }
        // As `fit::grid_normals` lays the grid out.
        let tilts = ((self.max_grid_tilt_deg + 1e-9) / self.grid_tilt_step_deg).floor();
        let azimuths = (360.0 / self.grid_azimuth_step_deg).ceil().max(1.0);
        if 1.0 + tilts > MAX_GRID_NORMALS {
            return bad("grid_tilt_step_deg");
        }
        if 1.0 + tilts * azimuths > MAX_GRID_NORMALS {
            return bad("grid_azimuth_step_deg");
        }
        for (name, value) in [
            ("tukey_c", self.tukey_c),
            ("correlation_length_px", self.correlation_length_px),
            ("noise_false_alarm", self.noise_false_alarm),
            ("max_sigma_deg", self.max_sigma_deg),
            ("max_mean_chi2", self.max_mean_chi2),
        ] {
            if !positive(value) {
                return bad(name);
            }
        }
        self.fit
            .check_together()
            .map_err(|key| NormalError::BadPairwiseFlowOption(under("fit", key)))
    }

    /// About how many sample reads one pair's flow makes at its finest level,
    /// on a crop of [`Self::max_crop_samples`]: each descent iteration reads
    /// every patch, and each Jacobi iteration a handful of values per sample.
    /// A patch wider than the crop has no flow, and so no work.
    fn flow_work(&self) -> f64 {
        let flow = &self.flow;
        if flow.patch_size > self.max_crop_samples {
            return 0.0;
        }
        let samples = f64::from(self.max_crop_samples).powi(2);
        let patches_per_side =
            f64::from((self.max_crop_samples - flow.patch_size) / flow.patch_stride.max(1) + 1);
        let descent = f64::from(flow.grad_descent_iterations)
            * (patches_per_side * f64::from(flow.patch_size)).powi(2);
        let jacobi = 8.0
            * f64::from(flow.variational_outer_iterations_base)
            * f64::from(flow.variational_jacobi_iterations);
        descent
            + if flow.variational_refinement {
                samples * jacobi
            } else {
                0.0
            }
    }
}

/// Turn the track's patch to the plane on which dense optical flow between
/// pairs of its observations agrees, at the largest support where it agrees.
///
/// In each round every `in` observation's photograph is rendered onto one
/// plane through the patch's centre, on one grid all the views share; a view
/// more than [`PairwiseFlowNormalOptions::max_view_angle_deg`] from the
/// plane's normal is left out. For every pair of rendered crops, or
/// [`PairwiseFlowNormalOptions::max_pairs`] of them, the DIS flow from one to
/// the other is computed at the pyramid level of the pair's coarser view, and
/// the plane through the point with a free 2D offset is fitted to that flow
/// over a disc at each of [`PairwiseFlowNormalOptions::radii`], with a σ from
/// the crops' texture and one from the fit's residuals. At each radius the
/// determined pairs (σ at most [`PairwiseFlowNormalOptions::max_sigma_deg`])
/// are combined, and the round's answer is the combined normal at the
/// largest radius where at least two are determined and their mean χ² is at
/// most [`PairwiseFlowNormalOptions::max_mean_chi2`].
///
/// The first round renders on the given normal, each later round on the
/// answer of the round before, or where it had none on its fallback, the
/// combination at [`PairwiseFlowNormalOptions::fallback_radius`] over every
/// pair with a finite σ. A point with two observations the step renders runs
/// one round and reads its one pair at
/// [`PairwiseFlowNormalOptions::single_pair_radius`]. An answer more than
/// [`PairwiseFlowNormalOptions::max_normal_from_mean_view_deg`] from the mean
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
/// [`EvaluateError::NoView`](crate::bench::EvaluateError::NoView); a flow
/// refusal the check could not foresee is [`NormalError::Flow`]. Cancelled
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
        options,
    };
    let count = if state.single_pair() {
        1
    } else {
        options.rounds
    };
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
        chosen_radius: answer.and(decision.chosen.map(|k| options.radii[k])),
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
        &options.fit,
        TurnSurface::Flat,
        progress,
    )
}
