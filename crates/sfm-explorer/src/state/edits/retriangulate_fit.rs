// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which of a point's observations a retriangulation reads: the two entries of
//! the `Retriangulate Point ▸` and `Retriangulate All Points ▸` submenus and
//! the wire's `fit`, and what a run of the consensus fit reports and selects.
//!
//! See `specs/gui/edits/retriangulate-point.md` § "The consensus fit". The fit
//! itself is the core operation's ([`PointFit::Consensus`]); what the viewer
//! adds is its default pixel bound, stated in the median noise the adjustment
//! in passes reads, and what it does with the observations the fit names: it
//! keeps every one of them in its track, counts them, and selects one.

use sfmtool_core::geometry::bundle_adjust::{AdjustmentPassesOptions, MismatchOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::triangulation::{
    retriangulate_points, ConsensusOptions, PointFit, PointVerdict, RetriangulateError,
    RetriangulateOptions, RetriangulateReport, RetriangulateWhich,
};
use sfmtool_core::reconstruction::ReconstructionError;
use sfmtool_core::EditedReconstruction;

use crate::document::PointMap;
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// What the entry of `Retriangulate Point ▸` and `Retriangulate All Points ▸`
/// that reads every observation is called, in both menus and in the tests
/// that aim at it.
pub(crate) const ALL_OBSERVATIONS_LABEL: &str = "All Observations";

/// What the entry of the two submenus that reads the consensus fit is
/// called.
pub(crate) const CONSENSUS_LABEL: &str = "Consensus";

/// Which of a point's observations a retriangulation reads: the entries of
/// the `Retriangulate Point ▸` and `Retriangulate All Points ▸` submenus, and
/// the wire's `fit` with its `consensus_px`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RetriangulateFit {
    /// *All Observations*: every usable observation, as the core operation
    /// reads them by default. The wire's default.
    AllObservations,
    /// *Consensus*: the observations a strict majority of the track agree on
    /// within `bound_px`, or within the default bound
    /// ([`default_consensus_bound`]) where it is `None`, as the menu entries
    /// ask for it.
    Consensus {
        /// The bound in pixels, finite and positive, or `None` for the
        /// default.
        bound_px: Option<f64>,
    },
}

impl RetriangulateFit {
    /// The consensus fit at the default bound: what the menus' *Consensus*
    /// entries ask for.
    pub(crate) const CONSENSUS: Self = Self::Consensus { bound_px: None };

    /// The core fit this one is for `edited`, with the bound a consensus fit
    /// reads and where it came from.
    ///
    /// # Errors
    ///
    /// [`RunEnd::Refused`] where the bound given is not a finite, positive
    /// number of pixels or the default bound cannot be measured on `edited`,
    /// and [`RunEnd::Cancelled`] where `progress`, which the measurement of
    /// the default bound reports through, was cancelled.
    pub(crate) fn resolve(
        self,
        edited: &EditedReconstruction,
        progress: &Progress<'_>,
    ) -> Result<(PointFit, Option<ConsensusBound>), RunEnd> {
        let bound = match self {
            RetriangulateFit::AllObservations => return Ok((PointFit::AllObservations, None)),
            RetriangulateFit::Consensus {
                bound_px: Some(bound_px),
            } => ConsensusBound {
                bound_px,
                median_noise_px: None,
                round: 1,
            },
            RetriangulateFit::Consensus { bound_px: None } => {
                default_consensus_bound(edited, progress)?
            }
        };
        let options =
            ConsensusOptions::new(bound.bound_px).map_err(|e| RunEnd::Refused(e.to_string()))?;
        Ok((PointFit::Consensus(options), Some(bound)))
    }

    /// What the version label says after its subject: nothing for the fit
    /// over every observation, whose label is the one the edit always had.
    pub(crate) fn label_tail(self) -> &'static str {
        match self {
            RetriangulateFit::AllObservations => "",
            RetriangulateFit::Consensus { .. } => " with the consensus fit",
        }
    }
}

/// The pixel bound a consensus run read, the median noise it was stated in
/// when it is the default, and the round of [`retriangulate_every_point`]
/// whose answer was kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ConsensusBound {
    /// The bound, in pixels.
    pub(crate) bound_px: f64,
    /// The median noise the default bound is a multiple of, or `None` for a
    /// bound the caller gave.
    pub(crate) median_noise_px: Option<f64>,
    /// The round whose answer was kept, from 1; 1 for a run that reads one
    /// bound.
    pub(crate) round: usize,
}

impl ConsensusBound {
    /// The bound in the words the Action Log's sentence gives it after the
    /// version label: `at 1.281 px (5 × median noise 0.256 px)`, with `, in
    /// round 3` before the closing parenthesis for a later round, or `at 2.000
    /// px` for a bound the caller gave.
    pub(crate) fn words(&self) -> String {
        match self.median_noise_px {
            Some(sigma) => format!(
                "at {:.3} px ({} \u{d7} median noise {sigma:.3} px{})",
                self.bound_px,
                MismatchOptions::default().set_aside_sigmas,
                match self.round {
                    1 => String::new(),
                    round => format!(", in round {round}"),
                }
            ),
            None => format!("at {:.3} px", self.bound_px),
        }
    }
}

/// The most rounds [`retriangulate_every_point`] runs at the default bound.
///
/// Four, measured: on the test data's ground truths with a fifth of their
/// keypoints moved to random pixels and every point placed through them, the
/// median noise reads 25 to 146 px, and the dino's reaches the keypoints'
/// noise in the fourth round. See `specs/gui/edits/retriangulate-point.md` §
/// "The consensus fit".
pub(crate) const CONSENSUS_ROUNDS: usize = 4;

/// Why [`retriangulate_every_point`] produced nothing.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RunEnd {
    /// The caller asked it to stop, and it did.
    Cancelled,
    /// It refused, in the sentence given.
    Refused(String),
}

impl RunEnd {
    /// The end as a sentence, for a caller that reports a cancellation as a
    /// refusal.
    pub(crate) fn sentence(self) -> String {
        match self {
            RunEnd::Cancelled => "the median noise was asked to stop before it was \
                                  measured"
                .to_string(),
            RunEnd::Refused(why) => why,
        }
    }
}

impl From<RetriangulateError> for RunEnd {
    fn from(e: RetriangulateError) -> Self {
        match e {
            RetriangulateError::Cancelled => RunEnd::Cancelled,
            e => RunEnd::Refused(e.to_string()),
        }
    }
}

/// What [`retriangulate_every_point`] answers: the next value, the map to it,
/// the core's report and, under the consensus fit, the bound.
pub(crate) type EveryPoint = (
    EditedReconstruction,
    PointMap,
    RetriangulateReport,
    Option<ConsensusBound>,
);

/// Retriangulate every point of `edited` by `fit`.
///
/// The fit over every observation, and the consensus fit at a bound the caller
/// gave, are one call of the core operation. The consensus fit at the default
/// bound runs in **rounds**: round 1 reads `set_aside_sigmas` times the base's median noise
/// ([`default_consensus_bound`]); each later round reads it times the median
/// noise of the answer the round before gave, and solves `edited` again. A
/// round after the first is kept only where its answer's median noise is
/// lower than the noise its bound was stated in, and another round follows
/// only while that noise fell by more than the passes' `settled_sigma_fall`
/// (a tenth), up to [`CONSENSUS_ROUNDS`].
///
/// The rounds are for a value whose points were placed through mismatched
/// observations: its residuals are measured at points those mismatches pulled
/// away, so its median noise reads far above the keypoints' own and round 1
/// names only the worst of them. On a value an adjustment placed, round 1
/// lowers the noise by under a tenth and is the only round.
///
/// # Errors
///
/// [`RunEnd::Cancelled`] where `progress` was cancelled, and the core's or the
/// bound's sentence otherwise.
pub(crate) fn retriangulate_every_point(
    edited: &EditedReconstruction,
    fit: RetriangulateFit,
    progress: &Progress<'_>,
) -> Result<EveryPoint, RunEnd> {
    let once = |rule: PointFit, progress: &Progress<'_>| {
        retriangulate_points(
            edited,
            RetriangulateWhich::All,
            &RetriangulateOptions {
                fit: rule,
                ..Default::default()
            },
            progress,
        )
    };
    let given = match fit {
        RetriangulateFit::AllObservations => {
            let (next, map, report) = once(PointFit::AllObservations, progress)?;
            return Ok((next, map, report, None));
        }
        RetriangulateFit::Consensus { bound_px } => bound_px,
    };
    if let Some(bound_px) = given {
        let options =
            ConsensusOptions::new(bound_px).map_err(|e| RunEnd::Refused(e.to_string()))?;
        let (next, map, report) = once(PointFit::Consensus(options), progress)?;
        let bound = ConsensusBound {
            bound_px,
            median_noise_px: None,
            round: 1,
        };
        return Ok((next, map, report, Some(bound)));
    }

    let sigmas = MismatchOptions::default().set_aside_sigmas;
    let settled = AdjustmentPassesOptions::default().settled_sigma_fall;
    // The bound's measurement has a range of its own, ahead of the rounds',
    // so that the count it reports does not fill the whole run's bar. It is
    // one pass over the observations, and each round makes that same pass
    // after solving every track, so it is given one round's share.
    let [measure, rounds] = progress.split([1.0, CONSENSUS_ROUNDS as f32]);
    let mut sigma = {
        let phase = measure.phase("consensus bound");
        base_noise(edited, &phase)?
    };
    let mut kept: Option<EveryPoint> = None;
    for (k, piece) in rounds.split_evenly(CONSENSUS_ROUNDS).enumerate() {
        piece.check_cancel().map_err(|_| RunEnd::Cancelled)?;
        let round = piece.phase("round");
        let bound_px = sigmas * sigma;
        let options =
            ConsensusOptions::new(bound_px).map_err(|e| RunEnd::Refused(e.to_string()))?;
        let (next, map, report) = once(PointFit::Consensus(options), &round)?;
        // The answer's own noise, which the next round's bound is stated in;
        // an answer whose noise cannot be measured ends the rounds, and a
        // cancel during the measurement ends the run.
        let after = {
            let phase = round.phase("median noise");
            match next.base.median_noise_px(&phase) {
                Ok(after) => after,
                Err(ReconstructionError::Cancelled) => return Err(RunEnd::Cancelled),
                Err(_) => None,
            }
        };
        let bound = ConsensusBound {
            bound_px,
            median_noise_px: Some(sigma),
            round: k + 1,
        };
        let lowered = after.is_some_and(|after| after < sigma);
        if k == 0 || lowered {
            kept = Some((next, map, report, Some(bound)));
        }
        match after {
            Some(after) if lowered && (sigma - after) / sigma > settled => sigma = after,
            _ => break,
        }
    }
    Ok(kept.expect("round 1 is always kept"))
}

/// The bound the consensus fit reads when none is given: the adjustment in
/// passes' `set_aside_sigmas` (5) times the median noise of `edited`'s base
/// ([`EditedReconstruction::base_median_noise_px`]).
///
/// The bound the passes' mismatch test sets an observation aside at, so a run
/// here names as disagreeing what the adjustment would decide is a mismatch at
/// the noise level the reconstruction's own residuals measure. The base's
/// noise rather than the version's, measured once per base, for the reason
/// the bench's point-or-bearing test reads the base's.
///
/// # Errors
///
/// [`RunEnd::Refused`] with the reason where the base's median noise cannot be
/// measured, and [`RunEnd::Cancelled`] where `progress` was cancelled while it
/// was.
pub(crate) fn default_consensus_bound(
    edited: &EditedReconstruction,
    progress: &Progress<'_>,
) -> Result<ConsensusBound, RunEnd> {
    let sigma = base_noise(edited, progress)?;
    Ok(ConsensusBound {
        bound_px: MismatchOptions::default().set_aside_sigmas * sigma,
        median_noise_px: Some(sigma),
        round: 1,
    })
}

/// The base's median noise, measured through `progress` where the base has
/// not kept one, or why there is none.
fn base_noise(edited: &EditedReconstruction, progress: &Progress<'_>) -> Result<f64, RunEnd> {
    let why = |reason: String| {
        RunEnd::Refused(format!(
            "the consensus fit's default bound cannot be measured: {reason}"
        ))
    };
    match edited.base_median_noise_px(progress) {
        Ok(Some(sigma)) => Ok(sigma),
        Ok(None) => Err(why(
            "the reconstruction has no observation with a valid residual to measure its \
             median noise from"
                .to_string(),
        )),
        Err(ReconstructionError::Cancelled) => Err(RunEnd::Cancelled),
        Err(e) => Err(why(format!("the median noise could not be measured: {e}"))),
    }
}

/// `1 disagreeing observation kept` or `N disagreeing observations kept`.
pub(crate) fn disagreeing_kept(n: usize) -> String {
    match n {
        1 => "1 disagreeing observation kept".to_string(),
        n => format!("{n} disagreeing observations kept"),
    }
}

/// What one run of the consensus fit found, in the indexes of the version it
/// pushed, and what it selected.
///
/// Kept on the background task's record for the wire's reply, and returned by
/// the point edit for the same reply.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConsensusFound {
    /// The bound the run read.
    pub(crate) bound: ConsensusBound,
    /// Points whose stored geometry the run replaced.
    pub(crate) moved: usize,
    /// The points no majority of whose observations agree on a place, which
    /// the run left where they were, ascending.
    pub(crate) no_consensus: Vec<u32>,
    /// The observations the fit found disagreeing, ascending by point and then
    /// by observation, each kept in its point's track.
    pub(crate) disagreeing: Vec<DisagreeingObservation>,
    /// What the run selected afterwards, if anything.
    pub(crate) selected: Option<ConsensusSelection>,
}

/// One observation the consensus fit found disagreeing, in the indexes of the
/// version the run pushed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DisagreeingObservation {
    /// The point's index.
    pub(crate) point: u32,
    /// The observation's position in that point's track.
    pub(crate) observation: u32,
    /// The image the observation was made in.
    pub(crate) image: u32,
}

/// What a consensus run selected: one observation, as its point and the image
/// it was made in, or one point with no consensus, with no image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConsensusSelection {
    /// The point selected.
    pub(crate) point: u32,
    /// The image of the observation selected, or `None` for a point with no
    /// consensus.
    pub(crate) image: Option<u32>,
}

impl ConsensusFound {
    /// What `report` found, its indexes forwarded to the version the run
    /// pushed through each point's [`new_index`](sfmtool_core::reconstruction::triangulation::RetriangulatedPoint::new_index).
    pub(crate) fn from_report(report: &RetriangulateReport, bound: ConsensusBound) -> Self {
        let forward = |index: u32| report.point(index).map_or(index, |p| p.new_index);
        let mut no_consensus: Vec<u32> = report
            .points
            .iter()
            .filter(|p| p.outcome.verdict() == Some(PointVerdict::NoConsensus))
            .map(|p| p.new_index)
            .collect();
        no_consensus.sort_unstable();
        let mut disagreeing: Vec<DisagreeingObservation> = report
            .disagreeing
            .iter()
            .map(|d| DisagreeingObservation {
                point: forward(d.point),
                observation: d.observation,
                image: d.image_index,
            })
            .collect();
        disagreeing.sort_unstable_by_key(|d| (d.point, d.observation));
        Self {
            bound,
            moved: report.moved(),
            no_consensus,
            disagreeing,
            selected: None,
        }
    }

    /// What the run selects: the first disagreeing observation of the point
    /// with the most of them, the lowest index among points with as many;
    /// where no observation disagrees, the first point with no consensus; and
    /// otherwise nothing.
    fn to_select(&self) -> Option<(u32, Option<u32>, u32)> {
        let mut best: Option<(u32, usize)> = None;
        for run in self.disagreeing.chunk_by(|a, b| a.point == b.point) {
            if best.is_none_or(|(_, count)| run.len() > count) {
                best = Some((run[0].point, run.len()));
            }
        }
        if let Some((point, _)) = best {
            let first = self
                .disagreeing
                .iter()
                .find(|d| d.point == point)
                .expect("the point has a disagreeing observation");
            return Some((point, Some(first.image), first.observation));
        }
        self.no_consensus.first().map(|&point| (point, None, 0))
    }
}

impl AppState {
    /// Select what a consensus run on `recon` found, and record it in `found`.
    ///
    /// The viewer's selection holds one point and, with it, one image, which
    /// together name one observation; it cannot hold a set of them. So the
    /// run selects one: the first disagreeing observation of the point with
    /// the most, as a Track View row click selects an observation -- the point,
    /// then its image with the observation's keypoint brought into view in
    /// Image Detail -- or, where no observation disagrees, the first point with
    /// no consensus. The others are counted in the Action Log's row and listed
    /// in the wire's reply. Where the run found neither, the selection is left
    /// as it is.
    pub(crate) fn select_consensus_found(&mut self, recon: ReconId, found: &mut ConsensusFound) {
        let Some((point, image, observation)) = found.to_select() else {
            return;
        };
        let point_ref = PointRef::new(recon, point as usize);
        self.select_point(point_ref);
        if let Some(image) = image {
            let pixel = self.node(recon).and_then(|node| {
                node.edited()
                    .point(point)
                    .and_then(|view| view.keypoint_xy(observation as usize))
            });
            let image_ref = ImageRef::new(recon, image as usize);
            match pixel {
                Some(pixel) => self.reveal_in_image(image_ref, pixel),
                None => self.select_image(Some(image_ref)),
            }
        }
        found.selected = Some(ConsensusSelection { point, image });
    }
}
