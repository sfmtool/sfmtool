// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The normal step a gesture or a wire call asks for: a member of the
//! `track_normal` op family (`sfmtool_ops`) with its params. Track View's
//! normal buttons, the *Refine All Normals* submenu and the two MCP tools all
//! give one, and it supplies the names the Action Log, the version labels and
//! the background task use for the step.

use sfmtool_core::bench::{
    EditableTrack, FiniteDifferenceOptions, MaskedPlaneNormalOptions, MaskedPlaneState,
    NormalError, NormalReport, PieceLayout, TrackNormal,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::progress::Progress;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{
    check_normal_for_run, registry, FiniteDifferenceNormal, GrownPlaneNormal, MaskedPlaneNormal,
    Op, OpError, PairwiseFlowNormal,
};
use sfmtool_params::serde_json::Value;
use sfmtool_params::Params;

use crate::background::Operation;
use crate::bench::SplitSettings;

#[cfg(test)]
mod tests;

/// A normal step to run: an op of the `track_normal` family and its params.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NormalStep {
    /// The op's id.
    op: &'static str,
    /// The params the gesture or the call gives, as a JSON object; the op
    /// takes its default for the others.
    params: Value,
}

impl NormalStep {
    /// The op `T` at `params`, giving the params that are not at their
    /// defaults.
    pub(crate) fn of<T: Op>(params: &T::Params) -> Self {
        let defaults = T::Params::default().to_value();
        let mut params = params.to_value();
        if let Value::Object(params) = &mut params {
            params.retain(|key, value| defaults.get(key) != Some(value));
        }
        Self { op: T::ID, params }
    }

    /// *Grown Plane Normal*, at its defaults.
    pub(crate) fn grown_plane() -> Self {
        Self::of::<GrownPlaneNormal>(&Default::default())
    }

    /// *Pairwise Flow Normal*, at its defaults.
    pub(crate) fn pairwise_flow() -> Self {
        Self::of::<PairwiseFlowNormal>(&Default::default())
    }

    /// *Masked Plane Normal*, at its defaults.
    pub(crate) fn masked_plane() -> Self {
        Self::of::<MaskedPlaneNormal>(&Default::default())
    }

    /// *Finite Diff Normal*, laid out and cut as `split` says.
    pub(crate) fn finite_difference(split: SplitSettings) -> Self {
        Self::of::<FiniteDifferenceNormal>(&split.options())
    }

    /// The step `choice` names.
    #[cfg(feature = "mcp")]
    pub(crate) fn from_choice(
        choice: &sfmtool_params::OpChoice<sfmtool_ops::TrackNormalFamily>,
    ) -> Option<Self> {
        let member = registry::track_normal_member(choice.op())?;
        Some(Self {
            op: member.op.id(),
            params: choice.given().clone(),
        })
    }

    /// The step in a sentence, "grown-plane normal": its op's title in lower
    /// case, the words before *Normal* joined with hyphens.
    pub(crate) fn noun(&self) -> String {
        let title = registry::op(self.op).map_or(self.op, |op| op.meta().title);
        let title = title.to_lowercase();
        match title.rsplit_once(' ') {
            Some((words, last)) => format!("{} {last}", words.replace(' ', "-")),
            None => title,
        }
    }

    /// The verb a refusal's sentence is built on: "Cannot {verb} {label}".
    pub(crate) fn verb(&self) -> String {
        format!("take the {} of", self.noun())
    }

    /// The history row the version of the track `label` is labelled with.
    pub(crate) fn version_label(&self, label: &str) -> String {
        let mut noun = self.noun();
        if let Some(first) = noun.get_mut(..1) {
            first.make_ascii_uppercase();
        }
        let mut text = format!("{noun} of {label}");
        if self.op == FiniteDifferenceNormal::ID {
            if let Ok(options) = FiniteDifferenceOptions::from_value(&self.params) {
                let pieces = options.pieces;
                let cut = match options.layout {
                    PieceLayout::Cross => format!("{pieces} pieces along each axis"),
                    PieceLayout::Grid => format!("{pieces}x{pieces} pieces"),
                };
                text.push_str(&format!(
                    " ({cut}, {:.0}% overlap)",
                    options.overlap_fraction * 100.0
                ));
            }
        }
        text
    }

    /// The background operation the step runs as on one bench track.
    pub(crate) fn operation(&self) -> Operation {
        match self.op {
            "grown_plane_normal" => Operation::BENCH_GROWN_PLANE_NORMAL,
            "pairwise_flow_normal" => Operation::BENCH_PAIRWISE_FLOW_NORMAL,
            "masked_plane_normal" => Operation::BENCH_MASKED_PLANE_NORMAL,
            "grid_plane_normal" => Operation::BENCH_GRID_PLANE_NORMAL,
            "finite_difference_normal" => Operation::BENCH_FINITE_DIFFERENCE_NORMAL,
            // A test names every member of the family, so one with no
            // operation of its own fails there.
            other => unreachable!("the normal op {other} has no background operation"),
        }
    }

    /// The configured step, or why its params are refused: by their schema,
    /// then by the step's own check. Reads no photograph.
    pub(crate) fn configured(&self) -> Result<Box<dyn TrackNormal>, OpError> {
        let member = registry::track_normal_member(self.op)
            .expect("a step is made only from a member of the family");
        let step = member.build(&self.params)?;
        step.check()?;
        Ok(step)
    }

    /// [`Self::configured`] for Refine All Normals, which also refuses a
    /// setting that a run over many points does not read.
    pub(crate) fn configured_for_run(&self) -> Result<Box<dyn TrackNormal>, OpError> {
        let step = self.configured()?;
        check_normal_for_run(&*step)?;
        Ok(step)
    }

    /// Whether the step is Masked Plane Normal, which can start from the
    /// per-cell state the track's last one left. The step itself decides
    /// whether it does: not where a param that reads the cells differs, nor
    /// where one of the Grown Plane stage is given.
    pub(crate) fn takes_masked_plane_state(&self) -> bool {
        self.op == MaskedPlaneNormal::ID
    }

    /// Runs the step on one track, starting from `warm_start` where it is
    /// given, which only Masked Plane Normal takes
    /// ([`Self::takes_masked_plane_state`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        views: &[ProjectedImage<'_>],
        pool: &RegionPool,
        warm_start: Option<MaskedPlaneState>,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), OpError> {
        if self.op == MaskedPlaneNormal::ID && warm_start.is_some() {
            let options = MaskedPlaneNormalOptions {
                warm_start,
                ..MaskedPlaneNormal::read_params(&self.params)?
            };
            return sfmtool_core::bench::masked_plane_normal(
                track, edited, views, pool, &options, progress,
            )
            .map_err(OpError::from);
        }
        self.configured()?
            .run(track, edited, views, pool, progress)
            .map_err(OpError::from)
    }
}

/// Whether `error` says the step was cancelled.
pub(crate) fn is_cancelled(error: &OpError) -> bool {
    matches!(error, OpError::Normal(NormalError::Cancelled))
}
