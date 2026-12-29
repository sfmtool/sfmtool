// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The normal step a gesture or a wire call asks for: a member of the
//! `track_normal` op family (`sfmtool_ops`) with its params. Track View's
//! normal buttons, the *Refine All Normals* submenu and the two MCP tools all
//! give one, and it supplies the names the Action Log, the version labels and
//! the background task use for the step.

use std::sync::Arc;

use sfmtool_core::bench::{
    EditableTrack, MaskedPlaneNormalOptions, MaskedPlaneState, NormalReport, TrackNormal,
};
use sfmtool_core::progress::Progress;
use sfmtool_ops::{
    registry, GrownPlaneNormal, MaskedPlaneNormal, Op, OpContext, OpError, RefineAllNormals,
    TrackInputs, TrackNormalMember, TrackOutputs,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::Params;

use crate::background::Operation;
use crate::state::edits::ConfiguredOp;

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

    /// *Masked Plane Normal*, at its defaults.
    pub(crate) fn masked_plane() -> Self {
        Self::of::<MaskedPlaneNormal>(&Default::default())
    }

    /// The step `choice` names.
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
        format!("{noun} of {label}")
    }

    /// The background operation the step runs as on one bench track.
    pub(crate) fn operation(&self) -> Operation {
        match self.op {
            "grown_plane_normal" => Operation::BENCH_GROWN_PLANE_NORMAL,
            "masked_plane_normal" => Operation::BENCH_MASKED_PLANE_NORMAL,
            // A test names every member of the family, so one with no
            // operation of its own fails there.
            other => unreachable!("the normal op {other} has no background operation"),
        }
    }

    fn member(&self) -> &'static TrackNormalMember {
        registry::track_normal_member(self.op)
            .expect("a step is made only from a member of the family")
    }

    /// The configured step, or why its params are refused: by their schema,
    /// then by the step's own check. Reads no photograph.
    pub(crate) fn configured(&self) -> Result<Box<dyn TrackNormal>, OpError> {
        let step = self.member().build(&self.params)?;
        step.check()?;
        Ok(step)
    }

    /// Refine All Normals with this step, which runs it on every finite
    /// point, or why the step's own params are refused.
    pub(crate) fn refine_all(&self) -> Result<ConfiguredOp, OpError> {
        let params = json!({ "normal": { "op": self.op, "params": self.params } });
        ConfiguredOp::new(&RefineAllNormals, params)
    }

    /// Whether the step is Masked Plane Normal, which can start from the
    /// per-cell state the track's last one left. The step itself decides
    /// whether it does: not where a param that reads the cells differs.
    pub(crate) fn takes_masked_plane_state(&self) -> bool {
        self.op == MaskedPlaneNormal::ID
    }

    /// Runs the step's op on one track, starting from `warm_start` where it is
    /// given, which only Masked Plane Normal takes
    /// ([`Self::takes_masked_plane_state`]), and gives the turned track with
    /// the step's report. Masked Plane Normal also reports
    /// its cells' positions in the photographs, which Track View draws
    /// (`report_cell_positions`, which changes nothing else the step does or
    /// reports). The op reads the photographs through the cache of `ctx`, so
    /// this is for a worker.
    pub(crate) fn run(
        &self,
        inputs: TrackInputs,
        warm_start: Option<MaskedPlaneState>,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Arc<EditableTrack>, NormalReport), OpError> {
        let (outputs, report) = self.outputs(inputs, warm_start, ctx, progress)?;
        Ok((outputs.into_next_track(self.member().op)?, report))
    }

    /// The outputs of [`Self::run`].
    fn outputs(
        &self,
        inputs: TrackInputs,
        warm_start: Option<MaskedPlaneState>,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(TrackOutputs, NormalReport), OpError> {
        if self.op == MaskedPlaneNormal::ID {
            let options = MaskedPlaneNormalOptions {
                warm_start,
                report_cell_positions: true,
                ..MaskedPlaneNormalOptions::from_value(&self.params)?
            };
            return <MaskedPlaneNormal as Op>::run(inputs, &options, ctx, progress);
        }
        self.member().run(&self.params, inputs, ctx, progress)
    }
}
