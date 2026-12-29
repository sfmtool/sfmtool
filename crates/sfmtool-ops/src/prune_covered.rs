// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Prune Covered Observations as an op: every observation a finer one covers
//! in the same image retired, and the points left with too few dropped.

use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, prune_covered_preconditions, PruneCoveredOptions,
    PruneCoveredReport,
};
use sfmtool_core::EditedReconstruction;
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::reconstruction::ReconstructionInput;
use crate::text::{OpText, VersionLabel};

/// Prune Covered Observations: [`prune_covered_observations`] on a
/// reconstruction. It reads no photograph. A prune that retires nothing gives the
/// input with its pending edits merged, or leaves it unchanged
/// ([`Replaced::Unchanged`]) where it has none.
#[derive(Debug, Clone, Copy, Default)]
pub struct PruneCoveredObservations;

impl Op for PruneCoveredObservations {
    const ID: &'static str = "prune_covered_observations";
    type Params = PruneCoveredOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = PruneCoveredReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Prune Covered Observations",
            task_name: "Prune covered observations",
            doc: "Retire every observation that a finer observation of another point covers in \
                  the same image, and drop the points left with too few observations. An \
                  observation's footprint is its point's patch projected into the image, and a \
                  finer observation inside it covers it. The coarse one is retired, never the \
                  fine one. Nothing is solved again and nothing moves: a point that is kept \
                  keeps its position, patch, colour and constraint, and only its list of \
                  observations is shorter. The observations of a point the reconstruction holds \
                  or ranges are never retired, though they still cover others. The kept points are \
                  numbered again. It needs a patch frame per point and a stored pixel per \
                  observation.",
            good_for: "",
            // `prune_covered_observations` polls the flag between its stages.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &PruneCoveredOptions) -> Result<(), OpError> {
        Ok(params.check()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &PruneCoveredOptions,
    ) -> Result<(), OpError> {
        Ok(prune_covered_preconditions(&inputs.reconstruction)?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &PruneCoveredOptions,
        _ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, PruneCoveredReport), OpError> {
        let (next, map, report) =
            prune_covered_observations(&inputs.reconstruction, params, progress)?;
        let output = if report.changed {
            Replaced::next(next.base, map)
        } else {
            inputs.nothing_changed(next.base, map)
        };
        Ok((output, report))
    }

    fn text(_params: &PruneCoveredOptions, report: &PruneCoveredReport) -> OpText {
        OpText {
            label: VersionLabel::around("Pruned covered observations in", ""),
            outcome: outcome(report),
            sentence: None,
        }
    }
}

/// What one prune did. A count of zero is left out.
fn outcome(report: &PruneCoveredReport) -> String {
    if !report.changed {
        return "no effect, no observation is covered by a finer one".to_string();
    }
    let mut text = format!(
        "{} of {} observations retired",
        report.census.rows_removed, report.observations_before
    );
    for (n, words) in [
        (report.points_before - report.points_after, "points dropped"),
        (report.protected_rows_spared, "pinned rows spared"),
        (report.degenerate_rows, "rows without a usable footprint"),
    ] {
        if n > 0 {
            text.push_str(&format!(", {n} {words}"));
        }
    }
    text
}
