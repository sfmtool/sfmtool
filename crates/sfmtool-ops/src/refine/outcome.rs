// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The outcome sentence of Refine All Normals.

use sfmtool_core::bench::{
    MaskedPlaneColourTest, NormalError, RefineNormalsOutcome, RefineNormalsReport,
};

use crate::text::{counted, reasons};

/// How many groups [`left_as_they_were`] names.
const LEFT_REASONS: usize = 9;

/// Where a point the step refused goes in the sentence, and the words that
/// say why: the step's refusal, or `None` for a point the step turned and
/// rendered no bitmap for.
///
/// The match names every [`NormalError`], so a refusal added to the normal
/// steps does not compile until the sentence has words for it.
fn left_as_they_were(error: Option<&NormalError>) -> (usize, &'static str) {
    match error {
        Some(NormalError::TooFewObservations(_)) => (0, "with too few observations"),
        Some(NormalError::NoPatchFrame) => (1, "with no patch frame"),
        None => (2, "with no bitmap to render"),
        Some(NormalError::Tilt(_)) => (3, "whose turn was refused"),
        Some(NormalError::Evaluate(_)) => (4, "whose reading failed"),
        // The run skips a point at infinity before the step, and every point
        // of a value comes onto its track at the track stage.
        Some(NormalError::AtInfinity) => (5, "at infinity"),
        Some(NormalError::ClusterStage) => (6, "at the cluster stage"),
        Some(NormalError::Flow(_)) => (7, "whose optical flow was refused"),
        // None of these reaches a point: the run checks the step's options
        // once, up front, and a photograph that cannot be read ends the run
        // as a cancel does.
        Some(
            NormalError::BadGrownPlaneOption(_)
            | NormalError::BadPairwiseFlowOption(_)
            | NormalError::BadMaskedPlaneOption(_)
            | NormalError::Cancelled
            | NormalError::Photograph(_),
        ) => (8, "whose step did not run"),
    }
}

/// What one refinement did. Each count is read off the report's statuses, and
/// a count of zero is left out.
pub(super) fn outcome(report: &RefineNormalsReport) -> String {
    let mut text = format!(
        "{} of {} finite points turned",
        report.turned(),
        report.read()
    );
    let unchanged = report.unchanged();
    if unchanged > 0 {
        text.push_str(&format!(", {unchanged} of them as stored"));
    }
    let low = report.low_confidence();
    if low > 0 {
        text.push_str(&format!(", {low} of them with low confidence"));
    }
    let single_pair = report.single_pair();
    if single_pair > 0 {
        text.push_str(&format!(", {single_pair} of them from a single pair"));
    }
    let grown_plane_only = report.grown_plane_only();
    if grown_plane_only > 0 {
        text.push_str(&format!(
            ", {grown_plane_only} of them by Grown Plane alone"
        ));
    }
    let measured = report.measured_surfaces();
    if measured > 0 {
        text.push_str(&format!(
            ", {measured} of them with a measured patch surface"
        ));
    }
    // A step that measures no surface leaves a measured point its flat
    // square, turned or not, as Track View's step does.
    let discarded = report.discarded_surfaces();
    if discarded > 0 {
        text.push_str(&format!(
            ", {} discarded",
            counted(
                discarded,
                "measured patch surface",
                "measured patch surfaces"
            )
        ));
    }
    let left = [
        (report.none_joined(), "with no view joined"),
        (report.weak_turn(), "with a large turn on weak evidence"),
        (report.undetermined(), "undetermined"),
        (report.unstable(), "unstable"),
        (report.no_masked_fit(), "with no plane found"),
    ];
    let unchanged_normals: usize = left.iter().map(|(n, _)| n).sum();
    if unchanged_normals > 0 {
        text.push_str(&format!(
            ", {} normal unchanged ({})",
            counted(unchanged_normals, "point left its", "points left their"),
            reasons(left)
        ));
    }
    let kept = report.kept();
    if kept > 0 {
        let mut groups = [0usize; LEFT_REASONS];
        let mut words = [""; LEFT_REASONS];
        for point in &report.points {
            let reason = match &point.outcome {
                RefineNormalsOutcome::NotRefined(error) => Some(error),
                RefineNormalsOutcome::NoBitmap => None,
                RefineNormalsOutcome::Turned { .. }
                | RefineNormalsOutcome::LeftUnchanged(_)
                | RefineNormalsOutcome::AtInfinity
                | RefineNormalsOutcome::NotAsked => continue,
            };
            let (k, w) = left_as_they_were(reason);
            groups[k] += 1;
            words[k] = w;
        }
        text.push_str(&format!(
            ", {} as {} ({})",
            counted(kept, "point left", "points left"),
            if kept == 1 { "it was" } else { "they were" },
            reasons(groups.into_iter().zip(words))
        ));
    }
    let at_infinity = report.at_infinity();
    if at_infinity > 0 {
        text.push_str(&format!(
            ", {} skipped",
            counted(at_infinity, "point at infinity", "points at infinity")
        ));
    }
    if let Some(median) = report.median_turn_deg() {
        text.push_str(&format!(", median turn {median:.1}\u{b0}"));
    }
    text.push_str(colour_test_clause(report.colour_test));
    text
}

/// What a run's sentence says of its colour test: nothing where the test
/// was applied, the value has none, or the run measured no surface, and why
/// every visibility bit was decided by cell shift where the test could not
/// be read.
fn colour_test_clause(colour_test: Option<MaskedPlaneColourTest>) -> &'static str {
    match colour_test {
        Some(MaskedPlaneColourTest::PhotographsMissing) => {
            ", visibility bits decided by cell shift, as the colour test was not read and \
             needs the photograph of every image a point observes"
        }
        Some(MaskedPlaneColourTest::Applied | MaskedPlaneColourTest::NotAvailable) | None => "",
    }
}
