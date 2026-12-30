// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Clear Inconsistent Colour`: the edit that judges every view of every
//! point by colour, through the node's colour model, and retires the views
//! that differ from their point's other views over too much of their patch.
//!
//! A bulk edit through one core step,
//! [`clear_inconsistent_colour_at_views`], run on a worker as `Calibrate
//! Colour Model` is: it reads the photographs of the images the points
//! observe through the photograph cache and fails the run on one that cannot
//! be read. The step removes observations and drops the points left with
//! fewer than two, so the row map is the removal the report names. It writes
//! no visibility bit. See `specs/gui/edits/clear-inconsistent-colour.md` and
//! `specs/core/reconstruction/clear-inconsistent-colour.md`.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::inconsistent_colour::{
    can_clear_inconsistent_colour, clear_inconsistent_colour_at_views,
    ClearInconsistentColourError, ClearInconsistentColourOptions, ClearInconsistentColourReport,
    NotJudgedReason, NullSource, ReferenceOutcome, RemadeBitmaps,
};
use sfmtool_core::{RowMap, SfmrReconstruction};

use super::refit_all_points::{counted, observed_images};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
mod tests;

/// What the menu entry is called, in the menu and in the tests that aim at
/// it. The step's name is kept in this module's three constants, so a rename
/// is made here.
pub(crate) const CLEAR_INCONSISTENT_COLOUR: &str = "Clear Inconsistent Colour";

/// The operation's name, in the task bar and at the start of a refused or
/// cancelled run's entry: the entry's words in sentence case.
pub(crate) const CLEAR_INCONSISTENT_COLOUR_OPERATION: &str = "Clear inconsistent colour";

/// What a version label and an entry open with, before ` in <label>`.
const CLEARED: &str = "Cleared inconsistent colour";

/// Why the inconsistent colour of `node` cannot be cleared, or `None` when it
/// can.
///
/// `busy` (with an open camera model proposal's sentence folded in), then the
/// core step's own refusals before it reads anything
/// ([`can_clear_inconsistent_colour`]), in sentences that name the entry that
/// mends each: a colour model that calibrates no image, and observations with
/// no inline keypoint. A node whose points carry no patch frame is not
/// refused: the step judges none of their views and says why in the entry
/// (`no patch frame`).
/// Whether every photograph can be read is not asked here, because it reads
/// files and the menu asks this every frame it is open; the job refuses it on
/// the worker.
pub(crate) fn clear_inconsistent_colour_refusal(
    node: &SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    if let Some(why) = busy {
        return Some(why.to_string());
    }
    // The match names every error, so an error the check may return in
    // future does not compile until the entry has words for it.
    match can_clear_inconsistent_colour(node.recon()) {
        Ok(()) => None,
        Err(ClearInconsistentColourError::NotCalibrated) => Some(format!(
            "The colour model of {} calibrates no image, and clearing inconsistent colour \
             compares the views of a point through it. Calibrate Colour Model first.",
            node.label
        )),
        Err(ClearInconsistentColourError::NoInlineKeypoints) => Some(
            "This reconstruction's observations are .sift feature indexes with no inline \
             keypoints, and clearing inconsistent colour renders each view at its keypoint. \
             Convert to Embedded Patches first."
                .to_string(),
        ),
        Err(
            e @ (ClearInconsistentColourError::Options(_)
            | ClearInconsistentColourError::PatchFrames(_)
            | ClearInconsistentColourError::ViewCount { .. }
            | ClearInconsistentColourError::LeftOutViewCount { .. }
            | ClearInconsistentColourError::Cancelled
            | ClearInconsistentColourError::Photograph(_)
            | ClearInconsistentColourError::Model(_)
            | ClearInconsistentColourError::Reconstruction(_)),
        ) => Some(crate::measurement_scale_prompt::sentence(e)),
    }
}

/// Each not-judged reason as the entry words it, the words of `sfm xform
/// --clear-inconsistent-colour`'s summary.
fn not_judged_phrase(reason: NotJudgedReason) -> &'static str {
    // The match names every reason, so a reason added to the core does not
    // compile until the entry has words for it.
    match reason {
        NotJudgedReason::ImageNotCalibrated => "image not calibrated",
        NotJudgedReason::NoPhotograph => "no photograph",
        NotJudgedReason::NoPatch => "no patch frame",
        NotJudgedReason::PointConstrained => "point held or ranged",
        NotJudgedReason::TooFewCalibratedViews => "too few calibrated views",
        NotJudgedReason::NoTexelRead => "no texel read",
    }
}

/// How many reference outcomes [`reference_words`] names.
const REFERENCE_OUTCOMES: usize = 5;

/// Where a reference outcome goes in the entry, and the summary's words for
/// it.
fn reference_words(outcome: ReferenceOutcome) -> (usize, &'static str) {
    // The match names every outcome, so an outcome added to the core does
    // not compile until the entry has words for it.
    match outcome {
        ReferenceOutcome::ReplacedByUnflagged => (0, "replaced by a view with no flagged texel"),
        ReferenceOutcome::ReplacedByLeastFlagged => (1, "replaced by the least flagged view"),
        ReferenceOutcome::ReplacedByNotJudged => (2, "replaced by a view not judged"),
        ReferenceOutcome::Kept => (3, "kept"),
        ReferenceOutcome::NoReference => (4, "left with no reference"),
    }
}

/// The version label of a run over `label` that did what `report` says:
/// how many of the judged views it retired, or that nothing changed.
pub(crate) fn clear_inconsistent_colour_label(
    label: &str,
    report: &ClearInconsistentColourReport,
) -> String {
    if !report.changed {
        return format!("{CLEARED} in {label}: nothing changed");
    }
    format!(
        "{CLEARED} in {label}: {} of {} retired",
        report.counts.retired,
        counted(report.counts.judged, "judged view", "judged views")
    )
}

/// What a run did, as the Action Log says it: the version label, then the
/// bar and the minimum region and what they were read from, the views judged
/// and what was decided for them, the directions of the flagged views, the
/// views not judged and why, the points whose reference view was flagged and
/// what became of it, and the points dropped, in the words of `sfm xform
/// --clear-inconsistent-colour`'s summary. A part with nothing to count is
/// left out.
pub(crate) fn clear_inconsistent_colour_text(
    label: &str,
    report: &ClearInconsistentColourReport,
) -> String {
    let mut parts = vec![clear_inconsistent_colour_label(label, report)];
    let pairs = counted(
        report.null_pair_count,
        "near-identical pair",
        "near-identical pairs",
    );
    let source = match report.null {
        NullSource::NearIdenticalPairs => format!(
            "read from {} of {pairs}",
            counted(report.null_view_count, "null view", "null views")
        ),
        NullSource::AllViews => format!(
            "read from {} against their consensus, with {pairs}, too few to read them from",
            counted(report.null_view_count, "view", "views")
        ),
    };
    let floors = if report.noise_floors_fitted {
        "noise floors fitted"
    } else {
        "noise floors not fitted, too few compared texels"
    };
    if report.bar.is_finite() {
        parts.push(format!(
            "bar {:.2}, minimum region {}, {source}; {floors}",
            report.bar,
            counted(report.min_region_texels, "texel", "texels")
        ));
    } else {
        parts.push(format!(
            "no bar, since no null view could be read, so no texel was flagged; {floors}"
        ));
    }
    if let Some(term) = &report.view_direction_term {
        parts.push(if term.point_count == 0 {
            "view-direction term at no point".to_string()
        } else {
            format!(
                "view-direction term at {}: coefficients spread by {:.2} stops, common \
                 leftover {:.3} stops",
                counted(term.point_count, "point", "points"),
                term.coefficient_spread_stops,
                term.leftover_common_stops
            )
        });
    }
    let c = &report.counts;
    parts.push(format!(
        "judged {} of {}: {} clean, {} kept whole, {} retired",
        c.judged,
        counted(report.observations.len(), "view", "views"),
        c.clean,
        c.kept_whole,
        c.retired
    ));
    if c.flagged() > 0 {
        parts.push(format!(
            "flagged {}: {} brighter, {} darker, {} mostly chroma",
            counted(c.flagged(), "view", "views"),
            c.brighter,
            c.darker,
            c.chroma
        ));
    }
    if c.not_judged_total() > 0 {
        let reasons: Vec<String> = (NotJudgedReason::ALL.iter().zip(&c.not_judged))
            .filter(|(_, &count)| count > 0)
            .map(|(&reason, count)| format!("{} {count}", not_judged_phrase(reason)))
            .collect();
        parts.push(format!(
            "not judged: {} ({})",
            counted(c.not_judged_total(), "view", "views"),
            reasons.join(", ")
        ));
    }
    if !report.reference_changes.is_empty() {
        let mut counts = [0usize; REFERENCE_OUTCOMES];
        let mut words = [""; REFERENCE_OUTCOMES];
        for change in &report.reference_changes {
            let (slot, phrase) = reference_words(change.outcome);
            counts[slot] += 1;
            words[slot] = phrase;
        }
        let outcomes: Vec<String> = (words.iter().zip(&counts))
            .filter(|(_, &count)| count > 0)
            .map(|(phrase, count)| format!("{phrase} {count}"))
            .collect();
        parts.push(format!(
            "reference view flagged: {} ({})",
            counted(report.reference_changes.len(), "point", "points"),
            outcomes.join(", ")
        ));
    }
    if !report.dropped_points.is_empty() {
        parts.push(format!(
            "dropped {} left with fewer than two observations",
            counted(report.dropped_points.len(), "point", "points")
        ));
    }
    // The match names every case, so a case added to the core does not
    // compile until the entry has words for it.
    match report.remade {
        RemadeBitmaps::NothingToRemake | RemadeBitmaps::RenderedAgain => {}
        RemadeBitmaps::Cleared => parts.push(
            "stored bitmaps dropped, and the readings of the points given another reference \
             view cleared: an image has no photograph"
                .to_string(),
        ),
    }
    parts.join("; ")
}

impl AppState {
    /// Why clearing `id`'s inconsistent colour is refused right now, or
    /// `None`: the menu entry's gate asked of a node this state holds, which
    /// is the form the wire and the job want.
    pub(crate) fn clear_inconsistent_colour_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        clear_inconsistent_colour_refusal(node, self.edit_refusal(id).as_deref())
    }

    /// Start clearing `id`'s inconsistent colour, as the node's next version,
    /// on a worker, at the step's default settings.
    ///
    /// Returns as soon as the worker is running, and the outcome's entry is
    /// written when it lands, as for Calibrate Images Not Calibrated. An `Err` is a
    /// refusal to begin, logged here.
    pub(crate) fn start_clear_inconsistent_colour(
        &mut self,
        id: ReconId,
    ) -> Result<Option<u64>, String> {
        let outcome = self
            .clear_inconsistent_colour_job(id)
            .and_then(|job| {
                self.start_background_task(Operation::CLEAR_INCONSISTENT_COLOUR, id, job)
            })
            .map(Some);
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The step, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor and
    /// the [`ViewSources`](super::ViewSources) of every image some point
    /// observes, as for Calibrate Images Not Calibrated. The worker reads the
    /// photographs (`decode images`; one that cannot be read fails the run),
    /// folds the overlay in where it is not empty (`materialise`), and runs
    /// the core step, whose phases nest under the operation's. A run that
    /// changes nothing pushes no version.
    pub(crate) fn clear_inconsistent_colour_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        let refuse = {
            let label = label.clone();
            move |why: String| {
                format!("{CLEAR_INCONSISTENT_COLOUR_OPERATION} of {label} refused: {why}")
            }
        };
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the step can run.
        if let Some(why) = self.clear_inconsistent_colour_refusal(id) {
            return Err(refuse(why));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let sources = self.view_sources_for(id, &observed_images(&edited))?;
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_clear] = progress.split(super::DECODE_AND_STEP);
            let decoded = match sources.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e)),
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = p_clear.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
            // Every image is given a view: an image no point observes holds
            // the decode's one-pixel placeholder, which nothing samples since
            // it has no view to judge. A slot of `None` would make the step
            // drop the stored bitmaps of the points whose reference it
            // changes, as it does where an image has no photograph.
            let views: Vec<_> = decoded.views().into_iter().map(Some).collect();
            let pool = RegionPool::for_kernel_call();
            let cleared = clear_inconsistent_colour_at_views(
                source,
                &views,
                None,
                &pool,
                &ClearInconsistentColourOptions::default(),
                &p_clear,
            );
            super::note_region_reads(&p_clear, &pool);
            let (value, report) = match cleared {
                Ok(cleared) => cleared,
                Err(ClearInconsistentColourError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
            let text = clear_inconsistent_colour_text(&label, &report);
            if !report.changed {
                // A run that retires nothing and re-chooses no reference has
                // run and found nothing to change; a version for it would be
                // a row in the history nobody can tell from one that changed
                // the value.
                return Finished::NoChange(text);
            }
            // The step drops points and moves none, and its report names
            // which, so the map is stated rather than read back off the two
            // values, as the prune's is.
            let rows = RowMap::by_removal(source.point_count() as u32, &report.dropped_points);
            let mut steps: Vec<PointMap> = mat_map.into_iter().collect();
            steps.push(PointMap::Rows(rows));
            Finished::Produced {
                value,
                map: PointMap::Chain(steps),
                version_label: clear_inconsistent_colour_label(&label, &report),
                text,
            }
        }))
    }
}
