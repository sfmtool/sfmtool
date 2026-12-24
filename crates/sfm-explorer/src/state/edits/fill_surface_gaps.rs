// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill Surface Gaps: a measured patch added between each pair of
//! neighbouring patch surfaces of a node that look like one surface and
//! overlap little, as one version, with the run's report kept beside the node
//! for the review of what was added.
//!
//! See `specs/gui/edits/fill-surface-gaps.md`. The mechanism is
//! [`fill_surface_gaps`](sfmtool_core::bench::fill_surface_gaps()); what the
//! viewer adds is the gate the menu entry, the wire and the job share
//! ([`fill_surface_gaps_refusal`]), the photographs read through the
//! photograph cache on the worker, the fold of the overlay in front of the
//! run, the Action Log's sentence, and the report kept with the version the
//! run made ([`FillSurfaceGapsRun`]). It is built the way Refine All Normals
//! is, and shares that entry's gate and its choice of photographs
//! ([`super::refit_all_points`]).

use std::sync::Arc;

use sfmtool_core::bench::{
    fill_surface_gaps, FillIn, FillInDrop, FillSite, FillSurfaceGapsError, FillSurfaceGapsOptions,
    FillSurfaceGapsReport, SiteRefusals,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::SfmrReconstruction;

use super::refit_all_points::{counted, observed_images, whole_value_bench_refusal};
use crate::action_log::Kind;
use crate::background::{FilledSurfaceGaps, Finished, Job, Operation};
use crate::document::{PointMap, VersionSerial};
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// How many fill-ins the Action Log's sentence names, the ones that agree
/// worst with a neighbour.
const WORST_NAMED: usize = 3;

/// One run of Fill Surface Gaps that wrote a fill-in, kept beside the node it
/// ran on for as long as the node is loaded: what
/// `get_fill_surface_gaps_report` reads.
///
/// A fill-in carries no mark in the file, so which points a run added is
/// known only from its report. The report's point indexes are those of the
/// version the run made, and a reader at another version follows each one
/// through the node's version graph (`History::follow`). The wire is its one
/// reader.
#[derive(Debug)]
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) struct FillSurfaceGapsRun {
    /// The version the run made.
    pub(crate) serial: VersionSerial,
    /// What the run found and wrote.
    pub(crate) report: FillSurfaceGapsReport,
    /// The run's `noise_bar_sigmas`, the bar its agreement count is stated
    /// at.
    pub(crate) noise_bar_sigmas: f64,
}

impl SceneNode {
    /// The latest run of Fill Surface Gaps whose version is the one at the
    /// cursor or a version it descends from, or `None` where no run made any
    /// of them: a run that was undone, or one on a line of history the cursor
    /// has left, is not it.
    #[cfg_attr(not(any(test, feature = "mcp")), allow(dead_code))]
    pub(crate) fn fill_surface_gaps_run(&self) -> Option<&Arc<FillSurfaceGapsRun>> {
        let ancestry = self.history.ancestry(self.history.current_version().serial);
        self.fill_surface_gaps_runs
            .iter()
            .rev()
            .find(|run| ancestry.contains(&run.serial))
    }
}

/// Why the surface gaps of `node` cannot be filled, or `None` when they can.
///
/// The reasons and their order are Refit All Points'
/// ([`super::refit_refusal`]), asked through the gate the whole-value bench
/// runs share: an operation already running on the node (`busy`, with an open
/// camera model proposal's sentence folded in by the Scene tree's menu),
/// observations that carry no inline keypoint, points that carry no patch
/// frame, and no posed image. After them, a reconstruction that holds no
/// patch surface. They are the core run's own refusals
/// ([`FillSurfaceGapsError`]) asked before the gesture. Whether every
/// photograph can be read is not asked here, because it reads files and the
/// menu asks this every frame it is open; the job refuses it on the worker.
/// A reconstruction whose patch surfaces are all unmeasured is not refused:
/// the run finds no pair and says so.
pub(crate) fn fill_surface_gaps_refusal(node: &SceneNode, busy: Option<&str>) -> Option<String> {
    whole_value_bench_refusal(
        node,
        busy,
        "This reconstruction's observations are .sift feature indexes with no inline \
         keypoints, and a fill-in is written with a keypoint per observation. Convert to \
         Embedded Patches first.",
        "This reconstruction's points carry no patch frame, so there is no patch to fill \
         between.",
    )
    .or_else(|| {
        (!node.history.current().has_patch_surface()).then(|| {
            "This reconstruction holds no patch surfaces. Convert to Patch Surfaces, then run \
             Refine All Normals \u{25b8} Masked Plane, which measures them."
                .to_string()
        })
    })
}

/// The pairs the site search refused, by reason, in the order the report
/// states them: the report's field names, which are the keys of the Python
/// binding's `refusals` dict.
///
/// The destructuring names every field, so a reason added to the search does
/// not compile until it is counted here.
pub(crate) fn refusal_counts(refusals: &SiteRefusals) -> [(&'static str, usize); 8] {
    let SiteRefusals {
        dissimilar_size,
        too_close,
        too_few_shared_images,
        too_few_edge_texels,
        depth_edge,
        crease,
        covered,
        next_to_site,
    } = *refusals;
    [
        ("dissimilar_size", dissimilar_size),
        ("too_close", too_close),
        ("too_few_shared_images", too_few_shared_images),
        ("too_few_edge_texels", too_few_edge_texels),
        ("depth_edge", depth_edge),
        ("crease", crease),
        ("covered", covered),
        ("next_to_site", next_to_site),
    ]
}

/// The run's fill-ins, the one that agrees worst with a neighbour first: by
/// [`FillIn::worst_abs_z`], descending, then by point index. A fill-in with
/// no agreement on either side has nothing to be judged by and comes after
/// every one that has.
pub(crate) fn worst_first(report: &FillSurfaceGapsReport) -> Vec<(&FillSite, &FillIn)> {
    let mut fill_ins: Vec<(&FillSite, &FillIn)> = report.fill_ins().collect();
    fill_ins.sort_by(|a, b| {
        let key = |f: &FillIn| f.worst_abs_z().unwrap_or(f32::NEG_INFINITY);
        key(b.1)
            .total_cmp(&key(a.1))
            .then(a.1.point.cmp(&b.1.point))
    });
    fill_ins
}

/// The nonzero counts of `counts` as `3 too close, 1 crease`, a name's
/// underscores written as spaces, or `None` where every count is zero.
fn named_counts(counts: impl IntoIterator<Item = (&'static str, usize)>) -> Option<String> {
    let named: Vec<String> = counts
        .into_iter()
        .filter(|(_, n)| *n > 0)
        .map(|(name, n)| format!("{n} {}", name.replace('_', " ")))
        .collect();
    (!named.is_empty()).then(|| named.join(", "))
}

/// What one run did, as the Action Log says it after the version label.
///
/// It opens with the counts of the core run's own closing message, the
/// fill-ins written, the sites, the candidate pairs and how many fill-ins
/// agree with both neighbours within `bar_sigmas`. After them, each with a
/// count of zero left out: the sites dropped and the pairs refused, by
/// reason, the points that are no neighbour, and the [`WORST_NAMED`]
/// fill-ins that agree worst with a neighbour, by point index.
fn fill_summary(report: &FillSurfaceGapsReport, bar_sigmas: f64) -> String {
    let accepted = report.accepted();
    let mut text = format!(
        "{} written at {} of {}",
        counted(accepted, "fill-in", "fill-ins"),
        counted(report.sites.len(), "site", "sites"),
        counted(report.candidate_pairs, "pair", "pairs"),
    );
    if accepted > 0 {
        text.push_str(&format!(
            ", {} of them agreeing with both neighbours within {} sigma",
            report.agreeing_with_both(bar_sigmas as f32),
            sfmtool_core::readable::Readable(bar_sigmas)
        ));
    }
    let drops = FillInDrop::NAMES.map(|name| (name, report.dropped_as(name)));
    if let Some(why) = named_counts(drops) {
        text.push_str(&format!(
            ", {} dropped ({why})",
            counted(report.dropped(), "site", "sites")
        ));
    }
    if let Some(why) = named_counts(refusal_counts(&report.refusals)) {
        text.push_str(&format!(
            ", {} refused ({why})",
            counted(report.refusals.total(), "pair", "pairs")
        ));
    }
    if report.points_at_infinity > 0 {
        text.push_str(&format!(
            ", {} skipped",
            counted(
                report.points_at_infinity,
                "point at infinity",
                "points at infinity"
            )
        ));
    }
    if report.unmeasured_points > 0 {
        text.push_str(&format!(
            ", {} with no measured patch surface",
            counted(report.unmeasured_points, "point", "points")
        ));
    }
    let worst: Vec<String> = worst_first(report)
        .into_iter()
        .filter_map(|(_, fill_in)| Some((fill_in.point, fill_in.worst_abs_z()?)))
        .take(WORST_NAMED)
        .map(|(point, z)| format!("point {point} at {z:.1} sigma"))
        .collect();
    if !worst.is_empty() {
        text.push_str(&format!(", worst agreement: {}", worst.join(", ")));
    }
    if let Some(colour_test) = report.colour_test {
        text.push_str(colour_test.sentence_clause());
    }
    text
}

impl AppState {
    /// Why filling the surface gaps of `id` is refused right now, or `None`.
    ///
    /// [`fill_surface_gaps_refusal`]'s question asked of a node this state
    /// holds, which is the form the wire and the job want; the Scene tree's
    /// menu asks the free function directly.
    pub(crate) fn fill_surface_gaps_refusal(&self, id: ReconId) -> Option<String> {
        let busy = self.busy_refusal(id);
        fill_surface_gaps_refusal(self.node(id)?, busy.as_deref())
    }

    /// Start a run of Fill Surface Gaps over `id` on a worker thread, at
    /// `options`.
    ///
    /// A bulk edit: the next version is a whole new base that holds every
    /// point of the input at its index and the fill-ins after them, apart
    /// from pending point edits closing up when the job folds the overlay in.
    ///
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here**: the entry is the outcome's, written by
    /// [`AppState::poll_background_tasks`] on the frame the answer lands. An
    /// `Err` is a refusal to *begin*, a setting the run does not take among
    /// them, logged the way the synchronous edits log theirs.
    pub(crate) fn start_fill_surface_gaps(
        &mut self,
        id: ReconId,
        options: &FillSurfaceGapsOptions,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.fill_surface_gaps_job(id, options) {
            Ok(job) => self
                .start_background_task(Operation::FILL_SURFACE_GAPS, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Edit, message.clone());
        }
        outcome
    }

    /// The run itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor, the
    /// options and the [`ViewSources`](super::ViewSources) of every image
    /// some point observes, as for Refine All Normals. The worker reads the
    /// photographs (`decode images`; one that cannot be read fails the run),
    /// folds the overlay in where it is not empty (`materialise`), and runs
    /// the core function, whose stages nest under the operation's.
    pub(crate) fn fill_surface_gaps_job(
        &self,
        id: ReconId,
        options: &FillSurfaceGapsOptions,
    ) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        let refuse = {
            let label = label.clone();
            move |why: String| format!("Fill surface gaps of {label} refused: {why}")
        };
        // The gate is the menu entry's own, so the entry and the edit cannot
        // disagree about when the run can start.
        if let Some(why) = self.fill_surface_gaps_refusal(id) {
            return Err(refuse(why));
        }
        // A setting the run does not take is refused before a photograph is
        // read, in the core's sentence.
        options.check().map_err(|e| refuse(e.to_string()))?;
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let sources = self.view_sources_for(id, &observed_images(&edited))?;
        let options = options.clone();
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            // The decode counts its images to the end of the range it is
            // handed, so it gets a share of the bar and the run the rest, as
            // for Refine All Normals.
            let [p_decode, p_fill] = progress.split([1.0, 9.0]);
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
                let _phase = p_fill.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = match materialised.as_ref() {
                Some(value) => value,
                None => &edited.base,
            };

            let views = decoded.views();
            let pool = RegionPool::for_kernel_call();
            let filled = fill_surface_gaps(source, &views, &pool, &options, &p_fill);
            super::note_region_reads(&p_fill, &pool);
            let (next, report) = match filled {
                Ok(filled) => filled,
                Err(FillSurfaceGapsError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };

            let version_label = format!("Filled the surface gaps of {label}");
            let text = format!(
                "{version_label}: {}",
                fill_summary(&report, options.noise_bar_sigmas)
            );
            // A run that wrote no fill-in has changed nothing, and a version
            // for it would be a row in the history nobody can tell from one
            // that added points.
            let produced = (report.accepted() > 0).then(|| {
                // Every point of the input keeps its index and the fill-ins
                // follow them, so after the fold the step only creates.
                let mut steps = Vec::new();
                steps.extend(mat_map);
                steps.push(PointMap::Created(
                    report
                        .fill_ins()
                        .map(|(_, fill_in)| fill_in.point)
                        .collect(),
                ));
                (next, PointMap::Chain(steps), version_label)
            });
            Finished::FilledSurfaceGaps(Box::new(FilledSurfaceGaps {
                produced,
                text,
                report,
                noise_bar_sigmas: options.noise_bar_sigmas,
            }))
        }))
    }
}
