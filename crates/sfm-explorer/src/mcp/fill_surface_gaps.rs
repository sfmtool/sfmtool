// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `fill_surface_gaps` and `get_fill_surface_gaps_report`: the wire's face of
//! the Scene tree's *Fill Surface Gaps* and of the report a run leaves with
//! the version it made.
//!
//! See `specs/gui/mcp-server.md` § "`fill_surface_gaps`" and
//! `specs/gui/edits/fill-surface-gaps.md`. The write is one `AppState` call,
//! the one the menu entry makes, and replies as the other whole-reconstruction
//! runs do. The read is how the fill-ins are found afterwards: a fill-in
//! carries no mark in the reconstruction, so the report is the one record of
//! which points a run added, and this lists them with the one that agrees
//! worst with a neighbour first.

use serde_json::{json, Map, Value};

use sfmtool_core::bench::{
    FillIn, FillInDrop, FillOutcome, FillSite, FillSurfaceGapsOptions, FillSurfaceGapsReport,
    SurfaceAgreement,
};

use super::edit::{finite, started_or, unchanged_reply};
use super::{resolve_reconstruction, JsonReply, ToolError};
use crate::background::FilledGaps;
use crate::document::VersionSerial;
use crate::scene::{point_id, SceneNode};
use crate::state::edits::{refusal_counts, worst_first};
use crate::state::AppState;

/// A `fill_surface_gaps` call: the node, and the settings it states, each
/// the [`FillSurfaceGapsOptions`] field of the same name and `None` for the
/// core default. The eleven of the operation's own that the `sfm xform
/// --fill-surface-gaps` step takes; the steps that measure a fill-in run at
/// their own defaults, so the masked-plane normal's `colour_reading`, which
/// that step also takes, is not taken here and is off.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct FillSurfaceGapsRequest {
    pub(crate) reconstruction_label: String,
    pub(crate) keypoint_sigma_px: Option<f64>,
    pub(crate) noise_bar_sigmas: Option<f64>,
    pub(crate) max_size_ratio: Option<f64>,
    pub(crate) min_separation: Option<f64>,
    pub(crate) max_separation: Option<f64>,
    pub(crate) min_shared_share: Option<f64>,
    pub(crate) max_slope_difference: Option<f64>,
    pub(crate) min_views: Option<usize>,
    pub(crate) min_included_share: Option<f64>,
    pub(crate) settled_half_extents: Option<f64>,
    pub(crate) max_fits: Option<u32>,
}

impl FillSurfaceGapsRequest {
    /// The run's options: the core defaults with the call's settings over
    /// them.
    pub(crate) fn options(&self) -> FillSurfaceGapsOptions {
        let d = FillSurfaceGapsOptions::default();
        FillSurfaceGapsOptions {
            keypoint_sigma_px: self.keypoint_sigma_px.unwrap_or(d.keypoint_sigma_px),
            noise_bar_sigmas: self.noise_bar_sigmas.unwrap_or(d.noise_bar_sigmas),
            max_size_ratio: self.max_size_ratio.unwrap_or(d.max_size_ratio),
            min_separation: self.min_separation.unwrap_or(d.min_separation),
            max_separation: self.max_separation.unwrap_or(d.max_separation),
            min_shared_share: self.min_shared_share.unwrap_or(d.min_shared_share),
            max_slope_difference: self.max_slope_difference.unwrap_or(d.max_slope_difference),
            min_views: self.min_views.unwrap_or(d.min_views),
            min_included_share: self.min_included_share.unwrap_or(d.min_included_share),
            settled_half_extents: self.settled_half_extents.unwrap_or(d.settled_half_extents),
            max_fits: self.max_fits.unwrap_or(d.max_fits),
            ..d
        }
    }
}

/// Which part of a report `get_fill_surface_gaps_report` returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReportPage {
    /// How many fill-ins, of the ones still in the version at the cursor and
    /// in worst-first order, come before the first one returned.
    pub(crate) offset: usize,
    /// The most fill-ins returned, and the most dropped sites.
    pub(crate) limit: usize,
    /// Whether the sites whose fill-in was dropped are listed too.
    pub(crate) include_dropped: bool,
}

impl ReportPage {
    /// The page a `fill_surface_gaps` reply carries: the first
    /// [`super::read::DEFAULT_LIMIT`] fill-ins and no dropped site.
    pub(super) const FIRST: ReportPage = ReportPage {
        offset: 0,
        limit: super::read::DEFAULT_LIMIT,
        include_dropped: false,
    };
}

/// `fill_surface_gaps`: start the run at the call's settings, and answer with its
/// version and report or with a handle, whichever the clock reaches first.
///
/// It replies the way [`super::edit::refine_all_normals`] does: every site is
/// a track measured on the bench, so any node of real size outlives
/// [`super::REPLY_DIRECTLY_WITHIN`] and answers with a
/// [`super::BackgroundReply`] the frame resolves. A refusal to begin, a
/// setting the run does not take among them, is immediate and in `AppState`'s
/// own words, which are the greyed menu entry's.
pub(super) fn fill_surface_gaps(
    state: &mut AppState,
    request: &FillSurfaceGapsRequest,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(&request.reconstruction_label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_fill_surface_gaps(id, &request.options()) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// The `fill_surface_gaps` object a landed `fill_surface_gaps` carries beside
/// its version and its sentence: the first page of what `get_fill_surface_gaps_report` returns for the run.
pub(super) fn landed_report(node: &SceneNode, filled: &FilledGaps) -> Value {
    match filled {
        FilledGaps::Kept(run) => report_json(
            node,
            Some(run.serial),
            &run.report,
            run.noise_bar_sigmas,
            ReportPage::FIRST,
        ),
        FilledGaps::Nothing(report, bar) => {
            report_json(node, None, report, *bar, ReportPage::FIRST)
        }
    }
}

/// `get_fill_surface_gaps_report`: the report of the latest run of Fill
/// Surface Gaps that made the version at the node's cursor or a version it
/// descends from, with its fill-ins worst first.
///
/// Refused where no such run exists: none has run this session, the runs were
/// undone, or each wrote no fill-in and so made no version.
pub(super) fn get_fill_surface_gaps_report(
    state: &AppState,
    label: &str,
    page: ReportPage,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let Some(run) = node.fill_surface_gaps_run() else {
        return Err(ToolError::new(format!(
            "No run of Fill Surface Gaps made the version {} is at ({}) or a version before \
             it. fill_surface_gaps makes one; a run that was undone, or that wrote no \
             fill-in, leaves none, and a report lasts for the session: it is not saved \
             with the file.",
            node.label,
            node.history.current_version().serial
        )));
    };
    Ok(report_json(
        node,
        Some(run.serial),
        &run.report,
        run.noise_bar_sigmas,
        page,
    ))
}

/// One run's report as the wire carries it.
///
/// The counts are the run's, under the names the Python binding's report dict
/// gives them. The fill-ins are the ones still in the version at `node`'s
/// cursor, each under the index it has there: `made` is the version the run
/// made, whose numbering the report's indexes are in, and each index is
/// followed from it to the cursor through the version graph. A fill-in
/// deleted since, or any fill-in while the cursor is on a version that does
/// not descend from `made`, does not resolve and is left out. `made` is
/// `None` for a run that wrote no fill-in.
fn report_json(
    node: &SceneNode,
    made: Option<VersionSerial>,
    report: &FillSurfaceGapsReport,
    noise_bar_sigmas: f64,
    page: ReportPage,
) -> Value {
    let cursor = node.history.current_version().serial;
    let at_cursor =
        |point: u32| made.and_then(|made| node.history.follow(made, cursor, point).ok());
    let neighbours = |site: &FillSite| -> Vec<Value> {
        site.neighbours
            .iter()
            .map(|&p| at_cursor(p).map_or(Value::Null, |p| json!(p)))
            .collect()
    };
    let site_fields = |site: &FillSite| -> Map<String, Value> {
        let mut fields = Map::new();
        fields.insert("neighbours".into(), json!(neighbours(site)));
        fields.insert("centre".into(), json!(site.centre));
        fields.insert("half_extent".into(), finite(site.half_extent));
        fields.insert("gap_px".into(), number(site.gap_px));
        fields
    };

    let live: Vec<(&FillSite, &FillIn, u32)> = worst_first(report)
        .into_iter()
        .filter_map(|(site, fill_in)| Some((site, fill_in, at_cursor(fill_in.point)?)))
        .collect();
    let fill_ins: Vec<Value> = live
        .iter()
        .skip(page.offset)
        .take(page.limit)
        .map(|&(site, fill_in, point)| {
            let mut entry = Map::new();
            entry.insert("point".into(), json!(point));
            entry.insert("point_id".into(), json!(point_id(node, point as usize)));
            entry.append(&mut site_fields(site));
            entry.insert("views".into(), json!(fill_in.views));
            entry.insert("added_by_search".into(), json!(fill_in.added_by_search));
            entry.insert("included_share".into(), number(fill_in.included_share));
            entry.insert(
                "moved_half_extents".into(),
                number(fill_in.moved_half_extents),
            );
            entry.insert(
                "agreement".into(),
                json!(fill_in
                    .agreement
                    .map(|side| side.map_or(Value::Null, agreement_json))),
            );
            entry.insert(
                "worst_abs_z".into(),
                fill_in.worst_abs_z().map_or(Value::Null, number),
            );
            Value::Object(entry)
        })
        .collect();

    let refusals: Map<String, Value> = refusal_counts(&report.refusals)
        .into_iter()
        .map(|(name, n)| (name.to_string(), json!(n)))
        .collect();
    let drops: Map<String, Value> = FillInDrop::NAMES
        .iter()
        .map(|name| (name.to_string(), json!(report.dropped_as(name))))
        .collect();
    let mut reply = json!({
        "reconstruction_label": node.label,
        "version": made.map(|serial| serial.to_string()),
        "cursor": cursor.to_string(),
        "noise_bar_sigmas": noise_bar_sigmas,
        "points_at_infinity": report.points_at_infinity,
        "unmeasured_points": report.unmeasured_points,
        "candidate_pairs": report.candidate_pairs,
        "refusals": refusals,
        "sites": report.sites.len(),
        "accepted": report.accepted(),
        "dropped": report.dropped(),
        "drops": drops,
        "agreeing_with_both": report.agreeing_with_both(noise_bar_sigmas as f32),
        "fill_ins_at_cursor": live.len(),
        "offset": page.offset,
        "limit": page.limit,
        "fill_ins": fill_ins,
    });
    if page.include_dropped {
        let dropped: Vec<Value> = report
            .sites
            .iter()
            .filter_map(|site| match &site.outcome {
                FillOutcome::Dropped(drop) => Some((site, drop)),
                FillOutcome::Accepted(_) => None,
            })
            .take(page.limit)
            .map(|(site, drop)| {
                let mut entry = site_fields(site);
                entry.insert("outcome".into(), json!(drop.name()));
                entry.insert("reason".into(), json!(drop.to_string()));
                Value::Object(entry)
            })
            .collect();
        reply
            .as_object_mut()
            .expect("the report is an object")
            .insert("dropped_sites".into(), json!(dropped));
    }
    reply
}

/// One side's agreement.
fn agreement_json(agreement: SurfaceAgreement) -> Value {
    json!({
        "parallax_px": number(agreement.parallax_px),
        "z": number(agreement.z),
        "texels": agreement.texels,
    })
}

/// An `f32` the report reads to two or three significant digits, as the
/// decimal number it prints as rather than as its `f64` widening, and `null`
/// where it is not finite.
fn number(value: f32) -> Value {
    value
        .to_string()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map_or(Value::Null, |v| json!(v))
}
