// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_fill_surface_gaps_report`: which points a run of Fill Surface Gaps
//! added, and how each agrees with its neighbours.
//!
//! See `specs/gui/mcp-server.md` § "`get_fill_surface_gaps_report`" and
//! `specs/gui/edits/fill-surface-gaps.md`. A fill-in carries no mark in the
//! reconstruction, so the values kept with the version the run made
//! ([`OpRun`]) are the one record of which points a run added. This lists them
//! under the indexes they have at the cursor, the one that agrees worst with a
//! neighbour first.

use serde_json::{json, Map, Value};
use sfmtool_ops::{FillSurfaceGaps, Op as _};

use super::{resolve_reconstruction, JsonReply, ToolError};
use crate::document::VersionSerial;
use crate::scene::{point_id, SceneNode};
use crate::state::edits::OpRun;
use crate::state::AppState;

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

/// `get_fill_surface_gaps_report`: the report of the latest run of Fill
/// Surface Gaps that wrote a fill-in and made the version at the node's cursor
/// or a version it descends from, with its fill-ins worst first.
///
/// Refused where no such run exists: none has run this session, the runs were
/// undone, or each wrote no fill-in.
pub(super) fn get_fill_surface_gaps_report(
    state: &AppState,
    label: &str,
    page: ReportPage,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let Some((made, run)) = latest_run(node) else {
        return Err(ToolError::new(format!(
            "No run of Fill Surface Gaps made the version {} is at ({}) or a version before \
             it. fill_surface_gaps makes one; a run that was undone, or that wrote no \
             fill-in, leaves none, and a report lasts for the session: it is not saved \
             with the file.",
            node.label,
            node.history.current_version().serial
        )));
    };
    Ok(report_json(node, made, run, page))
}

/// The latest run of Fill Surface Gaps that wrote a fill-in and whose version is
/// the one at the cursor or a version it descends from: a run that was undone,
/// or one on a line of history the cursor has left, is not it.
fn latest_run(node: &SceneNode) -> Option<(VersionSerial, &OpRun)> {
    let ancestry = node.history.ancestry(node.history.current_version().serial);
    node.history.versions().iter().rev().find_map(|version| {
        let run = version.op_run.as_ref()?;
        let wrote = run.op.id() == FillSurfaceGaps::ID && run.summary()["accepted"] != json!(0);
        (wrote && ancestry.contains(&version.serial)).then_some((version.serial, run))
    })
}

/// One run's report as the wire carries it.
///
/// The counts are the run's values. The fill-ins are the ones still in the
/// version at `node`'s cursor, each under the index it has there: `made` is the
/// version the run made, whose numbering the run's values are in, and each index
/// is followed from it to the cursor through the version graph. A fill-in
/// deleted since does not resolve and is left out.
fn report_json(node: &SceneNode, made: VersionSerial, run: &OpRun, page: ReportPage) -> Value {
    let cursor = node.history.current_version().serial;
    let at_cursor = |point: &Value| -> Option<u32> {
        let point = u32::try_from(point.as_u64()?).ok()?;
        node.history.follow(made, cursor, point).ok()
    };
    // A site's fields but its outcome, with its neighbours at the cursor.
    let site_fields = |site: &Value| -> Map<String, Value> {
        let neighbours = site["neighbours"].as_array().into_iter().flatten();
        let neighbours: Vec<Option<u32>> = neighbours.map(at_cursor).collect();
        Map::from_iter([
            ("neighbours".into(), json!(neighbours)),
            ("centre".into(), site["centre"].clone()),
            ("half_extent".into(), site["half_extent"].clone()),
            ("gap_px".into(), site["gap_px"].clone()),
        ])
    };
    let sites = run.list("sites").unwrap_or_default();
    let of_kind = |kind: &'static str| {
        let sites = sites.iter();
        sites.filter(move |site| site["outcome"]["kind"] == json!(kind))
    };

    let mut fill_ins: Vec<&Value> = of_kind("accepted").collect();
    // A fill-in with no agreement on either side has nothing to be judged by and
    // comes after every one that has. The sort keeps the order of the points,
    // which is that of the sites, where two agree equally badly.
    let key = |site: &Value| worst_abs_z(site).unwrap_or(f64::NEG_INFINITY);
    fill_ins.sort_by(|a, b| key(b).total_cmp(&key(a)));
    let live: Vec<(&Value, u32)> = (fill_ins.into_iter())
        .filter_map(|site| Some((site, at_cursor(&site["outcome"]["point"])?)))
        .collect();
    let listed: Vec<Value> = (live.iter().skip(page.offset).take(page.limit))
        .map(|&(site, point)| {
            let mut entry = site_fields(site);
            for (name, value) in site["outcome"].as_object().into_iter().flatten() {
                if name != "kind" {
                    entry.insert(name.clone(), value.clone());
                }
            }
            entry.insert("point".into(), json!(point));
            entry.insert("point_id".into(), json!(point_id(node, point as usize)));
            entry.insert("worst_abs_z".into(), json!(worst_abs_z(site)));
            Value::Object(entry)
        })
        .collect();

    let values = run.summary();
    let mut reply = json!({
        "reconstruction_label": node.label,
        "version": made.to_string(),
        "cursor": cursor.to_string(),
        "sites": sites.len(),
        "fill_ins_at_cursor": live.len(),
        "offset": page.offset,
        "limit": page.limit,
        "fill_ins": listed,
    });
    for name in [
        "noise_bar_sigmas",
        "points_at_infinity",
        "unmeasured_points",
        "candidate_pairs",
        "refusals",
        "accepted",
        "dropped",
        "drops",
        "agreeing_with_both",
    ] {
        reply[name] = values[name].clone();
    }
    if page.include_dropped {
        let dropped: Vec<Value> = (of_kind("dropped").take(page.limit))
            .map(|site| {
                let mut entry = site_fields(site);
                entry.insert("outcome".into(), site["outcome"]["drop"].clone());
                entry.insert("reason".into(), site["outcome"]["reason"].clone());
                Value::Object(entry)
            })
            .collect();
        reply["dropped_sites"] = json!(dropped);
    }
    reply
}

/// The larger `|z|` of a fill-in's agreements with its two neighbours, or `None`
/// where it overlaps neither enough to have one.
fn worst_abs_z(site: &Value) -> Option<f64> {
    let sides = site["outcome"]["agreement"].as_array()?.iter();
    sides
        .filter_map(|side| side["z"].as_f64())
        .map(f64::abs)
        .max_by(f64::total_cmp)
}
