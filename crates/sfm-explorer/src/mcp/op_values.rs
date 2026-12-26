// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_op_values`: what the op run that made a version of a node reported,
//! with the records of the points the call names.
//!
//! See `specs/gui/mcp-server.md` § "`get_op_values`". A run's reply gives the
//! values that describe the whole run and only the count of the ones with an
//! entry per point. The entries are kept with the version the run made
//! ([`OpRun`](crate::state::edits::OpRun)), and this reads them for any op: no
//! op and no value is named here.

use serde_json::{json, Value};

use super::edit::resolve_serial;
use super::{resolve_reconstruction, JsonReply, ToolError};
use crate::document::Version;
use crate::goto_point::PointQuery;
use crate::scene::SceneNode;
use crate::state::AppState;

/// `get_op_values`: the values of the op run that made the version `serial`
/// names, or the newest version an op run made, with the record of each of
/// `points` in each value per point.
pub(super) fn get_op_values(
    state: &AppState,
    label: &str,
    serial: Option<&str>,
    points: &[PointQuery],
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let version = version_of_a_run(node, serial)?;
    let run = version.op_run.as_ref().expect("chosen for its run");
    let mut entries = Vec::with_capacity(points.len());
    for query in points {
        let index = index_in(node, version, query);
        let records = match &index {
            Ok(index) => Value::Object(run.records_of(*index).ok_or_else(|| {
                ToolError::new(format!(
                    "The history of {} released {} to keep within its memory budget, and the \
                     records per point of the run that made it with it. Without points, \
                     get_op_values still gives the run's other values.",
                    node.label, version.serial
                ))
            })?),
            Err(_) => Value::Null,
        };
        let mut entry = json!({
            "point": match query {
                PointQuery::Index(index) => json!(index),
                PointQuery::Qualified { hash, index } => json!(format!("pt3d_{hash}_{index}")),
            },
            "index": index.as_ref().ok(),
            "records": records,
        });
        if let Err(why) = index {
            entry["refused"] = json!(why);
        }
        entries.push(entry);
    }
    Ok(json!({
        "reconstruction_label": node.label,
        "serial": version.serial.to_string(),
        "cursor": node.history.current_version().serial.to_string(),
        "label": version.label,
        "op": run.op.id(),
        "values": run.summary(),
        "points": entries,
    }))
}

/// The version of `node` that `serial` names, which an op run made, or with no
/// `serial` the newest that one did.
fn version_of_a_run<'a>(
    node: &'a SceneNode,
    serial: Option<&str>,
) -> Result<&'a Version, ToolError> {
    let made: Vec<&Version> = (node.history.versions().iter())
        .filter(|version| version.op_run.is_some())
        .collect();
    let Some(newest) = made.last() else {
        return Err(ToolError::new(format!(
            "No version of {} was made by an operation that reports values. A run's values last \
             for the session: they are not saved with the file.",
            node.label
        )));
    };
    let Some(serial) = serial else {
        return Ok(newest);
    };
    let serial = resolve_serial(node, serial)?;
    let found = made.iter().find(|version| version.serial == serial);
    found.copied().ok_or_else(|| {
        let serials: Vec<String> = made.iter().map(|v| v.serial.to_string()).collect();
        ToolError::new(format!(
            "{serial} of {} was not made by an operation that reports values; {} {}.",
            node.label,
            serials.join(", "),
            if serials.len() == 1 { "was" } else { "were" },
        ))
    })
}

/// The index in `version` of the point `query` names, or why it has none
/// there: a bare index is one of the version at the cursor, followed from it
/// through the maps of the history, and an id is resolved in `version`.
fn index_in(node: &SceneNode, version: &Version, query: &PointQuery) -> Result<u32, String> {
    let index = |index: usize| {
        u32::try_from(index).map_err(|_| format!("{index} is not the index of a point."))
    };
    match query {
        PointQuery::Index(at_cursor) => {
            let cursor = node.history.current_version().serial;
            let point = index(*at_cursor)?;
            if node.edited().point(point).is_none() {
                return Err(format!(
                    "{} has no point {point} at {cursor}, the version at the cursor.",
                    node.label
                ));
            }
            let followed = node.history.follow(cursor, version.serial, point);
            followed.map_err(|_| {
                format!(
                    "Point {point} at {cursor}, the version at the cursor, is not in {}.",
                    version.serial
                )
            })
        }
        PointQuery::Qualified { hash, index: row } => {
            crate::point_ids::resolve_in(node, version, hash, index(*row)?)
        }
    }
}
