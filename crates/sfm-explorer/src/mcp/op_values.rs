// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_op_values`: what the op run that made a version of a node reported,
//! with the records of the points, images and cameras the call names.
//!
//! See `specs/gui/mcp-server.md` § "`get_op_values`". A run's reply gives the
//! values that describe the whole run and only the count of the ones with an
//! entry per point, per image or per camera. The entries are kept with the
//! version the run made ([`OpRun`]), and this reads them for any op: no op and no
//! value is named here.

use serde_json::{json, Value};

use super::edit::resolve_serial;
use super::{resolve_camera_image, resolve_reconstruction, CameraImageSel, JsonReply, ToolError};
use crate::document::Version;
use crate::goto_point::PointQuery;
use crate::scene::SceneNode;
use crate::state::edits::OpRun;
use crate::state::AppState;
use sfmtool_params::ElementType;

/// The elements a call asks the records of.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct ElementQueries {
    pub(super) points: Vec<PointQuery>,
    pub(super) camera_images: Vec<CameraImageSel>,
    /// Indexes in the intrinsics table of the run's version.
    pub(super) camera_intrinsics_indexes: Vec<usize>,
}

impl ElementQueries {
    /// How many elements they are.
    pub(super) fn len(&self) -> usize {
        self.points.len() + self.camera_images.len() + self.camera_intrinsics_indexes.len()
    }
}

/// `get_op_values`: the values of the op run that made the version `serial`
/// names, or the newest version an op run made, with the record of each element
/// of `asked` in each value keyed by its element type.
pub(super) fn get_op_values(
    state: &AppState,
    label: &str,
    serial: Option<&str>,
    asked: &ElementQueries,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let version = version_of_a_run(node, serial)?;
    let run = version.op_run.as_ref().expect("chosen for its run");
    if asked.len() > 0 && !run.holds_records() {
        return Err(ToolError::new(format!(
            "The history of {} released {} to keep within its memory budget, and with it the \
             records the run that made it has per point, image and camera. With no point, image \
             or camera named, get_op_values still gives the run's other values.",
            node.label, version.serial
        )));
    }
    let points = asked.points.iter().map(|query| {
        let named = match query {
            PointQuery::Index(index) => json!(index),
            PointQuery::Qualified { hash, index } => json!(format!("pt3d_{hash}_{index}")),
        };
        let index = index_in(node, version, query);
        entry("point", named, run, ElementType::Point, index)
    });
    let camera_images = asked.camera_images.iter().map(|selector| {
        let named = match selector {
            CameraImageSel::Index(index) => json!(index),
            CameraImageSel::Name(name) => json!(name),
        };
        let index = image_index_in(state, node, version, selector);
        entry("camera_image", named, run, ElementType::Image, index)
    });
    let camera_intrinsics = asked.camera_intrinsics_indexes.iter().map(|&index| {
        entry(
            "camera_intrinsics_index",
            json!(index),
            run,
            ElementType::Camera,
            camera_index_in(node, version, index),
        )
    });
    Ok(json!({
        "reconstruction_label": node.label,
        "serial": version.serial.to_string(),
        "cursor": node.history.current_version().serial.to_string(),
        "label": version.label,
        "op": run.op.id(),
        "values": run.summary(),
        "points": points.collect::<Vec<_>>(),
        "camera_images": camera_images.collect::<Vec<_>>(),
        "camera_intrinsics": camera_intrinsics.collect::<Vec<_>>(),
    }))
}

/// The reply's entry of one element, which the call named as `named` under
/// `key`: its `index` in the run's version with its records there, or why it
/// has none.
fn entry(
    key: &str,
    named: Value,
    run: &OpRun,
    element: ElementType,
    index: Result<u32, String>,
) -> Value {
    let records = (index.as_ref().ok()).and_then(|&index| run.records_of(element, index));
    let mut entry = json!({
        key: named,
        "index": index.as_ref().ok(),
        "records": records,
    });
    if let Err(why) = index {
        entry["refused"] = json!(why);
    }
    entry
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

/// The index in `version` of the image `selector` names, or why it has none
/// there: a bare index is one of the version at the cursor, and the image is
/// found in `version` by its name, which every image keeps through an edit.
fn image_index_in(
    state: &AppState,
    node: &SceneNode,
    version: &Version,
    selector: &CameraImageSel,
) -> Result<u32, String> {
    let name = match selector {
        CameraImageSel::Index(_) => {
            let image = resolve_camera_image(state, node.id, selector).map_err(|why| why.0)?;
            &node.recon().image_set.images[image.index()].name
        }
        CameraImageSel::Name(name) => name,
    };
    let images = &images_of(version)?.images;
    let found = images.iter().position(|image| image.name == *name);
    let not_there = || {
        format!(
            "{} has no camera image named {name:?} in {}.",
            node.label, version.serial
        )
    };
    found.map(|index| index as u32).ok_or_else(not_there)
}

/// `index`, where `version` has a camera of that index, or why it has none.
fn camera_index_in(node: &SceneNode, version: &Version, index: usize) -> Result<u32, String> {
    let count = images_of(version)?.cameras.len();
    if index >= count {
        return Err(format!(
            "{} has {count} camera intrinsics records in {}: index {index} is out of range.",
            node.label, version.serial
        ));
    }
    Ok(index as u32)
}

/// The images and cameras of `version`.
fn images_of(version: &Version) -> Result<&sfmtool_core::reconstruction::ImageSet, String> {
    let released = || format!("The history has released {}.", version.serial);
    Ok(&version.value.as_ref().ok_or_else(released)?.base.image_set)
}
