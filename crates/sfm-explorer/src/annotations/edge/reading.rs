// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The 3D positions of an edge's vertices, each read under its side flags by
//! core's `resolve_edge_vertex` with its default options, and the text
//! Annotation View and the wire print of them.
//!
//! A stored edge's readings are the node's cached ones
//! ([`SceneNode::edge_readings`]), and an item's are cached with the item
//! ([`SceneNode::edge_item_readings`]).

use sfmtool_core::bench::EditableAnnotation;
use sfmtool_core::reconstruction::measurement_endpoint::{
    resolve_edge_annotations, resolve_edge_vertices, EdgeSide, EdgeVertexRefusal,
    EdgeVertexResolution, EndpointPosition, EndpointRefusal, MeasurementEndpointOptions,
    UnrestrictedResolution,
};
use sfmtool_core::reconstruction::EditedReconstruction;
use sfmtool_core::{EdgeVertex, LengthUnit};

use crate::annotations::distance;
use crate::scene::{point_id, SceneNode};

/// What one vertex reads: its position, or why it has none.
pub(crate) type VertexReading = Result<EdgeVertexResolution, EdgeVertexRefusal>;

/// The reading of every vertex of every edge `edited` stores, in stored order.
pub(crate) fn stored_readings(edited: &EditedReconstruction) -> Vec<Vec<VertexReading>> {
    resolve_edge_annotations(edited, &MeasurementEndpointOptions::default())
}

/// The reading of every vertex of the edge item `item` against `edited`. Each
/// is read as a commit would store it, so an item and the row it writes read
/// alike.
pub(crate) fn item_readings(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
) -> Vec<VertexReading> {
    let vertices: Vec<EdgeVertex> = item
        .as_edge()
        .into_iter()
        .flat_map(|edge| &edge.vertices)
        .map(EdgeVertex::from)
        .collect();
    resolve_edge_vertices(edited, &vertices, &MeasurementEndpointOptions::default())
}

/// The few words that stand for `refusal` where a row has no room for its
/// sentence: `no patch on the left reaches the pixel`.
pub(crate) fn refusal_short(refusal: &EdgeVertexRefusal) -> String {
    let refused = match refusal {
        EdgeVertexRefusal::TangentNotADirection { .. } => {
            return "the tangent is not a direction".to_string()
        }
        EdgeVertexRefusal::NoSideFlagged => return "no side is flagged".to_string(),
        EdgeVertexRefusal::Pixel(refusal) => return distance::refusal_short(refusal).to_string(),
        EdgeVertexRefusal::NoPatchOnFlaggedSides(refused) => refused,
    };
    let behind = |refusal: &EndpointRefusal| matches!(refusal, EndpointRefusal::AllExcluded { .. });
    match EdgeSide::BOTH.map(|side| refused.side(side)) {
        [Some(left), Some(right)] => match [behind(left), behind(right)] {
            [false, false] => "no patch on either side reaches the pixel",
            [true, true] => "every patch at the pixel faces away",
            _ => "no patch on either side can be used",
        }
        .to_string(),
        [left, right] => {
            let side = if left.is_some() {
                EdgeSide::Left
            } else {
                EdgeSide::Right
            };
            if left.or(right).is_some_and(behind) {
                format!("every patch on the {side} faces away")
            } else {
                format!("no patch on the {side} reaches the pixel")
            }
        }
    }
}

/// `Left` or `Right`, at the start of a line.
fn side_title(side: EdgeSide) -> &'static str {
    match side {
        EdgeSide::Left => "Left",
        EdgeSide::Right => "Right",
    }
}

/// A position in the unit `unit`, or a direction for one at infinity.
fn place_text(position: EndpointPosition, unit: Option<&str>) -> String {
    match position {
        EndpointPosition::Finite { position } => format!(
            "Position: {}",
            crate::annotation_view::position_text(position, unit)
        ),
        EndpointPosition::AtInfinity {
            direction: [x, y, z],
        } => {
            format!("Direction: ({x:.4}, {y:.4}, {z:.4}), at infinity")
        }
    }
}

/// How many lines [`reading_lines`] gives, without writing them.
pub(crate) fn reading_line_count(reading: &VertexReading, both: bool) -> usize {
    match reading {
        Ok(_) => 2 + usize::from(both),
        Err(refusal) => 1 + usize::from(unrestricted(refusal).is_some()),
    }
}

/// The lines a vertex's row draws of its reading: its position, or that it has
/// none and why; the patch the position is on, with how far past that patch's
/// edge it is where it was extrapolated, or without a position the patch that
/// would answer without the side flags; and, where `both` sides are flagged,
/// what the other side has and how far off it is.
pub(crate) fn reading_lines(node: &SceneNode, reading: &VertexReading, both: bool) -> Vec<String> {
    let unit = node.recon().metadata.world_space_unit.as_deref();
    let id = |point: u32| point_id(node, point as usize);
    let resolution = match reading {
        Ok(resolution) => resolution,
        Err(refusal) => {
            let mut lines = vec![format!("No position: {}", refusal_short(refusal))];
            if let Some((point, side)) = unrestricted_pick(refusal) {
                let point = id(point);
                lines.push(format!(
                    "Without the flags: a position from {point}, {side}"
                ));
            }
            return lines;
        }
    };
    let chosen = resolution.chosen();
    let mut from = format!("From {}", id(chosen.point));
    if both {
        from.push_str(&format!(" on the {}", resolution.chosen_side()));
    }
    if let Some(past) = distance::extrapolated_text(chosen) {
        from.push_str(&format!(", {past}"));
    }
    let mut lines = vec![place_text(chosen.position, unit), from];
    if both {
        let other = match resolution.chosen_side() {
            EdgeSide::Left => EdgeSide::Right,
            EdgeSide::Right => EdgeSide::Left,
        };
        let title = side_title(other);
        lines.push(match resolution.side(other) {
            Some(Ok(there)) => {
                let point = id(there.chosen().point);
                match resolution.distance_between_sides() {
                    Some(apart) => {
                        let unit = unit.and_then(LengthUnit::from_name);
                        let apart = distance::unstated_text(apart, unit, 3);
                        format!("{title}: {apart} away, {point}")
                    }
                    None if there.position().finite().is_none() => {
                        format!("{title}: at infinity, {point}")
                    }
                    None => format!("{title}: {point}"),
                }
            }
            Some(Err(refusal)) => format!("{title}: {}", distance::refusal_short(refusal)),
            None => String::new(),
        });
    }
    lines
}

/// What the endpoint rule answers where the side flags leave no position.
fn unrestricted(refusal: &EdgeVertexRefusal) -> Option<&UnrestrictedResolution> {
    let EdgeVertexRefusal::NoPatchOnFlaggedSides(refused) = refusal else {
        return None;
    };
    refused.unrestricted.as_ref().ok()
}

/// The point of [`unrestricted`], and where its keypoint is: `on the right`.
fn unrestricted_pick(refusal: &EdgeVertexRefusal) -> Option<(u32, String)> {
    let unrestricted = unrestricted(refusal)?;
    let side = unrestricted.side.map_or_else(
        || "on the edge's line".to_string(),
        |side| format!("on the {side}"),
    );
    Some((unrestricted.resolution.chosen().point, side))
}

/// A vertex's reading in full, for its row's hover text: each flagged side's
/// place and patch, and which of the two is the vertex's; or the refusal's
/// sentence.
pub(crate) fn reading_hover(node: &SceneNode, reading: &VertexReading) -> String {
    let unit = node.recon().metadata.world_space_unit.as_deref();
    let resolution = match reading {
        Ok(resolution) => resolution,
        Err(refusal) => return format!("No position: {refusal}"),
    };
    let mut lines = Vec::new();
    for side in EdgeSide::BOTH {
        let title = side_title(side);
        match resolution.side(side) {
            None => {}
            Some(Err(refusal)) => {
                lines.push(format!("{title}: {}", distance::refusal_short(refusal)));
            }
            Some(Ok(there)) => {
                let chosen = there.chosen();
                let past = distance::extrapolated_text(chosen)
                    .unwrap_or_else(|| "which holds the pixel".to_string());
                let place = match chosen.position {
                    EndpointPosition::Finite { position } => {
                        crate::annotation_view::position_text(position, unit)
                    }
                    at_infinity => place_text(at_infinity, unit).replacen('D', "d", 1),
                };
                lines.push(format!(
                    "{title}: {place}\nFrom {}, {past}",
                    point_id(node, chosen.point as usize),
                ));
            }
        }
    }
    if lines.len() > 1 {
        lines.push(format!(
            "The vertex's position is the one on the {}",
            resolution.chosen_side()
        ));
    }
    lines.join("\n")
}
