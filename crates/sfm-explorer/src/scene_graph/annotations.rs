// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Annotations group: one row per annotation the version on screen
//! stores, after the Points group and before the Bench groups.
//!
//! ```text
//! ▾ Annotations (5)
//!     Distance #0  ear to ear      12 cm  → 11.94 cm  −0.5%
//!     Distance #1  paw width      4.2 cm  ⚠ endpoint B: no patch reaches the pixel
//!     Distance #2                   8 cm  → 0.317 su
//!     Edge #0  ridge  3 vertices in 2 images
//!     Edge #1  sill  2 vertices in 1 image
//! ```
//!
//! The rows sit directly under the group, the distances first and then the
//! edges, each kind in stored order. A distance's reading is the node's cached
//! one ([`crate::annotations::distance::readings`]), read in the file's own
//! coordinates; an edge states no quantity, so its row prints what the file
//! stores. An annotation item on the bench is a row of the Bench
//! Annotations group, which `scene_graph` draws with the other Bench groups.

use eframe::egui;

use super::{row_id, NodeContext, TreeOutput, ROW_HEIGHT};
use crate::annotations::{
    annotation_count, distance, edge, AnnotationKind, AnnotationRef, DistanceRef, EdgeRef,
};
use crate::click::Click;
use crate::scene::SceneNode;

/// `[▸] Annotations (5)` and, expanded, one row per annotation.
///
/// Absent on a node that stores none. No eye: an annotation is drawn while it
/// is selected, or while a view's *Show all measurements* or *Show all edges*
/// is on, and the node's own eye hides them all.
pub(super) fn show_annotations_group(
    ui: &mut egui::Ui,
    node: &SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let count = annotation_count(node.edited());
    if count == 0 {
        return;
    }
    let id = node.id;
    let recon = node.recon();
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(id, "annotations"),
        true,
    );
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        let title = ui.add(egui::Label::new(format!("Annotations ({count})")).selectable(false));
        out.hit(row_id(id, "annotations_header"), title);
    });
    header.body(|ui| {
        let readings = distance::readings(node);
        let unit = recon.metadata.world_space_unit.as_deref();
        let distances = distance::distance_rows(node.edited().annotations());
        for (index, (row, resolved)) in distances.iter().zip(&readings.distance).enumerate() {
            let annotation = DistanceRef::new(id, index);
            let text = distance::row_text(annotation, row, resolved, unit);
            let hover = distance_hover(recon, row, resolved, unit);
            show_row(ui, annotation.into(), text, hover, ctx, out);
        }
        let edges = edge::edge_rows(node.edited().annotations());
        for (index, row) in edges.iter().enumerate() {
            let annotation = EdgeRef::new(id, index);
            let text = edge::row_text(annotation, row);
            show_row(
                ui,
                annotation.into(),
                text,
                edge_hover(recon, row),
                ctx,
                out,
            );
        }
    });
}

/// One annotation's row, drawn selected while it is the selected annotation.
///
/// A click selects the annotation and nothing else (G1). A double-click puts
/// it on the bench and focuses it, or focuses its item where it is on the
/// bench already, raises Annotation View beside the tree and frames a
/// distance's finite endpoints in the 3D view (`app::apply_annotation_open`)
/// (G2). A right-click selects nothing and opens the row's menu (G3): *Edit on
/// Bench*, which is the double-click, and *Delete*, greyed while the node is
/// busy.
fn show_row(
    ui: &mut egui::Ui,
    annotation: AnnotationRef,
    text: String,
    hover: String,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let (id, kind, index) = (
        annotation.recon(),
        annotation.kind().name(),
        annotation.index(),
    );
    let (edit_hint, delete_hint) = match annotation.kind() {
        AnnotationKind::Distance => (
            "Put this measurement on the bench and edit it",
            "Delete this measurement from the reconstruction; each distance after it takes the \
             index one lower",
        ),
        AnnotationKind::Edge => (
            "Put this edge on the bench and edit it in Annotation View",
            "Delete this edge from the reconstruction; each edge after it takes the index one \
             lower",
        ),
    };
    let key = format!("annotation_{kind}_{index}");
    let selected = ctx.selected_annotation == Some(annotation);
    let response = ui
        .push_id(("annotation", kind, index), |ui| {
            ui.add(egui::Button::selectable(selected, text))
        })
        .inner
        .on_hover_text(hover);
    let response = out.hit(row_id(id, &key), response);
    if response.clicked() {
        out.response.select_annotation = Some(annotation);
        out.response.click = Click::now(ui);
    }
    // A Ctrl double-click is two Ctrl-clicks, and opens nothing (G1).
    if response.double_clicked() && !Click::now(ui).toggles() {
        out.response.open_annotation = Some(annotation);
    }
    crate::context_menu::on_secondary_click(&response).show(|ui| {
        let edit = ui
            .button(crate::viewer_3d::EDIT_ON_BENCH_LABEL)
            .on_hover_text(edit_hint);
        if out.hit(row_id(id, &format!("{key}_edit")), edit).clicked() {
            out.response.open_annotation = Some(annotation);
            ui.close();
        }
        let refusal = out.edit_refusal(id).map(str::to_string);
        let delete = ui.add_enabled(refusal.is_none(), egui::Button::new("Delete"));
        let delete = match refusal {
            Some(why) => delete.on_disabled_hover_text(why),
            None => delete.on_hover_text(delete_hint),
        };
        if out
            .hit(row_id(id, &format!("{key}_delete")), delete)
            .clicked()
        {
            out.response.delete_annotation = Some(annotation);
            ui.close();
        }
    });
}

/// What every row's hover text ends with.
const ROW_GESTURES: &str = "Click to select, double-click to edit on the bench in Annotation View";

/// A distance row's hover text: the endpoints' images and pixels, each with
/// how far it was extrapolated where it was, or the refusal's whole sentence
/// where it has no position, then the gestures.
fn distance_hover(
    recon: &sfmtool_core::SfmrReconstruction,
    row: &distance::DistanceRow,
    resolved: &sfmtool_core::reconstruction::measurement_endpoint::ResolvedDistanceMeasurement,
    unit: Option<&str>,
) -> String {
    let mut lines = Vec::new();
    for side in distance::EndpointSide::BOTH {
        let Some(endpoint) = row.endpoint(side) else {
            lines.push(format!("Endpoint {} is not placed", side.letter()));
            continue;
        };
        let [x, y] = endpoint.pixel;
        lines.push(format!(
            "Endpoint {}: {} at ({x:.1}, {y:.1})",
            side.letter(),
            distance::image_name(recon, endpoint.image)
        ));
        match distance::endpoint(resolved, side) {
            Ok(resolution) => {
                if let Some(past) = distance::extrapolated_text(resolution.chosen()) {
                    lines.push(format!("  Extrapolated {past}"));
                }
            }
            Err(refusal) => lines.push(format!("  No position: {refusal}")),
        }
    }
    if unit.is_none() {
        lines.push("su: the reconstruction's own scene units".to_string());
    }
    lines.push(ROW_GESTURES.to_string());
    lines.join("\n")
}

/// An edge row's hover text: each vertex with its image, pixel, tangent and flagged
/// sides, then the gesture.
fn edge_hover(
    recon: &sfmtool_core::SfmrReconstruction,
    row: &sfmtool_core::EdgeAnnotationRow,
) -> String {
    let mut lines: Vec<String> = row
        .vertices
        .iter()
        .enumerate()
        .map(|(index, vertex)| {
            let [x, y] = vertex.xy;
            let [tx, ty] = vertex.tangent_xy;
            let sides = edge::sides_words(vertex.surface_left, vertex.surface_right);
            format!(
                "Vertex {index}: {} at ({x:.1}, {y:.1}), tangent ({tx:.2}, {ty:.2}), {sides}",
                distance::image_name(recon, vertex.image)
            )
        })
        .collect();
    lines.push(ROW_GESTURES.to_string());
    lines.join("\n")
}
