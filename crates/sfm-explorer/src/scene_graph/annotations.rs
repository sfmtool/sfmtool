// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Annotations group: one row per annotation the version on screen
//! stores, after the Measurements group and before the Bench groups.
//!
//! ```text
//! ▾ Annotations (2)
//!     Edge #0  ridge  3 vertices in 2 images
//!     Edge #1  sill  2 vertices in 1 image
//! ```
//!
//! The rows sit directly under the group while the edge is the one kind. A
//! row prints what the file stores: an annotation states no quantity, so
//! there is no reading beside it. An annotation item on the bench is a row of
//! the Bench Annotations group, which `scene_graph` draws with the other
//! Bench groups.

use eframe::egui;

use super::measurements::EDIT_ON_BENCH_LABEL;
use super::{row_id, NodeContext, TreeOutput, ROW_HEIGHT};
use crate::annotations::{self, AnnotationRef};
use crate::click::Click;
use crate::scene::SceneNode;

/// `[▸] Annotations (2)` and, expanded, one row per stored edge.
///
/// Absent on a node that stores none. No eye: no view draws an annotation.
///
/// A click on a row selects the edge and nothing else (G1), and the selected
/// edge's row is drawn selected. A double-click puts the edge on the bench and
/// focuses it, or focuses its item where it is on the bench already (G2); no
/// panel shows an annotation, so nothing is raised. A right-click selects
/// nothing and opens the row's menu (G3): *Edit on Bench*, which is the
/// double-click, and *Delete*, greyed while the node is busy.
pub(super) fn show_annotations_group(
    ui: &mut egui::Ui,
    node: &SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let stored = node.edited().annotations();
    let rows = annotations::edge_rows(stored);
    if rows.is_empty() {
        return;
    }
    let id = node.id;
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(id, "annotations"),
        true,
    );
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        let title = ui.add(
            egui::Label::new(format!(
                "Annotations ({})",
                annotations::annotation_count(stored)
            ))
            .selectable(false),
        );
        out.hit(row_id(id, "annotations_header"), title);
    });
    header.body(|ui| {
        for (index, row) in rows.iter().enumerate() {
            let annotation = AnnotationRef::edge(id, index);
            let text = annotations::row_text(annotation, row);
            let selected = ctx.selected_annotation == Some(annotation);
            let response = ui
                .push_id(("annotation", index), |ui| {
                    ui.add(egui::Button::selectable(selected, text))
                })
                .inner
                .on_hover_text(row_hover(node.recon(), row));
            let response = out.hit(row_id(id, &format!("annotation_edge_{index}")), response);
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
                    .button(EDIT_ON_BENCH_LABEL)
                    .on_hover_text("Put this edge on the bench and focus it");
                let key = format!("annotation_edge_{index}_edit");
                if out.hit(row_id(id, &key), edit).clicked() {
                    out.response.open_annotation = Some(annotation);
                    ui.close();
                }
                let refusal = out.edit_refusal(id).map(str::to_string);
                let delete = ui.add_enabled(refusal.is_none(), egui::Button::new("Delete"));
                let delete = match refusal {
                    Some(why) => delete.on_disabled_hover_text(why),
                    None => delete.on_hover_text(
                        "Delete this edge from the reconstruction; each row after it takes \
                         the index one lower",
                    ),
                };
                let key = format!("annotation_edge_{index}_delete");
                if out.hit(row_id(id, &key), delete).clicked() {
                    out.response.delete_annotation = Some(annotation);
                    ui.close();
                }
            });
        }
    });
}

/// A row's hover text: each vertex with its image, pixel, tangent and flagged
/// sides, then the gesture.
fn row_hover(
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
            let sides = match (vertex.surface_left, vertex.surface_right) {
                (true, true) => "surface on the left and right",
                (true, false) => "surface on the left",
                (false, true) => "surface on the right",
                (false, false) => "no surface on either side",
            };
            format!(
                "Vertex {index}: {} at ({x:.1}, {y:.1}), tangent ({tx:.2}, {ty:.2}), {sides}",
                crate::measurements::image_name(recon, vertex.image)
            )
        })
        .collect();
    lines.push("Click to select, double-click to put on the bench".to_string());
    lines.join("\n")
}
