// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image Detail's toolbar controls for the side flags of the focused edge
//! item: *Surface on left* and *Surface on right*, which show and set the
//! selected vertex's, and *Sides to All Vertices*, which gives every vertex
//! the selected one's. See `specs/gui/annotation-view.md` § "The side
//! controls".

use eframe::egui;
use sfmtool_core::bench::EdgeSides;

use crate::bench::annotation::AnnotationStep;
use crate::bench::ViewOnlyStep;
use crate::scene::ReconId;
use crate::state::AppState;

/// The toggle of a surface on the left of the edge at the selected vertex.
pub(crate) const SURFACE_ON_LEFT_LABEL: &str = "Surface on left";

/// The toggle of a surface on the right of the edge at the selected vertex.
pub(crate) const SURFACE_ON_RIGHT_LABEL: &str = "Surface on right";

/// The button that gives every vertex of the edge the selected one's sides.
pub(crate) const SIDES_TO_ALL_VERTICES_LABEL: &str = "Sides to All Vertices";

#[cfg(test)]
mod tests;

/// Why the three controls are greyed while no vertex is selected.
const NO_VERTEX_SELECTED: &str = "No vertex of the edge is selected. Click a vertex's mark in the \
                                  photograph, or its row in Annotation View.";

/// What the controls show and set: the focused edge item and its selected
/// vertex, read for one frame.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EdgeSidesControls {
    /// The item's label on its node's bench.
    pub(crate) item: String,
    /// The selected vertex and its flags, or `None` where none is selected.
    vertex: Option<(usize, EdgeSides)>,
    /// Why all three are greyed: a step on the item refused, or no vertex
    /// selected.
    refusal: Option<String>,
}

impl EdgeSidesControls {
    /// The controls for the edge item focused on `id`'s bench, or `None`
    /// where none is, which leaves them out of the toolbar.
    pub(crate) fn of(state: &AppState, id: ReconId) -> Option<Self> {
        let item = state.focused_annotation_label(id)?.to_string();
        let vertex = state.selected_edge_vertex(id).and_then(|index| {
            let held = state.bench_annotation(id, &item)?.as_edge()?;
            Some((index, held.vertices.get(index)?.sides))
        });
        Some(Self {
            refusal: state
                .bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit)
                .or_else(|| vertex.is_none().then(|| NO_VERTEX_SELECTED.to_string())),
            item,
            vertex,
        })
    }

    /// Draw the controls in the toolbar's row and return the step a
    /// click on one asks for.
    pub(crate) fn show(&self, ui: &mut egui::Ui) -> Option<AnnotationStep> {
        let mut step = None;
        let sides = self.vertex.map(|(_, sides)| sides);
        let name = self
            .vertex
            .map_or_else(String::new, |(index, _)| format!("vertex {index}"));
        let one_alone = sides.is_some_and(|s| s.left != s.right);
        for (label, other, side, left) in [
            (SURFACE_ON_LEFT_LABEL, SURFACE_ON_RIGHT_LABEL, "left", true),
            (
                SURFACE_ON_RIGHT_LABEL,
                SURFACE_ON_LEFT_LABEL,
                "right",
                false,
            ),
        ] {
            let mut on = sides.is_some_and(|s| if left { s.left } else { s.right });
            // The flag set alone cannot be cleared: the other is ticked first.
            // The step's refusal is about the vertex the click would leave,
            // and would read as false beside a ticked box.
            let only = (on && one_alone).then(|| {
                format!(
                    "A vertex needs a surface on at least one side, and {name} has one on the \
                     {side} alone. To clear it, tick {other} first."
                )
            });
            let refusal = self.refusal.as_deref().or(only.as_deref());
            let toggle = ui
                .add_enabled(refusal.is_none(), egui::Checkbox::new(&mut on, label))
                .on_disabled_hover_text(refusal.unwrap_or_default())
                .on_hover_text(format!(
                    "Whether there is a surface on the {side} of {} at {name}, seen along its \
                     arrow.",
                    self.item
                ));
            if let (true, Some((vertex, held))) = (toggle.clicked(), self.vertex) {
                let sides = if left {
                    EdgeSides { left: on, ..held }
                } else {
                    EdgeSides { right: on, ..held }
                };
                step = Some(AnnotationStep::SetVertexSides { vertex, sides });
            }
        }
        let button = ui
            .add_enabled(
                self.refusal.is_none(),
                egui::Button::new(SIDES_TO_ALL_VERTICES_LABEL),
            )
            .on_disabled_hover_text(self.refusal.as_deref().unwrap_or_default())
            .on_hover_text(format!(
                "Give every vertex of {} the sides {name} has.",
                self.item
            ));
        if button.clicked() {
            step = sides.map(AnnotationStep::SetSides);
        }
        step
    }
}
