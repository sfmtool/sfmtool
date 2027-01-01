// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Annotation View's controls of which sides of an edge have a surface: the two
//! toggles of a vertex's block, *Sides to All Vertices*, and *Add
//! vertices* with the sides of the vertex it adds next. See
//! `specs/gui/annotation-view.md` § "The side controls" and § "Adding vertices".

use eframe::egui;
use sfmtool_core::bench::EdgeSides;
use sfmtool_core::reconstruction::measurement_endpoint::EdgeSide;

use super::super::{AnnotationView, AnnotationViewResponse};
use crate::bench::annotation::adding::ADD_VERTICES_LABEL;
use crate::scene::ReconId;
use crate::state::AppState;
use crate::widget_name::set_widget_name;

/// The entry of a vertex block's menu, and the button of the selected vertex's, that
/// gives every vertex of the edge its vertex's sides.
pub(super) const SIDES_TO_ALL_VERTICES_LABEL: &str = "Sides to All Vertices";

/// What the side toggles of the vertex about to be added are labelled with.
const NEXT_VERTEX_LABEL: &str = "Next vertex:";

/// The label of the toggle of a surface on `side`.
pub(super) fn surface_on_label(side: EdgeSide) -> &'static str {
    match side {
        EdgeSide::Left => "Surface on left",
        EdgeSide::Right => "Surface on right",
    }
}

/// *Surface on left* and *Surface on right* of one vertex: of a vertex's block,
/// or of the vertex *Add vertices* adds next.
pub(super) struct SideToggles<'a> {
    /// What the hover texts call the edge.
    pub(super) edge: &'a str,
    /// What they call the vertex.
    pub(super) name: &'a str,
    /// The vertex's flags.
    pub(super) sides: EdgeSides,
    /// Why both are greyed.
    pub(super) refusal: Option<&'a str>,
}

impl SideToggles<'_> {
    /// Draw the toggle of `side`. The flags a click on it asks for come back.
    ///
    /// The flag set alone cannot be cleared: the other is ticked first. The
    /// step's refusal is about the vertex the click would leave, and would read
    /// as false beside a ticked box, so the toggle is greyed with its own.
    pub(super) fn show(
        &self,
        ui: &mut egui::Ui,
        side: EdgeSide,
    ) -> (egui::Response, Option<EdgeSides>) {
        let Self { edge, name, .. } = self;
        let other = match side {
            EdgeSide::Left => EdgeSide::Right,
            EdgeSide::Right => EdgeSide::Left,
        };
        let held = self.sides;
        let mut on = match side {
            EdgeSide::Left => held.left,
            EdgeSide::Right => held.right,
        };
        let only = (on && held.left != held.right).then(|| {
            format!(
                "A vertex needs a surface on at least one side, and {name} has one on the {side} \
                 alone. To clear it, tick {} first.",
                surface_on_label(other)
            )
        });
        let refusal = self.refusal.or(only.as_deref());
        let toggle = ui
            .add_enabled(
                refusal.is_none(),
                egui::Checkbox::new(&mut on, surface_on_label(side)),
            )
            .on_disabled_hover_text(refusal.unwrap_or_default())
            .on_hover_text(format!(
                "Whether there is a surface on the {side} of {edge} at {name}, seen along its \
                 arrow."
            ));
        let asked = toggle.clicked().then_some(match side {
            EdgeSide::Left => EdgeSides { left: on, ..held },
            EdgeSide::Right => EdgeSides { right: on, ..held },
        });
        (toggle, asked)
    }
}

impl AnnotationView {
    /// *Add vertices* for node `id`, which makes a press in Image Detail's
    /// photograph add a vertex to the edge being edited or, with none, start one;
    /// and, while it is on, the side flags of the vertex the next press adds.
    ///
    /// The toggle is greyed while no vertex can be added, but not while it is on,
    /// so that it can always be turned off. A click on it is kept for
    /// [`Self::take_add_vertices`].
    pub(in crate::annotation_view) fn show_add_vertices(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        id: ReconId,
        response: &mut AnnotationViewResponse,
    ) {
        let adding = state.adding_vertices_in(id);
        let refusal = state.add_vertices_refusal(id);
        let edge = state.focused_edge_label(id);
        let mut on = adding.is_some();
        let hint = match edge {
            Some(_) => "Add vertices at the end of the edge being edited",
            None => "Start a new edge and add vertices to it",
        };
        let toggle = ui
            .add_enabled(
                adding.is_some() || refusal.is_none(),
                egui::Checkbox::new(&mut on, ADD_VERTICES_LABEL),
            )
            .on_disabled_hover_text(refusal.as_deref().unwrap_or_default())
            .on_hover_text(format!(
                "{hint} with each press on the photograph in Image Detail: a click, or a drag \
                 that gives the vertex its direction. To move the photograph, drag with the \
                 middle button or with Shift held. Esc turns it off."
            ));
        if toggle.clicked() {
            self.add_vertices = Some((id, on));
        }
        let Some(adding) = adding else {
            return;
        };
        let item = edge.and_then(|label| state.bench_edge(id, label));
        let next = item.map_or(0, |item| item.vertex_count());
        let toggles = SideToggles {
            edge: edge.unwrap_or("the new edge"),
            name: &format!("the next vertex to be added, vertex {next}"),
            sides: state.next_vertex_sides(adding),
            refusal: refusal.as_deref(),
        };
        ui.horizontal_wrapped(|ui| {
            // A toggle moves to the next line whole, rather than in two pieces.
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.label(NEXT_VERTEX_LABEL);
            for side in EdgeSide::BOTH {
                let (toggle, set) = toggles.show(ui, side);
                set_widget_name(&toggle, &format!("next vertex surface on {side}"));
                if set.is_some() {
                    response.next_vertex_sides = set;
                }
            }
        });
    }

    /// Take the click on *Add vertices* of the last frame, if any: the node, and
    /// whether it turns it on. Drained by `app.rs` once the dock is back in the
    /// state, since turning it on raises Image Detail.
    pub(crate) fn take_add_vertices(&mut self) -> Option<(ReconId, bool)> {
        self.add_vertices.take()
    }
}
