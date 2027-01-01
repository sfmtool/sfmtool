// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image Detail's toolbar controls for edges: *Add vertices*, which makes a
//! press in the photograph add a vertex, and the side flags, *Surface on left*
//! and *Surface on right*, which show and set the selected vertex's or, while
//! vertices are added, those of the vertex about to be added, and *Sides to
//! All Vertices*, which gives every vertex the flags shown. See
//! `specs/gui/annotation-view.md` § "The side controls" and § "Adding
//! vertices".

use eframe::egui;
use sfmtool_core::bench::EdgeSides;
use sfmtool_core::reconstruction::measurement_endpoint::EdgeSide;

use crate::bench::annotation::adding::ADD_VERTICES_LABEL;
use crate::bench::annotation::EdgeStep;
use crate::bench::ViewOnlyStep;
use crate::scene::ReconId;
use crate::state::AppState;

/// The toggle of a surface on the left of the edge at the vertex shown.
pub(crate) const SURFACE_ON_LEFT_LABEL: &str = "Surface on left";

/// The toggle of a surface on the right of the edge at the vertex shown.
pub(crate) const SURFACE_ON_RIGHT_LABEL: &str = "Surface on right";

/// The button that gives every vertex of the edge the sides shown.
pub(crate) const SIDES_TO_ALL_VERTICES_LABEL: &str = "Sides to All Vertices";

/// What the side controls are labelled with while they are of the vertex about
/// to be added.
const NEXT_VERTEX_LABEL: &str = "Next vertex:";

#[cfg(test)]
mod tests;

/// Why the three controls are greyed while no vertex is selected.
const NO_VERTEX_SELECTED: &str = "No vertex of the edge is selected. Click a vertex's mark in the \
                                  photograph, or its row in Annotation View.";

/// Why *Sides to All Vertices* is greyed before a new edge has a vertex.
const NO_VERTEX_YET: &str = "The edge has no vertex yet.";

/// The label of the toggle of a surface on `side`.
pub(crate) fn surface_on_label(side: EdgeSide) -> &'static str {
    match side {
        EdgeSide::Left => SURFACE_ON_LEFT_LABEL,
        EdgeSide::Right => SURFACE_ON_RIGHT_LABEL,
    }
}

/// *Surface on left* and *Surface on right* of one vertex: the toolbar's, and
/// those of a vertex's block in Annotation View.
pub(crate) struct SideToggles<'a> {
    /// What the hover texts call the edge.
    pub(crate) edge: &'a str,
    /// What they call the vertex.
    pub(crate) name: &'a str,
    /// The vertex's flags, or `None` where there is no vertex to show them of.
    pub(crate) sides: Option<EdgeSides>,
    /// Why both are greyed.
    pub(crate) refusal: Option<&'a str>,
}

impl SideToggles<'_> {
    /// Draw the toggle of `side`. The flags a click on it asks for come back.
    ///
    /// The flag set alone cannot be cleared: the other is ticked first. The
    /// step's refusal is about the vertex the click would leave, and would read
    /// as false beside a ticked box, so the toggle is greyed with its own.
    pub(crate) fn show(
        &self,
        ui: &mut egui::Ui,
        side: EdgeSide,
    ) -> (egui::Response, Option<EdgeSides>) {
        let Self { edge, name, .. } = self;
        let other = match side {
            EdgeSide::Left => EdgeSide::Right,
            EdgeSide::Right => EdgeSide::Left,
        };
        let held = self.sides.unwrap_or(EdgeSides {
            left: false,
            right: false,
        });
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
        let asked = (toggle.clicked() && self.sides.is_some()).then_some(match side {
            EdgeSide::Left => EdgeSides { left: on, ..held },
            EdgeSide::Right => EdgeSides { right: on, ..held },
        });
        (toggle, asked)
    }
}

/// What a click on one of the toolbar's controls for edges asks for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum EdgeToolbarGesture {
    /// *Add vertices* turned on or off.
    AddVertices(bool),
    /// The side flags of the vertex about to be added.
    NextVertexSides(EdgeSides),
    /// A step on the edge item called `item`.
    Step {
        /// The item's label on the bench.
        item: String,
        /// The step.
        step: EdgeStep,
    },
}

/// The toolbar's controls for edges, read for one frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct EdgeToolbar {
    /// Whether *Add vertices* is on.
    adding: bool,
    /// Why it is greyed. It is not while it is on, so that it can always be
    /// turned off.
    add_refusal: Option<String>,
    /// The side controls, or `None` with no edge to show the sides of.
    pub(crate) sides: Option<EdgeSidesControls>,
}

impl EdgeToolbar {
    /// The controls of the panel showing node `id`.
    pub(crate) fn of(state: &AppState, id: ReconId) -> Self {
        let adding = state.adding_vertices_in(id).is_some();
        Self {
            adding,
            add_refusal: state.add_vertices_refusal(id).filter(|_| !adding),
            sides: EdgeSidesControls::of(state, id),
        }
    }

    /// Draw *Add vertices*, and return what a click on it asks for.
    pub(crate) fn show_add_vertices(&self, ui: &mut egui::Ui) -> Option<EdgeToolbarGesture> {
        let mut on = self.adding;
        let toggle = ui
            .add_enabled(
                self.add_refusal.is_none(),
                egui::Checkbox::new(&mut on, ADD_VERTICES_LABEL),
            )
            .on_disabled_hover_text(self.add_refusal.as_deref().unwrap_or_default())
            .on_hover_text(
                "Add vertices at the end of the edge being edited with each press on the \
                 photograph: a click, or a drag that gives the vertex its direction. To move the \
                 photograph, drag with the middle button or with Shift held. Esc turns it off.",
            );
        toggle
            .clicked()
            .then_some(EdgeToolbarGesture::AddVertices(on))
    }
}

/// Which vertex the side controls show and set.
#[derive(Debug, Clone, PartialEq)]
enum SidesOf {
    /// None, since none is selected.
    None,
    /// The selected vertex, by its index.
    Selected(usize),
    /// The vertex about to be added, and its index.
    Next(usize),
}

/// What the side controls show and set, read for one frame.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EdgeSidesControls {
    /// The item's label on its node's bench, or `None` for a new edge that has
    /// no vertex yet.
    item: Option<String>,
    of: SidesOf,
    /// The flags shown, or `None` where there is no vertex to show them of.
    sides: Option<EdgeSides>,
    /// Why all three are greyed: a step on the item refused, or no vertex
    /// selected.
    refusal: Option<String>,
}

impl EdgeSidesControls {
    /// The controls for the edge item focused on `id`'s bench, or for a new
    /// edge being started there, or `None` where there is neither, which
    /// leaves them out of the toolbar.
    ///
    /// While vertices are added they are of the vertex about to be added
    /// rather than of the selected one.
    pub(crate) fn of(state: &AppState, id: ReconId) -> Option<Self> {
        let item = state.focused_edge_label(id).map(str::to_string);
        let edge = item
            .as_deref()
            .and_then(|label| state.bench_edge(id, label)?.as_edge());
        let (of, sides, step) = if let Some(adding) = state.adding_vertices_in(id) {
            let next = edge.map_or(0, |edge| edge.vertices.len());
            let step = match edge {
                Some(_) => ViewOnlyStep::AnnotationEdit,
                None => ViewOnlyStep::NewEdge,
            };
            let sides = state.next_vertex_sides(adding);
            (SidesOf::Next(next), Some(sides), step)
        } else {
            let edge = edge?;
            let selected = state
                .selected_item_vertex(id)
                .and_then(|index| Some((index, edge.vertices.get(index)?.sides)));
            match selected {
                Some((index, sides)) => (
                    SidesOf::Selected(index),
                    Some(sides),
                    ViewOnlyStep::AnnotationEdit,
                ),
                None => (SidesOf::None, None, ViewOnlyStep::AnnotationEdit),
            }
        };
        let unselected = (of == SidesOf::None).then(|| NO_VERTEX_SELECTED.to_string());
        Some(Self {
            item,
            of,
            sides,
            refusal: state.bench_edit_refusal(id, step).or(unselected),
        })
    }

    /// Draw the controls in the toolbar's row and return what a click on one
    /// asks for.
    pub(crate) fn show(&self, ui: &mut egui::Ui) -> Option<EdgeToolbarGesture> {
        let mut gesture = None;
        let edge = self.item.as_deref().unwrap_or("the new edge");
        let name = match self.of {
            SidesOf::None => String::new(),
            SidesOf::Selected(index) => format!("vertex {index}"),
            SidesOf::Next(index) => format!("the next vertex to be added, vertex {index}"),
        };
        if matches!(self.of, SidesOf::Next(_)) {
            ui.label(NEXT_VERTEX_LABEL);
        }
        let toggles = SideToggles {
            edge,
            name: &name,
            sides: self.sides,
            refusal: self.refusal.as_deref(),
        };
        for side in EdgeSide::BOTH {
            if let (_, Some(sides)) = toggles.show(ui, side) {
                gesture = match self.of {
                    SidesOf::None => None,
                    SidesOf::Next(_) => Some(EdgeToolbarGesture::NextVertexSides(sides)),
                    SidesOf::Selected(vertex) => {
                        self.step(EdgeStep::SetVertexSides { vertex, sides })
                    }
                };
            }
        }
        let refusal = (self.refusal.as_deref()).or(self.item.is_none().then_some(NO_VERTEX_YET));
        let button = ui
            .add_enabled(
                refusal.is_none(),
                egui::Button::new(SIDES_TO_ALL_VERTICES_LABEL),
            )
            .on_disabled_hover_text(refusal.unwrap_or_default())
            .on_hover_text(match self.of {
                SidesOf::Next(_) => format!("Give every vertex of {edge} the sides shown here."),
                _ => format!("Give every vertex of {edge} the sides {name} has."),
            });
        if button.clicked() {
            gesture = self
                .sides
                .and_then(|sides| self.step(EdgeStep::SetSides(sides)));
        }
        gesture
    }

    /// `step` on the item the controls are of.
    fn step(&self, step: EdgeStep) -> Option<EdgeToolbarGesture> {
        let item = self.item.clone()?;
        Some(EdgeToolbarGesture::Step { item, step })
    }
}
