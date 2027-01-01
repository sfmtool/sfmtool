// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Adding vertices to an edge in Image Detail: which edge the next press
//! there adds a vertex to, the side flags it gives it, and the step it makes
//! ([`AppState::place_vertex`]).
//!
//! Whether it is on is session state beside the focused item, and no part of a
//! version: turning it on or off pushes none, and an undo leaves it as it is
//! unless it takes the item off the bench. What the panel draws and takes
//! presses with while it is on is `image_detail::new_vertex`. See
//! `specs/gui/annotation-view.md` § "Adding vertices".

use sfmtool_core::bench::{
    self, EdgeSides, EdgeStepRefusal, EdgeTangentOffer, EdgeTangentSource, EditableAnnotation,
};
use sfmtool_core::EditedReconstruction;

use super::EdgeStep;
use crate::action_log::Kind;
use crate::bench::{FocusedItem, ViewOnlyStep};
use crate::dock::Tab;
use crate::image_detail::ImageDetail;
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

#[cfg(test)]
mod tests;

/// The toggle in Annotation View, and what its Action Log rows call it.
pub(crate) const ADD_VERTICES_LABEL: &str = "Add vertices";

/// The entry of Image Detail's menu that starts an edge.
pub(crate) const NEW_EDGE_HERE_LABEL: &str = "New Edge from Here";

/// The place *New Edge from Here* marks for the first vertex.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NewEdgePlace {
    /// The image the menu was opened in.
    pub(crate) image: ImageRef,
    /// The image's name, since deleting or sorting images can give the index to
    /// another one.
    pub(crate) name: String,
    /// The pixel the menu was opened at.
    pub(crate) pixel: [f64; 2],
}

/// What the next press in Image Detail adds a vertex to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AddingTo {
    /// A new edge, which has no vertex yet and so is on no bench.
    New {
        /// The reconstruction whose bench it goes on.
        node: ReconId,
        /// Where its first vertex is offered, or `None` for an edge started with
        /// the toggle, whose first vertex is wherever the person drags.
        place: Option<NewEdgePlace>,
    },
    /// The focused edge item, at its end.
    Item(FocusedItem),
}

/// That Image Detail adds vertices, and what to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AddingVertices {
    /// What the next vertex is added to.
    pub(crate) to: AddingTo,
    /// The side flags chosen for the next vertex, or `None` for those of the
    /// vertex before it, and both for an edge's first.
    sides: Option<EdgeSides>,
    /// The image in which the last press was a click that placed nothing, for
    /// want of a direction, or `None` where it placed a vertex.
    pub(crate) needed_drag: Option<ImageRef>,
}

impl AddingVertices {
    fn to(to: AddingTo) -> Self {
        Self {
            to,
            sides: None,
            needed_drag: None,
        }
    }
}

/// A press in Image Detail that asks for a vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VertexPlacement {
    /// The image pressed on.
    pub(crate) image: ImageRef,
    /// The vertex's pixel.
    pub(crate) pixel: [f64; 2],
    /// The direction the press was dragged in, or `None` for a click.
    pub(crate) tangent: Option<[f64; 2]>,
    /// Whether the press is inside the last vertex's mark as it is drawn,
    /// where a click adds nothing.
    pub(crate) on_last: bool,
}

/// `item` with one more vertex at index `at`, and the tangent core's
/// `offer_edge_vertex_tangent` offers for it there, with which neighbours it
/// was worked out from. Where core offers none, the offer that says why.
pub(super) fn add_with_offer(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    at: usize,
    image: u32,
    pixel: [f64; 2],
    sides: Option<EdgeSides>,
) -> Result<Result<(EditableAnnotation, EdgeTangentSource), EdgeTangentOffer>, EdgeStepRefusal> {
    // The offer is worked out for a vertex of an item, so the vertex is placed
    // first, with a tangent that is replaced before anything holds the item.
    let placed = bench::add_edge_vertex(edited, item, at, image, pixel, [1.0, 0.0], sides)?;
    let offer = bench::offer_edge_vertex_tangent(&placed, at)?;
    let EdgeTangentOffer::Tangent { tangent, from } = offer else {
        return Ok(Err(offer));
    };
    let next = bench::set_edge_vertex_tangent(&placed, at, tangent.map(f64::from))?;
    Ok(Ok((next, from)))
}

/// The tangent a vertex added at the end of `item`, at `pixel` of image
/// `image`, takes where none is given, or `None` where it has to be given.
pub(crate) fn offered_tangent(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    image: u32,
    pixel: [f64; 2],
) -> Option<[f32; 2]> {
    let at = item.vertex_count();
    let (next, _) = add_with_offer(edited, item, at, image, pixel, None)
        .ok()?
        .ok()?;
    Some(next.as_edge()?.vertices.get(at)?.tangent)
}

impl AppState {
    /// *New Edge from Here* in Image Detail's menu: start an edge at `pixel`
    /// of `image` and turn *Add vertices* on for it.
    ///
    /// Nothing is put on the bench until the first vertex has a direction
    /// ([`Self::place_vertex`]), so an edge given up before that leaves no
    /// item and nothing to undo. A focused item is unfocused, since the edge
    /// to come is another one. Refused, as one failed `Bench` row, while a
    /// background task holds the node and on a view-only bench.
    ///
    /// Annotation View, which holds the toggle and the side flags of the next
    /// vertex, is raised without covering Image Detail, as *New Measurement from
    /// Here* raises it.
    pub(crate) fn new_edge_here(&mut self, image: ImageRef, pixel: [f64; 2]) {
        let id = image.recon;
        if let Some(why) = self.bench_edit_refusal(id, ViewOnlyStep::NewEdge) {
            self.action_log.fail(Kind::Bench, why);
            return;
        }
        let name = self
            .node(id)
            .and_then(|node| node.recon().image_set.images.get(image.index()))
            .map(|image| image.name.clone());
        let Some(name) = name else {
            return;
        };
        if self.focused_item().is_some() {
            self.unfocus_bench_item();
        }
        self.set_adding(Some(AddingVertices::to(AddingTo::New {
            node: id,
            place: Some(NewEdgePlace { image, name, pixel }),
        })));
        self.show_panel_beside(Tab::AnnotationView, Tab::ImageDetail);
    }

    /// *Add vertices* in Annotation View clicked for node `id`: turn it on or
    /// off, and, where it went on, bring Image Detail, where the presses go, to
    /// the front.
    pub(crate) fn toggle_adding_vertices(&mut self, id: ReconId, on: bool) {
        self.set_adding_vertices(id, on);
        if self.adding_vertices.is_some() {
            self.show_panel_beside(Tab::ImageDetail, Tab::AnnotationView);
        }
    }

    /// Why no vertex can be added on `id`'s bench now, to the edge item focused
    /// there or, where none is, as the first of a new edge; or `None` where one
    /// can.
    pub(crate) fn add_vertices_refusal(&self, id: ReconId) -> Option<String> {
        let step = match self.focused_edge_label(id) {
            Some(_) => ViewOnlyStep::AnnotationEdit,
            None => ViewOnlyStep::NewEdge,
        };
        self.bench_edit_refusal(id, step)
    }

    /// Turn *Add vertices* on for the edge item focused on `id`'s bench, or, with
    /// no item focused, for a new edge there; or off. Turning it on where
    /// [`Self::add_vertices_refusal`] refuses it, or with an item of another kind
    /// focused, does nothing: the toggle that asks is greyed or not drawn there.
    pub(crate) fn set_adding_vertices(&mut self, id: ReconId, on: bool) {
        if !on {
            self.set_adding(None);
            return;
        }
        if self.add_vertices_refusal(id).is_some() {
            return;
        }
        let to = match self.focused_item().copied() {
            Some(item) if self.focused_edge_label(id).is_some() => AddingTo::Item(item),
            Some(_) => return,
            None => AddingTo::New {
                node: id,
                place: None,
            },
        };
        self.set_adding(Some(AddingVertices::to(to)));
    }

    /// Whether *Add vertices* is on for a new edge of node `id`, one with no
    /// vertex yet.
    pub(crate) fn starts_new_edge(&self, id: ReconId) -> bool {
        self.adding_vertices_in(id)
            .is_some_and(|adding| matches!(adding.to, AddingTo::New { .. }))
    }

    /// Hold `next`, writing one `Display` row where it turns adding on or off.
    fn set_adding(&mut self, next: Option<AddingVertices>) {
        let (was, now) = (self.adding_vertices.is_some(), next.is_some());
        self.adding_vertices = next;
        if was != now {
            let on = if now { "on" } else { "off" };
            self.action_log.record_run(
                Kind::Display,
                ADD_VERTICES_LABEL,
                format!("{ADD_VERTICES_LABEL} {on}"),
            );
        }
    }

    /// What the panel showing node `id` adds vertices to, or `None` while it
    /// adds none.
    pub(crate) fn adding_vertices_in(&self, id: ReconId) -> Option<&AddingVertices> {
        self.adding_vertices
            .as_ref()
            .filter(|adding| match &adding.to {
                AddingTo::New { node, .. } => *node == id,
                AddingTo::Item(item) => item.node == id,
            })
    }

    /// The side flags the next vertex takes: those chosen for it, those of the
    /// edge's last vertex, or both for a first vertex.
    pub(crate) fn next_vertex_sides(&self, adding: &AddingVertices) -> EdgeSides {
        adding
            .sides
            .or_else(|| {
                let AddingTo::Item(item) = &adding.to else {
                    return None;
                };
                let label = self.focused_edge_label(item.node)?;
                let edge = self.bench_edge(item.node, label)?.as_edge()?;
                Some(edge.vertices.last()?.sides)
            })
            .unwrap_or(EdgeSides::BOTH)
    }

    /// Choose the side flags the next vertex takes. A pair with neither set,
    /// which no vertex holds, is left alone.
    pub(crate) fn set_next_vertex_sides(&mut self, sides: EdgeSides) {
        if let Some(adding) = self.adding_vertices.as_mut().filter(|_| sides.any()) {
            adding.sides = Some(sides);
        }
    }

    /// Add the vertex a press in Image Detail asks for: the first of a new
    /// edge, which puts it on the bench ([`Self::start_edge`]), or one more at
    /// the end of the focused edge ([`Self::step_bench_edge`]). Either is one
    /// version.
    ///
    /// A click takes the tangent core offers for the vertex, and where core
    /// offers none, or the click is on the last vertex, it adds nothing and
    /// marks that a drag is needed, which the panel's hint then says; no row is
    /// written. The vertex after it copies its side flags. A step that is
    /// refused is one failed `Bench` row, and adding stays on.
    pub(crate) fn place_vertex(&mut self, placement: VertexPlacement) {
        let VertexPlacement {
            image,
            pixel,
            tangent,
            on_last,
        } = placement;
        let id = image.recon;
        // Taken for the call, since the start focuses the item it puts on the
        // bench, and a change of focused item turns adding off.
        let Some(mut adding) = self.adding_vertices_in(id).cloned() else {
            return;
        };
        let sides = self.next_vertex_sides(&adding);
        let held = self.adding_vertices.take();
        let placed = match (&adding.to, tangent) {
            (AddingTo::New { .. }, None) => Ok(false),
            (AddingTo::Item(_), None) if on_last => Ok(false),
            (AddingTo::New { .. }, Some(tangent)) => {
                self.start_edge(image, pixel, tangent, sides).map(|_| {
                    if let Some(item) = self.focused_item().copied() {
                        adding.to = AddingTo::Item(item);
                    }
                    true
                })
            }
            (AddingTo::Item(_), tangent) => self.add_at_end(image, pixel, tangent, adding.sides),
        };
        self.adding_vertices = match placed {
            Ok(true) => Some(AddingVertices::to(adding.to)),
            Ok(false) => {
                adding.needed_drag = Some(image);
                Some(adding)
            }
            Err(why) => {
                self.action_log.fail(Kind::Bench, why);
                held
            }
        };
    }

    /// Add a vertex at the end of the edge item focused on `image`'s node, and
    /// say whether one was added: none is for a click core offers no tangent
    /// for.
    fn add_at_end(
        &mut self,
        image: ImageRef,
        pixel: [f64; 2],
        tangent: Option<[f64; 2]>,
        sides: Option<EdgeSides>,
    ) -> Result<bool, String> {
        let id = image.recon;
        let Some(label) = self.focused_edge_label(id).map(str::to_string) else {
            return Ok(true);
        };
        let index = image.index() as u32;
        if tangent.is_none()
            && self
                .bench_edit_refusal(id, ViewOnlyStep::AnnotationEdit)
                .is_none()
        {
            let offered = self
                .node(id)
                .zip(self.bench_edge(id, &label))
                .and_then(|(node, item)| offered_tangent(node.edited(), item, index, pixel));
            if offered.is_none() {
                return Ok(false);
            }
        }
        let step = EdgeStep::AddVertex {
            vertex: None,
            image: index,
            pixel,
            tangent,
            sides,
        };
        self.step_bench_edge(id, &label, &step).map(|_| true)
    }

    /// Turn *Add vertices* off where what it adds to is no longer there: the
    /// item is not the focused one, as after another item was focused or this
    /// one left the bench, or the new edge's reconstruction is not the
    /// selected one; and where Image Detail is closed.
    ///
    /// Called with each change of the focused item and at the start of each
    /// frame. Another image of the same reconstruction leaves it on, since an
    /// edge is continued in another photograph by showing it.
    pub(crate) fn settle_adding_vertices(&mut self) {
        let Some(adding) = &self.adding_vertices else {
            return;
        };
        let there = match &adding.to {
            AddingTo::New { node, .. } => {
                self.selected_recon == Some(*node) && self.focused_item().is_none()
            }
            AddingTo::Item(item) => self.focused_item() == Some(item),
        };
        if !there || !self.is_panel_open(Tab::ImageDetail) {
            self.set_adding(None);
        }
    }

    /// Let Escape turn *Add vertices* off, and take the key, so that it does
    /// nothing else in that press. Called at the start of a frame, before
    /// anything else reads the key.
    ///
    /// The key is left alone where it is something else's: a widget that has
    /// the keyboard, an open menu, a dialog over the panels, or, with
    /// Image Detail behind another tab, whatever is in front. `keyboard_taken`
    /// says whether a widget had the keyboard before the frame began: egui
    /// takes the focus off it at the start of a frame with Escape in it.
    ///
    /// It is also left to a press that is held, in any panel, but for one that
    /// adds a vertex: the eraser brush's stroke, a drag of a bench handle and
    /// every other drag that Escape cancels read it while the button is down.
    /// A stroke reads it until its last answers are in, after the release.
    pub(crate) fn escape_adding_vertices(
        &mut self,
        ctx: &eframe::egui::Context,
        keyboard_taken: bool,
        image_detail: &ImageDetail,
        viewer_3d: &Viewer3D,
    ) {
        use eframe::egui::{Key, Modifiers, Popup};
        let button = ctx.input(|i| i.pointer.any_down() || i.pointer.any_released());
        let press_elsewhere =
            (button && !image_detail.holds_new_vertex_press()) || viewer_3d.brush_stroke.is_some();
        if self.adding_vertices.is_none()
            || !self.panel_is_in_front(Tab::ImageDetail)
            || keyboard_taken
            || press_elsewhere
            || Popup::is_any_open(ctx)
            || self.dialog_is_open()
        {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            self.set_adding(None);
        }
    }

    /// Whether one of the dialogs drawn over the panels is open, each of which
    /// closes at Escape.
    fn dialog_is_open(&self) -> bool {
        self.show_demo_dialog
            || self.goto_point.is_open()
            || self.close_prompt.is_open()
            || self.bundle_adjust_prompt.is_open()
            || self.normal_settings_prompt.target().is_some()
            || self
                .op_settings_prompts
                .values()
                .any(|prompt| prompt.target().is_some())
            || self.measurement_scale_prompt.pending().is_some()
            || self.add_images_prompt.pending.is_some()
            || self.save_minimal_prompt.is_open()
    }
}
