// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The panel's side of *Add vertices*: where a press adds a vertex, the
//! direction a drag gives it, the vertex drawn before and during the press,
//! and the hint that says what the next press does.
//!
//! What is added to, and the step a press makes, are the state's
//! ([`crate::bench::annotation::adding`]); the press is followed with those of
//! the marks and lines ([`super::measurements`]). See
//! `specs/gui/annotation-view.md` § "Adding vertices".

use std::sync::Arc;

use eframe::egui::{self, Pos2, Vec2};
use sfmtool_core::bench::{EdgeSides, EditableAnnotation};
use sfmtool_core::EditedReconstruction;

use crate::bench::annotation::adding::{self, AddingTo, VertexPlacement};
use crate::bench::ViewOnlyStep;
use crate::measurement_marks::{
    unmodified, NewVertexTarget, Press, Target, MARK_RADIUS, MARK_REACH, OTHER_OPACITY,
};
use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

use super::edges::{draw_new_vertex, NewVertexDrawing};
use super::measurements::Placement;
use super::ImageDetail;

#[cfg(test)]
mod tests;

/// What a press in the panel adds a vertex to, read from the state for one
/// frame.
#[derive(Debug, Clone)]
pub(crate) struct NewVertexTool {
    /// The marked place of a new edge's first vertex, until it is added, and
    /// while the image that was marked still has its index.
    start: Option<(ImageRef, [f64; 2])>,
    /// The edge added to, or `None` for one with no vertex yet.
    item: Option<Arc<EditableAnnotation>>,
    /// The edge's last vertex.
    last: Option<LastVertex>,
    /// The side flags the vertex takes.
    sides: EdgeSides,
    /// The image in which the last press was a click that gave no direction
    /// where one was needed.
    needed_drag: Option<ImageRef>,
    /// Why no vertex can be added now, a background task holding the node.
    refusal: Option<String>,
}

/// The last vertex of the edge added to.
#[derive(Debug, Clone)]
struct LastVertex {
    image: ImageRef,
    /// The image's name.
    name: String,
    pixel: [f64; 2],
}

impl NewVertexTool {
    /// The tool in the panel showing node `id`, or `None` while *Add vertices*
    /// is off.
    pub(crate) fn of(state: &AppState, id: ReconId) -> Option<Self> {
        let adding = state.adding_vertices_in(id)?;
        let images = &state.node(id)?.recon().image_set.images;
        let name_of = |image: usize| images.get(image).map(|image| image.name.clone());
        let (start, item, step) = match &adding.to {
            AddingTo::New { image, name, pixel } => (
                (name_of(image.index()).as_ref() == Some(name)).then_some((*image, *pixel)),
                None,
                ViewOnlyStep::NewEdge,
            ),
            AddingTo::Item(_) => {
                let label = state.focused_edge_label(id)?;
                let item = state.bench_edge(id, label)?.clone();
                (None, Some(item), ViewOnlyStep::AnnotationEdit)
            }
        };
        let last = item
            .as_ref()
            .and_then(|item| item.as_edge()?.vertices.last())
            .and_then(|vertex| {
                Some(LastVertex {
                    image: ImageRef::new(id, vertex.image as usize),
                    name: name_of(vertex.image as usize)?,
                    pixel: vertex.pixel,
                })
            });
        Some(Self {
            start,
            item,
            last,
            sides: state.next_vertex_sides(adding),
            needed_drag: adding.needed_drag,
            refusal: state.bench_edit_refusal(id, step),
        })
    }

    /// Where an unmodified press at `pos` adds a vertex: at the pixel under it
    /// or, within reach of the mark of a new edge's start, at the marked
    /// pixel. `None` off the photograph, where a press is the view's.
    pub(super) fn target(&self, at: &Placement, pos: Pos2) -> Option<NewVertexTarget> {
        if !at.image_rect.contains(pos) {
            return None;
        }
        let marked = self
            .start
            .filter(|(image, _)| *image == at.image)
            .map(|(_, pixel)| (pixel, pos - at.to_panel(pixel)))
            .filter(|(_, off)| off.length() <= MARK_REACH);
        let (pixel, grab) = marked.unwrap_or_else(|| (at.to_image(pos), Vec2::ZERO));
        Some(NewVertexTarget { pixel, grab })
    }

    /// The vertex a release of `press` on `target` asks for, or `None` where
    /// none can be added now.
    pub(super) fn placement(
        &self,
        target: &NewVertexTarget,
        press: &Press,
        at: &Placement,
    ) -> Option<VertexPlacement> {
        self.refusal.is_none().then(|| VertexPlacement {
            image: at.image,
            pixel: target.pixel,
            tangent: dragged_toward(target, press, at).map(|d| [f64::from(d.x), f64::from(d.y)]),
        })
    }

    /// The tangent a vertex at `pixel` of `image` takes from a click.
    fn offered(
        &self,
        edited: &EditedReconstruction,
        image: ImageRef,
        pixel: [f64; 2],
    ) -> Option<[f32; 2]> {
        adding::offered_tangent(edited, self.item.as_ref()?, image.index() as u32, pixel)
    }

    /// What the next press does in `image`, the one selected.
    fn hint(&self, image: Option<ImageRef>) -> String {
        if let Some(why) = &self.refusal {
            return format!("No vertex can be added now. {why}");
        }
        let Some(image) = image else {
            return "Show a photograph to add a vertex in it. Esc: stop.".to_string();
        };
        self.hints_in(image)[usize::from(self.needed_drag == Some(image))].clone()
    }

    /// What the next press does in `image`, and what the hint says after a
    /// click there that gave no direction.
    fn hints_in(&self, image: ImageRef) -> [String; 2] {
        let Some(last) = &self.last else {
            return [
                "Drag to place the first vertex and its direction. Esc: stop.".to_string(),
                "A click gives the first vertex no direction. Press and drag to place it. Esc: \
                 stop."
                    .to_string(),
            ];
        };
        if last.image == image {
            return [
                "Click to add a vertex, or drag to set its direction. Esc: stop.".to_string(),
                "A click where the last vertex is gives no direction. Press and drag, or click \
                 elsewhere. Esc: stop."
                    .to_string(),
            ];
        }
        [
            format!(
                "Drag to add a vertex and its direction. The last vertex is in {}. Esc: stop.",
                last.name
            ),
            format!(
                "A click gives no direction here, since the last vertex is in {}. Press and drag. \
                 Esc: stop.",
                last.name
            ),
        ]
    }

    /// Draw the hint in a row of its own above the photograph, where it covers
    /// neither the pointer nor what is drawn. The row is as high as the
    /// highest text it can hold for this edge and image, so that the
    /// photograph does not move from one press to the next.
    pub(crate) fn show_hint(&self, ui: &mut egui::Ui, image: Option<ImageRef>) {
        let width = ui.available_width();
        let font = egui::TextStyle::Body.resolve(ui.style());
        let color = ui.visuals().strong_text_color();
        let layout = |text: String| ui.painter().layout(text, font.clone(), color, width);
        let text = layout(self.hint(image));
        let first = Self {
            last: None,
            ..self.clone()
        };
        let height = image
            .into_iter()
            .flat_map(|image| [self.hints_in(image), first.hints_in(image)])
            .flatten()
            .map(|hint| layout(hint).size().y)
            .fold(text.size().y, f32::max);
        ui.allocate_ui(egui::vec2(width, height), |ui| {
            ui.set_min_size(egui::vec2(width, height));
            ui.label(text);
        });
        ui.separator();
    }
}

/// The direction `press` was dragged in from the vertex of `target`, or `None`
/// where it is a click: its pointer did not travel, or is back inside the
/// vertex's mark, where an arrow's tip points nowhere.
fn dragged_toward(target: &NewVertexTarget, press: &Press, at: &Placement) -> Option<Vec2> {
    let toward = press.to - target.grab - at.to_panel(target.pixel);
    (press.moved && toward.length() > MARK_RADIUS).then_some(toward)
}

impl ImageDetail {
    /// Give up a press that adds a vertex where it must add none: one that
    /// `began` in this frame by closing an open menu, which is all that press
    /// does, and one held while *Add vertices* went off. `released` is the
    /// press that came up in this frame, which may be one that began in it.
    pub(super) fn settle_new_vertex_press(
        &mut self,
        ui: &egui::Ui,
        began: bool,
        released: Option<&mut Press>,
    ) {
        let off = self.new_vertex.is_none();
        let closes_a_menu = began && egui::Popup::is_any_open(ui.ctx());
        if let Some(press) = released.or(self.measurement_press.as_mut()) {
            if matches!(press.target, Target::NewVertex(_)) {
                press.cancelled |= off || closes_a_menu;
            }
        }
    }

    /// Draw the vertex a press adds while *Add vertices* is on: under the
    /// pointer before the press, dimmed, with the tangent a click gives it
    /// where it has one; and as a release would add it while the press is
    /// held. The marked start of a new edge is drawn until then.
    ///
    /// Nothing is drawn where a press would add nothing: with the pointer off
    /// the photograph or a modifier held, under an open menu, while the image
    /// shown is the one before the selected one (G13), and while a step is
    /// refused.
    pub(super) fn draw_new_vertex(
        &self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        interact: &egui::Response,
        edited: &EditedReconstruction,
        at: &Placement,
    ) {
        let Some(tool) = &self.new_vertex else {
            return;
        };
        let held = self
            .measurement_press
            .as_ref()
            .and_then(|press| match &press.target {
                Target::NewVertex(target) => Some((press, *target)),
                _ => None,
            });
        let from = tool
            .last
            .as_ref()
            .filter(|last| last.image == at.image)
            .map(|last| at.to_panel(last.pixel));
        let drawing = |pixel: [f64; 2], tangent: Option<[f32; 2]>, opacity: f32| NewVertexDrawing {
            pos: at.to_panel(pixel),
            from,
            tangent,
            sides: tool.sides,
            opacity,
        };
        if let Some((press, target)) = held.filter(|(press, _)| !press.cancelled) {
            let tangent = dragged_toward(&target, press, at)
                .map(|d| [d.x, d.y])
                .or_else(|| tool.offered(edited, at.image, target.pixel));
            if tool.refusal.is_none() {
                draw_new_vertex(painter, &drawing(target.pixel, tangent, 1.0));
            }
            return;
        }
        let start = tool.start.filter(|(image, _)| *image == at.image);
        if let Some((_, pixel)) = start {
            draw_new_vertex(painter, &drawing(pixel, None, 1.0));
        }
        let takes_a_press = held.is_none()
            && tool.refusal.is_none()
            && interact.sense.senses_click()
            && interact.contains_pointer()
            && unmodified(ui.input(|i| i.modifiers))
            && !egui::Popup::is_any_open(ui.ctx());
        let hovered = interact
            .hover_pos()
            .filter(|_| takes_a_press)
            .and_then(|pos| tool.target(at, pos))
            .filter(|target| start.is_none_or(|(_, pixel)| pixel != target.pixel));
        if let Some(target) = hovered {
            let tangent = tool.offered(edited, at.image, target.pixel);
            draw_new_vertex(painter, &drawing(target.pixel, tangent, OTHER_OPACITY));
        }
    }
}
