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
    SELECTED_MARK_SCALE,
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
    /// The marked place of a new edge's first vertex, where *New Edge from Here*
    /// marked one, until it is added, and while the image that was marked still
    /// has its index.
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
    /// Its index in the edge.
    index: usize,
    image: ImageRef,
    pixel: [f64; 2],
    /// The radius its mark is drawn at.
    mark_radius: f32,
}

impl LastVertex {
    /// Whether `pos` is inside its mark as drawn at `at`.
    fn is_under(&self, at: &Placement, pos: Pos2) -> bool {
        self.image == at.image && pos.distance(at.to_panel(self.pixel)) <= self.mark_radius
    }
}

/// What the hint says of the next press where the last vertex is.
#[derive(Debug, Clone, Copy, PartialEq)]
enum LastIs {
    /// Nowhere: the edge has no vertex yet.
    None,
    /// In the image shown.
    Here,
    /// In another image.
    Elsewhere,
}

impl LastIs {
    /// What the next press does, and what the hint says after a click that
    /// added nothing. No text names an image or an edge, so the row that holds
    /// them all has one height for a panel width.
    fn hints(self) -> [&'static str; 2] {
        match self {
            Self::None => [
                "Drag to place the first vertex and its direction. Esc: stop.",
                "A click gives the first vertex no direction. Press and drag to place it. Esc: \
                 stop.",
            ],
            Self::Here => [
                "Click to add a vertex, or drag to set its direction. Esc: stop.",
                "A click on the last vertex adds nothing. Press and drag, or click elsewhere. \
                 Esc: stop.",
            ],
            Self::Elsewhere => [
                "Drag to add a vertex and its direction: the last vertex is in another image. \
                 Esc: stop.",
                "A click gives no direction here: the last vertex is in another image. Press and \
                 drag. Esc: stop.",
            ],
        }
    }
}

/// What every hint ends with: how to leave *Add vertices*.
const HOW_TO_STOP: &str = "Esc: stop.";

/// The hint with no photograph shown.
const NO_PHOTOGRAPH_HINT: &str = "Show a photograph to add a vertex in it. Esc: stop.";

impl NewVertexTool {
    /// The tool in the panel showing node `id`, or `None` while *Add vertices*
    /// is off.
    pub(crate) fn of(state: &AppState, id: ReconId) -> Option<Self> {
        let adding = state.adding_vertices_in(id)?;
        let images = &state.node(id)?.recon().image_set.images;
        let name_of = |image: usize| images.get(image).map(|image| image.name.clone());
        let (start, item, step) = match &adding.to {
            AddingTo::New { place, .. } => (
                place
                    .as_ref()
                    .filter(|place| name_of(place.image.index()).as_ref() == Some(&place.name))
                    .map(|place| (place.image, place.pixel)),
                None,
                ViewOnlyStep::NewEdge,
            ),
            AddingTo::Item(_) => {
                let label = state.focused_edge_label(id)?;
                let item = state.bench_edge(id, label)?.clone();
                (None, Some(item), ViewOnlyStep::AnnotationEdit)
            }
        };
        let last = item.as_ref().and_then(|item| {
            let vertices = &item.as_edge()?.vertices;
            let vertex = vertices.last()?;
            let selected = state.selected_item_vertex(id) == Some(vertices.len() - 1);
            let scale = if selected { SELECTED_MARK_SCALE } else { 1.0 };
            Some(LastVertex {
                index: vertices.len() - 1,
                image: ImageRef::new(id, vertex.image as usize),
                pixel: vertex.pixel,
                mark_radius: MARK_RADIUS * scale,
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
            on_last: self.is_on_last(at, target.pixel),
        })
    }

    /// Whether `pixel` is drawn inside the last vertex's mark, where a click
    /// adds nothing: two clicks at one place are one vertex to a hand, and the
    /// direction between them is noise.
    fn is_on_last(&self, at: &Placement, pixel: [f64; 2]) -> bool {
        self.last
            .as_ref()
            .is_some_and(|last| last.is_under(at, at.to_panel(pixel)))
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
            return format!("No vertex can be added now. {why} {HOW_TO_STOP}");
        }
        let Some(image) = image else {
            return NO_PHOTOGRAPH_HINT.to_string();
        };
        let last_is = match &self.last {
            None => LastIs::None,
            Some(last) if last.image == image => LastIs::Here,
            Some(_) => LastIs::Elsewhere,
        };
        last_is.hints()[usize::from(self.needed_drag == Some(image))].to_string()
    }

    /// Draw the hint in a row of its own above the photograph, where it covers
    /// neither the pointer nor what is drawn. The row is as high as the highest
    /// of the texts that say what a press does, from the edge's start on, so
    /// that the photograph does not move from one press to the next. The reason
    /// that no vertex can be added is shortened with `…` where it is longer, so
    /// that the hint still ends in how to stop, with the whole of it in the hover
    /// text.
    pub(crate) fn show_hint(&self, ui: &mut egui::Ui, image: Option<ImageRef>) {
        let width = ui.available_width();
        let font = egui::TextStyle::Body.resolve(ui.style());
        let color = ui.visuals().strong_text_color();
        let layout = |text: &str| {
            ui.painter()
                .layout(text.to_string(), font.clone(), color, width)
        };
        let tallest = [LastIs::None, LastIs::Here, LastIs::Elsewhere]
            .into_iter()
            .flat_map(LastIs::hints)
            .chain([NO_PHOTOGRAPH_HINT])
            .map(layout)
            .max_by(|a, b| a.size().y.total_cmp(&b.size().y))
            .expect("there are hints");
        let height = tallest.size().y;
        let whole = self.hint(image);
        let fits = |text: &str| layout(text).rows.len() <= tallest.rows.len();
        let shown = shorten_before_end(&whole, HOW_TO_STOP, fits);
        let text = layout(&shown);
        ui.allocate_ui(egui::vec2(width, height), |ui| {
            ui.set_min_size(egui::vec2(width, height));
            let hint = ui.label(text);
            if shown != whole {
                hint.on_hover_text(whole);
            }
        });
        ui.separator();
    }
}

/// `text`, which ends in `end`, where it `fits`, and otherwise as much of its start
/// as fits with `…` and `end` after it.
fn shorten_before_end(text: &str, end: &str, fits: impl Fn(&str) -> bool) -> String {
    let Some(start) = text.strip_suffix(end).filter(|_| !fits(text)) else {
        return text.to_string();
    };
    let cuts: Vec<usize> = start.char_indices().map(|(at, _)| at).collect();
    let cut_at = |at: usize| format!("{}… {end}", start[..at].trim_end());
    let fitting = cuts.partition_point(|&at| fits(&cut_at(at)));
    cut_at(fitting.checked_sub(1).map_or(0, |last| cuts[last]))
}

/// The direction `press` was dragged in from the vertex of `target`, or `None`
/// where it is a click: its pointer did not travel, or is back inside the
/// vertex's mark, where an arrow's tip points nowhere.
fn dragged_toward(target: &NewVertexTarget, press: &Press, at: &Placement) -> Option<Vec2> {
    let toward = press.to - target.grab - at.to_panel(target.pixel);
    (press.moved && toward.length() > MARK_RADIUS).then_some(toward)
}

impl ImageDetail {
    /// Whether a press that adds a vertex is held, whose Escape is *Add
    /// vertices*' own.
    pub(crate) fn holds_new_vertex_press(&self) -> bool {
        self.measurement_press
            .as_ref()
            .is_some_and(|press| matches!(press.target, Target::NewVertex(_)))
    }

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
    /// Nothing is drawn where a click would add nothing at a place that already
    /// has a vertex, over the last vertex's mark, until a drag gives a
    /// direction; nor where a press would add nothing: with the pointer off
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
        // Where it is drawn: its own mark, or the one it projects to.
        let from = tool.last.as_ref().and_then(|last| {
            if last.image == at.image {
                Some((at.to_panel(last.pixel), false))
            } else {
                let projected = self.edges.layer().projected_item_vertex(at, last.index)?;
                Some((projected, true))
            }
        });
        let drawing = |pixel: [f64; 2], tangent: Option<[f32; 2]>, opacity: f32| NewVertexDrawing {
            pos: at.to_panel(pixel),
            from: from.map(|(pos, _)| pos),
            from_projected: from.is_some_and(|(_, projected)| projected),
            tangent,
            sides: tool.sides,
            opacity,
        };
        if let Some((press, target)) = held.filter(|(press, _)| !press.cancelled) {
            let dragged = dragged_toward(&target, press, at).map(|d| [d.x, d.y]);
            let adds_nothing = dragged.is_none() && tool.is_on_last(at, target.pixel);
            let tangent = dragged.or_else(|| tool.offered(edited, at.image, target.pixel));
            if tool.refusal.is_none() && !adds_nothing {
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
            .filter(|target| start.is_none_or(|(_, pixel)| pixel != target.pixel))
            .filter(|target| !tool.is_on_last(at, target.pixel));
        if let Some(target) = hovered {
            let tangent = tool.offered(edited, at.image, target.pixel);
            draw_new_vertex(painter, &drawing(target.pixel, tangent, OTHER_OPACITY));
        }
    }
}
