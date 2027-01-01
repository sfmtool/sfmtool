// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The measurements Image Detail draws: a mark at each endpoint pixel in the
//! image shown and a line where both endpoints are in it, the focused item's
//! marks as handles, and the off-screen indicator for the selected one.
//!
//! What is drawn, the hit test and the press are
//! [`crate::measurement_marks`]'s, which the 3D view shares; what is here is
//! where a pixel lands in the panel, the handle drags, and what a click on the
//! indicator does. See `specs/gui/annotation-view.md` § "Drawing
//! measurements". The press is followed over the edges [`super::edges`] draws
//! as well, since a press is one or the other's.

use eframe::egui::{self, Pos2, Rect, Vec2};

use crate::measurement_marks::{
    self, DrawnId, Indicator, MeasurementGesture, Place, Press, Screen, ScreenMark,
    ScreenMeasurement, Target, VertexTarget,
};
use crate::scene::{ImageRef, ReconId};

use super::{ImageDetail, ImageDetailResponse, Look};

#[cfg(test)]
pub(super) mod tests;

/// Where the image shown sits in the panel this frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct Placement {
    pub(super) image: ImageRef,
    /// The image's size, in its own pixels.
    pub(super) image_size: Vec2,
    /// The image's rectangle in the panel.
    pub(super) image_rect: Rect,
    /// Panel points per image pixel.
    pub(super) scale: f32,
    /// The panel body.
    pub(super) panel_rect: Rect,
}

impl Placement {
    /// Where image pixel `pixel` lands in the panel.
    pub(super) fn to_panel(self, pixel: [f64; 2]) -> Pos2 {
        self.image_rect.min + Vec2::new(pixel[0] as f32, pixel[1] as f32) * self.scale
    }

    /// The image pixel under `pos`, held inside the image: a drag past an
    /// edge lands on the edge.
    pub(super) fn to_image(self, pos: Pos2) -> [f64; 2] {
        let local = (pos - self.image_rect.min) / self.scale;
        let inside = |v: f32, extent: f32| f64::from(v.clamp(0.0, (extent - 1e-3).max(0.0)));
        [
            inside(local.x, self.image_size.x),
            inside(local.y, self.image_size.y),
        ]
    }

    fn node(self) -> ReconId {
        self.image.recon
    }
}

/// A photograph Image Detail drew, and the frame it drew it in.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DrawnPhotograph {
    /// The frame, by [`egui::Context::cumulative_frame_nr`]: one number for
    /// every pass of a frame, and one that counts the frames in which the
    /// panel is not shown.
    pub(super) frame: u64,
    pub(super) image: ImageRef,
    /// The image's name, which no other image of the reconstruction has:
    /// deleting or sorting images can give `image` to another one.
    pub(super) name: Option<String>,
}

impl DrawnPhotograph {
    /// Whether `self` is the photograph of `last` drawn again in the same
    /// frame or the next, so with no frame between them that did not draw it.
    fn carries_on(&self, last: &Self) -> bool {
        self.frame.saturating_sub(last.frame) <= 1
            && self.image == last.image
            && self.name == last.name
    }
}

impl ImageDetail {
    /// The layer's measurements with an endpoint in the image shown, at
    /// their pixels in the panel, with the indicator where the selected one
    /// has an endpoint in the image and no part of it is in the panel.
    ///
    /// A mark is drawn whether or not its endpoint resolves, since the pixel
    /// is what the measurement stores; a refused endpoint's is in the
    /// warning colour. A pixel that is not finite draws no mark, and so no
    /// line, hover target or indicator.
    pub(super) fn measurement_screen(&self, painter: &egui::Painter, at: &Placement) -> Screen {
        let layer = self.measurements.layer();
        let mut screen = Screen::default();
        for (index, drawn) in layer.drawn.iter().enumerate() {
            if drawn.node != at.node() {
                continue;
            }
            let marks: Vec<ScreenMark> = drawn
                .endpoints
                .iter()
                .filter(|e| e.image as usize == at.image.index())
                .filter(|e| e.pixel.iter().all(|v| v.is_finite()))
                .map(|e| ScreenMark {
                    side: e.side,
                    pos: at.to_panel(e.pixel),
                    warning: e.place == Place::Refused,
                })
                .collect();
            if marks.is_empty() {
                continue;
            }
            let line = match marks.as_slice() {
                [a, b] => Some([a.pos, b.pos]),
                _ => None,
            };
            screen
                .measurements
                .push(ScreenMeasurement { index, marks, line });
        }
        screen.indicator = (|| {
            let selected = layer.selected().filter(|d| d.node == at.node())?;
            let shown = screen.of(layer, &selected.id)?;
            if shown.in_view(at.panel_rect) {
                return None;
            }
            let target = indicator_target(shown);
            let size = measurement_marks::label_size(painter, &selected.title);
            Indicator::new(
                at.panel_rect,
                target - at.panel_rect.center(),
                &selected.title,
                size,
            )
        })();
        screen
    }

    /// Follow a press over the measurements and the edges for this frame and
    /// say whether the pointer is theirs (G7).
    ///
    /// Marks are tried before lines and the measurements, which are drawn on
    /// top, before the edges: a measurement's mark, an edge's, the tip of an
    /// arrow of the focused edge item, the sign of a vertex in another image, a
    /// measurement's line, an edge's. So a
    /// tip never covers a mark, and a mark at the tip leaves it as the
    /// photograph is zoomed in, since an arrow has one length on screen.
    ///
    /// While *Add vertices* is on, an unmodified press on the photograph is a
    /// new vertex's, whatever is drawn under it
    /// (`NewVertexTool::target`).
    ///
    /// `taken` is a press something else already holds, the bench layer's
    /// handle or Create Track Here's chord. A click on a mark or a line is the
    /// gesture the dock applies; a released drag of the focused item's handle
    /// is the step that sets that endpoint to the pixel under the release, in
    /// the image shown, or moves that vertex there or turns its tangent toward
    /// the release; a click on the indicator centres the panel on the pixel it
    /// points to, at the current zoom.
    ///
    /// [`ImageDetail::carry_measurement_press`] runs first in every frame, and
    /// abandons a press that is not carried on from the frame before.
    pub(super) fn update_measurement_press(
        &mut self,
        ui: &egui::Ui,
        interact: &egui::Response,
        painter: &egui::Painter,
        at: &Placement,
        taken: bool,
        response: &mut ImageDetailResponse,
    ) -> bool {
        if taken && self.measurement_press.is_none() {
            self.measurement_hover = None;
            self.menu_target = None;
            return false;
        }
        let screen = self.measurement_screen(painter, at);
        let drawn_at = |pos| {
            let (layer, edges) = (self.measurements.layer(), self.edges.layer());
            screen
                .hit_mark(layer, pos)
                .or_else(|| edges.mark_target(at, pos))
                .or_else(|| edges.tip_target(at, pos))
                .or_else(|| edges.sign_target(at, pos))
                .or_else(|| screen.hit_line(layer, pos))
                .or_else(|| edges.line_target(at, pos))
        };
        let adding = self
            .new_vertex
            .as_ref()
            .filter(|_| measurement_marks::unmodified(ui.input(|i| i.modifiers)));
        let began = self.measurement_press.is_none();
        let mut followed =
            measurement_marks::follow(&mut self.measurement_press, ui, interact, |pos| {
                adding
                    .and_then(|tool| tool.target(at, pos))
                    .map(Target::NewVertex)
                    .or_else(|| drawn_at(pos))
            });
        self.menu_target = match &followed.hovered {
            Some(Target::NewVertex(_)) => interact.hover_pos().and_then(drawn_at),
            hovered => hovered.clone(),
        };
        let released = followed.released.as_mut().map(|(press, _)| press);
        self.settle_new_vertex_press(ui, began, released);
        if let Some((press, double)) = &followed.released {
            let presses = ui.input(|i| {
                let pressed = |event: &&egui::Event| {
                    matches!(
                        event,
                        egui::Event::PointerButton {
                            button: egui::PointerButton::Primary,
                            pressed: true,
                            ..
                        }
                    )
                };
                i.events.iter().filter(pressed).count()
            });
            self.release_measurement_press(press, *double, presses, &screen, at, response);
        }
        let held = self.measurement_press.is_some();
        self.measurement_hover = followed.hovered.clone();
        if let Some(target) = &followed.hovered {
            let handle = measurement_marks::is_handle(self.measurements.layer(), target)
                || self.edges.layer().is_handle(target);
            let cursor = match target {
                Target::NewVertex(_) => egui::CursorIcon::Crosshair,
                _ => measurement_marks::cursor(handle, held),
            };
            ui.ctx().set_cursor_icon(cursor);
        }
        followed.owns
    }

    /// Record that this frame draws `drawn`, and abandon the press the panel
    /// holds unless it drew the same photograph in the frame before, or in an
    /// earlier pass of this one (G13). A frame that draws no photograph, or in
    /// which the panel is not shown, records nothing, so any such frame
    /// abandons the press for good, however it came about; the button may have
    /// come up in it, unseen.
    pub(super) fn carry_measurement_press(&mut self, drawn: DrawnPhotograph) {
        let last = self.last_drawn.as_ref();
        let carried = last.is_some_and(|last| drawn.carries_on(last));
        if let Some(held) = self.measurement_press.as_mut() {
            held.cancelled |= !carried;
        }
        self.last_drawn = Some(drawn);
    }

    /// The vertex of the focused edge item whose mark the pointer is over, as
    /// the frame's press found it: what a right-click there opens the menu on.
    /// An arrow's tip is not a mark, and names none.
    pub(super) fn menu_vertex_under_pointer(&self) -> Option<VertexTarget> {
        match self.menu_target {
            Some(Target::Edge {
                edge: None,
                vertex: Some(vertex),
            }) if !vertex.tip => Some(vertex),
            _ => None,
        }
    }

    /// What a press that came up asks for, in a frame with `presses_in_frame`
    /// presses of the button in it.
    fn release_measurement_press(
        &mut self,
        press: &Press,
        double: bool,
        presses_in_frame: usize,
        screen: &Screen,
        at: &Placement,
        response: &mut ImageDetailResponse,
    ) {
        if press.cancelled {
            return;
        }
        if let Target::NewVertex(target) = &press.target {
            // The second click of a double-click is no second vertex. A slow
            // frame can hold both of its clicks, which are followed as one
            // press.
            if !double || presses_in_frame > 1 {
                response.place_vertex = self
                    .new_vertex
                    .as_ref()
                    .and_then(|tool| tool.placement(target, press, at));
            }
            return;
        }
        if press.moved {
            response.measurement_gesture = self.edges.layer().drag_step(press, at);
            // A Ctrl press is a Ctrl-click's, and a Ctrl drag moves no handle.
            if let Target::Mark(DrawnId::Item { node, label }, side) = &press.target {
                if measurement_marks::is_handle(self.measurements.layer(), &press.target)
                    && !press.click.toggles()
                {
                    response.measurement_gesture = Some(MeasurementGesture::SetEndpoint(
                        crate::bench::annotation::distance::EndpointSet {
                            node: *node,
                            item: label.clone(),
                            side: *side,
                            image: at.image.index() as u32,
                            pixel: at.to_image(press.to),
                        },
                    ));
                }
            }
            return;
        }
        match &press.target {
            Target::Indicator => {
                let Some(target) = self
                    .measurements
                    .layer()
                    .selected()
                    .and_then(|d| screen.of(self.measurements.layer(), &d.id))
                    .map(indicator_target)
                else {
                    return;
                };
                let pixel = at.to_image(target);
                let geometry = self.geometry(at.image, at.image_size, at.panel_rect.size());
                self.look(
                    &Look::Pixel {
                        pixel: [pixel[0] as f32, pixel[1] as f32],
                        zoom: None,
                    },
                    geometry,
                );
            }
            target => {
                response.measurement_gesture =
                    measurement_marks::click_gesture(target, double, press.click)
            }
        }
    }

    /// Whether the panel paints no text beside the pointer: while a press on a
    /// mark or an arrow's tip is held, where it would cover the photograph
    /// about the place a handle is dragged to, until the press is abandoned,
    /// while *Add vertices* is on, where it would cover the vertex about to be
    /// added, and while the panel's context menu is open, which it would stick
    /// out behind.
    pub(super) fn hides_hover_text(&self, interact: &egui::Response) -> bool {
        let held = self.measurement_press.as_ref();
        let on_a_mark = held.filter(|press| !press.cancelled).is_some_and(|press| {
            matches!(
                press.target,
                Target::Mark(..)
                    | Target::Edge {
                        vertex: Some(_),
                        ..
                    }
            )
        });
        on_a_mark || self.new_vertex.is_some() || crate::context_menu::is_open(interact)
    }

    /// Draw the edges and then the measurements over the photograph, a held
    /// handle at the pixel it would set, and the hovered one's text beside
    /// the pointer, unless [`ImageDetail::hides_hover_text`].
    /// `vertex_annotations` draws the stored edges' arrows and ticks; the
    /// focused edge item's are drawn whatever it says. While *Add vertices* is
    /// on, the vertex a press would add is drawn over the edges
    /// ([`ImageDetail::draw_new_vertex`]).
    pub(super) fn draw_measurements(
        &self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        interact: &egui::Response,
        edited: &sfmtool_core::EditedReconstruction,
        at: &Placement,
        vertex_annotations: bool,
    ) {
        self.edges.layer().draw(
            painter,
            at,
            vertex_annotations,
            self.measurement_press.as_ref(),
        );
        self.draw_new_vertex(ui, painter, interact, edited, at);
        let mut screen = self.measurement_screen(painter, at);
        if let Some(press) = self
            .measurement_press
            .as_ref()
            .filter(|p| p.moved && !p.cancelled && !p.click.toggles())
        {
            if let Target::Mark(id, side) = &press.target {
                if measurement_marks::is_handle(self.measurements.layer(), &press.target) {
                    let pos = at.to_panel(at.to_image(press.to));
                    screen.move_mark(self.measurements.layer(), id, *side, pos);
                }
            }
        }
        screen.draw(
            painter,
            self.measurements.layer(),
            ui.visuals().warn_fg_color,
        );
        // An abandoned press still holds `measurement_hover` at what it was
        // made on, which the pointer has left.
        let abandoned = self.measurement_press.as_ref().is_some_and(|p| p.cancelled);
        if abandoned || self.hides_hover_text(interact) {
            return;
        }
        let Some(pos) = interact.hover_pos() else {
            return;
        };
        let (sign_text, projected_text);
        let text = match &self.measurement_hover {
            Some(Target::Edge {
                edge,
                vertex: Some(vertex),
            }) if vertex.projected => {
                projected_text = self.edges.layer().projected_text(*edge, vertex);
                projected_text.as_deref()
            }
            Some(Target::Edge { edge, .. }) => self.edges.layer().hover_text(*edge),
            Some(Target::EdgeSign { neighbour, .. }) => {
                sign_text = self.edges.layer().sign_text(neighbour);
                sign_text.as_deref()
            }
            Some(target) => measurement_marks::hover_text(self.measurements.layer(), target),
            None => None,
        };
        if let Some(text) = text {
            measurement_marks::draw_hover_text(painter, pos, text, at.panel_rect);
        }
    }
}

/// Where the indicator points in the panel: the midpoint of the two marks
/// where both endpoints are in the image, or the one mark.
fn indicator_target(shown: &ScreenMeasurement) -> Pos2 {
    let sum = shown
        .marks
        .iter()
        .fold(Vec2::ZERO, |sum, mark| sum + mark.pos.to_vec2());
    (sum / shown.marks.len().max(1) as f32).to_pos2()
}
