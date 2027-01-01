// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The block of one vertex of an edge in Annotation View: where each part of it
//! goes, worked out before anything is drawn, and its drawing. The fields, the
//! crop and the patch are the ones an endpoint's block has.

use std::sync::Arc;

use egui::{Align, Id, Layout, Pos2, Rect, Sense, UiBuilder, Vec2};
use sfmtool_core::bench::EdgeSides;
use sfmtool_core::reconstruction::measurement_endpoint::EdgeSide;

use super::super::vertex_fields::{
    is_standard_width, pixel_text, BlockVertex, PixelAxis, PixelTyped, PlaceFields,
};
use super::super::{
    show_crop, show_patch, switch_button, switch_entry, vertex_switch_refusal, AnnotationView,
    AnnotationViewResponse, EdgeAlong, OfferTo, PictureKey, Switch, SwitchItem, CROP_SIDE,
    PATCH_SIDE, SWITCH_LABEL,
};
use super::sides::{surface_on_label, SideToggles, SIDES_TO_ALL_VERTICES_LABEL};
use super::{EdgeEdit, RowsOf, VertexReading, VertexShown, VERTEX_LINES};
use crate::annotations::edge::reading::reading_line_count;
use crate::bench::annotation::EdgeStep;
use crate::click::Click;
use crate::scene::{ImageRef, SceneNode};
use crate::state::AppState;
use crate::widget_name::set_widget_name;

/// The space between a block's edges and what is in it, in points.
const MARGIN: f32 = 6.0;

/// One vertex's block, as a frame draws it.
pub(super) struct VertexBlock<'a> {
    pub(super) node: &'a SceneNode,
    pub(super) index: usize,
    /// How many vertices the edge has.
    pub(super) vertices: usize,
    pub(super) vertex: &'a VertexShown,
    pub(super) reading: &'a VertexReading,
    pub(super) selected: bool,
    pub(super) rows: &'a RowsOf<'a>,
    pub(super) state: &'a AppState,
}

/// The sizes the blocks of one frame are laid out with. A block's height is a
/// function of these, of its vertex and of how many lines its reading has, and is
/// known without drawing the block.
pub(super) struct BlockLayout {
    /// The width inside the margins.
    inner: f32,
    /// The height of a line of text.
    line: f32,
    /// The height of a line of controls.
    control: f32,
    /// The space between two parts of a block, and between two blocks.
    pub(super) gap: f32,
    /// The space between two controls on one line.
    beside: f32,
    /// The side of the crop, which leaves the patch room beside it.
    crop: f32,
    /// The size of a pixel field with its letter, `x`'s and `y`'s, holding text
    /// of the ordinary width.
    pixel: [Vec2; 2],
    /// The width of each side toggle.
    toggles: [f32; 2],
    /// The widths of *Sides to All Vertices* and of *Switch image…*.
    sides_to_all: f32,
    switch: f32,
    /// Whether the vertex's fields and side toggles are drawn, rather than their
    /// values as text.
    editing: bool,
}

/// Where the controls of one block go, below its first line.
struct Controls {
    pixel: [Rect; 2],
    toggles: [Rect; 2],
    /// *Sides to All Vertices*, which the selected vertex's block alone draws. Every
    /// block has the room for it, so that none changes its height, and moves those
    /// below it, when a click selects a vertex.
    sides_to_all: Rect,
    /// *Switch image…*.
    switch: Rect,
}

/// Where the parts of one block go.
struct Places {
    /// The vertex's index and its image: a line of text, or of controls.
    name: Rect,
    /// The controls of a block that has them.
    controls: Option<Controls>,
    /// The top of the lines of text above the pictures but the first.
    texts: f32,
    crop: Rect,
    patch: Rect,
    /// The top of the reading's lines.
    reading: f32,
    bottom: f32,
}

impl BlockLayout {
    /// The layout of blocks `width` points wide.
    pub(super) fn new(ui: &egui::Ui, width: f32, editing: bool) -> Self {
        let inner = (width - 2.0 * MARGIN).max(0.0);
        let spacing = ui.spacing();
        let gap = spacing.item_spacing.y;
        let beside = spacing.item_spacing.x;
        let pixel = PixelAxis::BOTH.map(|axis| PlaceFields::pixel_size(ui, axis, ""));
        let font = egui::TextStyle::Button.resolve(ui.style());
        let text_width = |text: &str| {
            ui.fonts_mut(|fonts| {
                fonts
                    .layout_no_wrap(text.to_string(), font.clone(), egui::Color32::WHITE)
                    .size()
                    .x
            })
        };
        let toggles = EdgeSide::BOTH.map(|side| {
            let text = text_width(surface_on_label(side));
            spacing.icon_width + spacing.icon_spacing + text + 1.0
        });
        let button_width = |label: &str| text_width(label) + 2.0 * spacing.button_padding.x + 1.0;
        Self {
            inner,
            line: ui.text_style_height(&egui::TextStyle::Body),
            control: spacing.interact_size.y.max(pixel[0].y),
            gap,
            beside,
            crop: (inner - PATCH_SIDE - beside).clamp(PATCH_SIDE, CROP_SIDE),
            pixel,
            toggles,
            sides_to_all: button_width(SIDES_TO_ALL_VERTICES_LABEL),
            switch: button_width(SWITCH_LABEL),
            editing,
        }
    }

    /// How high the block of `vertex` is, which reads `reading`.
    pub(super) fn height(
        &self,
        ui: &egui::Ui,
        vertex: &VertexShown,
        reading: &VertexReading,
    ) -> f32 {
        self.places(ui, Pos2::ZERO, vertex, reading).bottom
    }

    /// Where the parts of the block of `vertex` go, its top left corner at `at`.
    fn places(
        &self,
        ui: &egui::Ui,
        at: Pos2,
        vertex: &VertexShown,
        reading: &VertexReading,
    ) -> Places {
        let left = at.x + MARGIN;
        let mut top = at.y + MARGIN;
        let mut row = |height: f32, gap: f32| {
            let rect = Rect::from_min_size(Pos2::new(left, top), Vec2::new(self.inner, height));
            top += height + gap;
            rect
        };
        // Two controls of these widths, on one line where it holds both.
        let two = |row: &mut dyn FnMut(f32, f32) -> Rect, widths: [f32; 2]| {
            let first = row(self.control, self.gap);
            let one_line = widths[0] + self.beside + widths[1] <= self.inner;
            let second = if one_line {
                first.translate(Vec2::new(widths[0] + self.beside, 0.0))
            } else {
                row(self.control, self.gap)
            };
            let sized = |rect: Rect, width: f32| {
                Rect::from_min_size(rect.min, Vec2::new(width, self.control))
            };
            [sized(first, widths[0]), sized(second, widths[1])]
        };
        let (name, controls, texts);
        if self.editing {
            name = row(self.control, self.gap);
            let widths = PixelAxis::BOTH.map(|axis| {
                let coordinate = vertex.pixel[axis.index()];
                if is_standard_width(coordinate) {
                    self.pixel[axis.index()].x
                } else {
                    PlaceFields::pixel_size(ui, axis, &pixel_text(coordinate)).x
                }
            });
            let pixel = two(&mut row, widths);
            let toggles = two(&mut row, self.toggles);
            let beside = toggles[1].right() + self.beside;
            let (sides_to_all, switch);
            if beside + self.sides_to_all <= left + self.inner {
                let size = Vec2::new(self.sides_to_all, self.control);
                sides_to_all = Rect::from_min_size(Pos2::new(beside, toggles[1].top()), size);
                switch = row(self.control, self.gap);
            } else {
                [switch, sides_to_all] = two(&mut row, [self.switch, self.sides_to_all]);
            }
            controls = Some(Controls {
                pixel,
                toggles,
                sides_to_all,
                switch,
            });
            texts = row(self.line, self.gap).top();
        } else {
            name = row(self.line, 0.0);
            controls = None;
            texts = row(self.line * (VERTEX_LINES - 1) as f32, self.gap).top();
        }
        let pictures = row(self.crop, self.gap);
        let square = |x: f32, side: f32| {
            Rect::from_min_size(Pos2::new(x, pictures.top()), Vec2::splat(side))
        };
        let lines = reading_line_count(reading, vertex.left && vertex.right);
        let reading = row(self.line * lines as f32, 0.0).top();
        Places {
            name,
            controls,
            texts,
            crop: square(pictures.left(), self.crop),
            patch: square(pictures.left() + self.crop + self.beside, PATCH_SIDE),
            reading,
            bottom: top + MARGIN,
        }
    }
}

impl AnnotationView {
    /// Draw one vertex's block in `rect` and report its gestures.
    ///
    /// The block is one place to click: a click selects the vertex and its image
    /// and reveals its pixel, a double-click also looks through it (G1, G2, G5),
    /// and the pointer over it is a hover of the image. A block whose image the
    /// reconstruction does not have takes neither. The selected vertex's is
    /// drawn with the selection's fill and outline, as a selected endpoint's is.
    ///
    /// For the focused item the image is a drop-down, the pixel two number fields
    /// ([`PlaceFields`]) and the sides two toggles ([`SideToggles`]), each of
    /// which asks for one step on this vertex, selected or not. `pictures` names
    /// the crop and the patch, or is `None` for a block out of view.
    pub(super) fn show_vertex(
        &mut self,
        ui: &mut egui::Ui,
        layout: &BlockLayout,
        rect: Rect,
        block: &VertexBlock<'_>,
        pictures: Option<PictureKey>,
        response: &mut AnnotationViewResponse,
    ) {
        let VertexBlock {
            node,
            index,
            vertex,
            reading,
            ..
        } = *block;
        let recon = node.recon();
        let held = (vertex.image as usize) < recon.image_set.images.len();
        let sense = if held { Sense::click() } else { Sense::hover() };
        let id = ui.scope_id().with(("edge_vertex", index));
        let row = ui.interact(rect, id, sense);
        let lines = vertex.lines(node, index, reading);
        row.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, held, lines.join("  ")));
        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
        if held && row.contains_pointer() {
            // Faint, since an unticked checkbox is drawn in about this colour.
            let hovered = ui.visuals().widgets.hovered.weak_bg_fill;
            painter.rect_filled(rect, 2.0, hovered.gamma_multiply(0.35));
        }
        let (fill, stroke) = if block.selected {
            let selection = &ui.visuals().selection;
            (selection.bg_fill.gamma_multiply(0.35), selection.stroke)
        } else {
            let edge = ui.visuals().widgets.noninteractive.bg_stroke;
            (egui::Color32::TRANSPARENT, edge)
        };
        painter.rect(rect, 2.0, fill, stroke, egui::StrokeKind::Inside);

        let places = layout.places(ui, rect.min, vertex, reading);
        let text = |ui: &egui::Ui, text: &str, strong: bool, at: Pos2, color| -> f32 {
            let text = egui::RichText::new(text);
            let text = if strong { text.strong() } else { text };
            let galley = egui::WidgetText::from(text).into_galley(
                ui,
                Some(egui::TextWrapMode::Truncate),
                (layout.inner - (at.x - rect.left() - MARGIN)).max(0.0),
                egui::TextStyle::Body,
            );
            let width = galley.size().x;
            painter.galley(at, galley, color);
            width
        };
        let color = ui.visuals().text_color();
        let mut switch = None;
        let mut targets = Vec::new();
        match (block.rows, &places.controls) {
            (RowsOf::Item(edit), Some(controls)) => {
                let title = BlockVertex::Edge(index).to_string().replacen('v', "V", 1);
                let at = egui::pos2(
                    places.name.left(),
                    places.name.center().y - layout.line / 2.0,
                );
                let title = text(ui, &title, true, at, color);
                let place = PlaceFields {
                    vertex: BlockVertex::Edge(index),
                    item: edit.label,
                    image: vertex.image,
                    pixel: vertex.pixel,
                    refusal: edit.refusal.as_deref(),
                };
                let kept = self.edge_fields.entry(index).or_default();
                kept.of = Some(vertex.fields_of(block.vertices));
                let mut asked = None;
                let mut image = places.name;
                image.min.x += title + layout.beside;
                let mut line = control_line(ui, id.with("image"), image);
                let with_it = ", and gives the edge the direction it has on the surface there, \
                               where the vertex has a position";
                if let Some(image) = place.show_image(&mut line, recon, kept, with_it) {
                    asked = Some(EdgeStep::SetVertexImage {
                        vertex: index,
                        image,
                    });
                }
                for (axis, at) in PixelAxis::BOTH.into_iter().zip(&controls.pixel) {
                    let mut line = control_line(ui, id.with(("pixel", axis.index())), *at);
                    match place.show_pixel(&mut line, axis, kept) {
                        Some(PixelTyped::Pixel(pixel)) => {
                            asked = Some(EdgeStep::MoveVertex {
                                vertex: index,
                                image: vertex.image,
                                pixel,
                                tangent: None,
                            });
                        }
                        Some(PixelTyped::NotANumber(why)) => response.move_refused = Some(why),
                        None => {}
                    }
                }
                let name = BlockVertex::Edge(index).to_string();
                let sides = SideToggles {
                    edge: edit.label,
                    name: &name,
                    sides: vertex.sides(),
                    refusal: edit.refusal.as_deref(),
                };
                for (side, at) in EdgeSide::BOTH.into_iter().zip(&controls.toggles) {
                    let mut line = control_line(ui, id.with(("side", side)), *at);
                    let (toggle, set) = sides.show(&mut line, side);
                    set_widget_name(&toggle, &format!("{name} surface on {side}"));
                    if let Some(sides) = set {
                        asked = Some(EdgeStep::SetVertexSides {
                            vertex: index,
                            sides,
                        });
                    }
                }
                if block.selected {
                    let mut line = control_line(ui, id.with("sides_to_all"), controls.sides_to_all);
                    let button = egui::Button::new(SIDES_TO_ALL_VERTICES_LABEL).small();
                    let button = sides_to_all(&mut line, button, edit, index, vertex.sides());
                    set_widget_name(&button, &format!("{name} sides to all vertices"));
                    if !button.enabled() && self.sides_to_all_pressed == Some(index) {
                        // A press greys the button, and the row would take the second
                        // click of a double-click on it.
                        ui.interact(button.rect, id.with("sides_to_all_pressed"), Sense::click());
                    }
                    // The button is drawn once the first click of a double-click has
                    // selected the vertex, and the second is the row's.
                    if button.double_clicked() || button.triple_clicked() {
                        targets.push(button);
                    } else if button.clicked() {
                        asked = Some(EdgeStep::SetSides(vertex.sides()));
                        self.sides_to_all_pressed = Some(index);
                    }
                }
                let refusal = vertex_switch_refusal(edit.refusal.as_deref(), index, reading);
                let mut line = control_line(ui, id.with("switch"), controls.switch);
                switch = Some(switch_button(&mut line, BlockVertex::Edge(index), refusal));
                if let Some(step) = asked {
                    response.edit_edge = Some((node.id, edit.label.to_string(), step));
                }
                let [tx, ty] = vertex.tangent;
                let tangent = format!("tangent ({tx:.3}, {ty:.3})");
                let at = egui::pos2(places.name.left(), places.texts);
                text(ui, &tangent, false, at, color);
            }
            _ => {
                text(ui, &lines[0], true, places.name.min, color);
                for (k, line) in lines[1..VERTEX_LINES].iter().enumerate() {
                    let top = places.texts + k as f32 * layout.line;
                    text(ui, line, false, egui::pos2(places.name.left(), top), color);
                }
            }
        }

        if let Some(key) = pictures {
            let pictures = self.pictures.get(&key);
            let mut at = control_line(ui, id.with("crop"), places.crop);
            let along = EdgeAlong {
                tangent: vertex.tangent,
                sides: vertex.sides(),
            };
            targets.push(show_crop(
                &mut at,
                recon,
                vertex.image,
                pictures.map(|p| &p.crop),
                layout.crop,
                Some(along),
            ));
            if let Some(patch) = pictures.and_then(|p| p.patch.as_ref()) {
                let chosen = reading.as_ref().ok().map(|r| r.chosen());
                let mut at = control_line(ui, id.with("patch"), places.patch);
                targets.push(show_patch(&mut at, patch, BlockVertex::Edge(index), chosen));
            }
        }
        for (k, line) in lines[VERTEX_LINES..].iter().enumerate() {
            let color = if k == 0 && reading.is_err() {
                ui.visuals().warn_fg_color
            } else {
                color
            };
            let top = places.reading + k as f32 * layout.line;
            text(ui, line, false, egui::pos2(places.name.left(), top), color);
        }

        targets.push(row);
        if held {
            self.report_vertex_gestures(ui, block, &targets, response);
        }
        if let (RowsOf::Item(edit), Some(button)) = (block.rows, &switch) {
            let mut chosen = None;
            for target in &targets {
                chosen = vertex_menu(target, edit, index, vertex.sides(), reading).or(chosen);
            }
            let switch = Switch {
                item: SwitchItem::Edge(Arc::clone(edit.item)),
                vertex: BlockVertex::Edge(index),
                chosen: reading.as_ref().ok().map(|r| r.chosen()),
            };
            let open = chosen == Some(MenuEntry::SwitchImage);
            let offer = self.show_switch_popup(ui, block.state, node, &switch, button, open);
            let step = match offer.map(|offer| offer.to) {
                Some(OfferTo::Vertex(to)) => Some(EdgeStep::SwitchVertex { vertex: index, to }),
                _ => (chosen == Some(MenuEntry::SidesToAll))
                    .then(|| EdgeStep::SetSides(vertex.sides())),
            };
            if let Some(step) = step {
                response.edit_edge = Some((node.id, edit.label.to_string(), step));
            }
        }
        let row = targets.pop().expect("pushed above");
        row.on_hover_ui(|ui| {
            ui.label(vertex.hover(node, index, reading, held));
        });
    }

    /// Report the hover and the clicks on `targets`, the parts of one block that
    /// select its vertex.
    fn report_vertex_gestures(
        &mut self,
        ui: &egui::Ui,
        block: &VertexBlock<'_>,
        targets: &[egui::Response],
        response: &mut AnnotationViewResponse,
    ) {
        let image = ImageRef::new(block.node.id, block.vertex.image as usize);
        if targets.iter().any(egui::Response::hovered) {
            response.hovered_image = Some(image);
        }
        if targets.iter().any(egui::Response::clicked) {
            self.sides_to_all_pressed = None;
            match block.rows {
                RowsOf::Stored(edge) => {
                    response.select_vertex = Some(((*edge).into(), block.index));
                }
                RowsOf::Item(_) => {
                    response.select_item_vertex = Some((block.node.id, block.index));
                }
            }
            response.click = Click::now(ui);
        }
        // A Ctrl double-click is two Ctrl-clicks, and looks through nothing (G1).
        if targets.iter().any(egui::Response::double_clicked) && !Click::now(ui).toggles() {
            let pixel = block.vertex.pixel.map(|v| v as f32);
            response.look_through_vertex = Some((image, pixel));
        }
    }
}

/// An entry of a vertex block's menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuEntry {
    SwitchImage,
    SidesToAll,
}

/// The right-click menu of `target`, a part of the block of vertex `index` of the
/// item `edit` edits, which selects nothing (G3): *Switch Image…* and *Sides to All
/// Vertices*. The entry that was chosen.
fn vertex_menu(
    target: &egui::Response,
    edit: &EdgeEdit<'_>,
    index: usize,
    sides: EdgeSides,
    reading: &VertexReading,
) -> Option<MenuEntry> {
    let mut asked = None;
    crate::context_menu::on_secondary_click(target).show(|ui| {
        let no_switch = vertex_switch_refusal(edit.refusal.as_deref(), index, reading);
        if switch_entry(ui, no_switch.as_deref(), &mut None) {
            asked = Some(MenuEntry::SwitchImage);
        }
        let button = egui::Button::new(SIDES_TO_ALL_VERTICES_LABEL);
        let entry = sides_to_all(ui, button, edit, index, sides);
        if entry.clicked() {
            asked = Some(MenuEntry::SidesToAll);
            ui.close();
        }
    });
    asked
}

/// *Sides to All Vertices* of vertex `index`, which has `sides`, as `button`: greyed
/// where a step on the item `edit` edits would be refused, and where every vertex has
/// those sides, so that the step would change nothing.
fn sides_to_all(
    ui: &mut egui::Ui,
    button: egui::Button<'_>,
    edit: &EdgeEdit<'_>,
    index: usize,
    sides: EdgeSides,
) -> egui::Response {
    let edge = edit.label;
    let shared = || {
        let vertices = &edit.item.as_edge()?.vertices;
        let all = vertices.iter().all(|vertex| vertex.sides == sides);
        all.then(|| format!("Every vertex of {edge} has the sides vertex {index} has already."))
    };
    let refusal = edit.refusal.clone().or_else(shared);
    ui.add_enabled(refusal.is_none(), button)
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(format!(
            "Give every vertex of {edge} the sides vertex {index} has."
        ))
}

/// A `Ui` over `rect` alone that lays its widgets out left to right, `id` naming
/// it, so that its widgets keep their IDs whichever rows are drawn before them. A
/// part wider than `rect` is cut off there.
fn control_line(ui: &mut egui::Ui, id: Id, rect: Rect) -> egui::Ui {
    let line = UiBuilder::new()
        .scope_id(id)
        .max_rect(rect)
        .layout(Layout::left_to_right(Align::Center));
    let mut line = ui.new_child(line);
    // Room for a widget's outline, which is drawn around it.
    line.shrink_clip_rect(rect.expand(2.0));
    line
}
