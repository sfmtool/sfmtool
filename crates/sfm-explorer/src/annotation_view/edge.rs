// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What Annotation View shows of an edge: a stored one's header, count line
//! and vertex rows, read-only, an annotation item's toolbar, header and
//! vertex rows, and the empty state's list of the stored edges. Specified in
//! `specs/gui/annotation-view.md` § "The edge".

use egui::{Rect, Sense};
use sfmtool_core::EdgeAnnotationRow;

use super::{
    draft_field, show_bench_origin, show_title, AnnotationView, AnnotationViewResponse, DraftField,
    HeaderColumns, ToolbarItem,
};
use crate::annotations::edge::reading::{
    reading_hover, reading_line_count, reading_lines, VertexReading,
};
use crate::annotations::{edge, EdgeRef};
use crate::bench::annotation::AnnotationItem;
use crate::bench::ViewOnlyStep;
use crate::click::Click;
use crate::scene::{ImageRef, SceneNode};
use crate::state::AppState;

/// What the panel calls an edge in a hover text.
pub(super) const EDGE_NOUN: &str = "edge";

/// The name of the field *Rename* opens for an annotation item.
pub(crate) const ANNOTATION_RENAME_NAME: &str = "annotation item name";

/// The name of an annotation item's label field.
pub(crate) const ANNOTATION_LABEL_FIELD_NAME: &str = "annotation label";

/// The lines of a vertex row above those of its reading: its index and image,
/// its pixel and tangent, and its flagged sides. The reading's first line, which
/// gives the position, is the line of this index.
const VERTEX_LINES: usize = 3;

/// The space between a vertex row's text and its edges, in points.
const ROW_MARGIN: f32 = 4.0;

/// One vertex as a row draws it, of a stored edge or of an item.
#[derive(Debug, Clone, Copy, PartialEq)]
struct VertexShown {
    image: u32,
    pixel: [f64; 2],
    tangent: [f32; 2],
    left: bool,
    right: bool,
}

/// Which edge the vertex rows are of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowsOf {
    /// A stored edge.
    Stored(EdgeRef),
    /// The focused edge item.
    Item,
}

impl VertexShown {
    /// How many lines [`Self::lines`] gives, without writing them.
    fn line_count(&self, reading: &VertexReading) -> usize {
        VERTEX_LINES + reading_line_count(reading, self.left && self.right)
    }

    /// The row's lines: what the vertex holds, and what it reads (`reading`), with the
    /// other side's line where both sides are flagged.
    fn lines(&self, node: &SceneNode, index: usize, reading: &VertexReading) -> Vec<String> {
        let recon = node.recon();
        let [x, y] = self.pixel;
        let [tx, ty] = self.tangent;
        let mut lines = vec![
            format!(
                "Vertex {index}  {}",
                one_line(&crate::annotations::distance::image_name(recon, self.image))
            ),
            format!("({x:.1}, {y:.1})  tangent ({tx:.3}, {ty:.3})"),
            edge::sides_words(self.left, self.right).to_string(),
        ];
        lines.extend(reading_lines(node, reading, self.left && self.right));
        lines
    }

    /// The row's hover text: what the row shortens or rounds, in full, and
    /// what its gestures do where it has any.
    fn hover(&self, node: &SceneNode, index: usize, reading: &VertexReading, held: bool) -> String {
        let recon = node.recon();
        let [x, y] = self.pixel.map(super::pixel_text);
        let [tx, ty] = self.tangent;
        let gestures = if held {
            "Click to select the vertex and its image and show the pixel in Image Detail, \
             double-click to look through the image toward it"
        } else {
            "The reconstruction has no such image"
        };
        format!(
            "Vertex {index}: {}\npixel ({x}, {y})\ntangent ({tx}, {ty}), pointing the way the \
             vertex index increases\n{}\n{}\n{gestures}",
            crate::annotations::distance::image_name(recon, self.image),
            edge::sides_words(self.left, self.right),
            reading_hover(node, reading),
        )
    }
}

/// `text` with each line break and other control character a space, so a name
/// or a label takes one line however it was written.
fn one_line(text: &str) -> String {
    text.replace(char::is_control, " ")
}

/// A stored annotation's own label on one line, shortened to the panel's width with
/// the whole of it on hover, or that it has none.
fn show_own_label(ui: &mut egui::Ui, label: &str) {
    if label.trim().is_empty() {
        ui.weak("No label");
    } else {
        // A shortened label shows all of its text on hover by itself.
        ui.add(egui::Label::new(format!("Label: {}", one_line(label))).truncate());
    }
}

impl AnnotationView {
    /// The selected stored annotation, read-only: its title, reconstruction
    /// and label, how many vertices it has in how many images, and a row per
    /// vertex.
    pub(super) fn show_annotation(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        annotation: EdgeRef,
        response: &mut AnnotationViewResponse,
    ) {
        let rows = edge::edge_rows(node.edited().annotations());
        let Some(row) = rows.get(annotation.index()) else {
            return;
        };
        let readings = node.edge_readings();
        let vertices: Vec<VertexShown> = row
            .vertices
            .iter()
            .map(|vertex| VertexShown {
                image: vertex.image,
                pixel: vertex.xy.map(f64::from),
                tangent: vertex.tangent_xy,
                left: vertex.surface_left,
                right: vertex.surface_right,
            })
            .collect();
        egui::ScrollArea::vertical()
            .id_salt(("annotation_view_edge", annotation))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                show_title(ui, &annotation.title(), node);
                show_own_label(ui, &row.label);
                self.show_vertices(
                    ui,
                    node,
                    &vertices,
                    &readings[annotation.index()],
                    RowsOf::Stored(annotation),
                    state,
                    response,
                );
            });
    }

    /// The focused annotation item `label` on `node`'s bench: the toolbar,
    /// where it came from, its own label in a field, and the same count line
    /// and vertex rows as a stored edge's, read from the item.
    pub(super) fn show_annotation_item(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        response: &mut AnnotationViewResponse,
    ) {
        let Some(item) = state.bench_edge(node.id, label) else {
            return;
        };
        let from = AnnotationItem::Edge(item)
            .origin_in(node)
            .map(|row| EdgeRef::new(node.id, row.index()));
        let readings = node.edge_item_readings(item);
        let vertices: Vec<VertexShown> = item
            .as_edge()
            .into_iter()
            .flat_map(|edge| &edge.vertices)
            .map(|vertex| VertexShown {
                image: vertex.image,
                pixel: vertex.pixel,
                tangent: vertex.tangent,
                left: vertex.sides.left,
                right: vertex.sides.right,
            })
            .collect();
        egui::ScrollArea::vertical()
            .id_salt("annotation_view_edge_item")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let width = ui.available_width();
                let toolbar = ToolbarItem {
                    node: node.id,
                    label,
                    noun: EDGE_NOUN,
                    rename_name: ANNOTATION_RENAME_NAME,
                    commit_refusal: state.annotation_commit_refusal(node.id, label),
                    uncommitted: state.annotation_auto_commit
                        && state.annotation_uncommitted(node.id, label),
                    refusal_expected: state.edge_awaits_second_vertex(node.id, label),
                };
                if self.show_toolbar(ui, state, toolbar, response) {
                    response.commit = Some((node.id, label.to_string()));
                }
                ui.separator();
                show_bench_origin(ui, node, label, from.map(EdgeRef::title));
                self.show_label_field(ui, width, state, node, label, &item.label, response);
                self.show_vertices(
                    ui,
                    node,
                    &vertices,
                    &readings,
                    RowsOf::Item,
                    state,
                    response,
                );
            });
    }

    /// The label field of the annotation item `label`, holding its own label
    /// `value`: typed in, committed and put back as a measurement item's is
    /// ([`draft_field`]), and greyed with the refusal a step would give.
    /// `panel_width` is the panel's width read before anything in it was
    /// drawn.
    #[allow(
        clippy::too_many_arguments,
        reason = "the frame's inputs, read once by show_annotation_item"
    )]
    fn show_label_field(
        &mut self,
        ui: &mut egui::Ui,
        panel_width: f32,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        value: &str,
        response: &mut AnnotationViewResponse,
    ) {
        let refusal = state.bench_edit_refusal(node.id, ViewOnlyStep::AnnotationEdit);
        let columns = HeaderColumns::new(ui, panel_width, &["Label"]);
        ui.horizontal(|ui| {
            columns.name_cell(ui, "Label");
            let mut draft = self.annotation_label_draft.take().map(|(_, draft)| draft);
            let (committed, rect) = draft_field(
                ui,
                &mut draft,
                DraftField {
                    item: label,
                    value,
                    refusal: refusal.as_deref(),
                    empty: "No label",
                    hint: "The edge's own label, written into the file on commit. Enter or \
                           clicking elsewhere sets it; Escape puts it back.",
                    width: columns.field,
                    name: ANNOTATION_LABEL_FIELD_NAME,
                },
            );
            self.annotation_label_draft = draft.map(|draft| (node.id, draft));
            self.annotation_label_rect = Some(rect);
            if let Some(to) = committed {
                response.set_label = Some((node.id, label.to_string(), to));
            }
        });
    }

    /// The count line and a row per vertex, in the edge's order.
    ///
    /// `readings` has what each vertex reads, in the same order. A row is as
    /// high as its own lines, so the space between any two rows is the same,
    /// and only those the panel shows are laid out, whatever the number of
    /// vertices. What a frame does for every vertex is read it, count its image
    /// for the count line and count its lines. A row is one
    /// place to click: a click selects the vertex and its image and
    /// reveals its pixel, a double-click also looks through it (G1, G2, G5),
    /// and the pointer over it is a hover of the image. The selected vertex's
    /// row is drawn with the selection's fill and outline, as a selected
    /// endpoint's block is. A row whose image the reconstruction does not have
    /// takes no gesture.
    #[allow(
        clippy::too_many_arguments,
        reason = "the frame's inputs, read once by the caller"
    )]
    fn show_vertices(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        vertices: &[VertexShown],
        readings: &[VertexReading],
        rows: RowsOf,
        state: &AppState,
        response: &mut AnnotationViewResponse,
    ) {
        ui.label(edge::count_text(vertices.iter().map(|v| v.image)));
        ui.separator();
        let recon = node.recon();
        let selected = state.selected_annotation_vertex();
        let line_height = ui.text_style_height(&egui::TextStyle::Body);
        let height_of = |vertex: &VertexShown, reading: &VertexReading| {
            vertex.line_count(reading) as f32 * line_height + 2.0 * ROW_MARGIN
        };
        let shown = || vertices.iter().zip(readings);
        let width = ui.available_width();
        let whole = shown().map(|(v, r)| height_of(v, r)).sum::<f32>();
        let (_, all) = ui.allocate_space(egui::vec2(width, whole));
        let clip = ui.clip_rect();
        let mut bottom = all.top();
        for (index, (vertex, reading)) in shown().enumerate() {
            let size = egui::vec2(width, height_of(vertex, reading));
            let rect = Rect::from_min_size(egui::pos2(all.left(), bottom), size);
            bottom = rect.bottom();
            if bottom <= clip.top() {
                continue;
            }
            if rect.top() >= clip.bottom() {
                break;
            }
            let held = (vertex.image as usize) < recon.image_set.images.len();
            let sense = if held { Sense::click() } else { Sense::hover() };
            let row = ui.interact(rect, ui.scope_id().with(("edge_vertex", index)), sense);
            self.vertex_rows.push((index, rect));
            let lines = vertex.lines(node, index, reading);
            row.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, held, lines.join("  "))
            });
            let painter = ui.painter().with_clip_rect(rect.intersect(clip));
            if selected == Some(index) {
                let selection = &ui.visuals().selection;
                painter.rect(
                    rect,
                    2.0,
                    selection.bg_fill.gamma_multiply(0.35),
                    selection.stroke,
                    egui::StrokeKind::Inside,
                );
            }
            if held && row.hovered() {
                painter.rect_filled(rect, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
            }
            let text_width = (width - 2.0 * ROW_MARGIN).max(0.0);
            for (k, line) in lines.into_iter().enumerate() {
                let text = if k == 0 {
                    egui::RichText::new(line).strong()
                } else {
                    egui::RichText::new(line)
                };
                let galley = egui::WidgetText::from(text).into_galley(
                    ui,
                    Some(egui::TextWrapMode::Truncate),
                    text_width,
                    egui::TextStyle::Body,
                );
                let at = rect.min + egui::vec2(ROW_MARGIN, ROW_MARGIN + k as f32 * line_height);
                let color = if k == VERTEX_LINES && reading.is_err() {
                    ui.visuals().warn_fg_color
                } else {
                    ui.visuals().text_color()
                };
                painter.galley(at, galley, color);
            }
            if held {
                let image = ImageRef::new(node.id, vertex.image as usize);
                let pixel = vertex.pixel.map(|v| v as f32);
                if row.hovered() {
                    response.hovered_image = Some(image);
                }
                if row.clicked() {
                    match rows {
                        RowsOf::Stored(edge) => {
                            response.select_vertex = Some((edge.into(), index));
                        }
                        RowsOf::Item => {
                            response.select_item_vertex = Some((node.id, index));
                        }
                    }
                    response.click = Click::now(ui);
                }
                // A Ctrl double-click is two Ctrl-clicks, and looks through
                // nothing (G1).
                if row.double_clicked() && !Click::now(ui).toggles() {
                    response.look_through_vertex = Some((image, pixel));
                }
            }
            row.on_hover_ui(|ui| {
                ui.label(vertex.hover(node, index, reading, held));
            });
        }
    }

    /// The empty state's list of the stored edges, each a link that selects
    /// it, as the Scene tree lists them.
    pub(super) fn show_annotation_links(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        edges: &[EdgeAnnotationRow],
        response: &mut AnnotationViewResponse,
    ) {
        if edges.is_empty() {
            return;
        }
        ui.add_space(4.0);
        ui.weak(format!("The edges {} stores:", node.label));
        for (index, row) in edges.iter().enumerate() {
            let annotation = EdgeRef::new(node.id, index);
            let link = ui.link(one_line(&edge::row_text(annotation, row)));
            self.annotation_links.push(link.rect);
            if link.clicked() {
                response.select_annotation = Some(annotation.into());
                response.click = Click::now(ui);
            }
        }
    }
}
