// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What Annotation View shows of an edge: a stored one's header, count line
//! and vertex rows, read-only, an annotation item's toolbar, header and
//! vertex rows with the controls that edit each vertex ([`block`]), and the
//! empty state's list of the stored edges. Specified in
//! `specs/gui/annotation-view.md` § "The edge".

use std::sync::Arc;

use egui::Rect;
use sfmtool_core::bench::{EdgeSides, EditableAnnotation};
use sfmtool_core::EdgeAnnotationRow;

use super::{
    draft_field, show_bench_origin, show_title, AnnotationView, AnnotationViewResponse, DraftField,
    HeaderColumns, PictureKey, ToolbarItem,
};
use crate::annotations::edge::reading::{reading_hover, reading_lines, VertexReading};
use crate::annotations::{edge, EdgeRef};
use crate::bench::annotation::AnnotationItem;
use crate::bench::ViewOnlyStep;
use crate::click::Click;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

mod block;
mod sides;

use super::vertex_fields::{BlockVertex, FieldsOf};
use block::BlockLayout;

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
enum RowsOf<'a> {
    /// A stored edge, whose rows are read-only.
    Stored(EdgeRef),
    /// The focused edge item.
    Item(EdgeEdit<'a>),
}

/// What the vertex rows of the focused edge item need to edit it.
struct EdgeEdit<'a> {
    /// The item, by its label on the bench.
    label: &'a str,
    item: &'a Arc<EditableAnnotation>,
    /// Why a step on it would be refused, which greys the controls
    /// (`AppState::bench_edit_refusal`).
    refusal: Option<String>,
}

impl VertexShown {
    /// The vertex's side flags.
    fn sides(&self) -> EdgeSides {
        EdgeSides {
            left: self.left,
            right: self.right,
        }
    }

    /// What tells the vertex from another of its edge, which has `vertices`.
    fn fields_of(&self, vertices: usize) -> FieldsOf {
        FieldsOf {
            image: self.image,
            pixel: self.pixel,
            tangent: self.tangent,
            vertices,
        }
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

/// A new edge of `node` that has no vertex yet: how to give it one.
pub(super) fn show_new_edge(ui: &mut egui::Ui, node: &SceneNode) {
    show_title(ui, "New edge", node);
    ui.label("It has no vertex yet, so nothing is on the bench.");
    ui.weak(
        "Drag on the photograph in Image Detail to place the first vertex and give it the edge's \
         direction.",
    );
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
    /// and vertex rows as a stored edge's, read from the item, each with the
    /// controls that edit its vertex.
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
                    RowsOf::Item(EdgeEdit {
                        label,
                        item,
                        refusal: state.bench_edit_refusal(node.id, ViewOnlyStep::AnnotationEdit),
                    }),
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

    /// Drop the fields kept for another edge item than `label` of node `id`,
    /// or all of them where the panel edits no edge.
    pub(super) fn keep_edge_fields_of(&mut self, id: ReconId, label: Option<&str>) {
        let held = self.edge_fields_of.as_ref();
        if held.map(|(id, label)| (*id, label.as_str())) != label.map(|label| (id, label)) {
            self.edge_fields.clear();
            self.edge_fields_of = label.map(|label| (id, label.to_string()));
        }
    }

    /// The count line and a row per vertex, in the edge's order.
    ///
    /// `readings` has what each vertex reads, in the same order. A row is a
    /// block with the vertex's crop and its point's patch, as an endpoint's
    /// block is, and for the focused item the controls that edit it
    /// ([`Self::show_vertex`]). It is as high as what is in it, worked out
    /// before it is drawn ([`BlockLayout`]), so the space between any two rows is
    /// the same, and only those the panel shows are laid out and have their
    /// pictures kept, whatever the number of vertices. What a frame does for
    /// every vertex is read it, count its image for the count line and add up
    /// its height. A row with a pixel field being typed in is laid out also where
    /// it is scrolled out of the panel, so that what is typed is not lost.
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
        rows: RowsOf<'_>,
        state: &AppState,
        response: &mut AnnotationViewResponse,
    ) {
        ui.label(edge::count_text(vertices.iter().map(|v| v.image)));
        ui.separator();
        self.edge_fields.retain(|index, fields| {
            vertices.get(*index).is_some_and(|vertex| {
                fields.drop_text_of_another_vertex(vertex.fields_of(vertices.len()));
                fields.is_typed_in()
            })
        });
        let last_typed_in = self.edge_fields.keys().copied().max();
        let selected = state.selected_annotation_vertex();
        let document = node.history.current_version().document_serial;
        let width = ui.available_width();
        let layout = BlockLayout::new(ui, width, matches!(rows, RowsOf::Item(_)));
        let shown = || vertices.iter().zip(readings);
        let whole = shown().map(|(v, r)| layout.height(ui, v, r) + layout.gap);
        let whole = whole.sum::<f32>();
        let (_, all) = ui.allocate_space(egui::vec2(width, whole));
        let clip = ui.clip_rect();
        let mut top = all.top();
        let mut kept: Vec<PictureKey> = Vec::new();
        for (index, (vertex, reading)) in shown().enumerate() {
            let rect = Rect::from_min_size(
                egui::pos2(all.left(), top),
                egui::vec2(width, layout.height(ui, vertex, reading)),
            );
            top = rect.bottom() + layout.gap;
            let in_view = rect.bottom() > clip.top() && rect.top() < clip.bottom();
            if !in_view && !self.edge_fields.contains_key(&index) {
                if rect.top() >= clip.bottom() && last_typed_in.is_none_or(|last| last < index) {
                    break;
                }
                continue;
            }
            let key = in_view.then(|| {
                let chosen = reading.as_ref().ok().map(|r| r.chosen());
                PictureKey::new(node.id, document, index, vertex.image, vertex.pixel, chosen)
            });
            if let Some(key) = key {
                self.ensure_pictures(ui.ctx(), state, node, key);
                self.vertex_rows.push((index, rect));
                kept.push(key);
            }
            let block = block::VertexBlock {
                node,
                index,
                vertices: vertices.len(),
                vertex,
                reading,
                selected: selected == Some(index),
                rows: &rows,
                state,
            };
            self.show_vertex(ui, &layout, rect, &block, key, response);
        }
        let drawn = |vertex| match vertex {
            BlockVertex::Edge(index) => self.vertex_rows.iter().any(|(row, _)| *row == index),
            BlockVertex::Endpoint(_) => false,
        };
        // A popup whose row is scrolled away is closed, and so lets go of its offers.
        if self.offers.as_ref().is_some_and(|held| !drawn(held.vertex)) {
            self.drop_offers();
        }
        self.pictures.retain(|key, _| kept.contains(key));
        self.picture_needs.retain(|key, _| kept.contains(key));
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
