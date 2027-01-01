// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The fields that say where an annotation's vertex is, which an endpoint's
//! block of a distance and a vertex's block of an edge both draw in the edited
//! mode: the image as a drop-down of the reconstruction's images and the pixel
//! as two number fields. Specified in `specs/gui/annotation-view.md` § "Setting
//! an endpoint by hand".

use egui::{Color32, Rect};

use super::{draft_field, DraftField, FieldDraft};
use crate::annotations::distance::{image_name, EndpointSide};

/// The vertex a block is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BlockVertex {
    /// An endpoint of a distance.
    Endpoint(EndpointSide),
    /// A vertex of an edge, by its index.
    Edge(usize),
}

impl BlockVertex {
    /// `endpoint` or `vertex`.
    pub(super) fn noun(self) -> &'static str {
        match self {
            BlockVertex::Endpoint(_) => "endpoint",
            BlockVertex::Edge(_) => "vertex",
        }
    }
}

/// `endpoint A` or `vertex 3`.
impl std::fmt::Display for BlockVertex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BlockVertex::Endpoint(side) => write!(f, "endpoint {}", side.letter()),
            BlockVertex::Edge(index) => write!(f, "vertex {index}"),
        }
    }
}

/// One of a vertex block's two pixel fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixelAxis {
    X,
    Y,
}

impl PixelAxis {
    pub(super) const BOTH: [PixelAxis; 2] = [PixelAxis::X, PixelAxis::Y];

    pub(super) fn index(self) -> usize {
        match self {
            PixelAxis::X => 0,
            PixelAxis::Y => 1,
        }
    }

    fn letter(self) -> &'static str {
        match self {
            PixelAxis::X => "x",
            PixelAxis::Y => "y",
        }
    }
}

/// What a pixel field shows of a stored coordinate: the shortest text that
/// reads back as the same `float32`, which is how the file stores it, so a
/// field left as it is commits nothing and one typed over holds what was
/// typed.
pub(crate) fn pixel_text(coordinate: f64) -> String {
    format!("{}", coordinate as f32)
}

/// The widest text a pixel field is sized for, besides the value it holds:
/// ten digits and a decimal point, which holds the shortest text that reads
/// back as any `float32` pixel coordinate from 0.1 up to 100,000 (nine
/// significant digits at most, `117.847664`, `0.123456789`). A smaller
/// coordinate's leading zeros can make its text wider, and the field then
/// takes the width of the value.
const PIXEL_FIELD_TEXT: &str = "00000.00000";

/// The width of a pixel field holding `value`: room for
/// [`PIXEL_FIELD_TEXT`], or for `value` where it is wider, in the field's
/// font, with the field's margins and the cursor.
fn pixel_field_width(ui: &egui::Ui, value: &str) -> f32 {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let text_width = [PIXEL_FIELD_TEXT, value]
        .into_iter()
        .map(|text| {
            ui.fonts_mut(|fonts| {
                fonts
                    .layout_no_wrap(text.to_string(), font.clone(), egui::Color32::WHITE)
                    .size()
                    .x
            })
        })
        .fold(0.0, f32::max);
    // `TextEdit`'s default margin is 4 points on each side, and the cursor
    // takes a point or two beyond the last character.
    text_width + 2.0 * 4.0 + 2.0
}

/// Whether a pixel field holding `coordinate` is as wide as [`PIXEL_FIELD_TEXT`]
/// makes it, told without laying the coordinate's text out.
pub(super) fn is_standard_width(coordinate: f64) -> bool {
    coordinate == 0.0 || (0.1..100_000.0).contains(&coordinate)
}

/// What tells the vertex of an edge that a block's fields are of from another that
/// takes its index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FieldsOf {
    pub(super) image: u32,
    pub(super) pixel: [f64; 2],
    pub(super) tangent: [f32; 2],
    /// How many vertices the edge has.
    pub(super) vertices: usize,
}

impl FieldsOf {
    /// Whether `now`, which has the index this vertex had, can be this vertex after a
    /// step on it. Such a step leaves the edge's vertices as many as they were, and
    /// one that moves the vertex in its image leaves its tangent. Where a vertex before
    /// it was removed or added their number differs, and in a reversed edge the vertex
    /// that takes the index has its tangent turned around.
    fn can_be(&self, now: &FieldsOf) -> bool {
        let pixel = |of: &FieldsOf| of.pixel.map(|v| v as f32);
        let moved = pixel(self) != pixel(now);
        let turned = self.tangent != now.tangent;
        let as_many = self.vertices == now.vertices;
        self.image == now.image && !(moved && turned) && (as_many || !(moved || turned))
    }
}

/// What the fields of a vertex's block keep between frames: each pixel field's
/// draft, and where the fields and the drop-down's rows were drawn on the
/// last frame, for the tests that aim at them.
#[derive(Default)]
pub(super) struct VertexFields {
    pub(super) drafts: [Option<FieldDraft>; 2],
    pub(super) pixel_rects: [Option<Rect>; 2],
    pub(super) image_rect: Option<Rect>,
    /// The drop-down's rows while it is open: where each was drawn, and the
    /// image it names.
    pub(super) choices: Vec<(Rect, u32)>,
    /// The vertex of an edge when its fields were last drawn.
    pub(super) of: Option<FieldsOf>,
}

impl VertexFields {
    /// Whether somebody is typing in one of the pixel fields.
    pub(super) fn is_typed_in(&self) -> bool {
        self.drafts.iter().any(Option::is_some)
    }

    /// Drop the text typed in a field for another vertex than `now`, or for another
    /// value of the coordinate. An edge's fields are kept by the vertex's index, which
    /// another vertex takes when one before it is removed or the edge is reversed, as
    /// over MCP, and the text was not typed for that one.
    pub(super) fn drop_text_of_another_vertex(&mut self, now: FieldsOf) {
        let same = self.of.is_some_and(|of| of.can_be(&now));
        for (draft, coordinate) in self.drafts.iter_mut().zip(now.pixel) {
            *draft = draft
                .take()
                .filter(|draft| same && draft.original == pixel_text(coordinate));
        }
    }

    /// Forget where the fields were drawn, at the start of a frame.
    pub(super) fn forget_places(&mut self) {
        self.pixel_rects = [None, None];
        self.image_rect = None;
        self.choices.clear();
    }
}

/// What a pixel field was committed with.
pub(super) enum PixelTyped {
    /// The vertex's pixel with the coordinate typed.
    Pixel([f64; 2]),
    /// Text that is not a finite number, as the sentence that refuses it.
    NotANumber(String),
}

/// The fields of one vertex of an item, as a block draws them.
pub(super) struct PlaceFields<'a> {
    /// The vertex.
    pub(super) vertex: BlockVertex,
    /// The item, by its label on the bench.
    pub(super) item: &'a str,
    /// The vertex's image.
    pub(super) image: u32,
    /// Its pixel in that image.
    pub(super) pixel: [f64; 2],
    /// Why a step on the item would be refused, which greys the fields.
    pub(super) refusal: Option<&'a str>,
}

impl PlaceFields<'_> {
    /// The drop-down of the reconstruction's images, as wide as what is left of
    /// the line. The image picked in it, where it is another than the vertex's.
    ///
    /// Picking another keeps the pixel. `kept_with_it` ends the hover text's
    /// sentence on what the step keeps and sets.
    pub(super) fn show_image(
        &self,
        ui: &mut egui::Ui,
        recon: &sfmtool_core::SfmrReconstruction,
        kept: &mut VertexFields,
        kept_with_it: &str,
    ) -> Option<u32> {
        let mut chosen = None;
        let width = (ui.available_width() - 8.0).max(80.0);
        let combo = ui
            .add_enabled_ui(self.refusal.is_none(), |ui| {
                egui::ComboBox::from_id_salt(("annotation_vertex_image", self.vertex))
                    .selected_text(image_name(recon, self.image))
                    .width(width)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for (i, image) in recon.image_set.images.iter().enumerate() {
                            let i = i as u32;
                            let row = ui.selectable_label(i == self.image, &image.name);
                            kept.choices.push((row.rect, i));
                            if row.clicked() {
                                chosen = Some(i);
                            }
                        }
                    })
            })
            .inner
            .response;
        crate::widget_name::set_widget_name(&combo, &format!("{} image", self.vertex));
        kept.image_rect = Some(combo.rect);
        match self.refusal {
            Some(why) => {
                combo.on_disabled_hover_text(why);
            }
            None => {
                combo.on_hover_text(format!(
                    "The photograph this {} is in. Picking another keeps the pixel, which has to \
                     be inside that photograph{kept_with_it}.",
                    self.vertex.noun()
                ));
            }
        }
        chosen.filter(|&image| image != self.image)
    }

    /// The size of the letter and field of `axis` together. The width is the
    /// field's own rather than what is left of the line, since a row a wrapping
    /// line hands the rest of its width to never wraps.
    pub(super) fn pixel_size(ui: &egui::Ui, axis: PixelAxis, value: &str) -> egui::Vec2 {
        let font = egui::TextStyle::Body.resolve(ui.style());
        let letter = ui.fonts_mut(|fonts| {
            fonts
                .layout_no_wrap(axis.letter().to_string(), font.clone(), Color32::WHITE)
                .size()
                .x
        });
        // As tall as the field: a line of text with `TextEdit`'s default margin
        // of 2 points above and below, so two pairs on one line sit level.
        let field_height = ui.fonts_mut(|fonts| fonts.row_height(&font)) + 4.0;
        egui::vec2(
            letter + ui.spacing().item_spacing.x + pixel_field_width(ui, value),
            field_height.max(ui.spacing().interact_size.y),
        )
    }

    /// The letter and field of `axis`, side by side in `ui`. It commits as the
    /// header's fields do ([`draft_field`]).
    pub(super) fn show_pixel(
        &self,
        ui: &mut egui::Ui,
        axis: PixelAxis,
        kept: &mut VertexFields,
    ) -> Option<PixelTyped> {
        let Self { vertex, item, .. } = self;
        let value = pixel_text(self.pixel[axis.index()]);
        let hint = format!(
            "The {}'s {} pixel coordinate. Enter or clicking elsewhere sets it; Escape puts it \
             back.",
            vertex.noun(),
            axis.letter()
        );
        let width = pixel_field_width(ui, &value);
        ui.label(axis.letter());
        let (committed, rect) = draft_field(
            ui,
            &mut kept.drafts[axis.index()],
            DraftField {
                item,
                value: &value,
                refusal: self.refusal,
                empty: "",
                hint: &hint,
                width,
                name: &format!("{vertex} pixel {}", axis.letter()),
            },
        );
        kept.pixel_rects[axis.index()] = Some(rect);
        let text = committed?;
        let typed = text.trim().parse::<f64>().ok().filter(|v| v.is_finite());
        Some(match typed {
            Some(coordinate) => {
                let mut pixel = self.pixel;
                pixel[axis.index()] = coordinate;
                PixelTyped::Pixel(pixel)
            }
            None => PixelTyped::NotANumber(format!(
                "Cannot move {vertex} of {item}: \"{text}\" is not a number."
            )),
        })
    }
}
