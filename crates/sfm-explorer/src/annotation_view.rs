// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Annotation View panel: one annotation of the selected reconstruction,
//! a distance or an edge, in the way Track View shows one track. With the
//! **Edit** box clear it shows the selected stored annotation, read-only; with
//! it ticked, the focused annotation item on the bench, a measurement's with
//! its live readings and the controls that edit it. This file holds the
//! measurement's body and [`edge`] the edge's.
//! The layout, the endpoint blocks, the vertex rows and their gestures are
//! specified in `specs/gui/annotation-view.md`.
//!
//! The panel decides nothing. What a person does lands in
//! [`AnnotationViewResponse`], and the dock applies it through `AppState`.
//! A stored measurement's reading is the node's cached one
//! ([`crate::annotations::distance::readings`]), and the focused item's is the node's
//! too (`SceneNode::item_reading`).

use std::collections::HashMap;
use std::sync::Arc;

use egui::{Color32, Pos2, Rect, Stroke};
use sfmtool_core::bench::EditableMeasurement;
use sfmtool_core::camera::{PhotographReadError, TileKey};
use sfmtool_core::reconstruction::measurement_endpoint::{
    endpoint_views, CandidateStanding, EndpointCandidate, EndpointPosition, EndpointRefusal,
    EndpointResolution, EndpointView, ExtrapolatedFrom, MeasurementEndpointOptions,
    ResolvedDistanceMeasurement,
};
use sfmtool_core::LengthUnit;

use crate::annotations::distance::{
    self, DistanceRef, DistanceResult, DistanceRow, EndpointSide, ItemReading, MINUS,
};
use crate::annotations::AnnotationRef;
use crate::bench::annotation::AnnotationItem;
use crate::bench::annotation::AUTO_COMMIT_LABEL;
use crate::bench::ViewOnlyStep;
use crate::click::Click;
use crate::document::VersionSerial;
use crate::patch_pictures::crop::{self, DrawnCrop, Outline, CELL_TEXTURE_OPTIONS};
use crate::patch_pictures::marks::CONTEXT_HOVER_SIDE;
use crate::patch_pictures::PanelRegionPool;
use crate::scene::{ImageRef, ReconId, SceneNode};
use crate::state::{AppState, PeekedRead, PhotographSource};

mod edge;
#[cfg(test)]
mod tests;

/// The side of the square of photograph a crop shows around an endpoint no
/// square holds, in photograph pixels.
pub(crate) const UNRESOLVED_CROP_PX: f64 = 64.0;

/// The side of an endpoint's crop in the panel, in points.
const CROP_SIDE: f32 = 128.0;

/// The side of an endpoint's patch picture in the panel, in points.
const PATCH_SIDE: f32 = 64.0;

/// The empty state's first line, with no annotation selected.
pub(crate) const NOTHING_SELECTED: &str = "No annotation selected";

/// The *Edit* box's label, Track View's word.
pub(crate) const EDIT_LABEL: &str = "Edit";

/// The name of the field *Rename* opens for a measurement item.
pub(crate) const RENAME_NAME: &str = "measurement item name";

/// What one frame of the panel asks the dock to do.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct AnnotationViewResponse {
    /// Whether the pointer is over the panel, which makes it the owner of
    /// the hover fields for the frame.
    pub(crate) has_pointer: bool,
    /// The image of the endpoint block or the vertex row under the pointer.
    pub(crate) hovered_image: Option<ImageRef>,
    /// A link of the empty state was clicked.
    pub(crate) select_annotation: Option<AnnotationRef>,
    /// Which of G1's clicks made `select_annotation`, `select_vertex` or
    /// `select_item_vertex`.
    pub(crate) click: Click,
    /// An endpoint block of a stored measurement or a vertex row of a stored
    /// edge was clicked: select that vertex, by its index, and its image, and
    /// reveal its pixel in Image Detail.
    pub(crate) select_vertex: Option<(AnnotationRef, usize)>,
    /// An endpoint block or a vertex row of the annotation item focused on
    /// this node was clicked: select that vertex, by its index, as a click on
    /// its mark in Image Detail does.
    pub(crate) select_item_vertex: Option<(ReconId, usize)>,
    /// An endpoint block of a stored measurement was double-clicked: enter
    /// camera view through its image, turned toward its pixel.
    pub(crate) look_through: Option<(DistanceRef, EndpointSide)>,
    /// An endpoint block of the focused item on this node was double-clicked.
    pub(crate) look_through_item: Option<(ReconId, EndpointSide)>,
    /// A vertex row was double-clicked: enter camera view through the
    /// vertex's image, turned toward its pixel.
    pub(crate) look_through_vertex: Option<(ImageRef, [f32; 2])>,
    /// *Go to Point* beside an endpoint's point was clicked: open the Go to
    /// Point dialog with this ID in it.
    pub(crate) goto_point: Option<String>,
    /// The *Edit* box was ticked (`true`) or cleared on this node.
    pub(crate) set_edit: Option<(ReconId, bool)>,
    /// *Auto-Commit* was ticked (`true`) or cleared.
    pub(crate) set_auto_commit: Option<bool>,
    /// *Commit* was clicked on the annotation item with this label.
    pub(crate) commit: Option<(ReconId, String)>,
    /// *Discard* was clicked on the item with this label.
    pub(crate) discard: Option<(ReconId, String)>,
    /// *Rename* was committed: the item, and the label it should take.
    pub(crate) rename: Option<(ReconId, String, String)>,
    /// The label field of an annotation item was committed: the item, and the
    /// label it should hold.
    pub(crate) set_label: Option<(ReconId, String, String)>,
    /// The stated distance field was committed: the item, and the text typed.
    pub(crate) set_distance: Option<(ReconId, String, String)>,
    /// A row of an endpoint's *Switch image…* popup was clicked.
    pub(crate) switch_endpoint: Option<EndpointSwitch>,
    /// An endpoint block's image drop-down or pixel field was committed: the
    /// endpoint set to that image and pixel.
    pub(crate) set_endpoint: Option<crate::bench::annotation::distance::EndpointSet>,
    /// A pixel field was committed with text that is not a number: the
    /// sentence the dock writes as a failed row.
    pub(crate) endpoint_refused: Option<String>,
}

/// A row of the *Switch image…* popup that was clicked: move endpoint `side`
/// of the item `item` on `node`'s bench to `pixel` of `image`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EndpointSwitch {
    pub(crate) node: ReconId,
    pub(crate) item: String,
    pub(crate) side: EndpointSide,
    pub(crate) image: u32,
    pub(crate) pixel: [f64; 2],
}

/// The text of each endpoint block's button that opens the popup.
pub(crate) const SWITCH_LABEL: &str = "Switch image\u{2026}";

/// The entry of an endpoint block's right-click menu that opens the popup.
pub(crate) const SWITCH_ENTRY: &str = "Switch Image\u{2026}";

/// The side of a crop in the *Switch image…* popup, in points.
const OFFER_CROP_SIDE: f32 = 96.0;

/// The narrowest an endpoint block is drawn, in points: its crop and its
/// patch side by side, with the frame's margins. Narrower than two of these,
/// the panel stacks the blocks rather than putting them side by side.
const BLOCK_MIN_WIDTH: f32 = CROP_SIDE + PATCH_SIDE + 40.0;

/// The width of each of the edited mode header's fields, in points, where
/// the panel has room for it.
const HEADER_FIELD_WIDTH: f32 = 180.0;

/// The narrowest the edited mode header's fields shrink to in a narrow
/// panel, in points.
const HEADER_FIELD_MIN_WIDTH: f32 = 60.0;

/// One of the edited mode header's fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeaderField {
    /// The measurement's own label.
    Label,
    /// The stated distance, a number and a unit.
    Distance,
}

impl HeaderField {
    fn index(self) -> usize {
        match self {
            HeaderField::Label => 0,
            HeaderField::Distance => 1,
        }
    }

    /// The field's name, in the widget listing.
    pub(crate) fn widget_name(self) -> &'static str {
        match self {
            HeaderField::Label => LABEL_FIELD_NAME,
            HeaderField::Distance => DISTANCE_FIELD_NAME,
        }
    }
}

/// The name of the edited mode's label field.
pub(crate) const LABEL_FIELD_NAME: &str = "measurement label";

/// The name of the edited mode's stated distance field.
pub(crate) const DISTANCE_FIELD_NAME: &str = "measurement stated distance";

/// A field of the edited mode being typed in: which item, the text the field
/// held when it took focus, and the text typed so far.
struct FieldDraft {
    item: String,
    original: String,
    text: String,
}

/// One field of the edited mode, as [`draft_field`] draws it.
struct DraftField<'a> {
    /// The item the field edits, by its label on the bench.
    item: &'a str,
    /// What the field holds while nobody is typing in it.
    value: &'a str,
    /// Why a step on the item would be refused, which greys the field.
    refusal: Option<&'a str>,
    /// The grey text an empty field shows.
    empty: &'a str,
    /// The hover text of a field that can be typed in.
    hint: &'a str,
    width: f32,
    /// The field's name in the widget listing.
    name: &'a str,
}

/// A text field of the edited mode, holding `field.value` while nobody is
/// typing in it and its draft in `slot` while somebody is. What it was set
/// to, on the frame it is committed: Enter, or the field losing focus, with
/// text other than the text it held when it took focus. Escape puts the field
/// back and commits nothing. Where it was drawn comes back too.
///
/// Each field keeps its own draft, so moving the focus straight from one
/// field to another commits the first once rather than losing it or handing
/// its text to the second.
fn draft_field(
    ui: &mut egui::Ui,
    slot: &mut Option<FieldDraft>,
    field: DraftField<'_>,
) -> (Option<String>, Rect) {
    if slot.as_ref().is_some_and(|draft| draft.item != field.item) {
        *slot = None;
    }
    let mut text = match slot {
        Some(draft) => draft.text.clone(),
        None => field.value.to_string(),
    };
    let edit = egui::TextEdit::singleline(&mut text)
        .desired_width(field.width)
        .hint_text(field.empty);
    let shown = ui.add_enabled(field.refusal.is_none(), edit);
    crate::widget_name::set_widget_name(&shown, field.name);
    let rect = shown.rect;
    let shown = match field.refusal {
        Some(why) => shown.on_disabled_hover_text(why),
        None => shown.on_hover_text(field.hint),
    };
    if shown.lost_focus() {
        let cancelled = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let original = slot
            .take()
            .map_or_else(|| field.value.to_string(), |draft| draft.original);
        return ((!cancelled && text != original).then_some(text), rect);
    }
    // Focus as egui's memory holds it, which is what the field takes typing
    // by, rather than `Response::has_focus`, which is also false while the
    // window lacks the operating system's focus: an agent types into a
    // viewer that is not the front window.
    if ui.memory(|memory| memory.has_focus(shown.id)) {
        match slot {
            Some(draft) => draft.text = text,
            slot => {
                *slot = Some(FieldDraft {
                    item: field.item.to_string(),
                    original: field.value.to_string(),
                    text,
                })
            }
        }
    } else {
        // Not focused, so whatever was typed here was committed or put back
        // on the frame focus left.
        *slot = None;
    }
    (None, rect)
}

/// The two columns of an edited mode's header: each field's name, and the
/// field.
///
/// The fields take what the panel has beside the widest name, up to their full
/// width, so no row is wider than the panel. Rows with the names at the
/// measured width line the fields up as a grid would, without the grid's
/// column widths from the frame before, which on the frame the panel narrows
/// would be the old ones.
struct HeaderColumns {
    /// The width of the names' column, in points.
    name: f32,
    /// The width of each field, in points.
    field: f32,
}

impl HeaderColumns {
    /// The columns of a header whose fields are called `names`, in a panel
    /// `panel_width` points wide.
    fn new(ui: &egui::Ui, panel_width: f32, names: &[&str]) -> Self {
        let font = egui::TextStyle::Body.resolve(ui.style());
        let name = names
            .iter()
            .map(|name| {
                ui.fonts_mut(|fonts| {
                    fonts
                        .layout_no_wrap(name.to_string(), font.clone(), Color32::WHITE)
                        .size()
                        .x
                })
            })
            .fold(0.0, f32::max);
        Self {
            name,
            field: (panel_width - name - ui.spacing().item_spacing.x)
                .clamp(HEADER_FIELD_MIN_WIDTH, HEADER_FIELD_WIDTH),
        }
    }

    /// Draw the name of a field in the names' column.
    fn name_cell(&self, ui: &mut egui::Ui, name: &str) {
        ui.allocate_ui_with_layout(
            egui::vec2(self.name, ui.spacing().interact_size.y),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(self.name);
                ui.label(name);
            },
        );
    }
}

/// What the edited mode's toolbar reads of the item it is drawn for.
struct ToolbarItem<'a> {
    /// The node whose bench holds the item.
    node: ReconId,
    /// The item's label on the bench.
    label: &'a str,
    /// What the toolbar calls the item in its hover texts.
    noun: &'static str,
    /// The name of the field *Rename* opens.
    rename_name: &'static str,
    /// Why committing the item is refused, or `None`.
    commit_refusal: Option<String>,
    /// Whether Auto-Commit is ticked and the item holds what its row does
    /// not.
    uncommitted: bool,
    /// Whether the refusal is a state every such item passes through, whose
    /// line is drawn in the ordinary text colour rather than the error
    /// colour.
    refusal_expected: bool,
}

/// One of an endpoint block's two pixel fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixelAxis {
    X,
    Y,
}

impl PixelAxis {
    const BOTH: [PixelAxis; 2] = [PixelAxis::X, PixelAxis::Y];

    fn index(self) -> usize {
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

/// The name of endpoint `side`'s image drop-down in the widget listing.
pub(crate) fn image_field_name(side: EndpointSide) -> &'static str {
    match side {
        EndpointSide::A => "endpoint A image",
        EndpointSide::B => "endpoint B image",
    }
}

/// The name of endpoint `side`'s pixel field `axis` in the widget listing.
pub(crate) fn pixel_field_name(side: EndpointSide, axis: PixelAxis) -> &'static str {
    match (side, axis) {
        (EndpointSide::A, PixelAxis::X) => "endpoint A pixel x",
        (EndpointSide::A, PixelAxis::Y) => "endpoint A pixel y",
        (EndpointSide::B, PixelAxis::X) => "endpoint B pixel x",
        (EndpointSide::B, PixelAxis::Y) => "endpoint B pixel y",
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
pub(crate) fn pixel_field_width(ui: &egui::Ui, value: &str) -> f32 {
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

/// What an endpoint block's fields keep between frames: each pixel field's
/// draft, and where the fields and the drop-down's rows were drawn on the
/// last frame, for the tests that aim at them.
#[derive(Default)]
struct EndpointFields {
    drafts: [Option<FieldDraft>; 2],
    pixel_rects: [Option<Rect>; 2],
    image_rect: Option<Rect>,
    /// The drop-down's rows while it is open: where each was drawn, and the
    /// image it names.
    choices: Vec<(Rect, u32)>,
}

/// Which picture of which endpoint of which version a cached picture is: the
/// endpoint's image and pixel, which is all a picture is cut from, so a
/// stored row and an item with the same endpoint share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PictureKey {
    node: ReconId,
    document: VersionSerial,
    side: EndpointSide,
    image: u32,
    pixel: [u64; 2],
}

impl PictureKey {
    fn new(
        node: ReconId,
        document: VersionSerial,
        side: EndpointSide,
        image: u32,
        pixel: [f64; 2],
    ) -> Self {
        Self {
            node,
            document,
            side,
            image,
            pixel: pixel.map(f64::to_bits),
        }
    }
}

/// Why an endpoint has no crop when its photograph cannot be read. The one
/// reason not kept: a crop absent for it is cut again on every frame
/// ([`Crop::asks_again`]), so it is drawn once the photograph can be
/// read, whatever made it readable.
const UNREADABLE_CROP: &str = "The photograph could not be read";

/// An endpoint's crop, cut once the photograph tiles it needs are there.
enum Crop {
    /// The crop in its cell and in its hover view, with the caption the hover
    /// view gives.
    Ready {
        cell: Box<DrawnCrop>,
        context: Option<Box<DrawnCrop>>,
        caption: String,
    },
    /// Why there is no crop.
    Absent(&'static str),
    /// Not cut yet: the photograph is waiting for its mipmap
    /// ([`PeekedRead::Building`]). The cell draws a spinner with
    /// [`crate::state::BUILDING_MIPMAP_LABEL`], and the crop is asked for
    /// again on every frame, so it is cut on the first frame after the run of
    /// *Build mipmaps* that makes the mipmap.
    Building,
}

impl Crop {
    /// Whether the panel asks for the crop again on the next frame rather
    /// than keep it: there is no crop because the photograph cannot be read,
    /// or not yet because its mipmap is being made.
    fn asks_again(&self) -> bool {
        matches!(self, Crop::Building)
            || matches!(self, Crop::Absent(why) if *why == UNREADABLE_CROP)
    }
}

/// What the panel keeps of one endpoint's pictures between frames.
struct EndpointPictures {
    crop: Crop,
    /// The chosen point's stored patch, `None` where the endpoint does not
    /// resolve or the point stores no bitmap.
    patch: Option<egui::TextureHandle>,
}

/// Annotation View panel state: the pictures of the shown measurement's
/// endpoints, the focused item's readings, a rename in progress, and the
/// region pool its crops are read through.
#[derive(Default)]
pub(crate) struct AnnotationView {
    regions: PanelRegionPool,
    pictures: HashMap<PictureKey, EndpointPictures>,
    /// The photograph tiles each endpoint's crop not cut yet needed when it
    /// was last tried ([`crate::state::read_peeked`]), kept and dropped with
    /// [`AnnotationView::pictures`].
    picture_needs: HashMap<PictureKey, Vec<TileKey>>,
    /// The focused item's live readings, as the node's cache gave them on the
    /// last frame ([`SceneNode::item_reading`]).
    reading: Option<Arc<ItemReading>>,
    /// A rename in progress: the node, the item's label when it was opened,
    /// and the text typed so far. It ends when no item with that label is the
    /// one the panel shows for editing: another item or none is focused, or
    /// the item was renamed elsewhere, as over MCP.
    renaming: Option<((ReconId, String), String)>,
    /// Each header field's typing in progress, indexed by
    /// [`HeaderField::index`]. One per field, so moving the focus straight from
    /// one field to the other commits the first rather than losing it.
    drafts: [Option<FieldDraft>; 2],
    /// Where each header field was drawn on the last frame, for the tests
    /// that click one.
    fields: [Option<Rect>; 2],
    /// The typing in progress in an annotation item's label field, and the
    /// node of the item.
    annotation_label_draft: Option<(ReconId, FieldDraft)>,
    /// Where an annotation item's label field was drawn on the last frame,
    /// for the tests that click it.
    annotation_label_rect: Option<Rect>,
    /// Where each endpoint block's name was drawn on the last frame, for the
    /// tests that click one.
    names: [Option<Rect>; 2],
    /// Where each measurement link of the empty state was drawn on the last
    /// frame, for the tests that click one.
    links: Vec<Rect>,
    /// Where each annotation link of the empty state was drawn on the last
    /// frame, for the tests that click one.
    annotation_links: Vec<Rect>,
    /// The vertex rows the last frame drew, each by its vertex's index and
    /// where it was drawn, for the tests that click one. Rows scrolled out of
    /// the panel are not drawn.
    vertex_rows: Vec<(usize, Rect)>,
    /// What the toolbar drew on the last frame, for the tests that read it.
    toolbar: Vec<(String, Option<String>)>,
    /// The line under the toolbar saying why the item's commit is refused
    /// while Auto-Commit is ticked, as the last frame drew it, and its
    /// colour.
    refusal_line: Option<(String, Color32)>,
    /// Where the toolbar's *Auto-Commit* box was drawn on the last frame, for
    /// the tests that click it.
    auto_commit_box: Option<Rect>,
    /// Where each endpoint block was drawn on the last frame, its frame and
    /// everything in it.
    blocks: [Option<Rect>; 2],
    /// Each endpoint block's *Switch image…* button as the last frame drew
    /// it, with the refusal it was greyed with, if any.
    switches: [Option<(Rect, Option<String>)>; 2],
    /// Where each block's right-click menu drew *Switch Image…* on the last
    /// frame, while the menu is open.
    menu_entries: [Option<Rect>; 2],
    /// The offers of the endpoint whose popup is open.
    offers: Option<HeldOffers>,
    /// The crops of the popup's rows, cut once the photograph tiles each
    /// needs are there.
    offer_crops: HashMap<OfferKey, Crop>,
    /// The photograph tiles each popup row's crop not cut yet needed when it
    /// was last tried, dropped with [`AnnotationView::offer_crops`].
    offer_needs: HashMap<OfferKey, Vec<TileKey>>,
    /// The popup's rows as the last frame drew them: where each row's image
    /// name was drawn, and the image and pixel the row moves the endpoint to.
    offer_rows: Vec<(Rect, u32, [f64; 2])>,
    /// Each endpoint block's image drop-down and pixel fields in the edited
    /// mode, indexed by [`EndpointSide::index`].
    endpoint_fields: [EndpointFields; 2],
}

/// The offers of one endpoint of the focused item, read once per item value,
/// document and side ([`sfmtool_core::reconstruction::measurement_endpoint::endpoint_views`]).
struct HeldOffers {
    item: Arc<EditableMeasurement>,
    document: VersionSerial,
    side: EndpointSide,
    views: Result<Vec<EndpointView>, EndpointRefusal>,
}

/// Which row's crop a cached offer crop is: the observation it is cut
/// around and the pixel it marks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct OfferKey {
    node: ReconId,
    document: VersionSerial,
    point: u32,
    observation: usize,
    pixel: [u64; 2],
}

impl AnnotationView {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Where the name line of the endpoint block on `side` was drawn on the
    /// last frame.
    #[cfg(test)]
    pub(crate) fn name_rect(&self, side: EndpointSide) -> Option<Rect> {
        self.names[side.index()]
    }

    /// Where the edited mode header's `field` was drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn field_rect(&self, field: HeaderField) -> Option<Rect> {
        self.fields[field.index()]
    }

    /// Where an annotation item's label field was drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn annotation_label_rect(&self) -> Option<Rect> {
        self.annotation_label_rect
    }

    /// Where the empty state's measurement links were drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn link_rects(&self) -> &[Rect] {
        &self.links
    }

    /// Where the empty state's annotation links were drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn annotation_link_rects(&self) -> &[Rect] {
        &self.annotation_links
    }

    /// The vertex rows the last frame drew, each by its vertex's index and
    /// where it was drawn.
    #[cfg(test)]
    pub(crate) fn vertex_rows(&self) -> &[(usize, Rect)] {
        &self.vertex_rows
    }

    /// The toolbar's buttons as the last frame drew them, each with the
    /// refusal it was greyed with, if any. Empty with the *Edit* box clear.
    #[cfg(test)]
    pub(crate) fn toolbar(&self) -> &[(String, Option<String>)] {
        &self.toolbar
    }

    /// The line under the toolbar saying why the item's commit is refused,
    /// as the last frame drew it.
    #[cfg(test)]
    pub(crate) fn refusal_line(&self) -> Option<&str> {
        self.refusal_line.as_ref().map(|(line, _)| line.as_str())
    }

    /// The colour of the line [`Self::refusal_line`] gives.
    #[cfg(test)]
    pub(crate) fn refusal_line_colour(&self) -> Option<Color32> {
        self.refusal_line.as_ref().map(|(_, colour)| *colour)
    }

    /// Where the toolbar's *Auto-Commit* box was drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn auto_commit_box(&self) -> Option<Rect> {
        self.auto_commit_box
    }

    /// Where the endpoint block on `side` was drawn on the last frame.
    #[cfg(test)]
    pub(crate) fn block_rect(&self, side: EndpointSide) -> Option<Rect> {
        self.blocks[side.index()]
    }

    /// The *Switch image…* button of the block on `side` as the last frame
    /// drew it: where, and the refusal it was greyed with.
    #[cfg(test)]
    pub(crate) fn switch_button(&self, side: EndpointSide) -> Option<&(Rect, Option<String>)> {
        self.switches[side.index()].as_ref()
    }

    /// Where the right-click menu of the block on `side` drew *Switch
    /// Image…* on the last frame, while the menu is open.
    #[cfg(test)]
    pub(crate) fn menu_entry(&self, side: EndpointSide) -> Option<Rect> {
        self.menu_entries[side.index()]
    }

    /// The rows of the open *Switch image…* popup as the last frame drew
    /// them: where each row's image name was drawn, and the image and pixel
    /// the row moves the endpoint to.
    #[cfg(test)]
    pub(crate) fn offer_rows(&self) -> &[(Rect, u32, [f64; 2])] {
        &self.offer_rows
    }

    /// Where endpoint `side`'s pixel field `axis` was drawn on the last frame,
    /// in the edited mode.
    #[cfg(test)]
    pub(crate) fn pixel_field_rect(&self, side: EndpointSide, axis: PixelAxis) -> Option<Rect> {
        self.endpoint_fields[side.index()].pixel_rects[axis.index()]
    }

    /// Where endpoint `side`'s image drop-down was drawn on the last frame, in
    /// the edited mode.
    #[cfg(test)]
    pub(crate) fn image_field_rect(&self, side: EndpointSide) -> Option<Rect> {
        self.endpoint_fields[side.index()].image_rect
    }

    /// The rows of endpoint `side`'s open image drop-down as the last frame
    /// drew them: where each was drawn, and the image it names.
    #[cfg(test)]
    pub(crate) fn image_choices(&self, side: EndpointSide) -> &[(Rect, u32)] {
        &self.endpoint_fields[side.index()].choices
    }

    /// The focused item's readings, as the last frame read them.
    #[cfg(test)]
    pub(crate) fn item_reading(&self) -> Option<&ItemReading> {
        self.reading.as_deref()
    }

    /// Draw the panel and report what the person did with it.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, state: &AppState) -> AnnotationViewResponse {
        let mut response = AnnotationViewResponse::default();
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            response.has_pointer = ui.available_rect_before_wrap().contains(pos);
        }
        self.names = [None, None];
        self.fields = [None, None];
        self.annotation_label_rect = None;
        self.links.clear();
        self.annotation_links.clear();
        self.vertex_rows.clear();
        self.toolbar.clear();
        self.refusal_line = None;
        self.auto_commit_box = None;
        self.blocks = [None, None];
        self.switches = [None, None];
        self.menu_entries = [None, None];
        self.offer_rows.clear();
        for fields in &mut self.endpoint_fields {
            fields.pixel_rects = [None, None];
            fields.image_rect = None;
            fields.choices.clear();
        }
        let Some(node) = crate::scene::selected_node(&state.scene, state.selected_recon) else {
            self.pictures.clear();
            self.picture_needs.clear();
            self.reading = None;
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
            return response;
        };
        let rows = distance::distance_rows(node.edited().annotations());
        let readings = distance::readings(node);
        let selected = state
            .selected_distance()
            .filter(|m| m.recon == node.id && m.index() < rows.len());
        let selected_edge = state
            .selected_edge()
            .filter(|a| a.recon == node.id && state.holds_annotation(*a));
        let editing = state.focused_distance_label(node.id).map(str::to_string);
        let editing_annotation = state.focused_edge_label(node.id).map(str::to_string);
        let shown_item = editing.as_ref().or(editing_annotation.as_ref());
        self.annotation_label_draft = self
            .annotation_label_draft
            .take()
            .filter(|(id, _)| *id == node.id && editing_annotation.is_some());
        self.renaming = self
            .renaming
            .take()
            .filter(|((id, item), _)| *id == node.id && Some(item) == shown_item);
        show_edit_box(
            ui,
            state,
            node.id,
            if editing.is_some() {
                Some(MEASUREMENT_NOUN)
            } else {
                editing_annotation.as_ref().map(|_| edge::EDGE_NOUN)
            },
            selected
                .map(AnnotationRef::Distance)
                .or(selected_edge.map(AnnotationRef::Edge)),
            &mut response,
        );
        ui.separator();
        if let Some(label) = editing {
            self.show_item(
                ui,
                state,
                node,
                &label,
                &rows,
                &readings.distance,
                &mut response,
            );
            return response;
        }
        self.reading = None;
        self.drafts = [None, None];
        self.endpoint_fields = Default::default();
        self.offers = None;
        self.offer_crops.clear();
        self.offer_needs.clear();
        let Some(measurement) = selected else {
            self.pictures.clear();
            self.picture_needs.clear();
            if let Some(label) = editing_annotation {
                self.show_annotation_item(ui, state, node, &label, &mut response);
            } else if let Some(edge) = selected_edge {
                self.show_annotation(ui, state, node, edge, &mut response);
            } else {
                self.show_empty_state(ui, node, &rows, &readings.distance, &mut response);
            }
            return response;
        };
        let row = &rows[measurement.index()];
        let Some(resolved) = readings.distance.get(measurement.index()) else {
            return response;
        };
        let unit = node.recon().metadata.world_space_unit.as_deref();
        let blocks = EndpointSide::BOTH.map(|side| {
            let endpoint = row.endpoint(side)?;
            Some(Endpoint {
                image: endpoint.image,
                pixel: endpoint.pixel,
                resolution: distance::endpoint(resolved, side).clone(),
            })
        });
        let target = Target::Stored(measurement);
        egui::ScrollArea::vertical()
            .id_salt("annotation_view")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let width = ui.available_width();
                show_header(ui, node, measurement, row, &rows, &readings.distance);
                ui.separator();
                self.show_blocks(ui, width, state, node, target, &blocks, None, &mut response);
                ui.separator();
                show_result(ui, row, resolved, unit);
            });
        response
    }

    /// Edited mode: the focused item `label` on `node`'s bench, with the
    /// toolbar, its header and its endpoints read live.
    #[allow(
        clippy::too_many_arguments,
        reason = "the frame's inputs, read once by show"
    )]
    fn show_item(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        rows: &[DistanceRow],
        resolved: &[ResolvedDistanceMeasurement],
        response: &mut AnnotationViewResponse,
    ) {
        let Some(item) = state.bench_distance(node.id, label).cloned() else {
            return;
        };
        let reading = node.item_reading(&item);
        self.reading = Some(Arc::clone(&reading));
        let origin = AnnotationItem::Distance(&item)
            .origin_in(node)
            .map(|row| row.index() as u32);
        let unit = node.recon().metadata.world_space_unit.as_deref();
        let endpoints = item.as_distance().map_or([None, None], |d| d.endpoints);
        let blocks: [Option<Endpoint>; 2] = [0, 1].map(|k| {
            let endpoint = endpoints[k]?;
            Some(Endpoint {
                image: endpoint.image,
                pixel: endpoint.pixel,
                resolution: reading.endpoints[k].clone()?,
            })
        });
        let row = distance::item_row(&item);
        egui::ScrollArea::vertical()
            .id_salt("annotation_view_item")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let width = ui.available_width();
                let toolbar = ToolbarItem {
                    node: node.id,
                    label,
                    noun: MEASUREMENT_NOUN,
                    rename_name: RENAME_NAME,
                    commit_refusal: state.annotation_commit_refusal(node.id, label),
                    uncommitted: state.annotation_auto_commit
                        && state.annotation_uncommitted(node.id, label),
                    refusal_expected: false,
                };
                if self.show_toolbar(ui, state, toolbar, response) {
                    response.commit = Some((node.id, label.to_string()));
                }
                ui.separator();
                show_item_origin(ui, node, label, origin);
                self.show_header_fields(ui, width, state, node, label, &item, response);
                show_item_comparison(ui, &row, || {
                    distance::item_scale_comparison(rows, resolved, origin, &row, &reading.resolved)
                });
                ui.separator();
                let edit = ItemEdit {
                    label,
                    item: &item,
                    refusal: state.bench_edit_refusal(node.id, ViewOnlyStep::AnnotationEdit),
                };
                self.show_blocks(
                    ui,
                    width,
                    state,
                    node,
                    Target::Item(node.id),
                    &blocks,
                    Some(&edit),
                    response,
                );
                ui.separator();
                show_result(ui, &row, &reading.resolved, unit);
            });
    }

    /// The edited mode header's two fields: the measurement's own label and
    /// its stated distance, each greyed with the refusal a step would give
    /// while a task holds the node or the bench is view-only. The fields are
    /// sized from `panel_width`, the panel's width read before anything in it
    /// was drawn.
    #[allow(
        clippy::too_many_arguments,
        reason = "the frame's inputs, read once by show_item"
    )]
    fn show_header_fields(
        &mut self,
        ui: &mut egui::Ui,
        panel_width: f32,
        state: &AppState,
        node: &SceneNode,
        label: &str,
        item: &EditableMeasurement,
        response: &mut AnnotationViewResponse,
    ) {
        let refusal = state.bench_edit_refusal(node.id, ViewOnlyStep::AnnotationEdit);
        let bare = crate::bench::annotation::distance::bare_unit(
            node.recon().metadata.world_space_unit.as_deref(),
        );
        let stated = distance::item_row(item).stated_text().unwrap_or_default();
        let columns = HeaderColumns::new(ui, panel_width, &["Label", "Stated distance"]);
        let width = columns.field;
        ui.horizontal(|ui| {
            columns.name_cell(ui, "Label");
            if let Some(to) = self.header_field(
                ui,
                label,
                width,
                HeaderField::Label,
                &item.label,
                refusal.as_deref(),
                "No label",
                "The measurement's own label, written into the file on commit. Enter or \
                 clicking elsewhere sets it; Escape puts it back.",
            ) {
                response.set_label = Some((node.id, label.to_string(), to));
            }
        });
        let hint = format!(
            "A number and a unit: 12in, 30.48 cm. A bare number is in {}. Enter or \
             clicking elsewhere sets it; Escape puts it back.",
            bare.name()
        );
        ui.horizontal(|ui| {
            columns.name_cell(ui, "Stated distance");
            if let Some(to) = self.header_field(
                ui,
                label,
                width,
                HeaderField::Distance,
                &stated,
                refusal.as_deref(),
                "No stated distance",
                &hint,
            ) {
                response.set_distance = Some((node.id, label.to_string(), to));
            }
        });
    }

    /// One header field of the item `item`, `width` points wide, holding
    /// `value` while nobody is typing in it. What it was set to, on the frame
    /// it is committed: Enter, or the field losing focus, with text other than
    /// the text it held when it took focus. Escape puts the field back and
    /// commits nothing.
    #[allow(
        clippy::too_many_arguments,
        reason = "the field's own inputs, each one read once"
    )]
    fn header_field(
        &mut self,
        ui: &mut egui::Ui,
        item: &str,
        width: f32,
        field: HeaderField,
        value: &str,
        refusal: Option<&str>,
        empty: &str,
        hint: &str,
    ) -> Option<String> {
        let (committed, rect) = draft_field(
            ui,
            &mut self.drafts[field.index()],
            DraftField {
                item,
                value,
                refusal,
                empty,
                hint,
                width,
                name: field.widget_name(),
            },
        );
        self.fields[field.index()] = Some(rect);
        committed
    }

    /// The toolbar of the edited mode, for an item of either kind:
    /// *Auto-Commit*; *Commit*, greyed with the refusal the step would give,
    /// and shown while Auto-Commit is ticked only where the item holds what
    /// its row does not; *Discard* and *Rename*, greyed only while a task
    /// holds the node, since neither edits the item. Under it, while
    /// Auto-Commit is ticked and the item holds what its row does not, the
    /// line saying why its commit is refused. Whether *Commit* was clicked
    /// comes back.
    ///
    /// The buttons and the line are drawn in one child of `ui`, so the line's
    /// coming and going does not change the widget IDs of what is drawn after
    /// it, and a header field being typed in keeps the focus.
    fn show_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        item: ToolbarItem<'_>,
        response: &mut AnnotationViewResponse,
    ) -> bool {
        let ToolbarItem {
            node: id,
            label,
            noun,
            rename_name,
            commit_refusal,
            uncommitted,
            refusal_expected,
        } = item;
        let busy = state.busy_refusal(id);
        let auto = state.annotation_auto_commit;
        let mut commit = false;
        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                let mut ticked = auto;
                let checkbox = ui
                    .checkbox(&mut ticked, AUTO_COMMIT_LABEL)
                    .on_hover_text(if auto {
                        format!(
                            "Each change to this {noun} is written into the reconstruction \
                                 with it. Clear to keep changes on the bench until Commit"
                        )
                    } else {
                        format!(
                            "Write each change to this {noun} into the reconstruction with \
                                 it, and what the bench holds now at once"
                        )
                    });
                self.auto_commit_box = Some(checkbox.rect);
                if checkbox.changed() {
                    response.set_auto_commit = Some(ticked);
                }
                if !auto || uncommitted {
                    self.toolbar
                        .push(("Commit".to_string(), commit_refusal.clone()));
                    commit = entry(
                        ui,
                        "Commit",
                        commit_refusal.clone(),
                        &format!("Write this {noun} into the reconstruction"),
                    );
                }
                self.show_discard_and_rename(ui, id, label, busy, noun, rename_name, response);
            });
            if let Some(why) = commit_refusal.filter(|_| uncommitted) {
                let line = format!("Not committed: {why}");
                let colour = if refusal_expected {
                    ui.visuals().text_color()
                } else {
                    ui.visuals().error_fg_color
                };
                ui.colored_label(colour, &line);
                self.refusal_line = Some((line, colour));
            }
        });
        commit
    }

    /// The toolbar's *Discard* and *Rename*, which any item has: both greyed
    /// with `busy`, the refusal of a task holding the node. *Rename* opens a
    /// field, named `field_name`, that takes the item's label on the bench,
    /// not the label of what the item is an item of.
    #[allow(
        clippy::too_many_arguments,
        reason = "the toolbar's inputs, each read once"
    )]
    fn show_discard_and_rename(
        &mut self,
        ui: &mut egui::Ui,
        id: ReconId,
        label: &str,
        busy: Option<String>,
        noun: &str,
        field_name: &str,
        response: &mut AnnotationViewResponse,
    ) {
        self.toolbar.push(("Discard".to_string(), busy.clone()));
        if entry(
            ui,
            "Discard",
            busy.clone(),
            &format!("Take this {noun} off the bench"),
        ) {
            response.discard = Some((id, label.to_string()));
        }
        self.toolbar.push(("Rename".to_string(), busy.clone()));
        match self.renaming.as_mut() {
            None => {
                if entry(ui, "Rename", busy, "Give this item a name of your own") {
                    self.renaming = Some(((id, label.to_string()), label.to_string()));
                }
            }
            Some((_, text)) => {
                let field = ui.add(egui::TextEdit::singleline(text).desired_width(140.0));
                crate::widget_name::set_widget_name(&field, field_name);
                let commit = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let typed = text.clone();
                if commit || ui.button("Set").clicked() {
                    response.rename = Some((id, label.to_string(), typed));
                    self.renaming = None;
                } else if ui.button("Cancel").clicked() {
                    self.renaming = None;
                }
            }
        }
    }

    /// The two endpoint blocks, each with its pictures cut on the first frame
    /// that shows it: side by side where the panel is wide enough for two,
    /// and one above the other where it is not, so neither draws over the
    /// other. In the edited mode (`edit`) each block carries *Switch image…*
    /// and its right-click menu, and the popup the two open. Which of the two
    /// is decided by `panel_width`, the panel's width read before anything
    /// in it was drawn, so a row wider than the panel cannot change it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the frame's inputs, read once by show"
    )]
    fn show_blocks(
        &mut self,
        ui: &mut egui::Ui,
        panel_width: f32,
        state: &AppState,
        node: &SceneNode,
        target: Target,
        blocks: &[Option<Endpoint>; 2],
        edit: Option<&ItemEdit<'_>>,
        response: &mut AnnotationViewResponse,
    ) {
        let document = node.history.current_version().document_serial;
        let unit = node.recon().metadata.world_space_unit.as_deref();
        let keys: Vec<PictureKey> = EndpointSide::BOTH
            .into_iter()
            .filter_map(|side| {
                let endpoint = blocks[side.index()].as_ref()?;
                Some(PictureKey::new(
                    node.id,
                    document,
                    side,
                    endpoint.image,
                    endpoint.pixel,
                ))
            })
            .collect();
        self.pictures.retain(|key, _| keys.contains(key));
        self.picture_needs.retain(|key, _| keys.contains(key));
        let mut show_one = |this: &mut Self, ui: &mut egui::Ui, side: EndpointSide, width: f32| {
            let switch = edit.map(|edit| {
                switch_refusal(
                    edit.refusal.as_deref(),
                    side,
                    blocks[side.index()].as_ref().map(|e| &e.resolution),
                )
            });
            let Some(endpoint) = &blocks[side.index()] else {
                let drawn = show_unplaced(ui, width, side, switch.is_some(), switch);
                this.note_block(side, &drawn);
                return;
            };
            let key = PictureKey::new(node.id, document, side, endpoint.image, endpoint.pixel);
            let block = EndpointBlock {
                node,
                target,
                image: endpoint.image,
                pixel: endpoint.pixel,
                side,
                resolution: &endpoint.resolution,
                selected: state.selected_annotation_vertex() == Some(side.index()),
                unit,
                switch,
            };
            this.ensure_pictures(ui.ctx(), state, &block, key);
            let pictures = this.pictures.get(&key);
            let fields = edit.map(|edit| BlockFields {
                item: edit.label,
                refusal: edit.refusal.as_deref(),
                kept: &mut this.endpoint_fields[side.index()],
            });
            let drawn = block.show(ui, width, pictures, fields, response);
            this.names[side.index()] = Some(drawn.name);
            this.note_block(side, &drawn);
            if let (Some(edit), Some(button)) = (edit, &drawn.switch_button) {
                this.show_switch_popup(
                    ui,
                    state,
                    node,
                    edit,
                    endpoint,
                    side,
                    button,
                    drawn.open_switch,
                    response,
                );
            }
        };
        // Each block is as wide as its share of `panel_width`, as
        // `Ui::columns` divides it, rather than the `Ui`'s width, which a row
        // drawn wider than the panel earlier in the frame would have widened.
        if panel_width >= 2.0 * BLOCK_MIN_WIDTH {
            let column = (panel_width - ui.spacing().item_spacing.x) / 2.0;
            ui.columns(2, |columns| {
                for side in EndpointSide::BOTH {
                    show_one(self, &mut columns[side.index()], side, column);
                }
            });
        } else {
            for side in EndpointSide::BOTH {
                show_one(self, ui, side, panel_width);
            }
        }
    }

    /// Keep where an endpoint block and its *Switch image…* button were
    /// drawn, for the tests that read them.
    fn note_block(&mut self, side: EndpointSide, drawn: &BlockDrawn) {
        self.blocks[side.index()] = Some(drawn.rect);
        self.switches[side.index()] = drawn
            .switch_button
            .as_ref()
            .map(|button| (button.rect, drawn.switch_refusal.clone()));
        self.menu_entries[side.index()] = drawn.menu_entry;
    }

    /// The *Switch image…* popup of endpoint `side`, anchored on its button:
    /// opened by the button or by the block's right-click menu
    /// (`open_from_menu`), and closed by a click outside it or on a row.
    ///
    /// It lists the offers of core's `endpoint_views`, grouped by point, the
    /// chosen candidate's point first. Each row is the image name, a crop of
    /// that image around the observation's square with a cross at the offered
    /// pixel and the endpoint crop's hover view, the observation's `ℓ` and
    /// viewing angle, and a mark where the endpoint would resolve to another
    /// point there, or to none. A click on a row asks for the switch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the block's inputs, each read once"
    )]
    fn show_switch_popup(
        &mut self,
        ui: &egui::Ui,
        state: &AppState,
        node: &SceneNode,
        edit: &ItemEdit<'_>,
        endpoint: &Endpoint,
        side: EndpointSide,
        button: &egui::Response,
        open_from_menu: bool,
        response: &mut AnnotationViewResponse,
    ) {
        let popup = egui::Popup::from_toggle_button_response(button)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        let popup_id = popup.get_id();
        if open_from_menu {
            egui::Popup::open_id(ui.ctx(), popup_id);
        }
        if !button.enabled() {
            egui::Popup::close_id(ui.ctx(), popup_id);
            return;
        }
        let document = node.history.current_version().document_serial;
        let held = self.offers.as_ref().is_some_and(|held| {
            Arc::ptr_eq(&held.item, edit.item) && held.document == document && held.side == side
        });
        let is_open = egui::Popup::is_id_open(ui.ctx(), popup_id) || button.clicked();
        if is_open && !held {
            self.offer_crops.clear();
            self.offer_needs.clear();
            self.offers = Some(HeldOffers {
                item: Arc::clone(edit.item),
                document,
                side,
                views: endpoint_views(
                    node.edited(),
                    endpoint.image,
                    endpoint.pixel,
                    &MeasurementEndpointOptions::default(),
                ),
            });
        }
        let mut clicked = None;
        let shown = popup.show(|ui| {
            let Some(held) = self.offers.as_ref().filter(|held| held.side == side) else {
                return;
            };
            ui.set_max_width(OFFER_CROP_SIDE + 260.0);
            ui.label(
                egui::RichText::new(format!(
                    "Switch endpoint {} to another image",
                    side.letter()
                ))
                .strong(),
            );
            let chosen = endpoint.resolution.as_ref().ok().map(|r| r.chosen());
            ui.weak(switch_introduction(chosen));
            let views = match &held.views {
                Ok(views) => views.clone(),
                Err(refusal) => {
                    ui.colored_label(ui.visuals().warn_fg_color, format!("{refusal}."));
                    return;
                }
            };
            if views.is_empty() {
                ui.weak("No other observation of these points shows this place.");
                return;
            }
            let extrapolated = chosen.is_some_and(EndpointCandidate::is_extrapolated);
            let chosen = chosen.map(|candidate| candidate.point);
            egui::ScrollArea::vertical()
                .id_salt(("measurement_switch", side.index()))
                .max_height(420.0)
                .show(ui, |ui| {
                    let mut last_point = None;
                    for view in &views {
                        if last_point != Some(view.point) {
                            last_point = Some(view.point);
                            ui.separator();
                            let id = crate::scene::point_id(node, view.point as usize);
                            let which = if Some(view.point) == chosen {
                                "the point the endpoint resolves to"
                            } else if extrapolated {
                                "another patch near the pixel"
                            } else {
                                "another patch holding the pixel"
                            };
                            ui.label(egui::RichText::new(format!("Point {id}: {which}")).strong());
                        }
                        if self.show_offer(ui, state, node, document, view) {
                            clicked = Some(view.clone());
                        }
                    }
                });
        });
        // A closed popup lets go of its offers and their crops; the other
        // endpoint's popup, if open, keeps its own.
        if shown.is_none() && self.offers.as_ref().is_some_and(|held| held.side == side) {
            self.offers = None;
            self.offer_crops.clear();
            self.offer_needs.clear();
        }
        if let Some(view) = clicked {
            egui::Popup::close_id(ui.ctx(), popup_id);
            response.switch_endpoint = Some(EndpointSwitch {
                node: node.id,
                item: edit.label.to_string(),
                side,
                image: view.image,
                pixel: view.pixel,
            });
        }
    }

    /// One row of the *Switch image…* popup. Whether it was clicked.
    fn show_offer(
        &mut self,
        ui: &mut egui::Ui,
        state: &AppState,
        node: &SceneNode,
        document: VersionSerial,
        view: &EndpointView,
    ) -> bool {
        let key = OfferKey {
            node: node.id,
            document,
            point: view.point,
            observation: view.observation,
            pixel: view.pixel.map(f64::to_bits),
        };
        if self.offer_crops.get(&key).is_none_or(Crop::asks_again) {
            let name = format!(
                "measurement_offer_{:?}_{}_{}_{:.3}_{:.3}",
                node.id, view.point, view.observation, view.pixel[0], view.pixel[1]
            );
            let square = Some((view.point, view.observation));
            if let Some(crop) = endpoint_crop(
                ui.ctx(),
                state,
                node,
                view.image,
                view.pixel,
                square,
                name,
                &self.regions,
                self.offer_needs.entry(key).or_default(),
            ) {
                self.offer_needs.remove(&key);
                self.offer_crops.insert(key, crop);
            } else if matches!(self.offer_crops.get(&key), Some(Crop::Building)) {
                // Its mipmap is made and its tiles are loading.
                self.offer_crops.remove(&key);
            }
        }
        let recon = node.recon();
        let mut targets: Vec<egui::Response> = Vec::new();
        ui.horizontal(|ui| {
            targets.push(show_crop(
                ui,
                recon,
                view.image,
                self.offer_crops.get(&key),
                OFFER_CROP_SIDE,
            ));
            ui.vertical(|ui| {
                targets.push(
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(distance::image_name(recon, view.image)).strong(),
                        )
                        .sense(egui::Sense::click())
                        .truncate(),
                    ),
                );
                targets.push(
                    ui.add(
                        egui::Label::new(format!("({:.1}, {:.1})", view.pixel[0], view.pixel[1]))
                            .sense(egui::Sense::click()),
                    ),
                );
                let at_infinity = node
                    .edited()
                    .point(view.point)
                    .is_some_and(|p| p.point().w == 0.0);
                targets.push(
                    ui.add(
                        egui::Label::new(offer_readings_text(view, at_infinity, unit_of(node)))
                            .sense(egui::Sense::click()),
                    )
                    .on_hover_text(
                        "\u{2113}: how closely this observation fixes the patch on the \
                         surface, its self-similarity length on the patch. \u{03b8}: the angle \
                         it sees the patch at, 0\u{00b0} facing it. Smaller is sharper on both.",
                    ),
                );
                if let Some(mark) = offer_mark(node, view) {
                    targets.push(
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(mark).color(ui.visuals().warn_fg_color),
                            )
                            .sense(egui::Sense::click()),
                        )
                        .on_hover_text(
                            "Another patch holds this pixel in that photograph, or ends \
                             nearer it, so the endpoint would land on a different point \
                             there, or on none.",
                        ),
                    );
                }
            });
        });
        self.offer_rows
            .push((targets[1].rect, view.image, view.pixel));
        targets.iter().any(egui::Response::clicked)
    }

    /// No annotation selected: one line saying so, then the reconstruction's
    /// annotations, its distances and then its edges, each as a link that
    /// selects it, so the panel is usable without the Scene tree. The lists
    /// scroll, so a long list of distances does not put the edges out of
    /// reach.
    fn show_empty_state(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        rows: &[DistanceRow],
        resolved: &[ResolvedDistanceMeasurement],
        response: &mut AnnotationViewResponse,
    ) {
        let edges = crate::annotations::edge::edge_rows(node.edited().annotations());
        egui::ScrollArea::vertical()
            .id_salt("annotation_view_empty")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.label(NOTHING_SELECTED);
                if rows.is_empty() && edges.is_empty() {
                    ui.weak(format!("{} stores no annotations.", node.label));
                    return;
                }
                if !rows.is_empty() {
                    ui.add_space(4.0);
                    ui.weak(format!("The distances {} stores:", node.label));
                }
                let unit = node.recon().metadata.world_space_unit.as_deref();
                for (index, row) in rows.iter().enumerate() {
                    let Some(reading) = resolved.get(index) else {
                        continue;
                    };
                    let measurement = DistanceRef::new(node.id, index);
                    let link = ui.link(distance::row_text(measurement, row, reading, unit));
                    self.links.push(link.rect);
                    if link.clicked() {
                        response.select_annotation = Some(measurement.into());
                        response.click = Click::now(ui);
                    }
                }
                self.show_annotation_links(ui, node, &edges, response);
            });
    }

    /// Cut the pictures of the endpoint `block` shows when they are not held
    /// for `key` yet: its crop once the photograph tiles it needs are there,
    /// and its point's stored patch.
    ///
    /// Tiles still loading leave nothing held, so the next frame asks again;
    /// [`crate::state::read_peeked`] repaints when they land. A crop held as
    /// unreadable is cut again on every frame ([`UNREADABLE_CROP`]), and
    /// keeps what it shows until the new cut is done.
    fn ensure_pictures(
        &mut self,
        ctx: &egui::Context,
        state: &AppState,
        block: &EndpointBlock<'_>,
        key: PictureKey,
    ) {
        if self
            .pictures
            .get(&key)
            .is_some_and(|pictures| !pictures.crop.asks_again())
        {
            return;
        }
        let square = block.resolution.as_ref().ok().map(|resolution| {
            let chosen = resolution.chosen();
            (chosen.point, chosen.observation)
        });
        let name = format!(
            "measurement_crop_{:?}_{}_{}",
            block.node.id,
            block.texture_stem(),
            block.side.letter()
        );
        let Some(crop) = endpoint_crop(
            ctx,
            state,
            block.node,
            block.image,
            block.pixel,
            square,
            name,
            &self.regions,
            self.picture_needs.entry(key).or_default(),
        ) else {
            // A crop whose mipmap is made and whose tiles are loading is
            // drawn loading, not with the spinner it waited under.
            if self
                .pictures
                .get(&key)
                .is_some_and(|pictures| matches!(pictures.crop, Crop::Building))
            {
                self.pictures.remove(&key);
            }
            return;
        };
        self.picture_needs.remove(&key);
        if let Some(held) = self.pictures.get_mut(&key) {
            // A crop asked again because its photograph could not be read or
            // was waiting for its mipmap: the patch is the one already
            // uploaded.
            held.crop = crop;
            return;
        }
        let patch = block.resolution.as_ref().ok().and_then(|resolution| {
            let view = block.node.edited().point(resolution.chosen().point)?;
            let image = crate::patch_pictures::stored_patch_image(view.patch_bitmap()?)?;
            Some(ctx.load_texture(
                format!(
                    "measurement_patch_{:?}_{}_{}",
                    key.node,
                    block.texture_stem(),
                    block.side.letter()
                ),
                image,
                egui::TextureOptions::NEAREST,
            ))
        });
        self.pictures.insert(key, EndpointPictures { crop, patch });
    }
}

/// Which measurement an endpoint block is a block of, which says where its
/// gestures go.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    /// A stored row: the read-only mode.
    Stored(DistanceRef),
    /// The focused item on this node's bench: the edited mode.
    Item(ReconId),
}

/// One placed endpoint, with what the version makes of it.
struct Endpoint {
    image: u32,
    pixel: [f64; 2],
    resolution: Result<EndpointResolution, EndpointRefusal>,
}

/// What the panel calls a measurement in a hover text.
const MEASUREMENT_NOUN: &str = "measurement";

/// The *Edit* box, Track View's, with the same meaning: ticked exactly when
/// the focused item is an annotation on `id`'s bench, which `editing` gives
/// the noun of.
///
/// A tick puts the selected annotation on the bench and focuses it, or focuses
/// its item where it is on the bench already; with none selected it focuses
/// the most recent annotation item, of either kind, and with none of those it
/// is greyed naming the ways in. Only a tick that would put something on is
/// greyed by a task holding the node, since focusing and unfocusing push no
/// version.
fn show_edit_box(
    ui: &mut egui::Ui,
    state: &AppState,
    id: ReconId,
    editing: Option<&str>,
    selected: Option<AnnotationRef>,
    response: &mut AnnotationViewResponse,
) {
    let recent = state.most_recent_annotation_item();
    let refusal = if editing.is_some() {
        None
    } else {
        match selected {
            None => recent
                .is_none()
                .then(crate::bench::annotation::nothing_to_edit),
            Some(selected) => {
                if state.bench_item_from_annotation(selected).is_some() {
                    None
                } else {
                    state.busy_refusal(id)
                }
            }
        }
    };
    let hint = match (editing, selected, &recent) {
        (Some(noun), _, _) => format!(
            "Stop editing this {noun}: it stays on the bench, and the panel \
             shows the stored {noun} it came from, when it has one"
        ),
        (None, None, Some((_, label))) => format!("Edit {label} again"),
        (None, selected, _) => {
            let noun = match selected {
                Some(AnnotationRef::Edge(_)) => edge::EDGE_NOUN,
                Some(AnnotationRef::Distance(_)) | None => MEASUREMENT_NOUN,
            };
            format!("Put the selected {noun} on the bench and edit it")
        }
    };
    let mut checked = editing.is_some();
    let checkbox = ui.add_enabled(
        refusal.is_none(),
        egui::Checkbox::new(&mut checked, EDIT_LABEL),
    );
    let checkbox = match &refusal {
        Some(why) => checkbox.on_disabled_hover_text(why),
        None => checkbox.on_hover_text(hint),
    };
    if checkbox.changed() {
        response.set_edit = Some((id, checked));
    }
}

/// A toolbar button: enabled with `hint` as its hover text, or greyed with
/// the refusal as its hover text. Whether it was clicked.
fn entry(ui: &mut egui::Ui, text: &str, refusal: Option<String>, hint: &str) -> bool {
    let button = egui::Button::new(text);
    match refusal {
        None => ui.add(button).on_hover_text(hint).clicked(),
        Some(why) => {
            ui.add_enabled(false, button).on_disabled_hover_text(why);
            false
        }
    }
}

/// What an endpoint block that is not placed says to do: the two menus whose
/// *Set Endpoint … Here* places it.
pub(crate) fn place_instruction(side: EndpointSide) -> String {
    format!(
        "Right-click a pixel in Image Detail, or a point in the 3D view, and choose {}.",
        crate::bench::annotation::distance::set_endpoint_here_label(side)
    )
}

/// What a read-only block for a stored endpoint that is not placed says to
/// do: put the measurement on the bench, where the endpoint can be placed.
pub(crate) const PLACE_ON_BENCH: &str =
    "Tick Edit to put the measurement on the bench, where the endpoint can be placed.";

/// An endpoint that is not placed, in a block `width` points wide: a block
/// saying so and how to place it ([`place_instruction`] in the edited mode,
/// `editing`, and [`PLACE_ON_BENCH`] for a stored measurement), with *Switch
/// image…* greyed in the edited mode (`switch`).
fn show_unplaced(
    ui: &mut egui::Ui,
    width: f32,
    side: EndpointSide,
    editing: bool,
    switch: Option<Option<String>>,
) -> BlockDrawn {
    let mut button = None;
    let mut targets = Vec::new();
    let frame = egui::Frame::group(ui.style());
    let inner = width - frame.total_margin().sum().x;
    let frame = frame.show(ui, |ui| {
        ui.set_width(inner);
        ui.set_max_width(inner);
        targets.push(
            ui.add(
                egui::Label::new(egui::RichText::new(side.letter()).strong())
                    .sense(egui::Sense::click()),
            ),
        );
        targets.push(
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("Endpoint {} is not placed.", side.letter()))
                        .color(ui.visuals().weak_text_color()),
                )
                .sense(egui::Sense::click()),
            ),
        );
        // In a layout of its own that does not justify: a block in one of two
        // columns is laid out justified, and a label there spreads each
        // wrapped line to the column's width with wide gaps between its words.
        targets.push(
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                let instruction = if editing {
                    place_instruction(side)
                } else {
                    PLACE_ON_BENCH.to_string()
                };
                ui.add(egui::Label::new(instruction).sense(egui::Sense::click()))
            })
            .inner,
        );
        if let Some(refusal) = &switch {
            button = Some(switch_button(ui, refusal.clone()));
        }
    });
    let refusal = switch.flatten();
    let mut menu_entry = None;
    if button.is_some() {
        for target in &targets {
            switch_menu(target, refusal.clone(), &mut menu_entry);
        }
    }
    BlockDrawn {
        rect: frame.response.rect,
        name: targets[0].rect,
        switch_button: button,
        switch_refusal: refusal,
        open_switch: false,
        menu_entry,
    }
}

/// What the edited mode adds to the endpoint blocks: the item they show, its
/// label on the bench, and why a step on it would be refused
/// (`AppState::bench_edit_refusal`).
struct ItemEdit<'a> {
    label: &'a str,
    item: &'a Arc<EditableMeasurement>,
    refusal: Option<String>,
}

/// What drawing one endpoint block left: where it and its name line were
/// drawn, its *Switch image…* button in the edited mode with the refusal it
/// was greyed with, and whether its right-click menu asked for the popup.
struct BlockDrawn {
    rect: Rect,
    name: Rect,
    switch_button: Option<egui::Response>,
    switch_refusal: Option<String>,
    open_switch: bool,
    /// Where the right-click menu's *Switch Image…* was drawn, while it is
    /// open.
    menu_entry: Option<Rect>,
}

/// Why *Switch image…* is greyed for endpoint `side`, or `None`: a step on
/// the item refused (`bench_refusal`, a task holding the node or a view-only
/// bench), the endpoint not placed (`resolution` is `None`), or the endpoint
/// refused by the resolver, in which case no square names a place for other
/// images to show.
pub(crate) fn switch_refusal(
    bench_refusal: Option<&str>,
    side: EndpointSide,
    resolution: Option<&Result<EndpointResolution, EndpointRefusal>>,
) -> Option<String> {
    if let Some(why) = bench_refusal {
        return Some(why.to_string());
    }
    let letter = side.letter();
    match resolution {
        None => Some(format!(
            "Endpoint {letter} is not placed, so it has no image to switch from."
        )),
        Some(Err(refusal)) => Some(format!(
            "Endpoint {letter} has no position, so no other image can be offered: {refusal}."
        )),
        Some(Ok(_)) => None,
    }
}

/// What the *Switch image…* popup says its rows are, for an endpoint resolved
/// to `chosen`: an extrapolated place is on no patch.
fn switch_introduction(chosen: Option<&EndpointCandidate>) -> String {
    let past = match chosen.and_then(|c| c.extrapolated_from) {
        None => " on the surface",
        Some(ExtrapolatedFrom::PatchPlane) => ", past the patch's border",
        Some(ExtrapolatedFrom::MeasuredSurface { .. }) => {
            ", past the edge of the patch's measured surface"
        }
    };
    format!(
        "Each row is the same place{past}, seen in another photograph. Click one to move the \
         endpoint there."
    )
}

/// An endpoint block's *Switch image…* button, greyed with `refusal` as its
/// hover text where there is one.
fn switch_button(ui: &mut egui::Ui, refusal: Option<String>) -> egui::Response {
    let enabled = refusal.is_none();
    let button = ui.add_enabled(enabled, egui::Button::new(SWITCH_LABEL).small());
    match refusal {
        Some(why) => button.on_disabled_hover_text(why),
        None => button.on_hover_text("Move this endpoint to the same place in another photograph"),
    }
}

/// The right-click menu of an endpoint block's `target`, which selects
/// nothing (G3): *Switch Image…*, greyed with `refusal`. Whether the entry was
/// clicked; where it was drawn, while the menu is open, goes in `drawn`.
fn switch_menu(target: &egui::Response, refusal: Option<String>, drawn: &mut Option<Rect>) -> bool {
    let mut asked = false;
    crate::context_menu::on_secondary_click(target).show(|ui| {
        let entry = ui.add_enabled(refusal.is_none(), egui::Button::new(SWITCH_ENTRY));
        *drawn = Some(entry.rect);
        let entry = match &refusal {
            Some(why) => entry.on_disabled_hover_text(why),
            None => entry,
        };
        if entry.clicked() {
            asked = true;
            ui.close();
        }
    });
    asked
}

/// The readings line of a popup row: `ℓ` in the file's unit, scene units, or
/// degrees for a point at infinity, and the viewing angle.
pub(crate) fn offer_readings_text(
    view: &EndpointView,
    at_infinity: bool,
    unit: Option<&str>,
) -> String {
    let length = match view.localization {
        None => "\u{2113} not read".to_string(),
        Some(l) if at_infinity => format!("\u{2113} {}\u{00b0}", distance::significant(l, 3)),
        Some(l) => format!(
            "\u{2113} {} {}",
            distance::significant(l, 3),
            unit.unwrap_or("su")
        ),
    };
    let angle = view
        .viewing_angle_deg
        .map_or("\u{03b8} unknown".to_string(), |a| {
            format!("\u{03b8} {a:.1}\u{00b0}")
        });
    format!("{length}  {angle}")
}

/// The mark of a popup row whose pixel resolves elsewhere: the point the
/// endpoint would land on there, or that it would have no position.
pub(crate) fn offer_mark(node: &SceneNode, view: &EndpointView) -> Option<String> {
    if !view.resolves_elsewhere() {
        return None;
    }
    Some(match view.resolves_to {
        Some(point) => format!(
            "\u{26a0} resolves to point {} there",
            crate::scene::point_id(node, point as usize)
        ),
        None => "\u{26a0} no position there".to_string(),
    })
}

/// The file's unit as a length unit name, or `None` for scene units.
fn unit_of(node: &SceneNode) -> Option<&str> {
    node.recon()
        .metadata
        .world_space_unit
        .as_deref()
        .filter(|u| LengthUnit::from_name(u).is_some())
}

/// The start of the edited mode's header: the item's bench label and node,
/// and where it came from. The label and stated distance fields follow
/// ([`AnnotationView::show_header_fields`]), then the median line
/// ([`show_item_comparison`]).
fn show_item_origin(ui: &mut egui::Ui, node: &SceneNode, label: &str, origin: Option<u32>) {
    let from = origin.map(|index| DistanceRef::new(node.id, index as usize));
    show_bench_origin(ui, node, label, from.map(DistanceRef::title));
}

/// An item's label on the bench, its node, and what its commit does to the
/// stored row it came from, titled `from`, or with none.
fn show_bench_origin(ui: &mut egui::Ui, node: &SceneNode, label: &str, from: Option<String>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(label).strong());
        ui.weak("on the bench of");
        ui.label(&node.label);
    });
    ui.weak(match from {
        Some(title) => format!("From {title}: Commit replaces it"),
        None => "From no stored row: Commit adds it as a new row".to_string(),
    });
}

/// The end of the edited mode's header: the median line, which compares the
/// item with the stored measurements other than its origin.
fn show_item_comparison(
    ui: &mut egui::Ui,
    row: &DistanceRow,
    comparison: impl FnOnce() -> Option<distance::ScaleComparison>,
) {
    if let Some(line) = comparison() {
        ui.label(distance::scale_comparison_text(&line, row.unit))
            .on_hover_text(
                "The median of the scales this measurement and the other stored ones imply, \
                 and how far this one's is from it. su: one unit of the reconstruction's own \
                 coordinates.",
            );
    }
}

/// A stored row's title and the reconstruction that stores it: `Distance #2
/// in dino`.
fn show_title(ui: &mut egui::Ui, title: &str, node: &SceneNode) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(title).strong());
        ui.weak("in");
        ui.label(&node.label);
    });
}

/// The header: the kind, index and reconstruction, the label, the stated
/// distance, and the line comparing this measurement with the others of its
/// kind.
fn show_header(
    ui: &mut egui::Ui,
    node: &SceneNode,
    measurement: DistanceRef,
    row: &DistanceRow,
    rows: &[DistanceRow],
    resolved: &[ResolvedDistanceMeasurement],
) {
    show_title(ui, &measurement.title(), node);
    if row.label.is_empty() {
        ui.weak("No label");
    } else {
        ui.label(format!("Label: {}", row.label));
    }
    match row.stated_text() {
        Some(stated) => {
            ui.label(format!("Stated distance: {stated}"));
        }
        None => {
            ui.weak(distance::NO_STATED_DISTANCE);
        }
    }
    if let Some(line) = distance::scale_comparison(rows, resolved, measurement.index()) {
        ui.label(distance::scale_comparison_text(&line, row.unit))
            .on_hover_text(
                "The median of the scales the measurements with a reading imply, and how far \
             this one's is from it. su: one unit of the reconstruction's own coordinates.",
            );
    }
}

/// The result block: exactly one of the results.
fn show_result(
    ui: &mut egui::Ui,
    row: &DistanceRow,
    resolved: &ResolvedDistanceMeasurement,
    unit: Option<&str>,
) {
    ui.label(egui::RichText::new("Result").strong());
    for line in result_lines(row, resolved, unit) {
        match line {
            ResultLine::Text(text) => {
                ui.label(text);
            }
            ResultLine::Hovered(text, hover) => {
                ui.label(text).on_hover_text(hover);
            }
        }
    }
}

/// One line of the result block, with the hover text it carries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResultLine {
    Text(String),
    Hovered(String, String),
}

impl ResultLine {
    /// The line's text.
    #[cfg(test)]
    pub(crate) fn text(&self) -> &str {
        match self {
            ResultLine::Text(text) | ResultLine::Hovered(text, _) => text,
        }
    }
}

/// The lines of the result block.
pub(crate) fn result_lines(
    row: &DistanceRow,
    resolved: &ResolvedDistanceMeasurement,
    world_space_unit: Option<&str>,
) -> Vec<ResultLine> {
    let unit = row.unit.name();
    match distance::distance_result(row, resolved, world_space_unit) {
        DistanceResult::WithUnit {
            reconstructed,
            error,
            error_percent,
            implied_scale,
        } => {
            let words = if error >= 0.0 {
                format!(
                    "the reconstruction is {} {unit} longer than the stated distance",
                    distance::significant(error.abs(), 3)
                )
            } else {
                format!(
                    "the reconstruction is {} {unit} shorter than the stated distance",
                    distance::significant(error.abs(), 3)
                )
            };
            vec![
                ResultLine::Text(format!(
                    "Reconstructed: {} {unit}",
                    distance::significant(reconstructed, 4)
                )),
                ResultLine::Hovered(
                    format!(
                        "Error: {} {unit} ({}%)",
                        signed_significant(error, 3),
                        distance::signed(error_percent, 2)
                    ),
                    format!("Reconstructed minus stated: {words}"),
                ),
                ResultLine::Hovered(
                    format!(
                        "Implied scale: {}{}",
                        distance::significant(implied_scale, 5),
                        "\u{00d7}"
                    ),
                    "Stated over reconstructed: the factor the reconstruction's lengths \
                     would be scaled by to agree with this measurement"
                        .to_string(),
                ),
            ]
        }
        DistanceResult::SceneUnits {
            scene_distance,
            unit_per_scene_unit,
        } => vec![
            ResultLine::Hovered(
                format!(
                    "Reconstructed: {} su",
                    distance::significant(scene_distance, 4)
                ),
                "su: the reconstruction declares no unit, so its lengths are in scene units"
                    .to_string(),
            ),
            ResultLine::Hovered(
                format!(
                    "Implied scale: 1 su = {} {unit}",
                    distance::significant(unit_per_scene_unit, 4)
                ),
                "What Scale to Median Measurement and sfm xform \
                 --scale-to-median-measurement would apply were this the only measurement"
                    .to_string(),
            ),
        ],
        DistanceResult::AtInfinity(side) => vec![ResultLine::Text(format!(
            "No distance: endpoint {} lies on a point at infinity.",
            side.letter()
        ))],
        DistanceResult::Refused(side) => vec![ResultLine::Text(format!(
            "No distance: endpoint {} has no 3D position.",
            side.letter()
        ))],
        DistanceResult::NotPlaced(side) => vec![ResultLine::Text(format!(
            "No distance: endpoint {} is not placed.",
            side.letter()
        ))],
        DistanceResult::Unstated {
            reconstructed,
            unit: Some(unit),
        } => vec![ResultLine::Text(format!(
            "Reconstructed: {}",
            distance::unstated_text(reconstructed, Some(unit), 4)
        ))],
        DistanceResult::Unstated {
            reconstructed,
            unit: None,
        } => vec![ResultLine::Hovered(
            format!(
                "Reconstructed: {}",
                distance::unstated_text(reconstructed, None, 4)
            ),
            "su: the reconstruction declares no unit, so its lengths are in scene units"
                .to_string(),
        )],
    }
}

/// `value` with `digits` significant digits and its sign, the minus as
/// [`MINUS`].
fn signed_significant(value: f64, digits: i32) -> String {
    let text = distance::significant(value.abs(), digits);
    if value < 0.0 {
        format!("{MINUS}{text}")
    } else {
        format!("+{text}")
    }
}

/// One endpoint block's inputs.
struct EndpointBlock<'a> {
    node: &'a SceneNode,
    target: Target,
    image: u32,
    pixel: [f64; 2],
    side: EndpointSide,
    resolution: &'a Result<EndpointResolution, EndpointRefusal>,
    selected: bool,
    unit: Option<&'a str>,
    /// In the edited mode, *Switch image…* with the refusal it is greyed
    /// with, if any; `None` for a stored measurement, which has no steps.
    switch: Option<Option<String>>,
}

impl EndpointBlock<'_> {
    /// What the block's textures are named by: the endpoint's image and
    /// pixel, which is all its pictures are cut from.
    fn texture_stem(&self) -> String {
        format!("{}_{:.3}_{:.3}", self.image, self.pixel[0], self.pixel[1])
    }

    /// Draw the block, `width` points wide with its frame, and report its
    /// gestures into `response`. In the edited mode (`fields`) the image name
    /// is a drop-down of the reconstruction's images and the pixel is two
    /// number fields ([`Self::show_fields`]).
    ///
    /// Every line wraps inside the block's width, so a long one, such as the
    /// position, never reaches into the block beside it.
    fn show(
        &self,
        ui: &mut egui::Ui,
        width: f32,
        pictures: Option<&EndpointPictures>,
        fields: Option<BlockFields<'_>>,
        response: &mut AnnotationViewResponse,
    ) -> BlockDrawn {
        let visuals = ui.visuals().clone();
        let frame = if self.selected {
            egui::Frame::group(ui.style())
                .fill(visuals.selection.bg_fill.gamma_multiply(0.35))
                .stroke(visuals.selection.stroke)
        } else {
            egui::Frame::group(ui.style())
        };
        let recon = self.node.recon();
        let image = self.image;
        let [x, y] = self.pixel;
        let mut targets: Vec<egui::Response> = Vec::new();
        let mut name_rect = Rect::NOTHING;
        let mut button = None;
        let inner = width - frame.total_margin().sum().x;
        let drawn = frame.show(ui, |ui| {
            ui.set_width(inner);
            ui.set_max_width(inner);
            match fields {
                None => {
                    let name = ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{}  {}",
                                self.side.letter(),
                                distance::image_name(recon, image)
                            ))
                            .strong(),
                        )
                        .sense(egui::Sense::click())
                        .truncate(),
                    );
                    name_rect = name.rect;
                    targets.push(name);
                    targets.push(ui.add(
                        egui::Label::new(format!("({x:.1}, {y:.1})")).sense(egui::Sense::click()),
                    ));
                }
                Some(fields) => {
                    let letter = self.show_fields(ui, fields, response);
                    name_rect = letter.rect;
                    targets.push(letter);
                }
            }
            if let Some(refusal) = &self.switch {
                button = Some(switch_button(ui, refusal.clone()));
            }
            ui.horizontal_wrapped(|ui| {
                targets.push(show_crop(
                    ui,
                    recon,
                    image,
                    pictures.map(|p| &p.crop),
                    CROP_SIDE.min(ui.available_width()),
                ));
                if let Some(patch) = pictures.and_then(|p| p.patch.as_ref()) {
                    targets.push(self.show_patch(ui, patch));
                }
            });
            self.show_resolution(ui, response);
        });
        let refusal = self.switch.clone().flatten();
        let mut open_switch = false;
        let mut menu_entry = None;
        if button.is_some() {
            for target in &targets {
                open_switch |= switch_menu(target, refusal.clone(), &mut menu_entry);
            }
        }
        let hovered = targets.iter().any(egui::Response::hovered);
        if hovered {
            response.hovered_image = Some(ImageRef::new(self.node.id, image as usize));
        }
        if targets.iter().any(egui::Response::clicked) {
            response.click = Click::now(ui);
            match self.target {
                Target::Stored(measurement) => {
                    response.select_vertex = Some((measurement.into(), self.side.index()))
                }
                Target::Item(id) => response.select_item_vertex = Some((id, self.side.index())),
            }
        }
        // A Ctrl double-click is two Ctrl-clicks, and looks through nothing
        // (G1).
        if targets.iter().any(egui::Response::double_clicked) && !Click::now(ui).toggles() {
            match self.target {
                Target::Stored(measurement) => {
                    response.look_through = Some((measurement, self.side))
                }
                Target::Item(id) => response.look_through_item = Some((id, self.side)),
            }
        }
        BlockDrawn {
            rect: drawn.response.rect,
            name: name_rect,
            switch_button: button,
            switch_refusal: refusal,
            open_switch,
            menu_entry,
        }
    }
}

/// A crop cell `side` points square of image `image`, with its hover view: the
/// photograph's full name, the crop in context with the square's outline and
/// the cross, and the caption. Used by an endpoint block and by each row of
/// the *Switch image…* popup.
fn show_crop(
    ui: &mut egui::Ui,
    recon: &sfmtool_core::SfmrReconstruction,
    image: u32,
    crop: Option<&Crop>,
    side: f32,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
    let full_name = distance::image_name(recon, image);
    match crop {
        Some(Crop::Ready {
            cell,
            context,
            caption,
        }) => {
            cell.paint_cell(&painter, rect);
            paint_cross(&painter, cell.keypoint_in(rect));
            let context = context.as_ref();
            response.on_hover_ui(|ui| {
                ui.label(egui::RichText::new(&full_name).strong());
                if let Some(context) = context {
                    let bounds = Rect::from_min_size(
                        Pos2::ZERO,
                        egui::vec2(CONTEXT_HOVER_SIDE, CONTEXT_HOVER_SIDE),
                    );
                    let (view, _) =
                        ui.allocate_exact_size(context.fitted(bounds).size(), egui::Sense::hover());
                    let painter = ui.painter_at(view);
                    let halo = Stroke::new(3.0, Color32::from_black_alpha(170));
                    context.paint_cell_with(
                        &painter,
                        view,
                        Color32::WHITE,
                        &[halo, Stroke::new(1.5, outline_color())],
                    );
                    paint_cross(&painter, context.keypoint_in(view));
                }
                ui.set_max_width(CONTEXT_HOVER_SIDE);
                ui.label(caption);
            })
        }
        Some(Crop::Building) => {
            crate::patch_pictures::paint_building_mipmap(ui, rect);
            response.on_hover_text(format!(
                "{full_name}\n{}",
                crate::state::BUILDING_MIPMAP_LABEL
            ))
        }
        Some(Crop::Absent(why)) => {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "no crop",
                egui::FontId::proportional(11.0),
                ui.visuals().weak_text_color(),
            );
            response.on_hover_text(format!("{full_name}\n{why}"))
        }
        None => {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "loading…",
                egui::FontId::proportional(11.0),
                ui.visuals().weak_text_color(),
            );
            response.on_hover_text(format!("{full_name}\nThe photograph is being read"))
        }
    }
}

/// What the edited mode hands an endpoint block for its fields: the item, by
/// its label on the bench, why a step on it would be refused, which greys
/// them, and what the block keeps between frames.
struct BlockFields<'a> {
    item: &'a str,
    refusal: Option<&'a str>,
    kept: &'a mut EndpointFields,
}

impl EndpointBlock<'_> {
    /// The edited mode's first two lines of a block: the endpoint's letter,
    /// the block's click target on that line, beside a drop-down of the
    /// reconstruction's images, then the pixel as two number fields, `x` and
    /// `y`. The letter's response comes back.
    ///
    /// Picking another image in the drop-down is one step that sets the image
    /// and the pixel the endpoint holds. A pixel field commits as the header's
    /// fields do ([`draft_field`]), as one step that sets the image the
    /// endpoint holds and the pixel with that coordinate typed. Text that is
    /// not a finite number asks for no step and is reported as a refusal.
    /// Both are greyed, with the step's refusal as hover text, while a step
    /// on the item would be refused.
    fn show_fields(
        &self,
        ui: &mut egui::Ui,
        fields: BlockFields<'_>,
        response: &mut AnnotationViewResponse,
    ) -> egui::Response {
        let BlockFields {
            item,
            refusal,
            kept,
        } = fields;
        let recon = self.node.recon();
        let side = self.side;
        let set = |image: u32, pixel: [f64; 2]| crate::bench::annotation::distance::EndpointSet {
            node: self.node.id,
            item: item.to_string(),
            side,
            image,
            pixel,
        };
        let letter = ui
            .horizontal(|ui| {
                let letter = ui.add(
                    egui::Label::new(egui::RichText::new(side.letter()).strong())
                        .sense(egui::Sense::click()),
                );
                let mut chosen = None;
                let width = (ui.available_width() - 8.0).max(80.0);
                let combo = ui
                    .add_enabled_ui(refusal.is_none(), |ui| {
                        egui::ComboBox::from_id_salt(("measurement_endpoint_image", side.index()))
                            .selected_text(distance::image_name(recon, self.image))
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
                crate::widget_name::set_widget_name(&combo, image_field_name(side));
                kept.image_rect = Some(combo.rect);
                match refusal {
                    Some(why) => {
                        combo.on_disabled_hover_text(why);
                    }
                    None => {
                        combo.on_hover_text(
                            "The photograph this endpoint is in. Picking another keeps the \
                             pixel, which has to be inside that photograph.",
                        );
                    }
                }
                if let Some(image) = chosen.filter(|&image| image != self.image) {
                    response.set_endpoint = Some(set(image, self.pixel));
                }
                letter
            })
            .inner;
        // Each axis's letter and field stay together, and `y` goes under `x`
        // where the block is too narrow for both on one line. Each pair is
        // laid out at its own width, since a row the wrapping line hands the
        // rest of its width to never wraps.
        ui.horizontal_wrapped(|ui| {
            let font = egui::TextStyle::Body.resolve(ui.style());
            for axis in PixelAxis::BOTH {
                let value = pixel_text(self.pixel[axis.index()]);
                let hint = format!(
                    "The endpoint's {} pixel coordinate. Enter or clicking elsewhere sets it; \
                     Escape puts it back.",
                    axis.letter()
                );
                let width = pixel_field_width(ui, &value);
                let letter = ui.fonts_mut(|fonts| {
                    fonts
                        .layout_no_wrap(axis.letter().to_string(), font.clone(), Color32::WHITE)
                        .size()
                        .x
                });
                // As tall as the field: a line of text with `TextEdit`'s
                // default margin of 2 points above and below, so two pairs
                // on one line sit level.
                let field_height = ui.fonts_mut(|fonts| fonts.row_height(&font)) + 4.0;
                let pair = egui::vec2(
                    letter + ui.spacing().item_spacing.x + width,
                    field_height.max(ui.spacing().interact_size.y),
                );
                let (committed, rect) = ui
                    .allocate_ui_with_layout(
                        pair,
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.label(axis.letter());
                            draft_field(
                                ui,
                                &mut kept.drafts[axis.index()],
                                DraftField {
                                    item,
                                    value: &value,
                                    refusal,
                                    empty: "",
                                    hint: &hint,
                                    width,
                                    name: pixel_field_name(side, axis),
                                },
                            )
                        },
                    )
                    .inner;
                kept.pixel_rects[axis.index()] = Some(rect);
                let Some(text) = committed else {
                    continue;
                };
                match text.trim().parse::<f64>().ok().filter(|v| v.is_finite()) {
                    Some(coordinate) => {
                        let mut pixel = self.pixel;
                        pixel[axis.index()] = coordinate;
                        response.set_endpoint = Some(set(self.image, pixel));
                    }
                    None => {
                        response.endpoint_refused = Some(format!(
                            "Cannot move endpoint {} of {item}: \"{text}\" is not a number.",
                            side.letter()
                        ));
                    }
                }
            }
        });
        letter
    }

    /// The chosen point's stored patch, with a cross at the endpoint's texel, or
    /// with none where the endpoint was extrapolated past the patch's border.
    fn show_patch(&self, ui: &mut egui::Ui, patch: &egui::TextureHandle) -> egui::Response {
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(PATCH_SIDE, PATCH_SIDE), egui::Sense::click());
        let painter = ui.painter_at(rect);
        painter.image(
            patch.id(),
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        let chosen = self.resolution.as_ref().ok().map(|r| r.chosen());
        let cross = chosen.and_then(cross_texel);
        if let Some(texel) = cross {
            painter_cross_at_texel(&painter, rect, texel);
        }
        response.on_hover_text(
            match (chosen.and_then(distance::extrapolated_text), cross) {
                (None, _) => {
                    "The point's stored patch, with a cross at the place on it the endpoint names"
                        .to_string()
                }
                (Some(past), Some(_)) => format!(
                    "The point's stored patch, with a cross at the endpoint's place. The endpoint \
                     is {past}"
                ),
                (Some(past), None) => format!(
                    "The point's stored patch. The endpoint is {past}, so no cross marks it here"
                ),
            },
        )
    }

    /// How the endpoint was resolved: the point, the texel and the position,
    /// with the candidates where it was ranked; or why it has no position.
    fn show_resolution(&self, ui: &mut egui::Ui, response: &mut AnnotationViewResponse) {
        let resolution = match self.resolution {
            Ok(resolution) => resolution,
            Err(refusal) => {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!("No position: {refusal}."),
                );
                return;
            }
        };
        let chosen = resolution.chosen();
        let id = crate::scene::point_id(self.node, chosen.point as usize);
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(&id).monospace());
            if crate::track_view::header_buttons::copy_button(ui, "Copy Point ID") {
                ui.ctx().copy_text(id.clone());
            }
            if crate::track_view::header_buttons::goto_button(ui) {
                response.goto_point = Some(id.clone());
            }
        });
        let [s, t] = chosen.patch_coords;
        match distance::extrapolated_text(chosen) {
            None => {
                ui.label(format!("Texel (s, t): ({s:.3}, {t:.3})"));
            }
            Some(past) => {
                ui.label(format!("Place (s, t): ({s:.3}, {t:.3})"));
                ui.label(format!("Extrapolated: {past}"));
            }
        }
        match chosen.position {
            EndpointPosition::Finite { position } => {
                ui.label(format!("Position: {}", position_text(position, self.unit)));
            }
            EndpointPosition::AtInfinity { direction } => {
                ui.label(format!(
                    "Direction: ({:.4}, {:.4}, {:.4})",
                    direction[0], direction[1], direction[2]
                ));
                ui.label(
                    "This endpoint lies on a point at infinity, so no distance can be \
                     measured to it.",
                );
            }
        }
        match chosen.standing {
            CandidateStanding::Alone => {
                ui.weak("One patch holds the pixel.");
            }
            CandidateStanding::Nearest if resolution.candidates.len() == 1 => {
                ui.weak("No patch holds the pixel; one is near enough.");
            }
            _ => {
                egui::CollapsingHeader::new(if chosen.is_extrapolated() {
                    format!("Nearest of {} patches", resolution.candidates.len())
                } else {
                    format!("Chosen from {} patches", resolution.candidates.len())
                })
                .id_salt(("measurement_candidates", self.side.index()))
                .show(ui, |ui| {
                    for (i, candidate) in resolution.candidates.iter().enumerate() {
                        let id = crate::scene::point_id(self.node, candidate.point as usize);
                        let chosen = if i == resolution.chosen {
                            ", chosen"
                        } else {
                            ""
                        };
                        let past = distance::extrapolated_text(candidate)
                            .map_or(String::new(), |past| format!(", {past}"));
                        ui.label(format!(
                            "{id}  {}{past}{chosen}",
                            standing_text(candidate.standing)
                        ));
                    }
                });
            }
        }
    }
}

/// What a candidate's standing reads as in the candidates list: its cost and
/// its costliest term, or why it was left out.
pub(crate) fn standing_text(standing: CandidateStanding) -> String {
    match standing {
        CandidateStanding::Alone => "alone".to_string(),
        CandidateStanding::Nearest => "nearest".to_string(),
        CandidateStanding::Ranked(cost) => {
            let costliest = cost
                .ln_parts()
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or("none", |(term, _)| term.name());
            format!(
                "cost {}, costliest term {costliest}",
                distance::significant(cost.cost, 3)
            )
        }
        CandidateStanding::Excluded(why) => format!("excluded: {}", why.name().replace('_', " ")),
    }
}

/// A position in the file's unit, or in scene units where it declares none.
pub(crate) fn position_text(position: [f64; 3], unit: Option<&str>) -> String {
    let unit = unit
        .filter(|u| LengthUnit::from_name(u).is_some())
        .unwrap_or("su");
    format!(
        "({}, {}, {}) {unit}",
        distance::significant(position[0], 4),
        distance::significant(position[1], 4),
        distance::significant(position[2], 4)
    )
}

/// The colour a crop's square is outlined in.
fn outline_color() -> Color32 {
    Color32::from_rgb(120, 200, 255)
}

/// A cross at `at`: two light strokes over wider dark ones, so it reads over
/// a bright photograph and a dark one alike.
fn paint_cross(painter: &egui::Painter, at: Pos2) {
    let arm = 6.0;
    let halo = Stroke::new(3.0, Color32::from_black_alpha(190));
    let light = Stroke::new(1.5, Color32::from_rgb(255, 80, 80));
    for stroke in [halo, light] {
        painter.line_segment(
            [at - egui::vec2(arm, 0.0), at + egui::vec2(arm, 0.0)],
            stroke,
        );
        painter.line_segment(
            [at - egui::vec2(0.0, arm), at + egui::vec2(0.0, arm)],
            stroke,
        );
    }
}

/// The texel of its point's patch a cross marks `candidate` at, or `None` where
/// it was extrapolated past the patch's border. Over a hole of a measured
/// surface, inside the border, it is marked.
fn cross_texel(candidate: &EndpointCandidate) -> Option<[f64; 2]> {
    let [s, t] = candidate.patch_coords;
    (s.abs().max(t.abs()) <= 1.0).then_some([s, t])
}

/// A cross at texel `(s, t)` of a patch drawn over `rect`: `s` runs left to
/// right and `t` bottom to top, since a patch bitmap's rows step along `−v`.
fn painter_cross_at_texel(painter: &egui::Painter, rect: Rect, [s, t]: [f64; 2]) {
    let x = rect.left() + rect.width() * ((s as f32 + 1.0) / 2.0);
    let y = rect.top() + rect.height() * ((1.0 - t as f32) / 2.0);
    paint_cross(painter, Pos2::new(x, y));
}

/// The crop around pixel `pixel` of image `image`, or `None` while the
/// photograph tiles it needs are loading: an endpoint's, or a *Switch
/// image…* row's.
///
/// The crop and its hover view are cut together, by one render on a
/// photograph made of the tiles both need ([`crate::state::read_peeked`]),
/// which `needs` keeps between frames until it has run.
///
/// Where `square` names an observation (a point and its index in the
/// point's track), the crop is cut around that observation's square in the
/// image, as Track View's crop is cut around a row's square, with a cross at
/// the pixel. Where it is `None`, the endpoint does not resolve, and the crop
/// is a [`UNRESOLVED_CROP_PX`] square of the photograph centred on the pixel,
/// with no outline. `name` names its textures.
#[allow(
    clippy::too_many_arguments,
    reason = "what the crop is cut from, each read once"
)]
fn endpoint_crop(
    ctx: &egui::Context,
    state: &AppState,
    node: &SceneNode,
    image: u32,
    pixel: [f64; 2],
    square: Option<(u32, usize)>,
    name: String,
    regions: &PanelRegionPool,
    needs: &mut Vec<TileKey>,
) -> Option<Crop> {
    let recon = node.recon();
    let image = image as usize;
    if image >= recon.image_set.images.len() {
        return Some(Crop::Absent("The image is not in the reconstruction"));
    }
    let (outline, resolved) = endpoint_outline(node, image, pixel, square);
    let Some(path) = crate::state::photograph_path(recon, image) else {
        return Some(Crop::Absent(UNREADABLE_CROP));
    };
    let source = PhotographSource {
        cache: &state.photographs,
        requests: &state.photograph_requests,
        path: &path,
    };
    let pool = regions.pool();
    // Both pictures in one render, so a read that needs tiles not there yet
    // names the tiles of both and they are asked for together.
    let render = |src: &_| {
        let pictures = [
            crop::image(&outline, src, pool),
            crop::context(&outline, src, pool),
        ];
        let mut needed: Vec<TileKey> = Vec::new();
        for picture in &pictures {
            if let Err(PhotographReadError::NeedsTiles { keys }) = picture {
                for key in keys {
                    if !needed.contains(key) {
                        needed.push(*key);
                    }
                }
            }
        }
        if !needed.is_empty() {
            return Err(PhotographReadError::NeedsTiles { keys: needed });
        }
        Ok(pictures.map(|picture| {
            picture.ok().flatten().map(|mut picture| {
                if !resolved {
                    picture.outline.clear();
                }
                picture
            })
        }))
    };
    let [cell, context] = match crate::state::read_peeked(source, needs, ctx, render) {
        PeekedRead::Loading => return None,
        PeekedRead::Building => return Some(Crop::Building),
        PeekedRead::Read(Ok(pictures)) => pictures,
        PeekedRead::Read(Err(_)) | PeekedRead::Unreadable => {
            return Some(Crop::Absent(UNREADABLE_CROP))
        }
    };
    let Some(picture) = cell else {
        return Some(Crop::Absent(
            "The endpoint's place does not land in the photograph",
        ));
    };
    let [w, h] = picture.crop.size;
    let axes = |axis: Option<f64>| {
        axis.map_or("not all in this photograph".to_string(), |px| {
            format!("{px:.1} px")
        })
    };
    let caption = if resolved {
        format!(
            "\u{2022} Pixel: ({:.1}, {:.1}), at the cross\n\
             \u{2022} Crop: {w} x {h} px of the photograph\n\
             \u{2022} Patch: {} across, {} up",
            pixel[0],
            pixel[1],
            axes(picture.axes_px[0]),
            axes(picture.axes_px[1]),
        )
    } else {
        format!(
            "\u{2022} Pixel: ({:.1}, {:.1}), at the cross\n\
             \u{2022} Crop: {w} x {h} px of the photograph around it\n\
             \u{2022} No patch reaches the pixel",
            pixel[0], pixel[1],
        )
    };
    let cell = Box::new(DrawnCrop::new(
        ctx,
        picture,
        outline_color(),
        name.clone(),
        CELL_TEXTURE_OPTIONS,
    ));
    let context = context.map(|picture| {
        Box::new(DrawnCrop::new(
            ctx,
            picture,
            outline_color(),
            format!("{name}_context"),
            egui::TextureOptions::LINEAR,
        ))
    });
    Some(Crop::Ready {
        cell,
        context,
        caption,
    })
}

/// The outline an endpoint's crop of image `image` is cut around, and
/// whether the endpoint resolves: where `square` names an observation, that
/// observation's square in the image with the endpoint's pixel `pixel` as its
/// keypoint; where it does not, or the square cannot be made, a
/// [`UNRESOLVED_CROP_PX`] square centred on the pixel.
fn endpoint_outline(
    node: &SceneNode,
    image: usize,
    pixel: [f64; 2],
    square: Option<(u32, usize)>,
) -> (Outline, bool) {
    let recon = node.recon();
    let square = square.and_then(|(point, observation)| {
        let view = node.edited().point(point)?;
        let patch_frame = view.patch_frame()?;
        let keypoint = view.keypoint_xy(observation)?;
        let (camera, pose) = crate::bench::geometry::view_of(&recon.image_set, image)?;
        let mut outline = crop::patch_outline(
            &patch_frame,
            &camera,
            &pose,
            [f64::from(keypoint[0]), f64::from(keypoint[1])],
            view.point().position,
            crate::patch_pictures::marks::ProjectionOf::Point,
        );
        // The crop marks the endpoint's pixel, not the observation's keypoint
        // or the point's projection.
        outline.keypoint = pixel;
        outline.projection = None;
        outline.projection_of = None;
        // An extrapolated endpoint can be past the square, and the crop shows it.
        outline.reaches = Some(pixel);
        Some(outline)
    });
    let resolved = square.is_some();
    (square.unwrap_or_else(|| square_around(pixel)), resolved)
}

/// A square of [`UNRESOLVED_CROP_PX`] photograph pixels centred on `pixel`, as
/// an outline the crop is cut around.
fn square_around(pixel: [f64; 2]) -> Outline {
    let half = UNRESOLVED_CROP_PX / 2.0;
    let [x, y] = pixel;
    Outline {
        samples: vec![
            Some([x - half, y - half]),
            Some([x + half, y - half]),
            Some([x + half, y + half]),
            Some([x - half, y + half]),
        ],
        axes_px: [None, None],
        reaches: None,
        keypoint: pixel,
        projection: None,
        projection_of: None,
    }
}
