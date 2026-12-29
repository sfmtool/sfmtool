// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Colour Model panel: what the selected reconstruction's colour model
//! holds, read from the version at the cursor without opening a file. See
//! `specs/gui/colour-model-panel.md`.
//!
//! - this file — the panel's state, its header, the *Images* section and what
//!   the pointer did, which `dock.rs` applies.
//! - [`cameras`] — the *Cameras* section: each camera's vignetting and
//!   response, plotted.
//! - [`points`] — the *Points* section: the sizes of the points'
//!   view-direction terms.
//! - [`residuals`] — the *Residuals* section: the colour residuals of every
//!   view, computed when asked for ([`crate::colour_residuals`]).
//! - [`figures`] — the numbers: each image's record, the connected sets and
//!   their histograms, each camera's curves and the points' terms, which the
//!   MCP tools report too.
//!
//! The histograms are [`crate::histogram`]'s, and the table sorts by the rule
//! of [`crate::table_sort`].

use egui::{pos2, vec2, Align2, Rect, RichText, Sense};

use crate::click::Click;
use crate::colour_residuals::ResidualsState;
use crate::document::VersionSerial;
use crate::histogram::{self, Highlight, HistogramResponse};
use crate::image_menu::{ImageMenu, ImageMenuAction};
use crate::intrinsics_detail::format::signed;
use crate::scene::{ReconId, SceneNode};
use crate::table_sort::{
    paint_sort_triangle, sort_name, SortRule, TableSort, SORT_TRIANGLE_HALF_WIDTH,
};

mod cameras;
pub(crate) mod figures;
mod points;
mod residuals;

#[cfg(test)]
mod tests;

use figures::{CameraFigures, ConnectedSet, ImageFigures, PointFigures, COMPONENTS};

/// The height of a row and of the headings.
const ROW_HEIGHT: f32 = 20.0;
/// The space left of a cell's text.
const CELL_PAD: f32 = 6.0;
/// The space between two histograms.
const HISTOGRAM_GAP: f32 = 8.0;
/// The narrowest a histogram is drawn before fewer go on one line.
const MIN_HISTOGRAM_WIDTH: f32 = 96.0;
/// Decimals of an offset and of its standard error, in stops. A calibration's
/// errors are a few thousandths of a stop, so two would print most as zero.
const DECIMALS: usize = 3;

/// What an image with no record shows in place of its numbers.
const NOT_CALIBRATED: &str = "not calibrated";

/// The line under the header of a model that calibrates no image.
const HOW_TO_CALIBRATE: &str = "To fit one, choose Calibrate Colour Model... in the menu of the \
                                reconstruction or of its Colour Model row in the Scene tree.";

/// A column of the *Images* table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Column {
    Image,
    Name,
    Exposure,
    /// The offset of channel 0, 1 or 2: R, G or B.
    Channel(usize),
    /// The standard error that holds for each channel offset.
    ChannelError,
    Set,
}

impl Column {
    const ALL: [Self; 8] = [
        Self::Image,
        Self::Name,
        Self::Exposure,
        Self::Channel(0),
        Self::Channel(1),
        Self::Channel(2),
        Self::ChannelError,
        Self::Set,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Image => "Img",
            Self::Name => "Name",
            Self::Exposure => "Exposure",
            Self::Channel(0) => "R",
            Self::Channel(1) => "G",
            Self::Channel(_) => "B",
            Self::ChannelError => "\u{b1}",
            Self::Set => "Set",
        }
    }

    /// Its accessible name: its title, or words where the title is a sign.
    fn name(self) -> &'static str {
        match self {
            Self::ChannelError => "\u{b1} of R, G and B",
            _ => self.title(),
        }
    }

    fn width(self) -> f32 {
        match self {
            Self::Image => 44.0,
            Self::Name => 150.0,
            Self::Exposure => 112.0,
            Self::Channel(_) => 56.0,
            Self::ChannelError => 52.0,
            Self::Set => 44.0,
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Image => "The image's index.",
            Self::Name => "The image's name.",
            Self::Exposure => {
                "How much brighter the photograph is than the common colour space, and the \
                 standard error of that, in stops. The rows are ordered by the distance from \
                 the mean of the image's connected set."
            }
            Self::Channel(_) => {
                "The colour balance of the photograph: how much brighter this channel is than \
                 the exposure offset says, in stops. The three channels sum to zero."
            }
            Self::ChannelError => {
                "The standard error that holds for each of the three channel offsets, in stops."
            }
            Self::Set => {
                "The connected set the image is in. The exposure of an image of one set \
                 relative to an image of another is unknown."
            }
        }
    }
}

/// A column as one frame draws it.
#[derive(Debug, Clone, Copy)]
struct PlacedColumn {
    column: Column,
    /// Its left edge on screen.
    left: f32,
    /// Whether it stays at the panel's left edge while the others scroll
    /// sideways and pass under it.
    pinned: bool,
}

/// The columns of the *Images* table as one frame draws them.
struct TableLayout {
    columns: Vec<PlacedColumn>,
    /// The width of all of them.
    width: f32,
    /// Where the pinned columns end on screen.
    pinned_right: f32,
}

impl TableLayout {
    /// `columns` from the panel's left edge `left`, scrolled sideways by
    /// `scrolled` in a panel `panel_width` wide. The columns that say which
    /// image a row is, *Img* and *Name*, are pinned; *Name* only where the
    /// widest other column fits beside them, since the panel could otherwise
    /// not show it at any scroll.
    fn new(columns: &[Column], left: f32, scrolled: f32, panel_width: f32) -> Self {
        let identifying = Column::Image.width() + Column::Name.width();
        let pins_name = identifying + Column::Exposure.width() <= panel_width;
        let mut width = 0.0;
        let mut pinned_right = left;
        let columns = columns
            .iter()
            .map(|&column| {
                let pinned = column == Column::Image || (column == Column::Name && pins_name);
                let at = left + width - if pinned { 0.0 } else { scrolled };
                width += column.width();
                if pinned {
                    pinned_right = left + width;
                }
                PlacedColumn {
                    column,
                    left: at,
                    pinned,
                }
            })
            .collect();
        Self {
            columns,
            width,
            pinned_right,
        }
    }

    /// The part of `clip` that `placed` may be drawn in.
    fn clip(&self, placed: PlacedColumn, mut clip: Rect) -> Rect {
        if !placed.pinned {
            clip.min.x = clip.min.x.max(self.pinned_right);
        }
        clip
    }
}

impl SortRule for Column {
    fn worst_first_descending(self) -> bool {
        matches!(self, Self::Exposure | Self::ChannelError)
    }
}

/// What the panel computed from one version of one reconstruction.
#[derive(Debug)]
struct View {
    node: ReconId,
    document: VersionSerial,
    images: Vec<ImageFigures>,
    /// The connected sets, the largest first.
    sets: Vec<ConnectedSet>,
    cameras: Vec<CameraFigures>,
    points: PointFigures,
}

impl View {
    fn of(node: &SceneNode) -> Self {
        let model = node.recon().image_set.colour_model_in_step();
        let images = figures::image_figures(&model);
        Self {
            node: node.id,
            document: node.history.current_version().document_serial,
            sets: figures::connected_sets(&images),
            cameras: figures::camera_figures(&model),
            points: figures::point_figures(node.edited()),
            images,
        }
    }

    fn is_of(&self, node: &SceneNode) -> bool {
        self.node == node.id && self.document == node.history.current_version().document_serial
    }

    /// Whether there is more than one connected set, which is when the table
    /// has the *Set* column and the histograms their chooser.
    fn has_sets(&self) -> bool {
        self.sets.len() > 1
    }

    /// The image indexes in the order the table shows them: by the sort's
    /// column, the images with no value in it last in either direction, and
    /// images that agree by their index.
    fn order(&self, names: &dyn Fn(usize) -> String, sort: TableSort<Column>) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.images.len()).collect();
        if sort.column == Column::Name {
            order.sort_by_cached_key(|&i| names(i));
            if sort.descending {
                order.reverse();
            }
            return order;
        }
        let keys: Vec<Option<f64>> = (0..self.images.len())
            .map(|i| self.key(i, sort.column))
            .collect();
        order.sort_by(|&a, &b| match (keys[a], keys[b]) {
            (Some(ka), Some(kb)) if sort.descending => kb.total_cmp(&ka),
            (Some(ka), Some(kb)) => ka.total_cmp(&kb),
            (ka, kb) => ka.is_none().cmp(&kb.is_none()),
        });
        order
    }

    /// The number image `i` is ordered by in `column`.
    fn key(&self, i: usize, column: Column) -> Option<f64> {
        let image = &self.images[i];
        match column {
            Column::Image | Column::Name => Some(i as f64),
            Column::Exposure => {
                let mean = self
                    .sets
                    .iter()
                    .find(|set| Some(set.set) == image.set)
                    .map_or(0.0, |set| set.mean_exposure);
                Some((f64::from(image.exposure_offset?) - mean).abs())
            }
            Column::Channel(channel) => image.component(channel + 1).map(f64::from),
            Column::ChannelError => image.channel_error.map(f64::from),
            Column::Set => image.set.map(f64::from),
        }
    }
}

/// What the pointer did in the panel this frame, for the dock to apply. Each
/// image, camera and point is an index into the shown reconstruction's.
#[derive(Debug, Default)]
pub(crate) struct ColourModelResponse {
    /// The image a clicked row shows, or a clicked bin gives.
    pub(crate) select_image: Option<usize>,
    /// The view a clicked bin of the residuals gives, as its point and its
    /// image.
    pub(crate) select_view: Option<(usize, usize)>,
    /// The camera whose title was clicked.
    pub(crate) select_camera: Option<usize>,
    /// The point a clicked bin of the terms' sizes gives.
    pub(crate) select_point: Option<usize>,
    /// Which of rule G1's clicks `select_image`, `select_view`,
    /// `select_camera` or `select_point` was made with.
    pub(crate) click: Click,
    /// The image whose row or tick was double-clicked without Ctrl held.
    pub(crate) request_camera_view: Option<usize>,
    /// The camera whose title was double-clicked without Ctrl held, whose
    /// images are to be framed in the 3D view.
    pub(crate) zoom_to_camera: Option<usize>,
    /// The image of the row or the tick under the pointer, or the one a click
    /// on the bin under it would select.
    pub(crate) hovered_image: Option<usize>,
    /// The point a click on the bin under the pointer would select.
    pub(crate) hovered_point: Option<usize>,
    /// Whether the pointer is over the panel.
    pub(crate) has_pointer: bool,
    /// Whether *Compute Residuals* was clicked.
    pub(crate) compute_residuals: bool,
    /// The task whose *Cancel* was clicked in the *Residuals* section.
    pub(crate) cancel_residuals: Option<u64>,
    /// The entry chosen in the image menu, and the image it was opened on.
    pub(crate) menu_action: Option<(usize, ImageMenuAction)>,
}

/// The Colour Model panel's state.
#[derive(Debug)]
pub(crate) struct ColourModelPanel {
    sort: TableSort<Column>,
    /// The connected set chosen for the histograms, with the reconstruction it
    /// was chosen in. The largest is shown where the choice is of another
    /// reconstruction, or of a set the version on show does not have.
    chosen_set: Option<(ReconId, u32)>,
    /// The bin of the terms' sizes last clicked in the version on show, which
    /// *List in Track Table* lists; dropped with [`Self::view`].
    chosen_bin: Option<usize>,
    /// The view last clicked in a bin of the residuals, by its place in them;
    /// dropped with [`Self::view`].
    chosen_view: Option<usize>,
    /// The sizes *List in Track Table* was clicked for, kept for `app.rs` to
    /// apply after the dock is back in the state. See [`Self::take_term_list`].
    term_list: Option<[Option<f64>; 2]>,
    /// The figures of the version last shown, kept until another is.
    view: Option<View>,
    /// The table's order, with the sort it is in; dropped with [`Self::view`].
    order: Option<(TableSort<Column>, Vec<usize>)>,
    /// The selected image as of the last frame that drew the table, so a
    /// selection made elsewhere scrolls to its row once.
    seen_selection: Option<(ReconId, usize)>,
    /// The rows the last frame drew, each with its rectangle.
    #[cfg(test)]
    drawn: Vec<(usize, Rect)>,
}

impl ColourModelPanel {
    pub(crate) fn new() -> Self {
        Self {
            sort: TableSort::first_click(Column::Image),
            chosen_set: None,
            chosen_bin: None,
            chosen_view: None,
            term_list: None,
            view: None,
            order: None,
            seen_selection: None,
            #[cfg(test)]
            drawn: Vec::new(),
        }
    }

    /// Take the click on *List in Track Table* the last frame reported, if any:
    /// the least and the greatest size of the view-direction terms to list,
    /// both included and each `None` for no bound (`app::list_terms`).
    ///
    /// Drained by `app.rs` once the dock is back in the state, since the click
    /// ends in raising the Track Table: applied inside the tab body, the raise
    /// would land on the placeholder dock and be thrown away with it.
    pub(crate) fn take_term_list(&mut self) -> Option<[Option<f64>; 2]> {
        self.term_list.take()
    }

    /// Show the colour model of `node`, with the bins and rows of its images
    /// `highlight` and the bins of its points `points` marked, the title of
    /// `selected_camera` drawn as selected, and `residuals` in the *Residuals*
    /// section.
    /// `menu` gives the node's image menu, and is asked only while a row's menu
    /// is up.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn show(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        highlight: Highlight,
        points: Highlight,
        selected_camera: Option<usize>,
        residuals: &ResidualsState<'_>,
        menu: &dyn Fn() -> Option<ImageMenu>,
    ) -> ColourModelResponse {
        let panel = ui.available_rect_before_wrap();
        let mut response = ColourModelResponse {
            has_pointer: ui
                .ctx()
                .pointer_hover_pos()
                .is_some_and(|at| panel.contains(at)),
            ..Default::default()
        };
        let view = match self.view.take().filter(|view| view.is_of(node)) {
            Some(view) => view,
            None => {
                self.order = None;
                self.chosen_bin = None;
                self.chosen_view = None;
                View::of(node)
            }
        };
        #[cfg(test)]
        self.drawn.clear();
        egui::ScrollArea::both()
            .id_salt("colour_model_panel")
            .auto_shrink([false, false])
            .show_viewport(ui, |ui, viewport| {
                // Everything is laid out in the panel's own width, at its left
                // edge wherever the area is scrolled to, and the table alone
                // draws its columns from the sideways scroll.
                let top = ui.max_rect().min;
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(
                    pos2(panel.left(), top.y),
                    vec2(viewport.width(), ui.available_height()),
                )));
                let scrolled = viewport.left();
                let width = self.show_contents(
                    &mut child,
                    node,
                    &view,
                    highlight,
                    points,
                    selected_camera,
                    residuals,
                    scrolled,
                    menu,
                    &mut response,
                );
                // The table's width is what there is to scroll sideways over.
                let size = vec2(width, child.min_rect().height());
                ui.expand_to_include_rect(Rect::from_min_size(top, size));
            });
        self.view = Some(view);
        // The panel's own click has its target on screen already, and a click
        // on a bin that scrolled to the row would move the bin away from the
        // pointer that is stepping through it.
        let of_view = response.select_view.map(|(_, image)| image);
        if let Some(image) = response.select_image.or(of_view) {
            self.seen_selection = Some((node.id, image));
        }
        response
    }

    /// The header and the *Images*, *Cameras*, *Points* and *Residuals*
    /// sections, the table's columns `scrolled` sideways; the width of the
    /// table, or zero with none on show.
    #[allow(clippy::too_many_arguments)]
    fn show_contents(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        view: &View,
        highlight: Highlight,
        points: Highlight,
        selected_camera: Option<usize>,
        residuals: &ResidualsState<'_>,
        scrolled: f32,
        menu: &dyn Fn() -> Option<ImageMenu>,
        response: &mut ColourModelResponse,
    ) -> f32 {
        if !show_header(ui, node, view) {
            return 0.0;
        }
        let table_width = egui::CollapsingHeader::new("Images")
            .id_salt("colour_model_images")
            .default_open(true)
            .show_unindented(ui, |ui| {
                let shown = self.show_histograms(ui, node, view, highlight);
                if let Some((image, click)) = shown.select {
                    response.select_image = Some(image);
                    response.click = click;
                }
                response.hovered_image = shown.hovered;
                ui.add_space(4.0);
                self.show_table(ui, node, view, highlight, scrolled, menu, response)
            })
            .body_returned
            .unwrap_or(0.0);
        egui::CollapsingHeader::new("Cameras")
            .id_salt("colour_model_cameras")
            .default_open(true)
            .show_unindented(ui, |ui| {
                cameras::show_cameras(ui, node, &view.cameras, selected_camera, response);
            });
        egui::CollapsingHeader::new("Points")
            .id_salt("colour_model_points")
            .default_open(true)
            .show_unindented(ui, |ui| {
                let clicked =
                    points::show_points(ui, &view.points, points, self.chosen_bin, response);
                self.chosen_bin = clicked.bin.or(self.chosen_bin);
                self.term_list = clicked.list.or(self.term_list);
            });
        let heading = egui::CollapsingHeader::new("Residuals")
            .id_salt("colour_model_residuals")
            .default_open(true)
            .show_unindented(ui, |ui| {
                let chosen = &mut self.chosen_view;
                residuals::show_residuals(ui, node, residuals, highlight, points, chosen, response);
            })
            .header_response
            .rect;
        residuals::show_button(ui, heading, residuals, response);
        table_width
    }

    /// The four histograms of one connected set, under a chooser of the set
    /// where there is more than one.
    fn show_histograms(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        view: &View,
        highlight: Highlight,
    ) -> HistogramResponse {
        let mut out = HistogramResponse::default();
        let chosen = self
            .chosen_set
            .filter(|&(recon, _)| recon == node.id)
            .and_then(|(_, number)| view.sets.iter().find(|set| set.set == number));
        let Some(mut set) = chosen.or(view.sets.first()) else {
            return out;
        };
        let width = ui.available_width();
        if view.has_sets() {
            ui.horizontal(|ui| {
                let label = ui.label("Connected set");
                let combo = egui::ComboBox::from_id_salt("colour_model_set")
                    .selected_text(set_text(set))
                    .show_ui(ui, |ui| {
                        for choice in &view.sets {
                            if ui
                                .selectable_label(choice.set == set.set, set_text(choice))
                                .clicked()
                            {
                                self.chosen_set = Some((node.id, choice.set));
                                set = choice;
                            }
                        }
                    })
                    .response
                    .labelled_by(label.id)
                    .on_hover_text(
                        "The set of images the histograms are of. The exposure of one set \
                         relative to another is unknown, so each has its own.",
                    );
                crate::widget_name::set_widget_name(&combo, "Connected set");
            });
        }
        let per_line = [4, 2]
            .into_iter()
            .find(|&n| histogram_width(width, n) >= MIN_HISTOGRAM_WIDTH)
            .unwrap_or(1);
        let each = histogram_width(width, per_line).clamp(1.0, histogram::WIDTH);
        let image_name = |image: usize| image_name(node, image);
        for line in (0..COMPONENTS.len()).collect::<Vec<_>>().chunks(per_line) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = HISTOGRAM_GAP;
                for &component in line {
                    ui.vertical(|ui| {
                        ui.set_width(each);
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("{}, stops", heading(component))).small(),
                            )
                            .extend(),
                        );
                        let labels = histogram::Labels {
                            component: COMPONENTS[component],
                            unit: "stops",
                            items: ["image", "images"],
                            per: "",
                            selects: true,
                            value: &|v| signed(v, DECIMALS),
                            name: &image_name,
                        };
                        let id = ui.scope_id().with(("colour_model_histogram", component));
                        let shown = histogram::show_histogram(
                            ui,
                            id,
                            &set.histograms[component],
                            &labels,
                            highlight,
                            each,
                        );
                        out.select = out.select.or(shown.select);
                        out.hovered = out.hovered.or(shown.hovered);
                    });
                }
            });
        }
        out
    }

    /// The table: its headings, which stay at the top of the panel while its
    /// rows scroll under them, and one row per image, `scrolled` sideways but
    /// for the pinned columns. Only the rows on screen are laid out. Answers
    /// the width of the table.
    #[allow(clippy::too_many_arguments)]
    fn show_table(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        view: &View,
        highlight: Highlight,
        scrolled: f32,
        menu: &dyn Fn() -> Option<ImageMenu>,
        response: &mut ColourModelResponse,
    ) -> f32 {
        let columns: Vec<Column> = Column::ALL
            .into_iter()
            .filter(|&column| column != Column::Set || view.has_sets())
            .collect();
        // A version with one connected set has no Set column to be ordered by.
        let sort = if columns.contains(&self.sort.column) {
            self.sort
        } else {
            TableSort::first_click(Column::Image)
        };
        if self.order.as_ref().map(|(by, _)| *by) != Some(sort) {
            self.order = Some((sort, view.order(&|i| image_name(node, i), sort)));
        }
        let order = &self.order.as_ref().expect("just set").1;

        let height = ROW_HEIGHT * (order.len() + 1) as f32;
        let (space, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
        let layout = TableLayout::new(&columns, space.left(), scrolled, space.width());
        let width = layout.width;
        let table = Rect::from_min_size(
            pos2(space.left() - scrolled, space.top()),
            vec2(width, height),
        );
        let clip = ui.clip_rect();
        let headings = Rect::from_min_size(
            pos2(
                table.left(),
                clip.top()
                    .clamp(table.top(), (table.bottom() - ROW_HEIGHT).max(table.top())),
            ),
            vec2(width, ROW_HEIGHT),
        );
        let row_rect = |position: usize| {
            Rect::from_min_size(
                pos2(
                    table.left(),
                    table.top() + ROW_HEIGHT * (position + 1) as f32,
                ),
                vec2(width, ROW_HEIGHT),
            )
        };

        let selection = highlight.selected.map(|image| (node.id, image));
        if selection != self.seen_selection {
            self.seen_selection = selection;
            let position = highlight
                .selected
                .and_then(|image| order.iter().position(|&i| i == image));
            if let Some(row) = position.map(row_rect) {
                if row.top() < headings.bottom() || row.bottom() > clip.bottom() {
                    // The sideways scroll stays where it is.
                    let target = Rect::from_x_y_ranges(space.x_range(), row.y_range());
                    ui.scroll_to_rect(target, Some(egui::Align::Center));
                }
            }
        }

        let rows = Rect::from_min_max(pos2(clip.left(), headings.bottom()), clip.max);
        let first = ((rows.top() - table.top()) / ROW_HEIGHT - 1.0)
            .floor()
            .max(0.0) as usize;
        let last = ((rows.bottom() - table.top()) / ROW_HEIGHT - 1.0)
            .ceil()
            .max(0.0) as usize;
        for (position, &image) in order.iter().enumerate().take(last).skip(first) {
            let rect = row_rect(position);
            #[cfg(test)]
            self.drawn.push((image, rect));
            let row = show_row(ui, rect, &layout, node, view, image, position, highlight);
            if row.hovered() {
                response.hovered_image = Some(image);
            }
            if row.clicked() {
                response.select_image = Some(image);
                response.click = Click::now(ui);
            }
            // A Ctrl double-click is two Ctrl-clicks (G1).
            if row.double_clicked() && !Click::now(ui).toggles() {
                response.request_camera_view = Some(image);
            }
            // Closing is left to `ui.close()` on the entries that act, so a
            // greyed entry clicked to read its reason keeps the menu up.
            crate::context_menu::on_secondary_click(&row)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    if let Some(menu) = menu() {
                        let chosen = crate::image_menu::show(ui, image, &menu, &mut |_, _| {});
                        if let Some(action) = chosen {
                            response.menu_action = Some((image, action));
                        }
                    }
                });
        }
        // After the rows, so they pass under the headings, which take the
        // pointer over them.
        if let Some(column) = show_headings(ui, headings, &layout, sort) {
            self.sort = sort.clicked(column);
        }
        width
    }
}

/// The width of each of `n` histograms side by side in `width`.
fn histogram_width(width: f32, n: usize) -> f32 {
    (width - HISTOGRAM_GAP * (n - 1) as f32) / n as f32
}

/// What stands above the histogram of `component`: the column's own title.
fn heading(component: usize) -> &'static str {
    match component {
        0 => Column::Exposure.title(),
        c => Column::Channel(c - 1).title(),
    }
}

/// A connected set as its chooser lists it: `Set 0, 45 images`.
fn set_text(set: &ConnectedSet) -> String {
    let n = set.images.len();
    format!(
        "Set {}, {n} {}",
        set.set,
        if n == 1 { "image" } else { "images" }
    )
}

fn image_name(node: &SceneNode, image: usize) -> String {
    let images = &node.recon().image_set.images;
    images
        .get(image)
        .map_or_else(|| format!("image {image}"), |i| i.name.clone())
}

/// The header: the reconstruction and how many of its images are calibrated,
/// and the last joint calibration's held-out leftover. With no image
/// calibrated, that and how to calibrate; the answer is then `false`, and the
/// panel has no section.
fn show_header(ui: &mut egui::Ui, node: &SceneNode, view: &View) -> bool {
    let calibrated = view.images.iter().filter(|image| image.calibrated).count();
    if calibrated == 0 {
        ui.label(RichText::new(crate::state::edits::colour_model_state(node)).strong());
        ui.label(RichText::new(HOW_TO_CALIBRATE).weak());
        return false;
    }
    let count = view.images.len();
    ui.label(
        RichText::new(format!(
            "{} \u{b7} {calibrated} of {count} {} calibrated",
            node.label,
            if count == 1 { "image" } else { "images" }
        ))
        .strong(),
    );
    if let Some(record) = node.recon().image_set.colour_model_in_step().calibration() {
        ui.add(
            egui::Label::new(format!(
                "held-out leftover {}",
                crate::state::edits::stops(record.held_out_leftover_stops_rgb)
            ))
            .selectable(false),
        )
        .on_hover_text(
            "How far apart the images still put one patch of the scene, in each channel, when \
             the last joint calibration was tested on points it was not fitted on.",
        );
    }
    true
}

/// The headings, over whatever scrolled under them; answers the column of the
/// one clicked.
fn show_headings(
    ui: &mut egui::Ui,
    rect: Rect,
    layout: &TableLayout,
    sort: TableSort<Column>,
) -> Option<Column> {
    ui.painter().rect_filled(rect, 0.0, ui.visuals().panel_fill);
    ui.painter().hline(
        rect.x_range(),
        rect.bottom(),
        ui.visuals().widgets.noninteractive.bg_stroke,
    );
    let font = egui::TextStyle::Body.resolve(ui.style());
    let mut clicked = None;
    let clip = ui.clip_rect();
    for &placed in &layout.columns {
        let PlacedColumn { column, left, .. } = placed;
        let cell = Rect::from_min_size(pos2(left, rect.top()), vec2(column.width(), ROW_HEIGHT));
        // Cuts off what takes the pointer as well as what is painted.
        ui.set_clip_rect(layout.clip(placed, clip));
        let id = ui.scope_id().with(("colour_model_heading", column.name()));
        let response = ui.interact(cell, id, Sense::click());
        let color = if response.hovered() {
            ui.visuals().strong_text_color()
        } else {
            ui.visuals().text_color()
        };
        let word = ui.painter().text(
            pos2(cell.left() + CELL_PAD, cell.center().y),
            Align2::LEFT_CENTER,
            column.title(),
            font.clone(),
            color,
        );
        if sort.column == column {
            paint_sort_triangle(
                ui.painter(),
                pos2(
                    word.right() + 2.0 + SORT_TRIANGLE_HALF_WIDTH,
                    cell.center().y,
                ),
                sort.descending,
                color,
            );
        }
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Button, true, sort_name(column.name()))
        });
        if response.clicked() {
            clicked = Some(column);
        }
        response.on_hover_text(format!(
            "{}\n\n{}",
            column.description(),
            crate::table_sort::sort_hover(Some(sort), column)
        ));
    }
    ui.set_clip_rect(clip);
    clicked
}

/// One image's row, painted into `rect`.
#[allow(clippy::too_many_arguments)]
fn show_row(
    ui: &mut egui::Ui,
    rect: Rect,
    layout: &TableLayout,
    node: &SceneNode,
    view: &View,
    image: usize,
    position: usize,
    highlight: Highlight,
) -> egui::Response {
    let id = ui.scope_id().with(("colour_model_row", image));
    let response = ui.interact(rect, id, Sense::click());
    let name = image_name(node, image);
    let selected = highlight.selected == Some(image);
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            true,
            selected,
            format!("Image #{image} {name}"),
        )
    });
    let visuals = ui.visuals();
    let fill = if selected {
        Some(visuals.selection.bg_fill)
    } else if response.hovered() || highlight.hovered == Some(image) {
        Some(visuals.widgets.hovered.weak_bg_fill)
    } else {
        (position % 2 == 1).then_some(visuals.faint_bg_color)
    };
    if let Some(fill) = fill {
        ui.painter().rect_filled(rect, 0.0, fill);
    }
    let (text_color, weak) = (visuals.text_color(), visuals.weak_text_color());
    let font = egui::TextStyle::Body.resolve(ui.style());
    let measure = |text: &str| {
        ui.ctx().fonts_mut(|fonts| {
            fonts
                .layout_no_wrap(text.to_owned(), font.clone(), text_color)
                .rect
                .width()
        })
    };
    let figures = &view.images[image];
    for &placed in &layout.columns {
        let PlacedColumn { column, left, .. } = placed;
        let text = if column == Column::Name {
            crate::elide::middle(&name, column.width() - 2.0 * CELL_PAD, measure)
        } else {
            cell_text(figures, image, column)
        };
        let color = if figures.calibrated || column == Column::Image {
            text_color
        } else {
            weak
        };
        let clip = layout.clip(placed, ui.clip_rect());
        ui.painter().with_clip_rect(clip).text(
            pos2(left + CELL_PAD, rect.center().y),
            Align2::LEFT_CENTER,
            text,
            font.clone(),
            color,
        );
    }
    response.on_hover_text_at_pointer(format!(
        "{name}\n\nClick to select it, double-click to look through it."
    ))
}

/// What `column` says of an image, its name apart. The numbers of an image
/// that is not calibrated are blank, after [`NOT_CALIBRATED`] in the first of
/// their columns.
fn cell_text(figures: &ImageFigures, image: usize, column: Column) -> String {
    let error =
        |error: Option<f32>| error.map_or_else(|| "-".to_string(), |e| format!("{e:.DECIMALS$}"));
    match column {
        Column::Image => image.to_string(),
        Column::Name => String::new(),
        Column::Exposure => match figures.exposure_offset {
            Some(offset) => format!(
                "{} \u{b1} {}",
                signed(f64::from(offset), DECIMALS),
                error(figures.exposure_error)
            ),
            None => NOT_CALIBRATED.to_string(),
        },
        _ if !figures.calibrated => String::new(),
        Column::Channel(channel) => figures
            .component(channel + 1)
            .map_or_else(String::new, |v| signed(f64::from(v), DECIMALS)),
        Column::ChannelError => error(figures.channel_error),
        Column::Set => figures
            .set
            .map_or_else(|| "-".to_string(), |set| set.to_string()),
    }
}
