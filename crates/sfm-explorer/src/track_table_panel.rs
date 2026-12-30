// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Track Table panel: every live point of the selected reconstruction as
//! one row, with the track table columns, sortable by a click on a heading
//! and filtered by a minimum and a maximum per column. The stored columns are
//! computed first and the computed ones a visible column, a bound or the sort
//! needs after them ([`job`]); a cell of a column not computed yet shows `…`.
//! The column of the colour residuals is filled when a person has them
//! computed in the Colour Model panel, and never by this panel.
//!
//! See `specs/gui/track-table.md`. The panel reads the track table cache
//! ([`crate::track_table`]) that `find_points` reads, and its quiet table job
//! ([`job`]) fills it. What it keeps between frames is its query, which is UI
//! state of the panel and not part of any version, and the **row list**: the
//! point indexes that pass the query, in its order. A reconstruction can hold
//! millions of points, so the row list is computed again only when its inputs
//! change (the query, the document serial or the columns the cache holds),
//! never once per frame, and only the visible rows are drawn
//! (`ScrollArea::show_rows`). The picture columns ([`pictures`]) are pinned
//! beside the Point column, set the row height, and make a picture only for a
//! row on screen. The *Crop* column's photograph tiles are asked for, and the
//! references of points that store none picked ([`picks`]), only for the rows
//! on screen once the scroll position has stopped changing
//! ([`SCROLL_SETTLE_S`]).

mod filter;
pub(crate) mod job;
pub(crate) mod picks;
mod pictures;
#[cfg(feature = "mcp")]
mod wire;

#[cfg(test)]
mod tests;

#[cfg(feature = "mcp")]
pub(crate) use wire::{panel_column_names, Filter3dChoice, PanelColumn, TrackTableQueryChange};

use sfmtool_core::analysis::track_table::{
    query_points, ColumnBounds, ColumnCost, SortOrder, TrackTable, TrackTableColumn,
    TrackTableQueryOptions,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use sfmtool_core::camera::TileKey;
use sfmtool_core::EditedReconstruction;

use crate::click::Click;
use crate::document::VersionSerial;
use crate::filter_3d::{Filter3dMode, KeptPoints};
use crate::patch_pictures::crop;
use crate::patch_pictures::marks::ProjectionOf;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::edits::PointGesture;
use crate::state::{AppState, PeekedRead, PhotographSource};
use crate::table_sort::{
    paint_sort_triangle, sort_hover, sort_name, SortRule, TableSort, SORT_TRIANGLE_HALF_WIDTH,
};
use crate::track_table::RESIDUAL_COLUMN;
use pictures::{
    hover_size, paint_picture, patch_image, Absent, CellPicture, Made, NotCut, PictureColumn,
    PictureKey, PictureTextures, DEFAULT_PICTURE_SIZE, PICTURE_PAD, PICTURE_SIZES,
};

/// The wire names of the panel's picture columns, which `find_points`
/// refuses with a sentence of their own: they belong to the panel only.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) fn picture_column_names() -> Vec<&'static str> {
    PictureColumn::ALL
        .iter()
        .map(|column| column.wire_name())
        .collect()
}

/// How many columns the track table has.
const COLUMN_COUNT: usize = TrackTableColumn::ALL.len();

/// The columns shown before any are hidden or shown: the point is always
/// shown, and of the stored columns the track's length, its error and its
/// distance, which is `∞` for a point at infinity, and of the computed ones
/// the ray angle. A defect count ([`DEFECT_COLUMNS`]) is shown as well while
/// the reconstruction has a point whose count is not 0
/// ([`TrackTableQuery::is_shown`]).
const DEFAULT_COLUMNS: [TrackTableColumn; 4] = [
    TrackTableColumn::TrackLength,
    TrackTableColumn::RmsErrorPx,
    TrackTableColumn::CentroidDistance,
    TrackTableColumn::MaxRayAngleDeg,
];

/// The **defect counts**: the columns that are 0 for a sound track and count
/// a defect otherwise, Repeat obs. and Back-facing obs. Each is shown by
/// itself while the reconstruction has a point whose count is not 0, until
/// the person ticks or unticks it in the Columns menu, and the header counts
/// those points.
const DEFECT_COLUMNS: [TrackTableColumn; 2] = [
    TrackTableColumn::RepeatObservations,
    TrackTableColumn::BackFacingObservations,
];

/// The header's count of the points with a defect in `column`, one of
/// [`DEFECT_COLUMNS`], and its hover text.
fn defect_count_text(column: TrackTableColumn, count: usize) -> (String, &'static str) {
    match column {
        TrackTableColumn::BackFacingObservations => (
            format!("\u{b7} {} with back-facing observations", grouped(count)),
            "Live points whose patch one of their observations sees at a viewing angle of \
             90\u{b0} or more, edge on or from behind, whatever the bounds. No patch is drawn \
             on such a view, and the reference-view rule never picks it, so the patch's \
             normal is likely wrong for the point. Click the Back-facing obs. heading to put \
             them first.",
        ),
        _ => (
            format!("\u{b7} {} with repeat observations", grouped(count)),
            "Live points whose track holds more than one observation in one image, \
             whatever the bounds. That is a defect in the reconstruction, which \
             COLMAP's global mapper can produce. Click the Repeat obs. heading to put them \
             first.",
        ),
    }
}

/// The width of the Point column.
const POINT_WIDTH: f32 = 72.0;
/// The narrowest a value column is: room for its two bound boxes.
const MIN_VALUE_WIDTH: f32 = 84.0;
/// Space between a cell's text and its column's edges.
const CELL_PAD: f32 = 6.0;

/// What a row's hover text says after the point's id: the click (G1) and the
/// double-click (G2) it takes.
const ROW_HOVER: &str = "Click to select it, double-click to edit it on the bench in Track View.";

/// How long the rows on screen must stay the same before the *Crop* column
/// asks for their photographs and queues reference picks for them, in
/// seconds. While the rows are still changing, as a drag of the scroll bar or
/// a turn of the wheel moves them on every frame, the cells draw the crops
/// already held and ask for nothing, so scrolling through a large table
/// sorted by a number does not queue a decode for every photograph it passes.
/// See `specs/gui/track-table.md` § "The Crop column" for the measurement it
/// was chosen from.
pub(crate) const SCROLL_SETTLE_S: f64 = 0.15;

impl SortRule for TrackTableColumn {
    /// The columns whose large values are the bad end: the defect counts,
    /// the errors, the condition number, the self-similarity radii and the
    /// elongation, the viewing angle, the view-direction term's size and
    /// range, and the largest colour residual.
    fn worst_first_descending(self) -> bool {
        matches!(
            self,
            TrackTableColumn::RepeatObservations
                | TrackTableColumn::BackFacingObservations
                | TrackTableColumn::RmsErrorPx
                | TrackTableColumn::MaxErrorPx
                | TrackTableColumn::ConditionNumber
                | TrackTableColumn::MaxZnccSelfSimilarityRadius
                | TrackTableColumn::ReferenceZnccSelfSimilarityRadius
                | TrackTableColumn::ReferenceZnccSelfSimilarityElongation
                | TrackTableColumn::MaxViewingAngleDeg
                | TrackTableColumn::ViewDirectionTermSizeStops
                | TrackTableColumn::ViewDirectionTermRangeStops
                | TrackTableColumn::MaxColourResidualLevelStops
        )
    }

    fn worst_first_ascending(self) -> bool {
        worst_first_ascending(self)
    }
}

/// Whether a column's bad end is its small values, so that its first click,
/// which orders it increasing, puts the worst rows first. The inverse-depth z
/// is among them: it is the depth over its uncertainty, and a small one is a
/// point that cannot be told from one at infinity.
fn worst_first_ascending(column: TrackTableColumn) -> bool {
    matches!(
        column,
        TrackTableColumn::TrackLength
            | TrackTableColumn::MaxRayAngleDeg
            | TrackTableColumn::InverseDepthZ
            | TrackTableColumn::MinZncc
            | TrackTableColumn::MinBlurMatchedBitmapZncc
            | TrackTableColumn::NormalConfidence
    )
}

/// The heading a column is shown under.
fn column_title(column: TrackTableColumn) -> &'static str {
    match column {
        TrackTableColumn::TrackLength => "Track",
        TrackTableColumn::RepeatObservations => "Repeat obs.",
        TrackTableColumn::BackFacingObservations => "Back-facing obs.",
        TrackTableColumn::RmsErrorPx => "Error (px)",
        TrackTableColumn::MaxErrorPx => "Max. error (px)",
        TrackTableColumn::X => "X",
        TrackTableColumn::Y => "Y",
        TrackTableColumn::Z => "Z",
        TrackTableColumn::CentroidDistance => "Distance",
        TrackTableColumn::NormalConfidence => "Normal conf.",
        TrackTableColumn::MinZncc => "Min. ZNCC",
        TrackTableColumn::MinBlurMatchedBitmapZncc => "Min. bitmap ZNCC",
        TrackTableColumn::MaxZnccSelfSimilarityRadius => "Self-sim. radius",
        TrackTableColumn::ReferenceZnccSelfSimilarityRadius => "Ref. self-sim. radius",
        TrackTableColumn::ReferenceZnccSelfSimilarityElongation => "Ref. elongation",
        TrackTableColumn::MaxRayAngleDeg => "Ray angle (\u{b0})",
        TrackTableColumn::MaxViewingAngleDeg => "Viewing angle (\u{b0})",
        TrackTableColumn::ConditionNumber => "Cond.",
        TrackTableColumn::InverseDepthZ => "Inv. depth z",
        TrackTableColumn::ViewDirectionTermSizeStops => "Dir. term (stops)",
        TrackTableColumn::ViewDirectionTermRangeStops => "Dir. range (stops)",
        TrackTableColumn::MaxColourResidualLevelStops => "Max. colour res. (stops)",
    }
}

/// What a column holds, for its heading's hover text and its entry in the
/// Columns menu.
fn column_description(column: TrackTableColumn) -> &'static str {
    match column {
        TrackTableColumn::TrackLength => "The number of observations in the track.",
        TrackTableColumn::RepeatObservations => {
            "The track's observations beyond one per image: Track less the number of distinct \
             images that see the point. Anything but 0 is a defect, one image holding several \
             observations of the point, which COLMAP's global mapper can produce. The column \
             is shown while the reconstruction has such a point, unless it was unticked here."
        }
        TrackTableColumn::BackFacingObservations => {
            "The number of the track's observations that see the point's patch at a viewing \
             angle of 90\u{b0} or more, edge on or from behind, where no patch is drawn and \
             which the reference-view rule never picks. Anything but 0 says the patch's \
             normal is likely wrong. A point with no patch frame has no value. The column is \
             shown while the reconstruction has such a point, unless it was unticked here. \
             Computed after the stored columns."
        }
        TrackTableColumn::RmsErrorPx => {
            "The point's stored RMS reprojection error over its observations, in pixels."
        }
        TrackTableColumn::MaxErrorPx => {
            "The largest reprojection error among the track's observations, in pixels: each \
             observation's keypoint against the point's projection into its image, a point \
             at infinity projected along its direction. One bad observation in a long track \
             barely moves the RMS error but sets this. An observation behind its camera is \
             left out, as it is from the RMS. Computed after the stored columns."
        }
        TrackTableColumn::X | TrackTableColumn::Y | TrackTableColumn::Z => {
            "The point's position along this axis, in the reconstruction's unit. A point at \
             infinity has no value."
        }
        TrackTableColumn::CentroidDistance => {
            "The point's distance from the centroid of the posed cameras, in the unit of X. A \
             point at infinity, a direction rather than a position, is at \u{221e}: it sorts \
             above every finite distance, a finite maximum drops it, and a minimum of inf \
             keeps only the points at infinity."
        }
        TrackTableColumn::NormalConfidence => "The stored normal confidence, 0 to 255.",
        TrackTableColumn::MinZncc => {
            "The lowest measured ZNCC among the track's observations, 0 to 1. A track with no \
             measured observation has no value."
        }
        TrackTableColumn::MinBlurMatchedBitmapZncc => {
            "The lowest blur-matched ZNCC against the point's stored patch bitmap among the \
             track's observation readings, the score Track View's ZNCC column shows and its \
             bars judge, -1 to 1. Min. ZNCC reads another stored score. A track with no \
             score read has no value."
        }
        TrackTableColumn::MaxZnccSelfSimilarityRadius => {
            "The largest ZNCC self-similarity radius among the track's observation readings, \
             in patch px up to 3. A + marks a lower bound, as in Track View: 3+ is the \
             largest radius the reading searches and reads 3 or further, and a smaller value \
             with a + is one where some reading's region ran off the square of shifts \
             searched or met a gap, so the true radius may be larger. The column sorts and \
             bounds by the number shown, so a minimum over 3 drops a 3+ row whose true \
             radius may be larger. A track with no measured reading has no value."
        }
        TrackTableColumn::ReferenceZnccSelfSimilarityRadius => {
            "How far the point's patch, as its reference view sees it, can slide over itself \
             and still match itself, in patch px up to 3: the ZNCC self-similarity radius of \
             the stored reading at the reference observation, or of the patch bitmap where \
             there is none. A large radius is a patch with little texture, which nothing \
             localizes well. A + marks a lower bound, as in Track View: 3+ reads 3 or \
             further, and a smaller value with a + is one whose region ran off the square of \
             shifts searched or met a gap, so the true radius may be larger; the column sorts \
             and bounds by the number shown. A point with neither has no value. Computed \
             after the stored columns."
        }
        TrackTableColumn::ReferenceZnccSelfSimilarityElongation => {
            "The same reading's self-similarity ellipse, its long axis over its short one: 1 \
             for a patch that slides as far every way, large for an edge, which slides along \
             itself and is fixed only across it. A + marks a lower bound: the long axis may \
             be longer than it reads, as an edge's reaching 3 is, so the ratio may be larger. \
             Where the short axis may be longer than it reads, as a flat patch's at 3 is, the \
             ratio may be smaller, or anything at all where the long axis may be longer too, \
             so the point has no value, as a point with no reading has none. Computed after \
             the stored columns."
        }
        TrackTableColumn::MaxRayAngleDeg => {
            "The largest angle between two of the track's viewing rays, the rays from each \
             observing camera's centre to the point, in degrees. A small angle leaves the \
             point's depth poorly fixed. A point at infinity is at 0: every sighting of a \
             direction casts the same ray. Computed after the stored columns."
        }
        TrackTableColumn::MaxViewingAngleDeg => {
            "The most oblique view of the point's patch: the largest angle, in degrees, \
             between the patch's normal and the direction to an observing camera, as Track \
             View's Reference column shows it, 0 facing the patch and 90 edge on. Past 90 a \
             view sees the patch from behind. A point with no patch frame has no value. \
             Computed after the stored columns."
        }
        TrackTableColumn::ConditionNumber => {
            "The condition number of the point's triangulation from its viewing rays. A large \
             one means the rays are close to parallel and the position is poorly fixed. A \
             point at infinity, or a track with fewer than two usable rays, has no value. \
             Computed after the stored columns."
        }
        TrackTableColumn::InverseDepthZ => {
            "The point's depth over its one-sigma depth uncertainty, from the same \
             triangulation, with each ray's noise its error (at least 1 px) over the focal \
             length. Below about 3 to 4 the point cannot be told from one at infinity. A point \
             at infinity, or a track with fewer than two usable rays, has no value. Computed \
             after the stored columns."
        }
        TrackTableColumn::ViewDirectionTermSizeStops => {
            "The size of the point's view-direction term, in stops: the most the term brightens \
             or darkens the point from any one direction. Two directions can differ by up to \
             twice that. A point with few views has a small term partly because the fit draws \
             it toward zero. A point with no term has no value, and one whose term was fitted \
             at zero is at 0."
        }
        TrackTableColumn::ViewDirectionTermRangeStops => {
            "The range of the point's view-direction term over its views of calibrated images, \
             in stops: the largest less the smallest brightness it gives those views. It says \
             how much of the term the photographs show, where the size can lie along a \
             direction none was taken from. A point with no term has no value. Computed after \
             the stored columns."
        }
        TrackTableColumn::MaxColourResidualLevelStops => {
            "The level of the point's largest colour residual, in stops and without its sign: \
             how much brighter or darker than the colour model predicts the photograph shows \
             the patch in the view that differs most. With few views a residual is smaller \
             than the same error gives with many. A point none of whose views has a residual \
             has no value. Compute Residuals in the Colour Model panel fills the column for \
             the version on show, since it reads every calibrated photograph."
        }
    }
}

/// A column's place in [`TrackTableColumn::ALL`], which indexes the query's
/// bounds.
fn column_index(column: TrackTableColumn) -> usize {
    TrackTableColumn::ALL
        .iter()
        .position(|&c| c == column)
        .expect("every column is in ALL")
}

/// Whether the panel offers `column` for `edited`: a column the
/// reconstruction can supply. Every computed column is offered for every
/// reconstruction.
fn offered(column: TrackTableColumn, edited: &EditedReconstruction) -> bool {
    column.is_available(edited)
}

/// One column's two bound boxes, as typed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct BoundText {
    /// The minimum box's text.
    min: String,
    /// The maximum box's text.
    max: String,
}

/// One box's text read as a bound: `Ok(None)` for an empty box, which sets no
/// bound, and `Err(())` for text that is not a number, which sets none either
/// and is drawn as a mistake.
fn parse_bound(text: &str) -> Result<Option<f64>, ()> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    match text.parse::<f64>() {
        Ok(value) if !value.is_nan() => Ok(Some(value)),
        _ => Err(()),
    }
}

impl BoundText {
    /// Whether either box holds anything, which keeps the column from being
    /// hidden.
    fn is_set(&self) -> bool {
        !self.min.trim().is_empty() || !self.max.trim().is_empty()
    }

    /// The bound the two boxes set on `column`, or `None` when neither sets
    /// one.
    fn parsed(&self, column: TrackTableColumn) -> Option<ColumnBounds> {
        let min = parse_bound(&self.min).ok().flatten();
        let max = parse_bound(&self.max).ok().flatten();
        (min.is_some() || max.is_some()).then_some(ColumnBounds { column, min, max })
    }
}

/// The panel's query: the bounds, the sort, the columns shown and whether only
/// the points the selected image sees are kept. UI state of the panel, like
/// the Image Detail display settings: it is held in no version, costs no undo
/// step and is not saved. One query serves whichever reconstruction is
/// selected.
#[derive(Debug, Clone, PartialEq)]
struct TrackTableQuery {
    /// Each column's bound boxes, in [`TrackTableColumn::ALL`] order.
    bounds: [BoundText; COLUMN_COUNT],
    /// The column the rows are ordered by and which way, or `None` for
    /// increasing point index.
    sort: Option<TableSort<TrackTableColumn>>,
    /// The value columns shown, in [`TrackTableColumn::ALL`] order. The Point
    /// column is always shown.
    shown: Vec<TrackTableColumn>,
    /// The picture columns shown, in [`PictureColumn::ALL`] order. Every one
    /// is shown by default, for a reconstruction that can supply it.
    pictures: Vec<PictureColumn>,
    /// Whether only the points the selected image observes are kept.
    seen_in_selected_image: bool,
    /// The defect counts ([`DEFECT_COLUMNS`]) that have been ticked or
    /// unticked in the Columns menu. Until one has, it is shown exactly while
    /// the reconstruction on show has a point whose count is not 0; after,
    /// `shown` alone decides, so the panel never undoes the person's choice.
    chosen_defects: Vec<TrackTableColumn>,
    /// Whether the 3D view is filtered by the rows ([`filter`]).
    filter_3d: bool,
    /// What the 3D view does with the points the rows leave out.
    filter_3d_mode: Filter3dMode,
}

impl Default for TrackTableQuery {
    fn default() -> Self {
        Self {
            bounds: std::array::from_fn(|_| BoundText::default()),
            sort: None,
            shown: DEFAULT_COLUMNS.to_vec(),
            pictures: PictureColumn::ALL.to_vec(),
            seen_in_selected_image: false,
            chosen_defects: Vec::new(),
            filter_3d: false,
            filter_3d_mode: Filter3dMode::Dim,
        }
    }
}

impl TrackTableQuery {
    /// The bound boxes of `column`.
    fn bound(&self, column: TrackTableColumn) -> &BoundText {
        &self.bounds[column_index(column)]
    }

    /// The bound boxes of `column`, to edit.
    fn bound_mut(&mut self, column: TrackTableColumn) -> &mut BoundText {
        &mut self.bounds[column_index(column)]
    }

    /// Whether `column` holds a bound or the sort, which keeps it from being
    /// hidden: a hidden column never filters or orders the rows unseen.
    fn holds(&self, column: TrackTableColumn) -> bool {
        self.bound(column).is_set() || self.sort.is_some_and(|sort| sort.column == column)
    }

    /// Whether `column` is drawn, where `defective` names the defect counts
    /// ([`DEFECT_COLUMNS`]) in which the reconstruction on show has a point
    /// whose count is not 0. A column in `shown` is drawn. A defect count is
    /// drawn as well, until the person ticks or unticks it in the Columns
    /// menu, while it is in `defective` or while it holds a bound or the
    /// sort, so that it is not hidden while it filters or orders the rows.
    fn is_shown(&self, column: TrackTableColumn, defective: &[TrackTableColumn]) -> bool {
        self.shown.contains(&column)
            || (self.shows_by_itself(column) && (defective.contains(&column) || self.holds(column)))
    }

    /// Whether `column` is a defect count the person has neither ticked nor
    /// unticked, which is shown by itself while the reconstruction has a
    /// defect in it.
    fn shows_by_itself(&self, column: TrackTableColumn) -> bool {
        DEFECT_COLUMNS.contains(&column) && !self.chosen_defects.contains(&column)
    }

    /// The computed columns the table job has to compute for this query: the
    /// ones shown, the ones holding a bound or the sort (which are shown
    /// too), and a computed defect count that shows itself, whose values say
    /// whether it is drawn, in [`TrackTableColumn::ALL`] order. A computed
    /// column none of those needs is never computed for the panel.
    fn needed_computed(&self) -> Vec<TrackTableColumn> {
        TrackTableColumn::ALL
            .into_iter()
            .filter(|&c| c.cost() == ColumnCost::Computed)
            .filter(|&c| self.shown.contains(&c) || self.holds(c) || self.shows_by_itself(c))
            .collect()
    }

    /// The computed columns holding a bound or the sort, in
    /// [`TrackTableColumn::ALL`] order. After an edit the table job computes
    /// them with the new version's stored columns, so the old rows stay on
    /// show until the whole query can apply.
    fn ordering_computed(&self) -> Vec<TrackTableColumn> {
        TrackTableColumn::ALL
            .into_iter()
            .filter(|&c| c.cost() == ColumnCost::Computed && self.holds(c))
            .collect()
    }

    /// The columns drawn, in [`TrackTableColumn::ALL`] order
    /// ([`Self::is_shown`]).
    fn visible(&self, defective: &[TrackTableColumn]) -> Vec<TrackTableColumn> {
        TrackTableColumn::ALL
            .into_iter()
            .filter(|&c| self.is_shown(c, defective))
            .collect()
    }

    /// Tick or untick `column` in the Columns menu: [`Self::set_shown`], and
    /// for a defect count the end of showing it by itself.
    fn choose_shown(
        &mut self,
        column: TrackTableColumn,
        shown: bool,
        defective: &[TrackTableColumn],
    ) {
        if self.shows_by_itself(column) {
            if self.is_shown(column, defective) && !shown && self.holds(column) {
                return;
            }
            self.chosen_defects.push(column);
        }
        self.set_shown(column, shown);
    }

    /// Show or hide `column`. Hiding one that [`Self::holds`] does nothing.
    fn set_shown(&mut self, column: TrackTableColumn, shown: bool) {
        if shown {
            if !self.shown.contains(&column) {
                self.shown.push(column);
                self.shown.sort_by_key(|&c| column_index(c));
            }
        } else if !self.holds(column) {
            self.shown.retain(|&c| c != column);
        }
    }

    /// Show or hide the picture column `column`.
    fn set_picture_shown(&mut self, column: PictureColumn, shown: bool) {
        self.pictures.retain(|&c| c != column);
        if shown {
            self.pictures.push(column);
            self.pictures.sort();
        }
    }

    /// The picture columns drawn for `edited`: the shown ones it can supply.
    fn visible_pictures(&self, edited: &EditedReconstruction) -> Vec<PictureColumn> {
        self.pictures
            .iter()
            .copied()
            .filter(|c| c.is_available(edited))
            .collect()
    }

    /// The order a click on `column`'s heading leaves, by the rule the
    /// viewer's tables share ([`crate::table_sort`]).
    fn click_heading(&mut self, column: TrackTableColumn) {
        self.sort = Some(match self.sort {
            Some(sort) => sort.clicked(column),
            None => TableSort::first_click(column),
        });
    }
}

/// The panel's query where the wire reaches it, on `AppState`: the query as
/// the panel last published it, and whether a `set_track_table_query` call or
/// another panel's control has written one there since for the panel to take.
///
/// The panel keeps its query in its own state, since its widgets edit it in
/// place while they borrow the scene, and `App` owns the panel where the MCP
/// drain has only `AppState`. So the panel publishes its query here at the end
/// of every frame it runs, drawn or not ([`TrackTablePanel::after_dock`]), and
/// takes the query a call left here at the start of the next one. A call made
/// while the panel is closed is kept for when it opens.
#[derive(Debug, Default)]
pub(crate) struct PublishedQuery {
    /// The query as of the last frame, or as the last call or control left it.
    query: TrackTableQuery,
    /// Whether one has written `query` since the panel last took it.
    is_new: bool,
    /// The column another panel's control listed the points by, for the panel
    /// to scroll sideways to; `None` once the panel has taken it.
    into_view: Option<TrackTableColumn>,
}

impl PublishedQuery {
    /// Leave the query another panel's control asks for: the points whose
    /// `column` lies between the two `bounds`, both included and each `None`
    /// for no bound, the largest first.
    ///
    /// Every other bound is cleared and *Seen in selected image* is turned
    /// off, since either would leave out points that were asked for. `column`
    /// is shown, so that it does not filter or order the rows unseen; the
    /// other columns shown and *Filter the 3D view* stay as they are. The
    /// table scrolls sideways once to bring `column` into view, since a column
    /// shown last can lie past the panel's edge.
    pub(crate) fn list_largest(&mut self, column: TrackTableColumn, bounds: [Option<f64>; 2]) {
        let query = &mut self.query;
        query.bounds = std::array::from_fn(|_| BoundText::default());
        let [min, max] = bounds.map(|end| end.map_or_else(String::new, |v| v.to_string()));
        *query.bound_mut(column) = BoundText { min, max };
        query.sort = Some(TableSort {
            column,
            descending: true,
        });
        query.seen_in_selected_image = false;
        query.set_shown(column, true);
        self.is_new = true;
        self.into_view = Some(column);
    }
}

/// What the row list was computed from. Compared once per frame, which costs
/// nothing beside running the query again over a million rows.
#[derive(Debug, Clone, PartialEq)]
struct RowInputs {
    node: ReconId,
    document: VersionSerial,
    /// The columns the cached table held, in [`TrackTableColumn::ALL`] order.
    held: Vec<TrackTableColumn>,
    /// Which filling of the colour residuals' column it held
    /// ([`crate::track_table::TrackTableCache::residual_filling`]).
    residual_filling: u64,
    bounds: Vec<ColumnBounds>,
    seen_in_image: Option<u32>,
    order_by: Option<(TrackTableColumn, SortOrder)>,
}

/// The rows that pass the query, in its order, kept between frames.
#[derive(Debug, Default)]
struct RowList {
    /// What the rows were computed from, or `None` before the first time.
    inputs: Option<RowInputs>,
    /// The matched point indexes, in order.
    rows: Vec<u32>,
    /// The query's refusal, when it refused.
    error: Option<String>,
    /// Per defect count of [`DEFECT_COLUMNS`], how many live points of the
    /// table the rows were computed from have a count that is not 0, `0`
    /// while the table does not hold the column.
    defects: [usize; DEFECT_COLUMNS.len()],
    /// How many times the rows have been computed, for the test that holds
    /// the rule that an unchanged query does not compute them again.
    recomputed: u64,
}

impl RowList {
    /// The defect counts in which the table has a point whose count is not
    /// 0, in [`DEFECT_COLUMNS`] order.
    fn defective(&self) -> Vec<TrackTableColumn> {
        DEFECT_COLUMNS
            .into_iter()
            .zip(self.defects)
            .filter(|&(_, count)| count > 0)
            .map(|(column, _)| column)
            .collect()
    }

    /// Compute the rows again when `inputs` differ from the ones they were
    /// computed from, and answer whether the query or the node moved, which
    /// puts other rows at the top. A new version or a column landing in the
    /// cache moves neither.
    fn refresh(
        &mut self,
        edited: &EditedReconstruction,
        table: &TrackTable,
        inputs: RowInputs,
    ) -> bool {
        let moved = match &self.inputs {
            Some(old) if *old == inputs => return false,
            Some(old) => {
                old.node != inputs.node
                    || old.bounds != inputs.bounds
                    || old.seen_in_image != inputs.seen_in_image
                    || old.order_by != inputs.order_by
            }
            None => true,
        };
        let options = TrackTableQueryOptions {
            bounds: inputs.bounds.clone(),
            seen_in_image: inputs.seen_in_image,
            order_by: inputs.order_by,
        };
        match query_points(edited, table, &options) {
            Ok(rows) => {
                self.rows = rows;
                self.error = None;
            }
            Err(error) => {
                self.rows.clear();
                self.error = Some(error.to_string());
            }
        }
        // Counted with the rows, so once per change of the table rather than
        // once per frame.
        self.defects = DEFECT_COLUMNS.map(|column| {
            table
                .values(column)
                .map_or(0, |values| values.iter().filter(|&&v| v > 0.0).count())
        });
        self.inputs = Some(inputs);
        self.recomputed += 1;
        moved
    }
}

/// The label of the box that keeps only the points the selected image
/// observes. It does not name the image, so a long image name does not push
/// the header onto a second line; the hover text names it.
const SEEN_IN_SELECTED_IMAGE: &str = "Seen in selected image";

/// The hover text of the [`SEEN_IN_SELECTED_IMAGE`] box: what it keeps, and
/// the selected image's name, or that no image of the reconstruction is
/// selected and the box filters nothing.
fn seen_in_selected_image_hover(image_name: Option<&str>) -> String {
    match image_name {
        Some(name) => format!("Keep only the points seen in the selected image, {name}."),
        None => "Keep only the points seen in the selected image. No image of this \
                 reconstruction is selected, so this filters nothing."
            .to_string(),
    }
}

/// The name of the picture size's dropdown, which is also the label drawn
/// before it.
const SIZE_NAME: &str = "Size";

/// A picture size as the dropdown writes it: `64 pt`.
fn size_text(size: f32) -> String {
    format!("{size} pt")
}

/// The *Size* label and the dropdown of [`PICTURE_SIZES`] over `size`.
///
/// The dropdown carries [`SIZE_NAME`] as its AccessKit label, which is the
/// name `get_widgets` lists it under, and the size it shows as its value.
/// egui's `labelled_by`, which links it to the label for a screen reader,
/// leaves the label empty.
fn size_dropdown(ui: &mut egui::Ui, size: &mut f32) {
    let label = ui.label(SIZE_NAME);
    // As wide as the widest size and the arrow, not egui's default combo
    // width, so the header keeps its room; the same for every size, so the
    // header does not shift when the size changes.
    let widest = PICTURE_SIZES
        .iter()
        .map(|&choice| {
            egui::WidgetText::from(size_text(choice))
                .into_galley(
                    ui,
                    Some(egui::TextWrapMode::Extend),
                    f32::INFINITY,
                    egui::TextStyle::Button,
                )
                .size()
                .x
        })
        .fold(0.0, f32::max);
    let spacing = ui.spacing();
    let width = widest + spacing.icon_spacing + spacing.icon_width + 2.0 * spacing.button_padding.x;
    let response = egui::ComboBox::from_id_salt("track_table_picture_size")
        .width(width)
        .selected_text(size_text(*size))
        .show_ui(ui, |ui| {
            for choice in PICTURE_SIZES {
                ui.selectable_value(size, choice, size_text(choice));
            }
        })
        .response
        .labelled_by(label.id);
    ui.ctx()
        .accesskit_node_builder(response.id, |node| node.set_label(SIZE_NAME));
    response
        .on_hover_text(
            "The size of the pictures, which sets the height of the rows. The rows at the top \
             stay there when it changes.",
        )
        .on_disabled_hover_text(
            "The size of the pictures. No picture column is shown, so the rows are a line of \
             text high.",
        );
}

/// What the query cannot apply to the reconstruction on show, said in the
/// header so that nothing filters unseen and nothing is dropped unsaid.
#[derive(Debug, Default, PartialEq)]
struct Unapplied {
    /// Columns holding a bound or the sort that the reconstruction cannot
    /// supply: kept, and applied again once one that can is selected.
    unsupplied: Vec<TrackTableColumn>,
    /// Columns holding a bound that the cache does not hold yet and a job
    /// computes. One the photographs fill is in neither list: nothing computes
    /// it until a person asks, so the rest of the query does not wait for it,
    /// and [`residuals_text`] says that it is not applied.
    pending_bounds: Vec<TrackTableColumn>,
    /// The sort's column, when the cache does not hold it yet and a job
    /// computes it.
    pending_sort: Option<TrackTableColumn>,
}

impl Unapplied {
    /// Whether a bound or the sort waits for a column the cache does not hold
    /// yet.
    fn is_pending(&self) -> bool {
        !self.pending_bounds.is_empty() || self.pending_sort.is_some()
    }

    /// The columns a bound or the sort waits for, in
    /// [`TrackTableColumn::ALL`] order.
    fn pending(&self) -> Vec<TrackTableColumn> {
        TrackTableColumn::ALL
            .into_iter()
            .filter(|c| self.pending_bounds.contains(c) || self.pending_sort == Some(*c))
            .collect()
    }
}

/// The picture size the *Size* dropdown sets, in points: the side of each
/// picture, and with [`PICTURE_PAD`] above and below, the row height while a
/// picture column is shown. Panel state like the query, and not saved.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PictureSize(f32);

impl Default for PictureSize {
    fn default() -> Self {
        Self(DEFAULT_PICTURE_SIZE)
    }
}

/// Whether the rows on screen have stopped changing: the range of rows the
/// last frame drew and when it last changed, in egui's time.
#[derive(Debug, Clone, Default)]
struct ScrollMotion {
    /// The rows the last frame drew, by their place in the row list.
    range: Option<std::ops::Range<usize>>,
    /// When `range` last changed, or `None` while it has not changed since
    /// the panel first drew rows.
    changed_at: Option<f64>,
}

impl ScrollMotion {
    /// Note that the frame at `now` draws `range`, and answer how long until
    /// the rows count as stopped: `None` once they have stayed the same for
    /// [`SCROLL_SETTLE_S`], or from the first frame that draws rows.
    fn observe(&mut self, range: std::ops::Range<usize>, now: f64) -> Option<f64> {
        if self.range.as_ref().is_some_and(|last| *last != range) {
            self.changed_at = Some(now);
        }
        self.range = Some(range);
        let waited = now - self.changed_at?;
        (waited < SCROLL_SETTLE_S).then_some(SCROLL_SETTLE_S - waited)
    }
}

/// The Track Table panel's state: its query, the row list, the picture size
/// and the pictures drawn, and what it remembers of the last frame to keep the
/// selection, the hover and the scroll position in step.
#[derive(Debug, Default)]
pub(crate) struct TrackTablePanel {
    /// The query, which is panel state.
    query: TrackTableQuery,
    /// The rows that pass it, kept between frames.
    rows: RowList,
    /// The picture size the header's *Size* dropdown sets.
    picture_size: PictureSize,
    /// The textures of the pictures drawn, kept between frames.
    pictures: PictureTextures,
    /// The region pool the *Crop* cells and their hover views read their
    /// photographs through.
    regions: crate::patch_pictures::PanelRegionPool,
    /// The photograph tiles each *Crop* cell drawn last frame and not made
    /// yet needed when its crop was last tried ([`crate::state::read_peeked`]).
    needs: HashMap<PictureKey, Vec<TileKey>>,
    /// The row height and the vertical scroll offset of the last frame's
    /// rows, so that a new row height (the *Size* dropdown, or a picture column
    /// shown or hidden) keeps the same rows at the top.
    scroll: Option<(f32, f32)>,
    /// Whether the rows on screen have stopped changing, which the *Crop*
    /// column waits for before it asks for photographs and picks.
    motion: ScrollMotion,
    /// The selected point as of the last frame, so that a selection made
    /// elsewhere scrolls its row into view once.
    seen_selection: Option<PointRef>,
    /// The kept set last published to the 3D view, with the node and the row
    /// list's [`RowList::recomputed`] count it was built at, so it is built
    /// again only when the rows are ([`filter`]).
    kept: Option<(ReconId, u64, Arc<KeptPoints>)>,
    /// Whether the panel drew in this frame, which the frame reads after the
    /// dock with [`Self::after_dock`].
    drawn_this_frame: bool,
    /// Whether rows computed again while the panel was hidden put other rows
    /// first, so the panel scrolls to the top when it next draws.
    scroll_to_top: bool,
    /// The column the next frame that draws up-to-date rows scrolls sideways
    /// to, once ([`PublishedQuery::list_largest`]).
    into_view: Option<TrackTableColumn>,
    /// A row's double-click, kept for `app.rs` to apply after the dock is back
    /// in the state. See [`Self::take_point_open`].
    point_open: Option<PointRef>,
    /// The entry chosen in a row's point menu, kept for `app.rs` to apply
    /// after the dock is back in the state. See [`Self::take_point_gesture`].
    point_gesture: Option<PointGesture>,
    /// The point the row's point menu stood on in the last frame, `None` with
    /// no menu up.
    #[cfg(test)]
    menu_point: Option<PointRef>,
    /// The point menu's entries the last frame laid out, each with its
    /// rectangle; empty with no menu up.
    #[cfg(test)]
    menu_entries: Vec<(&'static str, egui::Rect)>,
    /// The rows the last frame drew, each with its rectangle.
    #[cfg(test)]
    drawn: Vec<(u32, egui::Rect)>,
    /// The picture cells the last frame drew: the row's point, the column
    /// and what the cell drew.
    #[cfg(test)]
    drawn_pictures: Vec<(u32, PictureColumn, CellPicture)>,
    /// Every image whose photograph tiles a *Crop* cell asked for, in order,
    /// over every frame.
    #[cfg(test)]
    requested_photographs: Vec<usize>,
}

/// What [`TrackTablePanel::refresh_rows`] found.
struct Refreshed {
    /// Whether the rows on show are of the version before an edit.
    stale: bool,
    /// What of the query the table on show cannot apply, or `None` with no
    /// table to show.
    unapplied: Option<Unapplied>,
    /// Whether the rows were computed again for a moved query or node, which
    /// puts other rows at the top.
    reordered: bool,
}

/// What the panel's frame asked the state for, applied once the node it drew
/// is no longer borrowed.
#[derive(Debug, Default)]
struct Asked {
    /// A row was clicked: its point, and which of G1's clicks it was.
    select: Option<(PointRef, Click)>,
    /// A row was double-clicked without Ctrl held: its point.
    open: Option<PointRef>,
    /// The entry chosen in a row's point menu.
    gesture: Option<PointGesture>,
    /// The point the row's point menu stands on.
    #[cfg(test)]
    menu_point: Option<PointRef>,
    /// The point menu's entries laid out, each with its rectangle.
    #[cfg(test)]
    menu_entries: Vec<(&'static str, egui::Rect)>,
    /// `Some` while the panel owns the hover: the row under the pointer, or
    /// `None` over no row.
    hover: Option<Option<PointRef>>,
    /// The rows drawn, each with its rectangle, for a test to click.
    #[cfg(test)]
    drawn: Vec<(u32, egui::Rect)>,
    /// The picture cells drawn, for a test to read.
    #[cfg(test)]
    pictures: Vec<(u32, PictureColumn, CellPicture)>,
    /// The points of the drawn rows whose crops wait for a reference pick,
    /// with their node and version, on a frame whose rows have stopped
    /// changing and are of the version at the cursor; `None` otherwise.
    picks: Option<(ReconId, VersionSerial, Vec<u32>)>,
    /// The images whose photograph tiles the drawn crops asked for.
    #[cfg(test)]
    requested: Vec<usize>,
}

impl TrackTablePanel {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Take the row double-click the last frame reported, if any: the point
    /// to put on the bench, raise Track View on and move the 3D view onto
    /// (`app::apply_point_open`).
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// the Image Detail panel's point gesture is drained there: the gesture
    /// ends in raising Track View, and applied inside the tab body the raise
    /// would land on the placeholder dock and be thrown away with it.
    pub(crate) fn take_point_open(&mut self) -> Option<PointRef> {
        self.point_open.take()
    }

    /// Take the entry the last frame's row point menu chose, if any, for
    /// `app.rs` to apply through `AppState::apply_point_gesture`, as it applies
    /// the 3D view's and Image Detail's, once the dock is back in the state
    /// for the reason [`Self::take_point_open`] gives.
    pub(crate) fn take_point_gesture(&mut self) -> Option<PointGesture> {
        self.point_gesture.take()
    }

    /// The point the row's point menu stood on in the last frame.
    #[cfg(test)]
    fn menu_point(&self) -> Option<PointRef> {
        self.menu_point
    }

    /// The point menu's entries the last frame laid out, each with its
    /// rectangle.
    #[cfg(test)]
    fn menu_entries(&self) -> &[(&'static str, egui::Rect)] {
        &self.menu_entries
    }

    /// The matched point indexes, in order, as of the last frame drawn.
    #[cfg(test)]
    pub(crate) fn rows(&self) -> &[u32] {
        &self.rows.rows
    }

    /// How many times the row list has been computed.
    #[cfg(test)]
    fn recomputed(&self) -> u64 {
        self.rows.recomputed
    }

    /// The rows the last frame drew, each with its rectangle.
    #[cfg(test)]
    fn drawn(&self) -> &[(u32, egui::Rect)] {
        &self.drawn
    }

    /// The row inputs and what of the query they leave out, for the node and
    /// the table on show.
    fn row_inputs(
        &self,
        node: &SceneNode,
        table: &TrackTable,
        residual_filling: u64,
        selected_image: Option<u32>,
    ) -> (RowInputs, Unapplied) {
        let edited = node.edited();
        let mut unapplied = Unapplied::default();
        let mut bounds = Vec::new();
        for column in TrackTableColumn::ALL {
            let text = self.query.bound(column);
            if !text.is_set() {
                continue;
            }
            if !offered(column, edited) {
                unapplied.unsupplied.push(column);
            } else if !table.has(column) {
                if column.cost() != ColumnCost::Supplied {
                    unapplied.pending_bounds.push(column);
                }
            } else {
                bounds.extend(text.parsed(column));
            }
        }
        let order_by = self.query.sort.and_then(|sort| {
            let usable = if !offered(sort.column, edited) {
                if !unapplied.unsupplied.contains(&sort.column) {
                    unapplied.unsupplied.push(sort.column);
                }
                false
            } else if !table.has(sort.column) {
                unapplied.pending_sort =
                    Some(sort.column).filter(|c| c.cost() != ColumnCost::Supplied);
                false
            } else {
                true
            };
            usable.then_some((
                sort.column,
                if sort.descending {
                    SortOrder::Descending
                } else {
                    SortOrder::Ascending
                },
            ))
        });
        let inputs = RowInputs {
            node: node.id,
            document: node.history.current_version().document_serial,
            held: TrackTableColumn::ALL
                .into_iter()
                .filter(|&c| table.has(c))
                .collect(),
            residual_filling,
            bounds,
            seen_in_image: if self.query.seen_in_selected_image {
                selected_image
            } else {
                None
            },
            order_by,
        };
        (inputs, unapplied)
    }

    /// Take the query a `set_track_table_query` call or another panel's
    /// control left on `AppState`, if one did since the last frame.
    fn take_published_query(&mut self, state: &mut AppState) {
        let published = &mut state.track_table_query;
        if std::mem::take(&mut published.is_new) {
            self.query = published.query.clone();
        }
        self.into_view = published.into_view.take().or(self.into_view);
    }

    /// Publish the query to `AppState`, where the wire reads it.
    fn publish_query(&self, state: &mut AppState) {
        if state.track_table_query.query != self.query {
            state.track_table_query.query = self.query.clone();
        }
    }

    /// Draw the panel for the selected reconstruction.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, state: &mut AppState) {
        self.take_published_query(state);
        self.show_selected(ui, state);
        self.publish_query(state);
    }

    /// The frame of [`Self::show`] between taking and publishing the query.
    fn show_selected(&mut self, ui: &mut egui::Ui, state: &mut AppState) {
        self.drawn_this_frame = true;
        let Some(id) =
            crate::scene::selected_node(&state.scene, state.selected_recon).map(|n| n.id)
        else {
            state.filter_3d = None;
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
            return;
        };
        let before = self.query.clone();
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut asked = self.show_node(ui, state, id);
        // After the frame's edits of the query, so a column ticked or a
        // heading clicked in this frame is computed from the drive that
        // follows the egui pass.
        state.want_track_table_columns(
            id,
            self.query.needed_computed(),
            self.query.ordering_computed(),
        );
        // After the frame's edits of the query too, so a box ticked in this
        // frame filters the 3D view drawn after it.
        self.publish_filter_3d(state, id);
        // The rows are computed from the query at the top of a frame, so an
        // edit this frame made shows in the next one, which is asked for here
        // rather than left to the next input event.
        if self.query != before {
            ui.ctx().request_repaint();
        }
        #[cfg(test)]
        {
            self.drawn = std::mem::take(&mut asked.drawn);
            self.drawn_pictures = std::mem::take(&mut asked.pictures);
            self.requested_photographs.append(&mut asked.requested);
            self.menu_point = asked.menu_point;
            self.menu_entries = std::mem::take(&mut asked.menu_entries);
        }
        if let Some((node, document, points)) = asked.picks.take() {
            state.want_reference_picks(node, document, points);
        }
        if let Some((point, click)) = asked.select {
            state.click_point(point, click);
            // The panel made this selection, so it scrolls nothing into view.
            self.seen_selection = state.selected_point;
        }
        if let Some(point) = asked.open {
            self.point_open = Some(point);
        }
        if let Some(gesture) = asked.gesture {
            self.point_gesture = Some(gesture);
        }
        // The table owns the hover while the pointer is over its live rows,
        // and produces no hovered image.
        if let Some(hover) = asked.hover {
            state.own_hover(None, hover);
        }
    }

    /// Compute the row list for the node `id`, which is loaded, again when
    /// its inputs moved and the rows can be: the part of a frame that does
    /// not draw, which [`Self::after_dock`] runs for a hidden panel too.
    fn refresh_rows(&mut self, state: &AppState, id: ReconId) -> Refreshed {
        let node = state.node(id).expect("the selected node is loaded");
        let edited = node.edited();
        let selected_image = state
            .selected_image
            .and_then(|image| image.index_in(id))
            .map(|index| index as u32);
        let current = state.track_table(id);
        // While the table of a new version is computed, the table the row
        // list was computed from is kept on show, marked out of date: the
        // cache holds it until the new one replaces it.
        let previous = match current {
            Some(_) => None,
            None => state.track_tables.latest(id).and_then(|(document, table)| {
                let inputs = self.rows.inputs.as_ref()?;
                (inputs.node == id && inputs.document == document && self.rows.error.is_none())
                    .then_some(table)
            }),
        };
        let stale = previous.is_some();
        let table = current.or(previous);

        // The rows first, so the header counts the rows this frame draws. Out
        // of date, they are not computed again: the old table's rows and the
        // new version's observations do not go together, so a change of the
        // query waits for the new table. While a bound or the sort waits for a
        // column the cache does not hold yet, rows already computed for this
        // version stay as they are rather than being ordered or filtered by
        // part of the query; with none, as when the table first lands, the
        // rest of the query is applied.
        let mut reordered = false;
        let unapplied = table.map(|table| {
            let (inputs, unapplied) = self.row_inputs(
                node,
                table,
                state.track_tables.residual_filling(id),
                selected_image,
            );
            let waiting = unapplied.is_pending()
                && self.rows.error.is_none()
                && self
                    .rows
                    .inputs
                    .as_ref()
                    .is_some_and(|old| old.node == id && old.document == inputs.document);
            if !stale && !waiting {
                reordered = self.rows.refresh(edited, table, inputs);
            }
            unapplied
        });
        Refreshed {
            stale,
            unapplied,
            reordered,
        }
    }

    /// The panel body for the node `id`, which is loaded.
    fn show_node(&mut self, ui: &mut egui::Ui, state: &AppState, id: ReconId) -> Asked {
        let mut asked = Asked::default();
        let Refreshed {
            stale,
            unapplied,
            reordered,
        } = self.refresh_rows(state, id);
        let reordered = reordered || std::mem::take(&mut self.scroll_to_top);
        let node = state.node(id).expect("the selected node is loaded");
        let edited = node.edited();
        let selected_image = state
            .selected_image
            .and_then(|image| image.index_in(id))
            .map(|index| index as u32);
        // Out of date, the table on show is the one the row list was computed
        // from, which the cache still holds (`refresh_rows`).
        let table = if stale {
            state.track_tables.latest(id).map(|(_, table)| table)
        } else {
            state.track_table(id)
        };

        self.show_header(ui, node, table, stale, selected_image);
        self.show_filter_line(ui, node);
        if let Some(unapplied) = &unapplied {
            show_unapplied(ui, node, unapplied);
        }
        self.show_residuals_line(ui, state, id);
        ui.separator();

        let Some(table) = table else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(
                    egui::RichText::new(format!(
                        "Computing the track table of {}\u{2026}",
                        node.label
                    ))
                    .weak(),
                );
            });
            return asked;
        };
        if let Some(error) = &self.rows.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
            return asked;
        }

        let layout = ColumnLayout::new(
            ui,
            &self.query.visible_pictures(edited),
            &self.query.visible(&self.rows.defective()),
            edited,
            self.picture_size.0,
        );
        let selected = state.selected_point.filter(|p| p.recon == id);
        // A selection made elsewhere scrolls its row into view; otherwise a
        // new sort, new bounds or another reconstruction starts at the top,
        // where the rows the query puts first are. Out of date, the rows may
        // name points the new version deleted, so the selection is looked for
        // once the new table lands.
        let scroll_to = if stale {
            None
        } else if state.selected_point != self.seen_selection {
            self.seen_selection = state.selected_point;
            selected.and_then(|p| self.rows.rows.iter().position(|&row| row == p.point))
        } else {
            None
        }
        .or(reordered.then_some(0));
        let hovered = state.hovered_point.filter(|p| p.recon == id);

        // The headings and the bounds are above the rows' scroll area, so they
        // stay put while the rows scroll up and down. Their space is taken
        // now and they are drawn after the rows, from the left edge the rows
        // were drawn from on this frame, so a sideways scroll moves them with
        // the columns under them, as Track View's headings do. The Point
        // column is pinned at the panel's left edge, in the rows and above
        // them.
        let heading_band = reserve_band(ui, heading_height(ui));
        let bounds_band = reserve_band(ui, bounds_height(ui));
        let mut left = heading_band.left();
        // Kept while the rows are out of date, since the new version's table
        // can have other columns; dropped where no row is there to scroll.
        let into_view = if stale { None } else { self.into_view.take() };
        if self.rows.rows.is_empty() {
            ui.label(egui::RichText::new("No point passes the bounds.").weak());
        } else {
            let document = self
                .rows
                .inputs
                .as_ref()
                .expect("rows on show were computed")
                .document;
            let rows = RowsView {
                state,
                node,
                table,
                rows: &self.rows.rows,
                document,
                layout: &layout,
                into_view,
                selected,
                hovered,
                stale,
                regions: &self.regions,
                needs: RefCell::new(std::mem::take(&mut self.needs)),
                still_needed: RefCell::new(HashMap::new()),
                wanted_picks: RefCell::new(Vec::new()),
                requested: RefCell::new(Vec::new()),
            };
            self.pictures.begin_frame();
            let shown = rows.show(
                ui,
                scroll_to,
                self.scroll,
                &mut self.motion,
                &mut self.pictures,
                &mut asked,
            );
            self.pictures.end_frame();
            self.needs = rows.still_needed.take();
            if shown.settled && !stale {
                asked.picks = Some((id, document, rows.wanted_picks.take()));
            }
            #[cfg(test)]
            asked.requested.append(&mut rows.requested.borrow_mut());
            self.scroll = Some(shown.scroll);
            left = shown.left;
        }
        // Out of date, the headings and the boxes stay live: an edit of them
        // changes the query, and the rows follow it once the new table lands.
        self.show_headings(ui, heading_band, left, &layout);
        self.show_bounds(ui, bounds_band, left, &layout);
        asked
    }

    /// The line under the header that says the colour residuals' column is
    /// empty and what fills it, while it is shown for the node `id` and the
    /// residuals of the version at its cursor are not computed.
    fn show_residuals_line(&self, ui: &mut egui::Ui, state: &AppState, id: ReconId) {
        let node = state.node(id).expect("the selected node is loaded");
        let filled = (state.track_table(id)).is_some_and(|table| table.has(RESIDUAL_COLUMN));
        if filled
            || state.colour_residuals(id).is_some()
            || !self.query.is_shown(RESIDUAL_COLUMN, &[])
            || !offered(RESIDUAL_COLUMN, node.edited())
        {
            return;
        }
        let text = residuals_text(
            state.colour_residuals_run(id).is_some(),
            self.query.bound(RESIDUAL_COLUMN).is_set(),
            (self.query.sort).is_some_and(|sort| sort.column == RESIDUAL_COLUMN),
        );
        ui.label(egui::RichText::new(text).weak())
            .on_hover_text(column_description(RESIDUAL_COLUMN));
    }

    /// The header line: the reconstruction, the count of matched rows against
    /// live points, the Columns menu and the selected-image box.
    fn show_header(
        &mut self,
        ui: &mut egui::Ui,
        node: &SceneNode,
        table: Option<&TrackTable>,
        stale: bool,
        selected_image: Option<u32>,
    ) {
        let edited = node.edited();
        // The counts of the table on show, which the row list was computed
        // from.
        let defective = if table.is_some() {
            self.rows.defective()
        } else {
            Vec::new()
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(&node.label).strong());
            if let Some(table) = table {
                ui.label(format!(
                    "{} of {} points",
                    grouped(self.rows.rows.len()),
                    grouped(table.point_indexes().len())
                ));
            }
            if table.is_some() {
                for (column, count) in DEFECT_COLUMNS.into_iter().zip(self.rows.defects) {
                    if count > 0 {
                        let (text, hover) = defect_count_text(column, count);
                        ui.label(text).on_hover_text(hover);
                    }
                }
            }
            if stale {
                ui.spinner();
                ui.label(egui::RichText::new("Updating\u{2026}").weak())
                    .on_hover_text(
                        "The reconstruction has changed. These rows and the count are of the \
                         version before the change, and they are replaced when the track table \
                         of the version now shown is ready. Until then a row cannot be selected \
                         or hovered, since it may name a point that no longer exists, and a \
                         change of the bounds or the sort applies once the new rows arrive.",
                    );
            }
            let query = &mut self.query;
            egui::containers::menu::MenuButton::new("Columns")
                .config(
                    egui::containers::menu::MenuConfig::new()
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                )
                .ui(ui, |ui| {
                    // The picture columns first, as they are drawn.
                    for column in PictureColumn::ALL {
                        if !column.is_available(edited) {
                            continue;
                        }
                        let mut shown = query.pictures.contains(&column);
                        let response = ui
                            .checkbox(&mut shown, column.title())
                            .on_hover_text(column.description());
                        if response.changed() {
                            query.set_picture_shown(column, shown);
                        }
                    }
                    for column in TrackTableColumn::ALL {
                        if !offered(column, edited) {
                            continue;
                        }
                        let mut shown = query.is_shown(column, &defective);
                        let locked = shown && query.holds(column);
                        let response = ui
                            .add_enabled(
                                !locked,
                                egui::Checkbox::new(&mut shown, column_title(column)),
                            )
                            .on_hover_text(column_description(column))
                            .on_disabled_hover_text(format!(
                                "{} holds a bound or the sort. Clear them before hiding it, so \
                                 that a hidden column never filters or orders the rows.",
                                column_title(column)
                            ));
                        if response.changed() {
                            query.choose_shown(column, shown, &defective);
                        }
                    }
                });
            // The picture size, for a reconstruction with a picture column;
            // greyed while none is shown, since the rows are then text.
            if PictureColumn::ALL.iter().any(|c| c.is_available(edited)) {
                let pictures_shown = !query.visible_pictures(edited).is_empty();
                ui.add_enabled_ui(pictures_shown, |ui| {
                    // One group, so that a wrapping header line keeps the
                    // label beside its dropdown.
                    ui.horizontal(|ui| size_dropdown(ui, &mut self.picture_size.0));
                });
            }
            let image_name = selected_image.and_then(|index| {
                node.recon()
                    .image_set
                    .images
                    .get(index as usize)
                    .map(|image| image.name.clone())
            });
            // A fixed label, so the line does not grow with the image's name;
            // the hover text names the image.
            let mut text = egui::RichText::new(SEEN_IN_SELECTED_IMAGE);
            if image_name.is_none() && self.query.seen_in_selected_image {
                text = text.weak();
            }
            ui.checkbox(&mut self.query.seen_in_selected_image, text)
                .on_hover_text(seen_in_selected_image_hover(image_name.as_deref()));
        });
    }

    /// The heading row: a click on a value column's heading orders the rows
    /// by it, and a click on *Point* puts them back in point order. A picture
    /// column's heading takes no click, since its pictures have no order.
    fn show_headings(
        &mut self,
        ui: &mut egui::Ui,
        band: egui::Rect,
        left: f32,
        layout: &ColumnLayout,
    ) {
        let pinned_ui = &mut band_ui(ui, band);
        let scrolled_ui = &mut band_ui(ui, scrolled_part(band, layout.pinned_width));
        let height = band.height();
        let font = egui::TextStyle::Body.resolve(pinned_ui.style());
        for &(slot, x, width) in &layout.slots {
            let (ui, cell_left) = match slot {
                Slot::Point | Slot::Picture(_) => (&mut *pinned_ui, band.left() + x),
                Slot::Value(_) => (&mut *scrolled_ui, left + x),
            };
            let cell = egui::Rect::from_min_size(
                egui::pos2(cell_left, band.min.y),
                egui::vec2(width, height),
            );
            if let Slot::Picture(picture) = slot {
                ui.painter().text(
                    egui::pos2(cell.min.x + CELL_PAD, cell.center().y),
                    egui::Align2::LEFT_CENTER,
                    picture.title(),
                    font.clone(),
                    ui.visuals().text_color(),
                );
                let response = ui.interact(
                    cell,
                    ui.scope_id().with(("track_table_heading", slot)),
                    egui::Sense::hover(),
                );
                response.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::Role::Label, true, picture.title())
                });
                response.on_hover_text(picture.description());
                continue;
            }
            let response = ui.interact(
                cell,
                ui.scope_id().with(("track_table_heading", slot)),
                egui::Sense::click(),
            );
            let color = if response.hovered() {
                ui.visuals().strong_text_color()
            } else {
                ui.visuals().text_color()
            };
            let (title, column) = match slot {
                Slot::Value(column) => (column_title(column), Some(column)),
                _ => ("Point", None),
            };
            let word = ui.painter().text(
                egui::pos2(cell.min.x + CELL_PAD, cell.center().y),
                egui::Align2::LEFT_CENTER,
                title,
                font.clone(),
                color,
            );
            let sort = self.query.sort;
            match column {
                None => {
                    response.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::Role::Button, true, sort_name(title))
                    });
                    let clicked = response.clicked();
                    response.on_hover_text(match sort {
                        None => "The point's index. The rows are in increasing order by it.",
                        Some(_) => {
                            "The point's index. Click to put the rows back in increasing order \
                             by it."
                        }
                    });
                    if clicked {
                        self.query.sort = None;
                    }
                }
                Some(column) => {
                    if let Some(sort) = sort.filter(|sort| sort.column == column) {
                        paint_sort_triangle(
                            ui.painter(),
                            egui::pos2(
                                word.right() + 2.0 + SORT_TRIANGLE_HALF_WIDTH,
                                cell.center().y,
                            ),
                            sort.descending,
                            color,
                        );
                    }
                    response.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::Role::Button, true, sort_name(title))
                    });
                    let clicked = response.clicked();
                    response.on_hover_text(format!(
                        "{}\n\n`{}` on the wire.\n\n{}",
                        column_description(column),
                        column.wire_name(),
                        sort_hover(sort, column)
                    ));
                    if clicked {
                        self.query.click_heading(column);
                    }
                }
            }
        }
    }

    /// The bounds row under the headings: a minimum box and a maximum box per
    /// value column. An empty box sets no bound.
    fn show_bounds(
        &mut self,
        ui: &mut egui::Ui,
        band: egui::Rect,
        left: f32,
        layout: &ColumnLayout,
    ) {
        // The pinned columns have no boxes, and the value columns' boxes pass
        // under them, as their cells do.
        let ui = &mut band_ui(ui, scrolled_part(band, layout.pinned_width));
        let height = band.height();
        let rect = egui::Rect::from_min_size(
            egui::pos2(left, band.min.y),
            egui::vec2(layout.width, height),
        );
        for &(slot, x, width) in &layout.slots {
            let Slot::Value(column) = slot else {
                continue;
            };
            let cell = egui::Rect::from_min_size(
                egui::pos2(rect.min.x + x + 2.0, rect.min.y + 2.0),
                egui::vec2(width - 4.0, height - 4.0),
            );
            let mut cell_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(cell)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            cell_ui.set_clip_rect(ui.clip_rect());
            cell_ui.spacing_mut().item_spacing.x = 2.0;
            let box_width = (cell.width() - 2.0) / 2.0;
            let title = column_title(column);
            let bound = self.query.bound_mut(column);
            for (text, hint, end) in [
                (&mut bound.min, "min", "below"),
                (&mut bound.max, "max", "above"),
            ] {
                let bad = parse_bound(text).is_err();
                let mut edit = egui::TextEdit::singleline(text)
                    .hint_text(hint)
                    .desired_width(box_width)
                    .id_salt(("track_table_bound", column.wire_name(), hint));
                if bad {
                    edit = edit.text_color(cell_ui.visuals().error_fg_color);
                }
                let response = cell_ui.add_sized([box_width, cell.height()], edit);
                // Named for the column, so a screen reader and `get_widgets`
                // say which box this is rather than an unnamed text input.
                let value = text.clone();
                response.widget_info(|| {
                    let mut info = egui::WidgetInfo::text_edit(true, &value, &value, hint);
                    info.label = Some(format!("{hint}imum {title}"));
                    info
                });
                response.on_hover_text(if bad {
                    format!("This is not a number, so it sets no bound on {title}.")
                } else {
                    format!(
                        "The {hint}imum {title}: rows {end} it are hidden. An empty box sets no \
                         bound, and a row with no value fails any bound on its column."
                    )
                });
            }
        }
    }
}

/// Take a band of `height` across the panel, above the rows.
fn reserve_band(ui: &mut egui::Ui, height: f32) -> egui::Rect {
    let available = ui.available_rect_before_wrap();
    let rect = egui::Rect::from_min_size(available.min, egui::vec2(available.width(), height));
    ui.allocate_rect(rect, egui::Sense::hover()).rect
}

/// A child of `ui` that draws in `band` and is clipped to it, so a heading or
/// a box scrolled sideways past the panel's edge is cut off there.
fn band_ui(ui: &mut egui::Ui, band: egui::Rect) -> egui::Ui {
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(band));
    child.set_clip_rect(band.intersect(ui.clip_rect()));
    child
}

/// The part of `band` right of the pinned columns, `pinned_width` wide,
/// where the value columns scroll sideways.
fn scrolled_part(band: egui::Rect, pinned_width: f32) -> egui::Rect {
    let mut part = band;
    part.min.x = (band.min.x + pinned_width).min(band.max.x);
    part
}

/// The heading row's height.
fn heading_height(ui: &egui::Ui) -> f32 {
    ui.text_style_height(&egui::TextStyle::Body) + 6.0
}

/// The bounds row's height: one line of boxes.
fn bounds_height(ui: &egui::Ui) -> f32 {
    ui.spacing().interact_size.y + 4.0
}

/// The header's second line, when the query names columns it cannot apply.
fn show_unapplied(ui: &mut egui::Ui, node: &SceneNode, unapplied: &Unapplied) {
    let titles = |columns: &[TrackTableColumn]| {
        columns
            .iter()
            .map(|&c| column_title(c))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !unapplied.unsupplied.is_empty() {
        ui.label(egui::RichText::new(unsupplied_text(node, &unapplied.unsupplied)).weak());
    }
    if unapplied.is_pending() {
        let pending = unapplied.pending();
        ui.label(egui::RichText::new(waiting_text(unapplied)).weak())
            .on_hover_text(format!(
                "{} {} still being computed. Until then the rows are not filtered or sorted by \
                 {}: rows already listed stay as they are, and a change of the bounds or the \
                 sort applies once {} ready.",
                titles(&pending),
                if pending.len() == 1 { "is" } else { "are" },
                if pending.len() == 1 { "it" } else { "them" },
                if pending.len() == 1 {
                    "it is"
                } else {
                    "they are"
                },
            ));
    }
}

/// The line that says the query names columns the reconstruction on show
/// cannot supply. It opens with the sentence `find_points` refuses such a
/// column with, which names the columns by their wire names and lists the
/// ones the reconstruction can supply
/// ([`crate::track_table::cannot_supply_sentence`]), and goes on to say that
/// the bounds and the sort on them are kept.
fn unsupplied_text(node: &SceneNode, unsupplied: &[TrackTableColumn]) -> String {
    format!(
        "{} Not filtering or sorting by {}; the bounds are kept for a reconstruction that can.",
        crate::track_table::cannot_supply_sentence(&node.label, unsupplied, node.edited()),
        unsupplied
            .iter()
            .map(|&c| column_title(c))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The line that says the query waits for columns the cache does not hold
/// yet: *Sorting when Ray angle (°) is ready.*, *Filtering when … is ready.*
/// or *Filtering and sorting when … are ready.*, by what waits.
fn waiting_text(unapplied: &Unapplied) -> String {
    let pending = unapplied.pending();
    let doing = match (
        !unapplied.pending_bounds.is_empty(),
        unapplied.pending_sort.is_some(),
    ) {
        (true, true) => "Filtering and sorting",
        (true, false) => "Filtering",
        _ => "Sorting",
    };
    format!(
        "{doing} when {} {} ready.",
        pending
            .iter()
            .map(|&c| column_title(c))
            .collect::<Vec<_>>()
            .join(", "),
        if pending.len() == 1 { "is" } else { "are" }
    )
}

/// The line that says the colour residuals' column is empty: that a run is
/// computing them or what does, and what of the query it leaves out until
/// then.
fn residuals_text(running: bool, bounded: bool, sorted: bool) -> String {
    let title = column_title(RESIDUAL_COLUMN);
    let state = if running {
        format!("{title} is being computed.")
    } else {
        format!(
            "{title} is not computed for this version; Compute Residuals in the Colour Model \
             panel fills it."
        )
    };
    let doing = match (bounded, sorted) {
        (true, true) => "filtering or sorting",
        (true, false) => "filtering",
        (false, true) => "sorting",
        (false, false) => return state,
    };
    format!("{state} Not {doing} by it until then.")
}

/// One column the table draws.
///
/// The Point column and the value columns are text; a picture column draws a
/// picture per row, and while one is shown the row height follows the
/// picture size rather than the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    /// The point index, the row's key.
    Point,
    /// A picture column, pinned beside the Point column.
    Picture(PictureColumn),
    /// One track table column.
    Value(TrackTableColumn),
}

/// The columns drawn, left to right, each with its left edge and its width
/// from the table's left edge, and the height of every row.
struct ColumnLayout {
    slots: Vec<(Slot, f32, f32)>,
    width: f32,
    /// The width of the pinned columns: the Point column and the picture
    /// columns, which stay at the panel's left edge while the value columns
    /// scroll sideways under them.
    pinned_width: f32,
    /// The side of each picture.
    picture_size: f32,
    /// Every row's height: the picture size and [`PICTURE_PAD`] above and
    /// below while a picture column is shown, or a line of text where that is
    /// taller or while none is shown.
    row_height: f32,
}

impl ColumnLayout {
    /// The left edge and the width of value column `column`, `None` where it
    /// is not drawn.
    fn value_column(&self, column: TrackTableColumn) -> Option<(f32, f32)> {
        (self.slots.iter())
            .find(|(slot, _, _)| *slot == Slot::Value(column))
            .map(|&(_, x, width)| (x, width))
    }

    /// The Point column, then each picture column of `pictures` at
    /// `picture_size`, then each shown column `edited` can supply, each value
    /// column wide enough for its heading, its sort triangle and its two bound
    /// boxes.
    fn new(
        ui: &egui::Ui,
        pictures: &[PictureColumn],
        shown: &[TrackTableColumn],
        edited: &EditedReconstruction,
        picture_size: f32,
    ) -> Self {
        let font = egui::TextStyle::Body.resolve(ui.style());
        let title_width = |title: &str| {
            ui.painter()
                .layout_no_wrap(title.to_string(), font.clone(), egui::Color32::WHITE)
                .size()
                .x
        };
        let mut slots = vec![(Slot::Point, 0.0, POINT_WIDTH)];
        let mut x = POINT_WIDTH;
        for &picture in pictures {
            let width = (picture_size.max(title_width(picture.title())) + 2.0 * CELL_PAD).round();
            slots.push((Slot::Picture(picture), x, width));
            x += width;
        }
        let pinned_width = x;
        for &column in shown {
            if !offered(column, edited) {
                continue;
            }
            let title = title_width(column_title(column));
            let width =
                (title + 2.0 * CELL_PAD + 4.0 * SORT_TRIANGLE_HALF_WIDTH).max(MIN_VALUE_WIDTH);
            slots.push((Slot::Value(column), x, width));
            x += width;
        }
        let row_height = if pictures.is_empty() {
            text_row_height(ui)
        } else {
            (picture_size + 2.0 * PICTURE_PAD).max(text_row_height(ui))
        };
        Self {
            slots,
            width: x,
            pinned_width,
            picture_size,
            row_height,
        }
    }
}

/// The row height while no picture column is shown: a line of text.
fn text_row_height(ui: &egui::Ui) -> f32 {
    ui.text_style_height(&egui::TextStyle::Body) + 6.0
}

/// The rows, as one frame draws them.
struct RowsView<'a> {
    /// The state, for the photograph cache and the reference picks the
    /// *Crop* cells read.
    state: &'a AppState,
    node: &'a SceneNode,
    table: &'a TrackTable,
    rows: &'a [u32],
    /// The document serial of the version the rows belong to, which names
    /// their pictures: the node's serial at its cursor while the rows are up
    /// to date, the version before an edit while they are not.
    document: VersionSerial,
    layout: &'a ColumnLayout,
    /// The column this frame scrolls sideways to, if any.
    into_view: Option<TrackTableColumn>,
    selected: Option<PointRef>,
    hovered: Option<PointRef>,
    /// Whether the rows are of a version the node has left, kept on show
    /// while the new version's table is computed. Such rows are dimmed and
    /// take no click and no hover: one may name a point the new version
    /// deleted. Their pictures are the ones already drawn for that version,
    /// dimmed; none is made for them.
    stale: bool,
    /// The panel's region pool, which the *Crop* cells and their hover views
    /// read their photographs through.
    regions: &'a crate::patch_pictures::PanelRegionPool,
    /// The photograph tiles each *Crop* cell needed when its crop was last
    /// tried, as the last frame left them, taken out as the cells are drawn.
    needs: RefCell<HashMap<PictureKey, Vec<TileKey>>>,
    /// The tiles of the cells drawn in this frame whose crops are still
    /// loading, which the panel keeps for the next frame, so a cell that
    /// leaves the view leaves nothing kept.
    still_needed: RefCell<HashMap<PictureKey, Vec<TileKey>>>,
    /// The points whose crops wait for a reference pick, gathered as the
    /// cells are drawn on a frame whose rows have stopped changing.
    wanted_picks: RefCell<Vec<u32>>,
    /// The images whose photograph tiles the crops drawn asked for.
    requested: RefCell<Vec<usize>>,
}

/// What drawing the rows answers.
struct RowsShown {
    /// The left edge the rows were drawn from, which the headings follow.
    left: f32,
    /// The row height and the vertical scroll offset the rows were drawn at.
    scroll: (f32, f32),
    /// Whether the rows drawn have stopped changing, so the crops asked for
    /// their photographs and picks.
    settled: bool,
}

/// One picture cell a row drew: its column, its rectangle and its picture.
type DrawnPicture = (PictureColumn, egui::Rect, CellPicture);

impl RowsView<'_> {
    /// Ask the rows' scroll area, whose contents `ui` draws, to scroll
    /// sideways by the least that shows the value column at `left`, `width`
    /// wide, whole and clear of the pinned columns; not at all where it is
    /// shown so already. In a panel too narrow for both, its right end shows,
    /// where the values are.
    fn scroll_to_column(&self, ui: &egui::Ui, left: f32, width: f32) {
        let view = ui.clip_rect();
        let right = left + width;
        let past_right = right - view.right();
        let under_pinned = view.left() + self.layout.pinned_width - left;
        let by = if past_right > 0.0 {
            -past_right
        } else {
            under_pinned.clamp(0.0, -past_right)
        };
        if by != 0.0 {
            ui.scroll_with_delta(egui::vec2(by, 0.0));
        }
    }

    /// Draw the visible rows, scrolling row `scroll_to` into view, and column
    /// [`Self::into_view`] from the next frame on. With no row to scroll to
    /// and a row height other than the last frame's (`last_scroll`, the height
    /// and offset it was drawn at), the offset is scaled to the new height, so
    /// the same rows stay at the top. A click and a hover go into `asked`. The
    /// pinned cells are drawn at the viewport's left edge rather than the
    /// rows', so they stay there while the rest scrolls sideways. The pictures
    /// of the drawn rows come from `pictures`, which makes the ones it lacks
    /// for rows that are up to date. `motion` says whether the rows drawn have
    /// stopped changing; until they have, a crop asks for no photograph and no
    /// pick, and a repaint is asked for the moment they will count as stopped.
    fn show(
        &self,
        ui: &mut egui::Ui,
        scroll_to: Option<usize>,
        last_scroll: Option<(f32, f32)>,
        motion: &mut ScrollMotion,
        pictures: &mut PictureTextures,
        asked: &mut Asked,
    ) -> RowsShown {
        let row_height = self.layout.row_height;
        // Rows touch: the selection and hover fills meet, and row `k` starts at
        // exactly `k` row heights, which is what the scroll below aims at.
        ui.spacing_mut().item_spacing.y = 0.0;
        // Both ways: the columns can be wider than the panel.
        let mut area = egui::ScrollArea::both()
            .id_salt("track_table_rows")
            .auto_shrink([false, false])
            // The next frame draws the column in view.
            .animated(self.into_view.is_none());
        if let Some(row) = scroll_to {
            let centred = row as f32 * row_height - 0.5 * ui.available_height() + row_height;
            area = area.vertical_scroll_offset(centred.max(0.0));
        } else if let Some((last_height, last_offset)) =
            last_scroll.filter(|&(height, _)| height != row_height && height > 0.0)
        {
            area = area.vertical_scroll_offset(last_offset / last_height * row_height);
        }
        let pinned_left = ui.available_rect_before_wrap().left();
        let mut drawn_left = pinned_left;
        let now = ui.input(|i| i.time);
        let mut settled = true;
        let output = area.show_rows(ui, row_height, self.rows.len(), |ui, range| {
            ui.set_min_width(self.layout.width);
            let top = ui.max_rect().top();
            let left = ui.max_rect().left();
            drawn_left = left;
            if let Some((x, width)) = self.into_view.and_then(|c| self.layout.value_column(c)) {
                self.scroll_to_column(ui, left + x, width);
            }
            if let Some(wait) = motion.observe(range.clone(), now) {
                settled = false;
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(wait));
            }
            let mut hovered_row = None;
            // Every row's response before any row is painted, so the row a
            // menu is open on, or opens on with this frame's right-click, is
            // known when the rows are painted, and is drawn as the menu's
            // target from the frame the menu opens.
            let responses: Vec<(usize, u32, egui::Rect, egui::Response)> = range
                .clone()
                .enumerate()
                .map(|(k, position)| {
                    let point = self.rows[position];
                    let rect = egui::Rect::from_min_size(
                        egui::pos2(left, top + k as f32 * row_height),
                        egui::vec2(self.layout.width, row_height),
                    );
                    // The whole row, the pinned cells with it: they lie inside
                    // the row's rectangle wherever it is scrolled to.
                    let sense = if self.stale {
                        egui::Sense::hover()
                    } else {
                        egui::Sense::click()
                    };
                    let response =
                        ui.interact(rect, ui.scope_id().with(("track_table_row", point)), sense);
                    (position, point, rect, response)
                })
                .collect();
            let menu_point = self.menu_row(ui.ctx(), &responses).map(|point| PointRef {
                recon: self.node.id,
                point,
            });
            #[cfg(test)]
            {
                asked.menu_point = menu_point;
            }
            for (position, point, rect, response) in responses {
                let reference = PointRef {
                    recon: self.node.id,
                    point,
                };
                let selected = self.selected == Some(reference);
                let cells = self.paint_row(
                    ui,
                    rect,
                    pinned_left,
                    position,
                    reference,
                    menu_point == Some(reference),
                    pictures,
                    settled,
                );
                response.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::Role::Button,
                        true,
                        selected,
                        format!("Point #{point}"),
                    )
                });
                #[cfg(test)]
                {
                    asked.drawn.push((point, rect));
                    asked.pictures.extend(
                        cells
                            .iter()
                            .map(|&(column, _, picture)| (point, column, picture)),
                    );
                }
                if response.clicked() {
                    asked.select = Some((reference, Click::now(ui)));
                }
                // A Ctrl double-click is two Ctrl-clicks (G1), and opens
                // nothing.
                if response.double_clicked() && !Click::now(ui).toggles() {
                    asked.open = Some(reference);
                }
                // A row out of date takes no right-click, and the menu of a
                // row that went out of date while it was up is not shown,
                // which closes it.
                if !self.stale {
                    self.show_point_menu(&response, reference, asked);
                }
                if response.hovered() && !self.stale {
                    hovered_row = Some(reference);
                    // Minted for the row under the pointer only: an id walks
                    // the node's version graph.
                    let id = crate::scene::point_id(self.node, point as usize);
                    let under = ui
                        .ctx()
                        .pointer_hover_pos()
                        .and_then(|at| cells.iter().find(|(_, cell, _)| cell.contains(at)));
                    match under {
                        Some(&(column, _, picture)) => {
                            let size = hover_size(self.layout.picture_size);
                            let key = self.key(column, point);
                            response.on_hover_ui_at_pointer(|ui| {
                                self.show_picture_hover(
                                    ui, key, picture, size, pictures, &id, settled,
                                );
                            });
                        }
                        None => {
                            response.on_hover_text_at_pointer(format!("{id}. {ROW_HOVER}"));
                        }
                    }
                }
            }
            hovered_row
        });
        // The hover position rather than `rect_contains_pointer`, which reads
        // the last position a pointer that has left the window had; and only
        // where no popup or window lies over the rows.
        // Out of date, the rows do not own the hover: a pointer over them is
        // over no panel that produces one, and the dock forgets the hover
        // (`AppState::forget_unowned_hover`), as it does for the headings.
        let over = !self.stale
            && ui.ctx().pointer_hover_pos().is_some_and(|at| {
                output.inner_rect.contains(at) && ui.ctx().layer_id_at(at) == Some(ui.layer_id())
            });
        if over {
            asked.hover = Some(output.inner);
        }
        RowsShown {
            left: drawn_left,
            scroll: (row_height, output.state.unclamped_offset().y),
            settled,
        }
    }

    /// The cache key of `point`'s cell in `column`, for the version the rows
    /// belong to.
    fn key(&self, column: PictureColumn, point: u32) -> PictureKey {
        PictureKey {
            column,
            node: self.node.id,
            point,
            document: self.document,
        }
    }

    /// The *Crop* picture of `point`: its reference photograph cut around its
    /// patch's outline, or why there is none, or [`Made::NotYet`] while the
    /// photograph tiles it needs are loading or the reference is being
    /// picked.
    ///
    /// The photograph is the point's reference observation's. A point that
    /// stores none gets the reference-view rule's pick ([`picks`]), unless a
    /// bitmap writer already ran the rule for it and found no eligible view
    /// ([`rule_found_no_reference`]): then the cell says *no reference* at
    /// once. Only while `settled` does a crop ask for a pick or for its
    /// photograph tiles; until then it draws from what is there
    /// ([`crate::state::read_peeked_without_asking`]).
    fn crop_picture(&self, ctx: &egui::Context, point: u32, settled: bool) -> Made {
        let edited = self.node.edited();
        let recon = self.node.recon();
        let Some(view) = edited.point(point) else {
            return Made::Absent(Absent::NoPatch);
        };
        let Some(patch_frame) = view.patch_frame() else {
            return Made::Absent(Absent::NoPatch);
        };
        let stored = view
            .reference_observation()
            .and_then(|r| u32::try_from(r).ok());
        let reference = match stored {
            Some(reference) => reference,
            // A bitmap writer ran the rule for this point and found nothing.
            None if rule_found_no_reference(&view) => return Made::Absent(Absent::NoReference),
            None => match self
                .state
                .reference_pick(self.node.id, point, self.document)
            {
                Some(Some(reference)) => reference,
                Some(None) => return Made::Absent(Absent::NoReference),
                None => {
                    if settled {
                        self.wanted_picks.borrow_mut().push(point);
                    }
                    return Made::NotYet;
                }
            },
        } as usize;
        let (Some(observation), Some(keypoint)) = (
            view.observations().get(reference),
            view.keypoint_xy(reference),
        ) else {
            return Made::Absent(Absent::NoReference);
        };
        let image = observation.image_index as usize;
        let Some((camera, pose)) = crate::bench::geometry::view_of(&recon.image_set, image) else {
            return Made::Absent(Absent::Unreadable);
        };
        let Some(path) = crate::state::photograph_path(recon, image) else {
            return Made::Absent(Absent::Unreadable);
        };
        let outline = crop::patch_outline(
            &patch_frame,
            &camera,
            &pose,
            [f64::from(keypoint[0]), f64::from(keypoint[1])],
            view.point().position,
            ProjectionOf::Point,
        );
        // Read from the photograph tiles it needs, through the panel's pool:
        // the crop reads only the pixels its texels take.
        let key = self.key(PictureColumn::Crop, point);
        let mut needs = self.needs.borrow_mut().remove(&key).unwrap_or_default();
        let source = PhotographSource {
            cache: &self.state.photographs,
            requests: &self.state.photograph_requests,
            path: &path,
        };
        let pool = self.regions.pool();
        let render = |src: &_| crop::image(&outline, src, pool);
        let read = if settled {
            crate::state::read_peeked(source, &mut needs, ctx, render)
        } else {
            crate::state::read_peeked_without_asking(source, &mut needs, render)
        };
        match read {
            PeekedRead::Loading => {
                if settled {
                    self.requested.borrow_mut().push(image);
                }
                self.still_needed.borrow_mut().insert(key, needs);
                Made::NotYet
            }
            // Queued for *Build mipmaps* when the rows have stopped, as the
            // tiles would have been asked for; drawn with a spinner until the
            // run that makes the mipmap ends, with a repaint.
            PeekedRead::Building => Made::Building,
            PeekedRead::Read(Ok(Some(picture))) => Made::Crop {
                picture: Box::new(picture),
                outline: Box::new(outline),
                image,
            },
            PeekedRead::Read(Ok(None)) => Made::Absent(Absent::OffImage),
            PeekedRead::Read(Err(_)) | PeekedRead::Unreadable => Made::Absent(Absent::Unreadable),
        }
    }

    /// A picture cell's hover view: the picture with what it is, or why the
    /// cell has none, and the point's portable id `id` under it.
    ///
    /// A crop shows Track View's crop hover view: the photograph's name, then
    /// the crop in three times its width and height of the photograph with the
    /// outline, the dot at the keypoint and the ring where the point projects,
    /// then the caption under it. A patch shows the picture at `size` points
    /// with the stored-patch text, or, for a point that stores no reference,
    /// a text saying that the bitmap is not the render of the photograph the
    /// Crop column shows.
    ///
    /// The crop's hover view is cut from the photograph tiles it needs, which
    /// it asks for only while `settled`, as the cells do; until they are all
    /// there it says the photograph is loading.
    #[allow(clippy::too_many_arguments)]
    fn show_picture_hover(
        &self,
        ui: &mut egui::Ui,
        key: PictureKey,
        picture: CellPicture,
        size: f32,
        pictures: &mut PictureTextures,
        id: &str,
        settled: bool,
    ) {
        match (key.column, picture) {
            (PictureColumn::Crop, CellPicture::Texture(_)) => {
                let recon = self.node.recon();
                let image = pictures.crop(&key).map(|(_, _, image)| image);
                if let Some(name) = image
                    .and_then(|image| recon.image_set.images.get(image))
                    .map(|image| image.name.clone())
                {
                    ui.label(egui::RichText::new(name).strong());
                }
                let ctx = ui.ctx().clone();
                match pictures.crop_context(
                    &ctx,
                    key,
                    self.state,
                    recon,
                    settled,
                    self.regions.pool(),
                ) {
                    Err(NotCut::Loading) => {
                        ui.label(crate::patch_pictures::HOVER_LOADING);
                    }
                    Err(NotCut::Building) => crate::patch_pictures::show_building_mipmap(ui),
                    Ok(Ok(Some(drawn))) => drawn.show(ui),
                    Ok(Ok(None)) => {
                        ui.label("Nothing around this crop could be rendered.");
                    }
                    Ok(Err(why)) => {
                        ui.set_max_width(320.0);
                        ui.label(format!(
                            "The photograph of the point's reference observation could not be \
                             read: {why}"
                        ));
                    }
                }
            }
            (PictureColumn::Crop, CellPicture::Absent(absent)) => {
                ui.set_max_width(320.0);
                ui.label(crop_absent_hover(absent));
            }
            (PictureColumn::Crop, CellPicture::Building) => {
                ui.set_max_width(320.0);
                crate::patch_pictures::show_building_mipmap(ui);
                ui.label(
                    "The photograph of the point's reference observation is waiting for \
                     its mipmap, which the Build mipmaps task is making.",
                );
            }
            (PictureColumn::Crop, CellPicture::Waiting) => {
                ui.set_max_width(320.0);
                ui.label(
                    "The photograph of the point's reference observation is being read, or its \
                     reference is being picked.",
                );
            }
            (PictureColumn::Patch, CellPicture::Texture(texture)) => {
                ui.set_max_width(size.max(240.0));
                ui.add(egui::Image::new((texture, egui::vec2(size, size))));
                // Said only where the reconstruction has a Crop column for
                // the bitmap to differ from.
                let edited = self.node.edited();
                let unreferenced = PictureColumn::Crop.is_available(edited)
                    && !edited
                        .point(key.point)
                        .and_then(|view| view.reference_observation())
                        .is_some_and(|r| r >= 0);
                ui.label(format!(
                    "{}.",
                    if unreferenced {
                        crate::patch_pictures::UNREFERENCED_PATCH_HOVER
                    } else {
                        crate::patch_pictures::STORED_PATCH_HOVER
                    }
                ));
            }
            (PictureColumn::Patch, _) => {
                ui.set_max_width(size.max(240.0));
                ui.label(format!("{}.", crate::patch_pictures::NO_STORED_PATCH_HOVER));
            }
        }
        ui.label(format!("{id}. {ROW_HOVER}"));
    }

    /// The point of the row the point menu stands on in this frame, among
    /// `rows`, each drawn row's position, point, rectangle and response, read
    /// before the rows are painted: the live row right-clicked in this frame,
    /// unless its own menu was up, which that click closes; else, with no
    /// click and no Escape in this frame, either of which closes the menu that
    /// is up, the row whose menu is up. `None` while the rows are out of date.
    ///
    /// The menu's open state is egui's, read here as the menu itself reads it
    /// when [`Self::show_point_menu`] shows it later in the frame, so the
    /// row is marked from the frame its menu opens to the frame it closes.
    fn menu_row(
        &self,
        ctx: &egui::Context,
        rows: &[(usize, u32, egui::Rect, egui::Response)],
    ) -> Option<u32> {
        if self.stale {
            return None;
        }
        let open = |response: &egui::Response| {
            egui::Popup::is_id_open(ctx, egui::Popup::default_response_id(response))
        };
        if let Some((_, point, _, response)) = rows
            .iter()
            .find(|(.., response)| response.clicked_by(egui::PointerButton::Secondary))
        {
            return (!open(response)).then_some(*point);
        }
        if ctx.input(|i| i.pointer.any_click() || i.key_pressed(egui::Key::Escape)) {
            return None;
        }
        rows.iter()
            .find(|(.., response)| open(response))
            .map(|&(_, point, ..)| point)
    }

    /// The point menu on the row of `point`, laid out by
    /// [`crate::point_menu::show`], the function the 3D view's point menu
    /// calls, so the two places offer one menu (G8). A right-click opens it
    /// and selects nothing (G3); the entry chosen goes into `asked`, for
    /// `app.rs` to apply through `AppState::apply_point_gesture`.
    ///
    /// The menu stands on the point's centre: a row names no texel of the
    /// point's patch. A row has no pixel either, so the menu leaves out *New
    /// Measurement from Here*, *Set Endpoint A Here* and *Set Endpoint B
    /// Here*, which act at the spot pointed at, and reads neither the focused
    /// measurement item nor where a measurement could start.
    fn show_point_menu(&self, response: &egui::Response, point: PointRef, asked: &mut Asked) {
        #[cfg(test)]
        let mut entries = Vec::new();
        let shown = crate::context_menu::on_secondary_click(response).show(|ui| {
            // Read only while the menu is up, rather than for every row drawn.
            let busy = self.state.edit_refusal(point.recon);
            let inputs = crate::point_menu::PointMenuInputs {
                at_pixel: false,
                busy: busy.as_deref(),
                endpoint_target: None,
                measurement_start: &crate::bench::annotation::distance::MeasurementStart::default(),
            };
            let spot = crate::annotations::distance::PointSpot { point, texel: None };
            crate::point_menu::show(ui, spot, &self.state.scene, &inputs, &mut |_text, _rect| {
                #[cfg(test)]
                entries.push((_text, _rect));
            })
        });
        let Some(shown) = shown else {
            return;
        };
        #[cfg(test)]
        {
            asked.menu_entries = entries;
        }
        if let Some(gesture) = shown.inner {
            asked.gesture = Some(gesture);
        }
    }

    /// Paint one row: its fill, then each cell. The pinned cells, the Point
    /// cell and the pictures, are at `pinned_left`, the viewport's left edge,
    /// and the value cells are clipped to the right of them. Answers each
    /// picture cell drawn.
    ///
    /// The row is drawn with the hover highlight while it is hovered, and
    /// while the point menu stands on it (`menu_target`): a right-click
    /// selects nothing (G3 of the interaction rules), so the highlight is what
    /// shows which row the entries act on. A selected row keeps the selection
    /// highlight.
    #[allow(clippy::too_many_arguments)]
    fn paint_row(
        &self,
        ui: &egui::Ui,
        rect: egui::Rect,
        pinned_left: f32,
        position: usize,
        reference: PointRef,
        menu_target: bool,
        pictures: &mut PictureTextures,
        settled: bool,
    ) -> Vec<DrawnPicture> {
        let point = reference.point;
        let selected = self.selected == Some(reference);
        let hovered = menu_target || self.hovered == Some(reference);
        let visuals = ui.visuals();
        let fill = if selected {
            Some(visuals.selection.bg_fill)
        } else if hovered {
            Some(visuals.widgets.hovered.weak_bg_fill)
        } else if position % 2 == 1 {
            Some(visuals.faint_bg_color)
        } else {
            None
        };
        if let Some(fill) = fill {
            ui.painter().rect_filled(rect, 0.0, fill);
        }
        let color = if selected {
            visuals.selection.stroke.color
        } else if hovered {
            // The hover fill is lighter than the panel, so the text over it
            // is the strong colour to keep its contrast.
            visuals.strong_text_color()
        } else if self.stale {
            // Dimmed: the rows are of the version before an edit.
            visuals.weak_text_color()
        } else {
            visuals.text_color()
        };
        let font = egui::TextStyle::Body.resolve(ui.style());
        let row = self
            .table
            .point_indexes()
            .binary_search(&point)
            .expect("a matched point is a row of the table it was matched in");
        let clip = ui.clip_rect();
        let mut scrolled_clip = clip;
        scrolled_clip.min.x = scrolled_clip
            .min
            .x
            .max(pinned_left + self.layout.pinned_width);
        let scrolled = ui.painter().with_clip_rect(scrolled_clip);
        let mut cells = Vec::new();
        for &(slot, x, width) in &self.layout.slots {
            match slot {
                Slot::Point => {
                    ui.painter().text(
                        egui::pos2(pinned_left + CELL_PAD, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        format!("#{point}"),
                        font.clone(),
                        color,
                    );
                }
                Slot::Picture(column) => {
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(pinned_left + x, rect.min.y),
                        egui::vec2(width, rect.height()),
                    );
                    let key = self.key(column, point);
                    // Made only for a row of the version on show: a row of the
                    // version before an edit may name a point the edit deleted
                    // or changed, so it draws only what was drawn for it.
                    let edited = self.node.edited();
                    let make = || match column {
                        PictureColumn::Crop => self.crop_picture(ui.ctx(), point, settled),
                        PictureColumn::Patch => patch_image(edited, point),
                    };
                    let make: Option<&dyn Fn() -> Made> = (!self.stale).then_some(&make);
                    let picture = pictures.picture(ui.ctx(), key, make);
                    let crop = pictures.crop(&key).map(|(drawn, _, _)| drawn);
                    paint_picture(
                        ui,
                        cell,
                        self.layout.picture_size,
                        picture,
                        crop,
                        self.stale,
                    );
                    cells.push((column, cell, picture));
                }
                Slot::Value(column) => {
                    scrolled.text(
                        egui::pos2(rect.min.x + x + width - CELL_PAD, rect.center().y),
                        egui::Align2::RIGHT_CENTER,
                        cell_text(self.table, column, row),
                        font.clone(),
                        color,
                    );
                }
            }
        }
        cells
    }
}

/// Whether a bitmap writer has already run the reference-view rule for the
/// point of `view` and found no eligible view, so a pick would find nothing:
/// the point stores no reference (`-1` or no column) beside a bitmap row of
/// zeros. See `specs/gui/track-table.md` § "The reference photograph" for the
/// writers that leave that pair and the one other point that carries it.
fn rule_found_no_reference(view: &sfmtool_core::PointView<'_>) -> bool {
    view.reference_observation().is_none_or(|r| r < 0)
        && view
            .patch_bitmap()
            .is_some_and(|bitmap| !sfmtool_core::reconstruction::patch_bitmap_is_stored(bitmap))
}

/// What a *Crop* cell's hover says when the cell has no picture.
fn crop_absent_hover(absent: Absent) -> &'static str {
    match absent {
        Absent::NoPatch => {
            "The point has no patch frame, so there is no outline to cut a crop around."
        }
        Absent::Unreadable => "The photograph of the point's reference observation cannot be read.",
        Absent::NoReference => {
            "The point stores no reference observation and the reference-view rule picks none: \
             fewer than two photographs that see it can be read, or none of them sees its \
             patch well enough."
        }
        Absent::OffImage => {
            "No part of the patch's outline projects into the photograph of the point's \
             reference observation."
        }
    }
}

/// One cell's text: `…` for a column the cache does not hold yet, `-` for a
/// point with no value (the condition number and the inverse-depth z of a
/// point at infinity), a whole number for a count, `∞` for an infinite value
/// (the distance of a point at infinity), and three significant digits
/// otherwise, in scientific notation for a large condition number or
/// inverse-depth z, with a `+` after a self-similarity value that is a lower
/// bound ([`lower_bound_text`]). Positions keep up to three decimals however
/// large they are.
fn cell_text(table: &TrackTable, column: TrackTableColumn, row: usize) -> String {
    if column.is_f64() {
        return match table.values_f64(column) {
            None => "\u{2026}".to_string(),
            Some(values) => position_text(values[row]),
        };
    }
    let Some(values) = table.values(column) else {
        return "\u{2026}".to_string();
    };
    let v = values[row];
    if v.is_nan() {
        return "-".to_string();
    }
    match column {
        TrackTableColumn::TrackLength
        | TrackTableColumn::RepeatObservations
        | TrackTableColumn::BackFacingObservations
        | TrackTableColumn::NormalConfidence => format!("{}", v as i64),
        TrackTableColumn::MinZncc | TrackTableColumn::MinBlurMatchedBitmapZncc => {
            format!("{v:.2}")
        }
        TrackTableColumn::ConditionNumber | TrackTableColumn::InverseDepthZ => {
            compact(f64::from(v))
        }
        _ if table.is_at_least(column).is_some_and(|flags| flags[row]) => {
            lower_bound_text(column, f64::from(v))
        }
        _ => significant(f64::from(v), 3, 3),
    }
}

/// A value that is a lower bound, with a `+` after it as Track View marks
/// one: `3+` for a radius at the largest the reading searches, which reads
/// "that far or further", and otherwise the number to three significant
/// digits with the `+` after it (`2.41+`, an elongation's `8.12+`).
fn lower_bound_text(column: TrackTableColumn, v: f64) -> String {
    let cap =
        f64::from(sfmtool_core::patch::self_similarity::SelfSimilarityParams::default().max_radius);
    let is_radius = column != TrackTableColumn::ReferenceZnccSelfSimilarityElongation;
    if is_radius && v >= cap {
        format!("{cap:.0}+")
    } else {
        format!("{}+", significant(v, 3, 3))
    }
}

/// From this magnitude on, [`compact`] writes a value in scientific notation.
const SCIENTIFIC_FROM: f64 = 1e5;

/// A value that can run to many orders of magnitude, as a condition number
/// and an inverse-depth z can: three significant digits, written as `1.23e7`
/// from [`SCIENTIFIC_FROM`] on so the cell stays narrow; `∞` for an infinite
/// value.
fn compact(v: f64) -> String {
    if v.is_finite() && v.abs() >= SCIENTIFIC_FROM {
        format!("{v:.2e}")
    } else {
        significant(v, 3, 3)
    }
}

/// A position: four significant digits, with at most three
/// decimals and every whole digit kept.
fn position_text(v: f64) -> String {
    if v.is_nan() {
        return "-".to_string();
    }
    significant(v, 4, 3)
}

/// `v` to `digits` significant digits, with at most `max_decimals` decimals,
/// keeping every whole digit; `∞` or `-∞` for an infinite value.
fn significant(v: f64, digits: i32, max_decimals: i32) -> String {
    if v.is_infinite() {
        return if v > 0.0 { "\u{221e}" } else { "-\u{221e}" }.to_string();
    }
    if v.is_nan() {
        return "-".to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let magnitude = v.abs().log10().floor() as i32;
    let decimals = (digits - 1 - magnitude).clamp(0, max_decimals) as usize;
    format!("{v:.decimals$}")
}

/// A count with its thousands grouped by commas: `9,941`.
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (k, c) in digits.chars().enumerate() {
        if k > 0 && (digits.len() - k).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
