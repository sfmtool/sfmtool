// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane cells drawn over a row's tile and its hover view: what
//! the last *Masked Plane Normal* of a bench track read of the square around
//! its patch, each cell at the place that row's photograph shows it.
//!
//! See `specs/gui/track-view.md` § "The masked-plane cells". The cells are
//! [`crate::bench::masked_plane_states::MaskedPlaneCells`], kept for the
//! session beside the track. A row draws the cells its view matched, each at
//! the photograph position the fit reported for it, read into the row's
//! hover view as that view's own marks are ([`super::tile::context_places`]),
//! so a mark lies on the part of the photograph the fit matched the cell to
//! and not where the pose projects the cell.

use sfmtool_core::bench::{EditableTrack, MaskedPlaneCellClass, RenderSurface};
use sfmtool_core::SfmrReconstruction;

use crate::bench::masked_plane_states::MaskedPlaneCells;
use crate::patch_pictures::marks::CONTEXT_FACTOR;

/// The *Masked Plane Cells* box's label.
pub(super) const CELLS_LABEL: &str = "Masked Plane Cells";

/// The *Masked Plane Cells* box's hover text.
pub(super) const CELLS_HOVER: &str = "Draw the cells the last Masked Plane Normal of this \
     track read, over each row's tile and its hover view, where that row's photograph shows \
     them: a disc is a member cell, on the plane, and a square a cell off the plane, each red \
     above the plane and blue below it; a cross is a cell no one height fits, and a ring a \
     cell with too little texture or baseline to measure. The larger marks are the cells of \
     the patch's own square. Shown until the patch is moved or turned again, and on a row \
     until its keypoint moves";

/// A mark's radius as a share of the distance between neighbouring cells:
/// for a cell of the patch's own square, and for a cell of the rest of the
/// read square.
const PATCH_RADIUS: f32 = 0.42;
const REST_RADIUS: f32 = 0.26;

/// The least radius a mark is drawn at, in points.
const MIN_RADIUS: f32 = 1.2;

/// What one cell is drawn as, by its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MarkKind {
    /// A member cell: a disc in its height's colour, outlined dark.
    Member,
    /// A cell off the plane: a square in its height's colour, outlined
    /// white.
    Off,
    /// A cell no one height fits: a white cross.
    NoHeight,
    /// A cell with too little texture or baseline to measure: a grey ring.
    Unknown,
}

impl MarkKind {
    /// The mark of a cell of `class`; `None` for an `unseen` cell, which the
    /// reference's photograph does not hold and no view matched, so it is
    /// not drawn.
    fn of(class: MaskedPlaneCellClass) -> Option<Self> {
        match class {
            MaskedPlaneCellClass::Member => Some(Self::Member),
            MaskedPlaneCellClass::Off => Some(Self::Off),
            MaskedPlaneCellClass::NoHeight => Some(Self::NoHeight),
            MaskedPlaneCellClass::Unknown => Some(Self::Unknown),
            MaskedPlaneCellClass::Unseen => None,
        }
    }
}

/// One cell as one row draws it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CellMark {
    /// The cell, row-major on the fit's grid.
    pub(super) cell: usize,
    /// Where it is drawn, as a share of the hover view's picture from its
    /// top-left corner; the row's tile is the middle [`CONTEXT_FACTOR`]th.
    pub(super) at: [f32; 2],
    pub(super) kind: MarkKind,
    /// The colour of a member's disc and of an off cell's square, by the
    /// cell's height ([`height_colour`]).
    pub(super) colour: egui::Color32,
    /// Whether the cell's centre lies in the patch's own square.
    pub(super) in_patch: bool,
}

/// The cells one row draws.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct RowMarks {
    pub(super) marks: Vec<CellMark>,
    /// The distance between neighbouring cells, as a share of the hover
    /// view's picture.
    step: f32,
    /// The height the colours are full at, in half-extents
    /// ([`MaskedPlaneCells::height_scale`]).
    scale: f64,
    /// How many cells the fit read, and how many of them this view matched.
    cells: usize,
    matched: usize,
}

/// The colour of a cell `height` half-extents above the plane, on the ramp
/// the header's height field uses (`colormap::HEIGHT_COLORMAP`): pale grey
/// on the plane, red above it and blue below it, full at `scale`
/// ([`MaskedPlaneCells::height_scale`]) and beyond. A cell with no finite height is drawn as
/// on the plane.
pub(super) fn height_colour(height: f64, scale: f64) -> egui::Color32 {
    let height = if height.is_finite() { height } else { 0.0 };
    crate::colormap::ramp(
        height as f32,
        -scale as f32,
        scale as f32,
        &crate::colormap::HEIGHT_COLORMAP,
    )
}

/// The cells observation `observation` of `track` draws: those of
/// `cells`' row for the observation
/// ([`MaskedPlaneCells::row_of`]) that the view matched, each
/// at the place the row's hover view shows its photograph position at.
/// `None` for an observation with no row, and where the row has no hover
/// view to place them in.
pub(super) fn row_marks(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    cells: &MaskedPlaneCells,
) -> Option<RowMarks> {
    let row = cells.row_of(track, observation)?;
    let state = &cells.state;
    let step = state.cell_step_half_extents()?;
    let places = super::tile::context_places(
        recon,
        track,
        observation,
        surface,
        row.positions.iter().map(|at| at.map(f64::from)),
    )?;
    let scale = cells.height_scale();
    let marks = (places.iter().enumerate())
        .filter_map(|(cell, at)| {
            let kind = MarkKind::of(*state.classes.get(cell)?)?;
            let centre = state.cell_centre_half_extents(cell)?;
            Some(CellMark {
                cell,
                at: (*at)?,
                kind,
                colour: height_colour(state.heights.get(cell).copied()?, scale),
                in_patch: centre.iter().all(|c| c.abs() <= 1.0),
            })
        })
        .collect();
    Some(RowMarks {
        marks,
        // The picture is `CONTEXT_FACTOR` patch widths, two half-extents
        // each.
        step: (step / (2.0 * f64::from(CONTEXT_FACTOR))) as f32,
        scale,
        cells: row.positions.len(),
        matched: row.matched(),
    })
}

impl RowMarks {
    /// Draw the marks with `painter`, which clips them, over the hover
    /// view's picture laid on `picture`. The tile passes the rectangle its
    /// hover view's picture would cover around it
    /// ([`tile_picture_rect`]) and a painter clipped to the tile.
    pub(super) fn paint(&self, painter: &egui::Painter, picture: egui::Rect) {
        let step = self.step * picture.width();
        let dark = egui::Color32::from_black_alpha(200);
        for mark in &self.marks {
            let at = picture.min + egui::vec2(mark.at[0], mark.at[1]) * picture.size();
            let share = if mark.in_patch {
                PATCH_RADIUS
            } else {
                REST_RADIUS
            };
            let r = (share * step).max(MIN_RADIUS);
            match mark.kind {
                MarkKind::Member => {
                    painter.circle(at, r, mark.colour, egui::Stroke::new(0.75, dark));
                }
                MarkKind::Off => {
                    painter.rect(
                        egui::Rect::from_center_size(at, egui::vec2(2.0 * r, 2.0 * r)),
                        0.0,
                        mark.colour,
                        egui::Stroke::new(0.75, egui::Color32::WHITE),
                        egui::StrokeKind::Inside,
                    );
                }
                MarkKind::NoHeight => {
                    for (width, colour) in [(2.5, dark), (1.0, egui::Color32::WHITE)] {
                        let stroke = egui::Stroke::new(width, colour);
                        painter
                            .line_segment([at + egui::vec2(-r, -r), at + egui::vec2(r, r)], stroke);
                        painter
                            .line_segment([at + egui::vec2(-r, r), at + egui::vec2(r, -r)], stroke);
                    }
                }
                MarkKind::Unknown => {
                    let r = 0.7 * r;
                    painter.circle_stroke(at, r, egui::Stroke::new(2.0, dark));
                    painter.circle_stroke(
                        at,
                        r,
                        egui::Stroke::new(1.0, egui::Color32::from_gray(200)),
                    );
                }
            }
        }
    }

    /// The bullet a tile's hover view adds for the cells: what the marks
    /// are, the height their colours are full at, and how many cells this
    /// view matched.
    pub(super) fn caption(&self) -> String {
        format!(
            "\u{2022} Cells: what the last Masked Plane Normal read, where this photograph \
             shows it. Disc: on the plane. Square: off the plane. Red is above the plane \
             and blue below it, full at \u{b1}{:.3} half-extents (a half-extent is half the \
             patch's side). Cross: no one height fits. Ring: not measurable. The larger \
             marks are the patch's own cells. This view matched {} of {} cells",
            self.scale, self.matched, self.cells
        )
    }
}

/// The rectangle the hover view's picture would cover around a tile drawn
/// on `tile`: `tile` widened [`CONTEXT_FACTOR`] times about its centre, the
/// tile being the middle of that picture.
pub(super) fn tile_picture_rect(tile: egui::Rect) -> egui::Rect {
    egui::Rect::from_center_size(tile.center(), tile.size() * CONTEXT_FACTOR as f32)
}
