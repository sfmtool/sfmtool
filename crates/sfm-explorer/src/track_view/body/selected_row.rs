// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The selected image's row of the observation table: its mark, and the one
//! scroll that brings it on screen after a selection made in another panel.
//!
//! See `specs/gui/track-view.md` § "The selected image's row is outlined"
//! and § "A selection made in another panel scrolls to that row once".

use sfmtool_core::bench::{EditableTrack, ItemId};

use super::table::ROW_HEIGHT;
use super::{Showing, TrackBody};
use crate::scene::ReconId;

/// The width of the outline of the selected image's row, in points.
pub(super) const OUTLINE_WIDTH: f32 = 2.0;

/// The track the table last drew and the image that was selected then, so a
/// selection made elsewhere scrolls to its row once.
#[derive(Debug, Clone, Copy)]
pub(super) struct SeenSelection {
    node: ReconId,
    /// The live point the track was read from.
    origin: Option<u32>,
    /// The bench item the track is, in Edited mode.
    item: Option<ItemId>,
    image: Option<usize>,
}

impl SeenSelection {
    fn of(showing: &Showing, image: Option<usize>) -> Self {
        Self {
            node: showing.node,
            origin: showing.origin,
            item: showing.item,
            image,
        }
    }

    /// Whether `other` is of the same track: the same point, viewed or edited,
    /// or the same bench item, renamed or committed since.
    fn same_track(&self, other: &Self) -> bool {
        self.node == other.node
            && ((self.origin.is_some() && self.origin == other.origin)
                || (self.item.is_some() && self.item == other.item))
    }
}

impl TrackBody {
    /// Where the rows are to be scrolled to, down the table, before they are
    /// drawn into the rest of `ui` in the order `shown`: `Some` on the first
    /// frame that draws another track or has another image selected, where no
    /// row of the selected image is whole on screen.
    ///
    /// An image with no row in the track is as seen as one with a row, so no
    /// scroll is left waiting for it.
    pub(super) fn scroll_to_selected_image(
        &mut self,
        ui: &egui::Ui,
        track: &EditableTrack,
        shown: &[usize],
        selected: Option<usize>,
    ) -> Option<f32> {
        let now = SeenSelection::of(self.showing.as_ref()?, selected);
        let seen = self.seen_selection.replace(now);
        if seen.is_some_and(|seen| seen.image == selected && seen.same_track(&now)) {
            return None;
        }
        let image = selected?;
        let gap = ui.spacing().item_spacing.y;
        let viewport = ui.available_height() - ui.spacing().scroll.allocated_width();
        let content = shown.len() as f32 * (ROW_HEIGHT + gap) - gap;
        let end = (content - viewport).max(0.0);
        // The last track's offset can be past the end of this one's rows.
        let offset = self.scroll_offset.y.clamp(0.0, end);
        // More than one, where a cluster has several sightings in one image.
        let mut tops = shown
            .iter()
            .enumerate()
            .filter(|&(_, &row)| track.observations[row].image as usize == image)
            .map(|(position, _)| position as f32 * (ROW_HEIGHT + gap));
        let first = tops.clone().next()?;
        if tops.any(|top| top >= offset && top + ROW_HEIGHT <= offset + viewport) {
            return None;
        }
        Some((first + 0.5 * (ROW_HEIGHT - viewport)).clamp(0.0, end))
    }

    /// Take `image`, whose row or mark was clicked in this panel, as seen: a
    /// click here never scrolls the table.
    pub(super) fn see_clicked_image(&mut self, image: usize) {
        if let Some(seen) = &mut self.seen_selection {
            seen.image = Some(image);
        }
    }
}

/// Outline the part of the selected image's row, `rect`, that is on screen
/// sideways, so the outline is closed wherever the table is scrolled to. An
/// outline, because a fill is how a row of the split selection is drawn.
pub(super) fn paint_outline(ui: &egui::Ui, rect: egui::Rect) {
    let across = rect.x_range().intersection(ui.clip_rect().x_range());
    ui.painter().rect_stroke(
        egui::Rect::from_x_y_ranges(across, rect.y_range()),
        0.0,
        egui::Stroke::new(OUTLINE_WIDTH, ui.visuals().selection.stroke.color),
        egui::StrokeKind::Inside,
    );
}
