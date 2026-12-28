// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the last *Masked Plane Normal* of each bench track read of its
//! cells: the per-cell state, for the next *Masked Plane Normal* of that
//! track to start from, and with it where each view of the fit shows each
//! cell in its photograph, for Track View to draw in the rows' *Heights*
//! cells.
//!
//! See `specs/gui/track-view.md` § "The toolbar" and § "The masked-plane
//! cells". The cells belong to the patch they were read on, so they are kept
//! beside the patch frame the step left the track at and handed out only
//! while the track still has that frame. Anything else that places the patch
//! (another normal step, a fit, a drag, an undo or a redo to another
//! version) leaves the track at another frame, and the cells are then
//! neither used nor shown. A view's positions belong also to the keypoint
//! the view was read at, so a row of them is shown only while the track's
//! observation in that image still has it ([`MaskedPlaneCells::row_of`]).
//! Session state, not part of any version and not in the track, which holds
//! what a commit and a patch file write of it; a closed or replaced
//! reconstruction's entries are forgotten with it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use sfmtool_core::bench::{EditableTrack, MaskedPlaneCellClass, MaskedPlaneFit, MaskedPlaneState};
use sfmtool_core::patch::cloud::OrientedPatch;

use crate::scene::ReconId;

#[cfg(test)]
mod tests;

/// Each bench track's last cells, keyed by its node and label, shared with
/// the worker that replaces an entry when a step finishes.
#[derive(Debug, Clone, Default)]
pub(crate) struct MaskedPlaneStates {
    entries: Arc<Mutex<HashMap<(ReconId, String), Kept>>>,
}

/// One track's cells and the patch frame they were left for.
#[derive(Debug, Clone)]
struct Kept {
    patch: OrientedPatch,
    cells: Arc<MaskedPlaneCells>,
}

/// What one *Masked Plane Normal* read of its cells: the state it left and
/// each view's positions of the cells.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MaskedPlaneCells {
    /// The per-cell state: the grid, and each cell's class and height.
    pub(crate) state: MaskedPlaneState,
    /// One row per view of the fit, the reference's first
    /// (`MaskedPlaneFit::cell_positions`). Empty where the fit reported no
    /// positions.
    pub(crate) rows: Vec<CellRow>,
}

/// One view's positions of the cells.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CellRow {
    /// The image the row is of.
    pub(crate) image: u32,
    /// Where the observation the fit read in that image sat when it was
    /// read: the keypoint the view was read at. `None` for a view read with
    /// none.
    pub(crate) keypoint: Option<[f64; 2]>,
    /// One `[x, y]` per cell, row-major, in photograph pixels; `[NaN, NaN]`
    /// for a cell with no match in the view.
    pub(crate) positions: Vec<[f32; 2]>,
}

impl CellRow {
    /// How many cells the view matched: those with a position.
    pub(crate) fn matched(&self) -> usize {
        (self.positions.iter())
            .filter(|at| at.iter().all(|c| c.is_finite()))
            .count()
    }
}

impl MaskedPlaneCells {
    /// The height at which Track View draws a cell in the full colour of
    /// its side of the plane, in patch half-extents: the largest height,
    /// above or below the plane, of the member cells. The member cells are
    /// the ones the fit took as on the plane, so the ramp shows how far the
    /// surface it fitted stands off the plane, and a cell off the plane,
    /// which is further from it than the members beside it, is usually
    /// drawn in full colour. `0` where no member cell has a height, and
    /// every height is then drawn at the ramp's middle.
    pub(crate) fn height_scale(&self) -> f64 {
        (self.state.classes.iter().zip(&self.state.heights))
            .filter(|(class, height)| **class == MaskedPlaneCellClass::Member && height.is_finite())
            .fold(0.0, |most, (_, height)| most.max(height.abs()))
    }

    /// What `fit` read of its cells on the track it turned to `turned`, or
    /// `None` for a fit that left no state. The step moves no sighting, so
    /// the keypoints of `turned` are the ones the views were read at.
    pub(crate) fn of_fit(fit: &MaskedPlaneFit, turned: &EditableTrack) -> Option<Self> {
        let state = fit.state.clone()?;
        let cells = state.classes.len();
        let observations = fit.reference.iter().chain(&fit.views);
        let rows = match (&fit.cell_positions, &fit.cell_position_images) {
            (Some(positions), Some(images))
                if positions.len() == images.len()
                    && positions.iter().all(|row| row.len() == cells) =>
            {
                (positions.iter().zip(images).zip(observations))
                    .map(|((positions, &image), &observation)| CellRow {
                        image,
                        keypoint: (turned.observations.get(observation))
                            .filter(|row| row.image == image)
                            .and_then(|row| row.site()),
                        positions: positions.clone(),
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        Some(Self { state, rows })
    }

    /// The row of positions Track View draws for observation `observation`
    /// of `track`: the row of the observation's image, while the observation
    /// still sits at the keypoint the view was read at. `None` for an
    /// observation the fit has no row of, and for one whose keypoint has
    /// moved since, whose row was read with the patch slid onto a place the
    /// observation has left.
    pub(crate) fn row_of(&self, track: &EditableTrack, observation: usize) -> Option<&CellRow> {
        let of = track.observations.get(observation)?;
        let site = of.site()?;
        (self.rows.iter()).find(|row| row.image == of.image && row.keypoint == Some(site))
    }
}

/// The patch frame a track carries, `None` at the cluster stage or with no
/// frame.
fn patch_of(track: &EditableTrack) -> Option<&OrientedPatch> {
    track
        .track()
        .and_then(|payload| payload.patch_frame.as_ref())
}

impl MaskedPlaneStates {
    fn lock(&self) -> MutexGuard<'_, HashMap<(ReconId, String), Kept>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The cells the last step on `track` (the track `label` of node `id`,
    /// as the bench holds it now) left, while the track still carries the
    /// patch frame that step left it at: what Track View draws.
    pub(crate) fn cells_for_track(
        &self,
        id: ReconId,
        label: &str,
        track: &EditableTrack,
    ) -> Option<Arc<MaskedPlaneCells>> {
        let patch = patch_of(track)?;
        self.lock()
            .get(&(id, label.to_string()))
            .filter(|kept| kept.patch == *patch)
            .map(|kept| Arc::clone(&kept.cells))
    }

    /// The state to start `track` from: that of [`Self::cells_for_track`].
    pub(crate) fn for_track(
        &self,
        id: ReconId,
        label: &str,
        track: &EditableTrack,
    ) -> Option<MaskedPlaneState> {
        self.cells_for_track(id, label, track)
            .map(|cells| cells.state.clone())
    }

    /// Keep `cells`, read by the step that turned the track `label` of node
    /// `id` to `turned` ([`MaskedPlaneCells::of_fit`]), in place of the
    /// track's last cells. A step that left none, and a turned track with no
    /// patch frame, drop the entry instead.
    pub(crate) fn keep(
        &self,
        id: ReconId,
        label: &str,
        turned: &EditableTrack,
        cells: Option<MaskedPlaneCells>,
    ) {
        let key = (id, label.to_string());
        let mut entries = self.lock();
        match (patch_of(turned), cells) {
            (Some(patch), Some(cells)) => {
                entries.insert(
                    key,
                    Kept {
                        patch: patch.clone(),
                        cells: Arc::new(cells),
                    },
                );
            }
            _ => {
                entries.remove(&key);
            }
        }
    }

    /// Forget every entry of node `id`, which was closed or replaced.
    pub(crate) fn forget_node(&self, id: ReconId) {
        self.lock().retain(|(node, _), _| *node != id);
    }

    /// Forget every entry.
    pub(crate) fn clear(&self) {
        self.lock().clear();
    }

    /// How many tracks have cells kept.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }
}
