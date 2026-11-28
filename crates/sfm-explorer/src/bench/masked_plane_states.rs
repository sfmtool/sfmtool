// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-cell state the last *Masked Plane Normal* of each bench track
//! left, for the next *Masked Plane Normal* of that track to start from.
//!
//! See `specs/gui/track-view.md` § "The toolbar". The state belongs to the
//! patch it was read on, so it is kept beside the patch frame the step left
//! the track at and handed out only while the track still has that frame.
//! Anything else that places the patch (another normal step, a fit, a drag,
//! an undo or a redo to another version) leaves the track at another frame,
//! and the state is then not used. Session state, not part of any version;
//! a closed or replaced reconstruction's entries are forgotten with it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use sfmtool_core::bench::{EditableTrack, MaskedPlaneState};
use sfmtool_core::patch::cloud::OrientedPatch;

use crate::scene::ReconId;

#[cfg(test)]
mod tests;

/// Each bench track's last state, keyed by its node and label, shared with
/// the worker that replaces an entry when a step finishes.
#[derive(Debug, Clone, Default)]
pub(crate) struct MaskedPlaneStates {
    entries: Arc<Mutex<HashMap<(ReconId, String), Kept>>>,
}

/// One track's state and the patch frame it was left for.
#[derive(Debug, Clone)]
struct Kept {
    patch: OrientedPatch,
    state: MaskedPlaneState,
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

    /// The state to start `track` (the track `label` of node `id`, as the
    /// bench holds it now) from: the one the last step on it left, while the
    /// track still carries the patch frame that step left it at.
    pub(crate) fn for_track(
        &self,
        id: ReconId,
        label: &str,
        track: &EditableTrack,
    ) -> Option<MaskedPlaneState> {
        let patch = patch_of(track)?;
        self.lock()
            .get(&(id, label.to_string()))
            .filter(|kept| kept.patch == *patch)
            .map(|kept| kept.state.clone())
    }

    /// Keep `state`, left by the step that turned the track `label` of node
    /// `id` to `turned`, in place of the track's last one. A turned track with
    /// no patch frame drops the entry instead.
    pub(crate) fn keep(
        &self,
        id: ReconId,
        label: &str,
        turned: &EditableTrack,
        state: Option<MaskedPlaneState>,
    ) {
        let key = (id, label.to_string());
        let mut entries = self.lock();
        match (patch_of(turned), state) {
            (Some(patch), Some(state)) => {
                entries.insert(
                    key,
                    Kept {
                        patch: patch.clone(),
                        state,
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

    /// How many tracks have a state kept.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }
}
