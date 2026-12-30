// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The point menu: the context menu of one point of a reconstruction.
//!
//! One menu shown in two places, a point in the 3D view and a Track Table row.
//! Both call [`show`], so the entries they share, their order, their greyed
//! states and their hover text are the same by construction (G8 of the
//! interaction rules), and both hand the chosen [`PointGesture`] to `app.rs`, which
//! carries it out through [`crate::state::AppState::apply_point_gesture`].
//! See `specs/gui/viewport-navigation.md` § "The point context menu" and
//! `specs/gui/track-table.md`.
//!
//! What a place adds is the spot the menu stands on and where it records the
//! entries it laid out. The 3D view names the texel of the point's patch
//! under the pointer where the point is drawn as its surfel; a Track Table row
//! names the point's centre ([`crate::annotations::distance::PointSpot`] with no
//! texel), as the 3D view does for a point drawn as a dot. And a place says
//! whether the menu was opened at a pixel ([`PointMenuInputs::at_pixel`]):
//! the 3D view's was, where the point is drawn, and offers the measurement
//! entries, which start a measurement or set an endpoint at the spot pointed
//! at; a row has no pixel, and its menu leaves them out.
//!
//! Image Detail's feature menu is a menu of its own: its entries act at the
//! pixel of the photograph the menu was opened at, which neither of these
//! places has.

use eframe::egui;

use crate::annotations::distance::{EndpointSide, PointSpot};
use crate::bench::annotation::distance::{EndpointTarget, MeasurementStart};
use crate::scene::SceneNode;
use crate::state::edits::{
    PointGesture, RetriangulateFit, ALL_OBSERVATIONS_LABEL, CONSENSUS_LABEL,
};

/// What the point menu needs to know, beyond the point and the scene, to
/// choose and grey its entries.
pub(crate) struct PointMenuInputs<'a> {
    /// Whether the menu was opened at a pixel where a view draws the point, as
    /// the 3D view's is. Only then does it offer *New Measurement from Here*,
    /// *Set Endpoint A Here* and *Set Endpoint B Here*, which act at the spot
    /// pointed at; a Track Table row has no pixel, and its menu leaves the
    /// three out.
    pub(crate) at_pixel: bool,
    /// Why an entry that makes a version is refused on the point's node (a
    /// task holding it, or a camera model proposal open on it), or `None`.
    pub(crate) busy: Option<&'a str>,
    /// The focused measurement item, which *Set Endpoint A Here* and *Set
    /// Endpoint B Here* set an endpoint of; `None` with no measurement item
    /// focused, which leaves the two entries out. Read only when `at_pixel`
    /// is true.
    pub(crate) endpoint_target: Option<&'a EndpointTarget>,
    /// Why *New Measurement from Here* is refused on each node where it is.
    /// Read only when `at_pixel` is true.
    pub(crate) measurement_start: &'a MeasurementStart,
}

/// Lay out the point menu's entries for `spot` in `ui`, the body of a context
/// menu, and return the gesture of the entry chosen on this frame, if any,
/// having closed the menu.
///
/// The entries are `Edit on Bench` and `Retriangulate Point ▸`, a submenu of
/// `All Observations` and `Consensus` ([`retriangulate_submenu`]), then, opened
/// at a pixel ([`PointMenuInputs::at_pixel`]) and after a separator, `New
/// Measurement from Here`, which starts a measurement at the pixel that shows
/// the spot ([`crate::annotations::distance::spot_pixel`]), and, with a measurement
/// item focused, `Set Endpoint A Here` and `Set Endpoint B Here`, which set
/// that endpoint to it; and last, after a separator, `Save Patch...`, which
/// writes the point as a patch file through the save dialog.
///
/// The measurement entries are greyed with the reason where a step on the
/// bench they edit is refused, the point has no reference pixel
/// ([`crate::annotations::distance::reference_pixel`]), or, for the endpoint entries,
/// the point is on a node other than the item's. `Save Patch...` is greyed
/// with the reason where the point has no patch to save
/// ([`crate::save_patch::save_patch_refusal`]). `Edit on Bench` is greyed
/// where the node is busy ([`PointMenuInputs::busy`]), and `Retriangulate
/// Point` where the point's node cannot be retriangulated, the busy sentence
/// first.
/// `record` is handed each entry's label and rectangle as it is laid out.
pub(crate) fn show(
    ui: &mut egui::Ui,
    spot: PointSpot,
    scene: &[SceneNode],
    inputs: &PointMenuInputs<'_>,
    record: &mut dyn FnMut(&'static str, egui::Rect),
) -> Option<PointGesture> {
    let point = spot.point;
    let busy = inputs.busy;
    let save_refusal = scene
        .iter()
        .find(|node| node.id == point.recon)
        .and_then(|node| crate::save_patch::save_patch_refusal(node.edited(), point.point));
    // The edit's own gate, the busy sentence first, so the greyed entry and the
    // edit give one answer.
    let retriangulate_refusal = scene
        .iter()
        .find(|node| node.id == point.recon)
        .and_then(|node| crate::state::edits::retriangulate_refusal(node, busy));
    let mut chosen = None;
    if entry(
        ui,
        crate::viewer_3d::EDIT_ON_BENCH_LABEL,
        busy,
        "Put this point's track on the bench and open Track View on it.",
        record,
    ) {
        chosen = Some(PointGesture::EditOnBench(point));
    }
    if let Some(fit) = retriangulate_submenu(ui, retriangulate_refusal.as_deref(), record) {
        chosen = Some(PointGesture::Retriangulate(point, fit));
    }
    if inputs.at_pixel {
        let start_refusal = inputs.measurement_start.at_point(scene, spot).err();
        let endpoint_refusal = inputs
            .endpoint_target
            .map(|target| target.at_point(scene, spot).err());
        ui.separator();
        if entry(
            ui,
            crate::bench::annotation::distance::NEW_MEASUREMENT_HERE_LABEL,
            start_refusal.as_deref(),
            "Start a distance measurement with endpoint A at the spot on this point's \
             patch that was right-clicked, as the image its patch is rendered from shows \
             it, and open Annotation View on it.",
            record,
        ) {
            chosen = Some(PointGesture::NewMeasurementHere(spot));
        }
        if let Some(refusal) = &endpoint_refusal {
            for side in EndpointSide::BOTH {
                let hint = format!(
                    "Set endpoint {} of the measurement being edited to the spot on this \
                     point's patch that was right-clicked, as the image its patch is \
                     rendered from shows it.",
                    side.letter()
                );
                if entry(
                    ui,
                    crate::bench::annotation::distance::set_endpoint_here_label(side),
                    refusal.as_deref(),
                    &hint,
                    record,
                ) {
                    chosen = Some(PointGesture::SetEndpointHere(spot, side));
                }
            }
        }
    }
    ui.separator();
    if entry(
        ui,
        crate::save_patch::SAVE_PATCH_LABEL,
        save_refusal.as_deref(),
        crate::save_patch::SAVE_PATCH_HINT,
        record,
    ) {
        chosen = Some(PointGesture::SavePatch(point));
    }
    if chosen.is_some() {
        ui.close();
    }
    chosen
}

/// One entry of the point menu: a button live with `hint` as its hover text,
/// or greyed with `refusal` as its hover text. Hands `record` its label and
/// rectangle, and returns whether it was clicked on this frame.
fn entry(
    ui: &mut egui::Ui,
    text: &'static str,
    refusal: Option<&str>,
    hint: &str,
    record: &mut dyn FnMut(&'static str, egui::Rect),
) -> bool {
    let button = egui::Button::new(text);
    let (response, clicked) = match refusal {
        None => {
            let response = ui.add(button);
            let clicked = response.clicked();
            (response.on_hover_text(hint), clicked)
        }
        Some(why) => (
            ui.add_enabled(false, button).on_disabled_hover_text(why),
            false,
        ),
    };
    record(text, response.rect);
    clicked
}

/// `Retriangulate Point ▸`: the point re-solved from its own observations by
/// the fit the entry names, `All Observations` or `Consensus`, the entries of
/// the Scene tree's `Retriangulate All Points ▸` under the same names.
///
/// Greyed as a plain button with `refusal` as its hover text where the
/// point's node cannot be retriangulated (`state::edits::retriangulate_refusal`,
/// the busy sentence first), since a greyed submenu would not show why.
/// `record` is handed the submenu's label and rectangle, and each entry's
/// while the submenu is open. Returns the fit of the entry clicked on this
/// frame, having closed the menu and its submenu.
fn retriangulate_submenu(
    ui: &mut egui::Ui,
    refusal: Option<&str>,
    record: &mut dyn FnMut(&'static str, egui::Rect),
) -> Option<RetriangulateFit> {
    let label = crate::viewer_3d::RETRIANGULATE_POINT_LABEL;
    if let Some(why) = refusal {
        entry(ui, label, Some(why), "", record);
        return None;
    }
    let mut chosen = None;
    let entries = [
        (
            RetriangulateFit::AllObservations,
            ALL_OBSERVATIONS_LABEL,
            "Re-solve this point from all of its observations at these poses and these \
             lenses, as one version."
                .to_string(),
        ),
        (
            RetriangulateFit::CONSENSUS,
            CONSENSUS_LABEL,
            format!(
                "Re-solve this point from the observations a majority of its track agree \
                 on, within {} times the median noise of the reprojection errors, at these \
                 poses and these lenses, as one version. Keeps every observation, and selects \
                 one that disagrees. A point no majority agrees on is left where it was.",
                sfmtool_core::geometry::bundle_adjust::MismatchOptions::default().set_aside_sigmas
            ),
        ),
    ];
    let menu = crate::context_menu::submenu(ui, label, |ui| {
        for (fit, text, hint) in entries {
            if entry(ui, text, None, &hint, record) {
                chosen = Some(fit);
                // Both levels, as the Scene tree's submenus close them.
                egui::Popup::close_all(ui.ctx());
            }
        }
    });
    record(label, menu.response.rect);
    chosen
}
