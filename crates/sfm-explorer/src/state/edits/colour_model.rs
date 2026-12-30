// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the menu says of the colour model a node holds. `Calibrate Colour
//! Model`, `Calibrate Images Not Calibrated` and `Drop Colour Model`, which
//! change it, are ops that `AppState::start_op` runs. See
//! `specs/gui/edits/calibrate-colour-model.md`.

use super::refit_all_points::counted;
use crate::scene::SceneNode;

#[cfg(test)]
pub(crate) mod tests;

/// What the colour model of `node` holds, as one sentence: how many of its
/// images are calibrated, the held-out leftover of the last joint
/// calibration and how many of its cameras have a calibrated response, or
/// that no image is, with the cameras where some camera's response is
/// calibrated. What `Drop Colour Model`'s hover text ends with, so a person
/// reads the model's state where they would drop it.
pub(crate) fn colour_model_state(node: &SceneNode) -> String {
    let model = node.recon().image_set.colour_model_in_step();
    let images = model.model().images();
    let calibrated = images.iter().filter(|record| record.calibrated).count();
    let responses = model.model().response();
    let with_response = responses.iter().filter(|r| r.calibrated).count();
    let cameras = format!(
        "cameras with a calibrated response: {with_response} of {}",
        responses.len()
    );
    match model.calibration() {
        Some(record) if calibrated > 0 => format!(
            "{calibrated} of {} {} calibrated; the last joint calibration's held-out leftover \
             is {}; {cameras}.",
            counted(images.len(), "image", "images"),
            if calibrated == 1 { "is" } else { "are" },
            stops(record.held_out_leftover_stops_rgb)
        ),
        _ if with_response > 0 => format!("No image is calibrated; {cameras}."),
        _ => "No image is calibrated.".to_string(),
    }
}

/// Three per-channel figures in stops, as `R 0.086, G 0.075, B 0.113 stops`,
/// the form `sfm xform --calibrate-colour-model` prints them in.
pub(crate) fn stops(values: [f32; 3]) -> String {
    let [r, g, b] = values;
    format!("R {r:.3}, G {g:.3}, B {b:.3} stops")
}
