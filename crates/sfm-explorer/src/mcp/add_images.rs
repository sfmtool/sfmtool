// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `add_camera_images` and `list_camera_image_candidates`: the wire's face of
//! a reconstruction row's *Add Images...* and of the list its dialog shows.
//!
//! See `specs/gui/mcp-server.md` § "`add_camera_images` /
//! `list_camera_image_candidates`" and `specs/gui/edits/add-images.md`. The
//! write is the `AppState` call the dialog's `Add` makes, and replies as the
//! other background edits do; the read lists what the dialog lists, with the
//! camera the rule chooses for each photograph and how.

use serde_json::{json, Value};
use sfmtool_core::reconstruction::add_images::{CameraChoice, ImageToAdd};

use super::edit::{started_or, unchanged_reply};
use super::{resolve_reconstruction, JsonReply, ToolError};
use crate::add_images::{image_directories, list_candidates, node_refusal, Candidate};
use crate::state::AppState;

/// `add_camera_images`: start appending `images` to the node as unposed
/// images, and answer with its version or with a handle, whichever the clock
/// reaches first.
///
/// The step the dialog's `Add` takes, so a refusal to begin is in the state's
/// own words, which are the greyed entry's. A refusal of one of the images,
/// which needs its photograph's header, is found on the worker, and the call
/// then answers with it as a failed run.
pub(super) fn add_camera_images(
    state: &mut AppState,
    label: &str,
    images: Vec<ImageToAdd>,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_add_images(id, images) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `list_camera_image_candidates`: the photographs the Add Images dialog
/// lists for the node, in the image name order, each with its size and the
/// camera the rule chooses for it.
///
/// A node that cannot take images at all is refused in the greyed entry's
/// words; a busy node is not, since this reads and changes nothing.
pub(super) fn list_camera_image_candidates(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
) -> JsonReply {
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    if let Some(why) = node_refusal(recon) {
        return Err(ToolError::new(why));
    }
    let candidates: Vec<Value> = list_candidates(recon)
        .iter()
        .map(|candidate| candidate_row(recon, candidate))
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "image_directories": image_directories(recon),
        "candidates": candidates,
    }))
}

/// One photograph as the list reports it.
fn candidate_row(recon: &sfmtool_core::SfmrReconstruction, candidate: &Candidate) -> Value {
    let (width, height) = match candidate.size {
        Ok((w, h)) => (json!(w), json!(h)),
        Err(_) => (Value::Null, Value::Null),
    };
    let of_size: Vec<u32> = match candidate.size {
        Ok(size) => (0..recon.image_set.cameras.len() as u32)
            .filter(|&c| {
                let camera = &recon.image_set.cameras[c as usize];
                (camera.width, camera.height) == size
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    let (choice, sequence_image) = match &candidate.choice {
        Some(CameraChoice::Sequence { image, .. }) => (
            json!("sequence"),
            json!(recon.image_set.images[*image].name),
        ),
        Some(CameraChoice::OnlyCameraOfSize { .. }) => (json!("only_camera_of_size"), Value::Null),
        Some(CameraChoice::Ambiguous { .. }) => (json!("ambiguous"), Value::Null),
        Some(CameraChoice::NoCameraOfSize) => (json!("no_camera_of_size"), Value::Null),
        None => (Value::Null, Value::Null),
    };
    json!({
        "image_name": candidate.name,
        "width": width,
        "height": height,
        "camera_intrinsics_index": candidate.choice.as_ref().and_then(CameraChoice::camera),
        "camera_choice": choice,
        "sequence_image": sequence_image,
        "cameras_of_size": of_size,
        "refusal": candidate.refusal(),
    })
}
