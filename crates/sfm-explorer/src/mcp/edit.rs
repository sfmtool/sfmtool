// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The tools that give a node a new version, move its cursor, read its history,
//! and write it out.
//!
//! See `specs/gui/mcp-server.md` § "Editing reconstruction data". Every one of
//! them is one `AppState` call -- the same call the menu or the panel makes --
//! so an agent's edit is a version like any other, in the history the human is
//! looking at and undoable by either of them. What this module adds is the
//! resolution of a wire handle to a node, and a reply that says which version
//! was pushed.
//!
//! Three shapes account for all of it:
//!
//! - [`edited`] wraps every edit that finishes inside the call. It reads the
//!   Action Log's revision before the call and the node's cursor after it, so
//!   the reply carries the version's serial and label and the **sentence the
//!   edit recorded** -- which is where each family's own numbers already are
//!   (the commit's counts, the adjustment's residuals), in the words the human
//!   is reading off the panel.
//!   One text, not a second rendering of the same report. It also carries
//!   `changed`, which is whether the cursor moved: a step that had no effect
//!   pushes no version and answers with the one the node still stands at, and
//!   `changed: false` is what tells the two apart without comparing serials
//!   across calls (`specs/gui/bench.md` section "The wire").
//! - [`moved`] wraps the three cursor moves, whose answer is the version now
//!   current rather than one that was made.
//! - [`background_reply`] answers the edits whose operation runs on a worker,
//!   such as [`bundle_adjust`] and [`retriangulate_all_points`], each of which
//!   hands the task it started to [`started_or`]. Each is still one `AppState`
//!   call, the one that starts the operation, and its version still lands in
//!   the history; the call starts it and a later frame answers it, with the
//!   version it pushed or with a handle to an operation that is still going.

use std::path::Path;

use serde_json::{json, Value};

use super::{
    resolve_camera_image, resolve_point_in, resolve_reconstruction, BackgroundReply,
    CameraImageSel, Deferred, JsonReply, ToolError, REPLY_DIRECTLY_WITHIN,
};
use crate::action_log::{Actor, Kind};
use crate::background::TaskState;
use crate::document::VersionSerial;
use crate::goto_point::PointQuery;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

// ── The history ─────────────────────────────────────────────────────────

/// `get_reconstruction_history`: the node's versions in order, with the
/// cursor, the version on disk, and what undo and redo would do.
///
/// The Edit History panel's own reading of [`crate::document::History`], as
/// JSON: a released row is listed and marked rather than dropped, because the
/// history still knows what happened there while having nothing to show.
pub(super) fn get_reconstruction_history(state: &AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let history = &node.history;
    let cursor = history.current_version().serial;
    let disk = history.disk_serial();
    // A node that came from no file has no version on disk, whatever the
    // history's own bookkeeping says: there is no file holding one.
    let on_disk = node.path.is_some().then_some(disk);
    let versions: Vec<Value> = history
        .versions()
        .iter()
        .map(|version| {
            json!({
                "serial": version.serial.to_string(),
                "label": version.label,
                "at": state.action_log.format_rfc3339(version.at),
                // False where the budget released the value. The row keeps its
                // place, its label and its map; it is simply no longer a
                // version the cursor can reach.
                "held": version.value.is_some(),
                "is_cursor": version.serial == cursor,
                "is_on_disk": on_disk == Some(version.serial),
            })
        })
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "path": node.path.as_ref().map(|path| path.display().to_string()),
        "cursor": cursor.to_string(),
        "disk_serial": on_disk.map(|serial| serial.to_string()),
        "dirty": node.is_dirty(),
        "can_undo": history.can_undo(),
        "can_redo": history.can_redo(),
        "versions": versions,
    }))
}

pub(super) fn undo(state: &mut AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    moved(state, id, |state| state.undo(id))
}

pub(super) fn redo(state: &mut AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    moved(state, id, |state| state.redo(id))
}

pub(super) fn jump_to_version(state: &mut AppState, label: &str, serial: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let serial = resolve_serial(node, serial)?;
    moved(state, id, |state| state.jump_to_version(id, serial))
}

// ── The save ────────────────────────────────────────────────────────────

/// `save_reconstruction`: write the node out, over its own path or a named one.
///
/// The two are `AppState::save_node` and `AppState::save_node_as`, which is the
/// same split the File menu makes: Save writes where the node came from and
/// refuses when it came from nowhere, Save As writes where it is told and
/// re-points the node. No dialog is involved on either side -- the path-taking
/// half is the method, and the chooser is the menu's own.
///
/// `minimal: true` is `AppState::save_minimal_copy`, File > Save As Minimal:
/// a copy written to the path given, which leaves the node where it was.
///
/// `workspace_path` states the `workspace.relative_path` the file records
/// instead of the measured one, and needs a `path` for the same reason `minimal`
/// does: a save over the node's own file leaves the file where it already is, so
/// the path it records is already the right one.
pub(super) fn save_reconstruction(
    state: &mut AppState,
    label: &str,
    path: Option<&Path>,
    minimal: bool,
    workspace_path: Option<&str>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    if workspace_path.is_some() && path.is_none() {
        return Err(ToolError::new(
            "A workspace path only means something for a file written elsewhere; \
             pass path with workspace_path.",
        ));
    }
    if minimal {
        // An export: the node is not re-pointed and not marked clean, so the
        // reply names where the copy went and the version it holds.
        let path = path.ok_or_else(|| {
            ToolError::new(
                "A minimal copy is written to a path of its own; pass path with minimal: true.",
            )
        })?;
        state
            .save_minimal_copy(id, path, workspace_path)
            .map_err(ToolError::new)?;
        let node = state.node(id).expect("just resolved");
        return Ok(json!({
            "reconstruction_label": node.label,
            "path": path.display().to_string(),
            "serial": node.history.current_version().serial.to_string(),
            "minimal": true,
        }));
    }
    match path {
        Some(path) => state.save_node_as(id, path, workspace_path),
        None => state.save_node(id),
    }
    .map_err(ToolError::new)?;
    let node = state.node(id).expect("just resolved");
    Ok(json!({
        // Save As re-points the node, and re-labels it after the file it now
        // holds, so the reply says which label the next call should use.
        "reconstruction_label": node.label,
        "path": node.path.as_ref().map(|path| path.display().to_string()),
        "serial": node.history.disk_serial().to_string(),
    }))
}

/// `save_point_patch`: write one point as a patch file at `path`, from the
/// version at the cursor, as the point menus' *Save Patch...* does once its
/// dialog has named a path ([`AppState::save_point_patch`]).
///
/// The node is left as it was, so the reply names the point, the file and the
/// version it was written from rather than a new version.
pub(super) fn save_point_patch(
    state: &mut AppState,
    label: &str,
    query: &PointQuery,
    path: &Path,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let point = resolve_point_in(state, id, query)?;
    state
        .save_point_patch(point, path)
        .map_err(ToolError::new)?;
    let node = state.node(id).expect("just resolved");
    Ok(json!({
        "reconstruction_label": node.label,
        "point": point.point,
        "path": path.display().to_string(),
        "serial": node.history.current_version().serial.to_string(),
    }))
}

// ── The edit families ───────────────────────────────────────────────────

pub(super) fn delete_point(state: &mut AppState, label: &str, query: &PointQuery) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let point = resolve_point_in(state, id, query)?;
    edited(state, id, |state| state.delete_point(point))
}

/// `delete_points`: many points of one reconstruction deleted as one version,
/// with the reply `delete_point` gives.
pub(super) fn delete_points(state: &mut AppState, label: &str, points: &[u32]) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    edited(state, id, |state| state.delete_points(id, points))
}

/// `retriangulate_point`: one point re-solved from its own observations, at
/// the poses and the lenses the reconstruction already holds.
///
/// A point edit, and it finishes inside the call: one track's rays are a
/// microsecond of arithmetic whatever the reconstruction's size. The reply is
/// the edit's own Action Log sentence, which carries what the operation did to
/// the point -- its verdict, such as finite or at infinity, and whether its
/// geometry is unchanged --
/// and the new index a rewritten point took, so an agent learns what the
/// observations supported and where to find the point next, not merely that
/// something moved. Under the consensus fit the reply also carries a
/// `consensus` object ([`consensus_json`]).
pub(super) fn retriangulate_point(
    state: &mut AppState,
    label: &str,
    query: &PointQuery,
    fit: crate::state::edits::RetriangulateFit,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let point = resolve_point_in(state, id, query)?;
    let mut found = None;
    let mut reply = edited(state, id, |state| {
        found = state.retriangulate_point(point, fit)?;
        Ok(())
    })?;
    if let Some(found) = &found {
        reply
            .as_object_mut()
            .expect("a version reply is an object")
            .insert("consensus".into(), consensus_json(found));
    }
    Ok(reply)
}

/// The `consensus` object of a `retriangulate_point` or
/// `retriangulate_all_points` reply under the consensus fit: the bound it
/// read and the median noise a default bound is a multiple of (`null` for a
/// bound the call gave), how many points moved, the points left where they
/// were with no consensus and the disagreeing observations, each with its
/// count, all in the indexes of the version the call pushed, and what the run
/// selected (`null` where it selected nothing). Every observation is still in
/// its track.
pub(super) fn consensus_json(found: &crate::state::edits::ConsensusFound) -> Value {
    json!({
        "bound_px": found.bound.bound_px,
        "median_noise_px": found.bound.median_noise_px,
        "moved_points": found.moved,
        "no_consensus_count": found.no_consensus.len(),
        "no_consensus_points": found.no_consensus,
        "disagreeing_count": found.disagreeing.len(),
        "disagreeing_observations": found
            .disagreeing
            .iter()
            .map(|d| json!({
                "point_index": d.point,
                "observation": d.observation,
                "image_index": d.image,
            }))
            .collect::<Vec<_>>(),
        "selected": found.selected.map(|s| json!({
            "point_index": s.point,
            "image_index": s.image,
        })),
    })
}

/// `retriangulate_all_points`: start the whole-value retriangulation, and
/// answer with its version or with a handle, whichever the clock reaches first.
///
/// The third background operation on the surface, and it replies the way the
/// other two do: a reconstruction of any size spends real time re-solving every
/// track, so a large node outlives [`REPLY_DIRECTLY_WITHIN`] and answers with a
/// [`BackgroundReply`] the frame resolves. A refusal to begin is immediate and
/// in `AppState`'s own words, which are the words the greyed menu entry
/// carries. Under the consensus fit the version's reply also carries a
/// `consensus` object ([`consensus_json`]).
pub(super) fn retriangulate_all_points(
    state: &mut AppState,
    label: &str,
    fit: crate::state::edits::RetriangulateFit,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_retriangulate_all_points(id, fit) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `refit_all_points`: start the refit of every point, and answer with its
/// version or with a handle, whichever the clock reaches first.
///
/// It replies the way [`retriangulate_all_points`] does: every point is a bench
/// fit, so any node of real size outlives [`REPLY_DIRECTLY_WITHIN`] and answers
/// with a [`BackgroundReply`] the frame resolves. A refusal to begin is
/// immediate and in `AppState`'s own words, which are the greyed menu entry's.
pub(super) fn refit_all_points(state: &mut AppState, label: &str) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_refit_all_points(id) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `refine_all_normals`: start the refinement of every finite point's normal
/// by `step`, and answer with its version or with a handle, whichever the
/// clock reaches first.
///
/// It replies the way [`refit_all_points`] does: every point is a bench
/// normal step, so any node of real size outlives [`REPLY_DIRECTLY_WITHIN`]
/// and answers with a [`BackgroundReply`] the frame resolves. A refusal to
/// begin is immediate and in `AppState`'s own words, which are the greyed menu
/// entry's.
pub(super) fn refine_all_normals(
    state: &mut AppState,
    label: &str,
    step: crate::normal_step::NormalStep,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_refine_all_normals(id, step) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `expand_all_track_views`: start the expansion of every point's track views
/// at `params`, and answer with its version or with a handle, whichever the
/// clock reaches first.
///
/// It replies the way [`refine_all_normals`] does: every point is a bench
/// geometry search and an evaluation, so any node of real size outlives
/// [`REPLY_DIRECTLY_WITHIN`] and answers with a [`BackgroundReply`] the frame
/// resolves. A run that adds no observation pushes no version, and answers
/// with the version the node stands at and the Action Log row's sentence. A
/// refusal to begin is immediate and in `AppState`'s own words, which are the
/// greyed menu entry's.
pub(super) fn expand_all_track_views(
    state: &mut AppState,
    label: &str,
    params: &sfmtool_core::bench::ExpandTrackViewsOptions,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_expand_all_track_views(id, params) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `prune_covered_observations`: start the prune, and answer with its version
/// or with a handle, whichever the clock reaches first.
///
/// It replies the way the other background operations do: a reconstruction of
/// any size spends real time projecting every patch frame into every image that
/// sees it, so a large node outlives [`REPLY_DIRECTLY_WITHIN`] and answers with
/// a [`BackgroundReply`] the frame resolves. A prune that retires nothing
/// pushes no version, and the Action Log row says so.
pub(super) fn prune_covered_observations(
    state: &mut AppState,
    label: &str,
    options: &sfmtool_core::reconstruction::prune_covered::PruneCoveredOptions,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_prune_covered_observations(id, options) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

pub(super) fn delete_camera_image(
    state: &mut AppState,
    label: &str,
    selector: &CameraImageSel,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let image = resolve_camera_image(state, id, selector)?;
    edited(state, id, |state| state.delete_image(image))
}

/// `sort_camera_images_by_name`: the reconstruction row's `Sort Images by
/// Name`, refused in the entry's words, with the count of images that took a
/// new index beside the version.
pub(super) fn sort_camera_images_by_name(state: &mut AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let mut moved = 0;
    let mut reply = edited(state, id, |state| {
        moved = state.sort_images_by_name(id)?;
        Ok(())
    })?;
    reply
        .as_object_mut()
        .expect("a version reply is an object")
        .insert("images_moved".into(), json!(moved));
    Ok(reply)
}

/// `move_camera_image`: one camera image put at a pose, by a caller with no
/// hand to place it with.
///
/// The pose is world-from-camera in the reconstruction's **own** frame -- the
/// rotation carries camera axes onto world axes, the translation is the camera
/// centre -- which is the frame every read on this surface reports poses in, so
/// a pose read from `get_camera_image` can be adjusted and sent back: its
/// `center` as the translation and the conjugate of its `quaternion_wxyz` as
/// `rotation_wxyz`.
///
/// The lock the human places a camera with ([`crate::camera_lock`]) is
/// deliberately not on the wire: an agent has no viewport to steer, and the
/// pose is the whole input. What the wire owes a lock somebody is holding is to
/// end it before an edit lands under it, and that is [`super::apply_as_agent`]'s
/// job, the lock being the viewport's rather than the state's.
pub(super) fn move_camera_image(
    state: &mut AppState,
    label: &str,
    selector: &CameraImageSel,
    rotation_wxyz: [f64; 4],
    translation: [f64; 3],
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let image = resolve_camera_image(state, id, selector)?;
    let pose = sfmtool_core::Se3Transform::new(
        sfmtool_core::RotQuaternion::from_wxyz_array(rotation_wxyz),
        nalgebra::Vector3::from_row_slice(&translation),
        1.0,
    );
    edited(state, id, |state| state.move_camera(image, &pose))
}

/// `resect_camera_image`: the resection landed as the node's next version.
///
/// The step the image menu's `Resect Image` takes, so a node without a current
/// cluster-patches file is refused in the state's own words, which are the
/// greyed entry's.
pub(super) fn resect_camera_image(
    state: &mut AppState,
    label: &str,
    selector: &CameraImageSel,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let image = resolve_camera_image(state, id, selector)?;
    edited(state, id, |state| state.resect_image(id, image.index()))
}

/// `add_camera_image_to_tracks`: start adding the image to the tracks it
/// sees, and answer with its version or with a handle, whichever the clock
/// reaches first.
///
/// The step the image menu's `Add Image to Tracks` takes, so a refusal to
/// begin is in the state's own words, which are the greyed entry's. It replies
/// the way the other background operations do: decoding the photographs and
/// measuring every candidate point can outlast [`REPLY_DIRECTLY_WITHIN`], and
/// then the answer is a [`BackgroundReply`] the frame resolves. A call that
/// adds nothing pushes no version, and the Action Log row says so.
pub(super) fn add_camera_image_to_tracks(
    state: &mut AppState,
    label: &str,
    selector: &CameraImageSel,
) -> super::Outcome {
    let (id, image) = match resolve_reconstruction(state, Some(label))
        .and_then(|id| resolve_camera_image(state, id, selector).map(|image| (id, image)))
    {
        Ok(found) => found,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_add_image_to_tracks(image) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `bundle_adjust`: start the solve, and answer with its result or with a
/// handle, whichever the clock reaches first.
///
/// The one tool here that does not finish inside the call, because the
/// operation it asks for does not: the solve runs on a worker
/// ([`crate::background`]), so what this returns is a [`Deferred`] that the
/// frame answers once the operation has finished or once
/// [`REPLY_DIRECTLY_WITHIN`] has passed.
///
/// Nothing waits and no frame is held. An adjustment of a small reconstruction
/// answers with its version and its residuals exactly as it did when it ran on
/// the GUI thread; a long one answers with a handle instead of timing out on
/// the transport, which is what the call used to do for any reconstruction
/// worth adjusting.
///
/// `defaults` is the release every camera of the node's image set takes, and
/// `default_scanlines` the scanlines every camera's rolling-shutter rates are
/// solved on, `None` for the camera's stored setting or `Unknown` where it has
/// none; each of `overrides` replaces them for one camera, field by field. An
/// override naming a camera the image set does not have, or naming one camera
/// twice, is refused before anything starts. `options` carries the rest of the
/// request; its release and scanlines lists are the ones built here.
/// `decision_steps` is [`AppState::start_bundle_adjust`]'s.
pub(super) fn bundle_adjust(
    state: &mut AppState,
    label: &str,
    defaults: sfmtool_core::reconstruction::bundle_adjust::CameraRelease,
    default_scanlines: Option<
        sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice,
    >,
    overrides: &[super::CameraReleaseOverride],
    mut options: sfmtool_core::BundleAdjustOptions,
    decision_steps: bool,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let count = state
        .node(id)
        .map_or(0, |node| node.edited().base.image_set.cameras.len());
    let mut releases = vec![defaults; count];
    let mut scanlines = vec![default_scanlines; count];
    let mut named = vec![false; count];
    for entry in overrides {
        let c = entry.camera_intrinsics_index;
        let Some(slot) = releases.get_mut(c) else {
            return super::Outcome::Done(Err(ToolError::new(format!(
                "bundle_adjust names camera_intrinsics_index {c} in cameras, and {label} has \
                 {count} camera(s)."
            ))));
        };
        if std::mem::replace(&mut named[c], true) {
            return super::Outcome::Done(Err(ToolError::new(format!(
                "bundle_adjust names camera_intrinsics_index {c} twice in cameras."
            ))));
        }
        *slot = sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
            focal: entry.release_focal.unwrap_or(defaults.focal),
            distortion: entry.release_distortion.unwrap_or(defaults.distortion),
            principal_point: entry
                .release_principal_point
                .unwrap_or(defaults.principal_point),
            image_focal: entry.release_image_focal.unwrap_or(defaults.image_focal),
            image_principal_point: entry
                .release_image_principal_point
                .unwrap_or(defaults.image_principal_point),
            image_radial_bspline: entry
                .release_image_radial_bspline
                .unwrap_or(defaults.image_radial_bspline),
            image_rolling_shutter: entry
                .release_image_rolling_shutter
                .unwrap_or(defaults.image_rolling_shutter),
        };
        if entry.rolling_shutter_scanlines.is_some() {
            scanlines[c] = entry.rolling_shutter_scanlines;
        }
    }
    options.releases = releases;
    options.rolling_shutter_scanlines = scanlines;
    let since = state.action_log.revision();
    match state.start_bundle_adjust(id, &options, decision_steps) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `switch_camera_model` in its direct form: one camera switched to a model
/// fitted to it, landed as the node's next version, with no point moved.
///
/// The lens-only switch, with any target model: an omitted `camera_model` is
/// the camera's own, which for a spline
/// camera makes the switch a refit of its spline, keeping its count and its
/// domain end unless they are named. Beside the version the reply carries
/// `fit`, the numbers the Action Log sentence is written from: the fit's
/// distance from the old camera, where its monotonicity constraint bound, and
/// the median reprojection error of the camera's observations before and
/// after.
pub(super) fn switch_camera_model(
    state: &mut AppState,
    label: &str,
    request: &crate::state::edits::SwitchCameraModelRequest,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let mut entry = None;
    let mut reply = edited(state, id, |state| {
        entry = Some(state.switch_camera_model(id, request)?);
        Ok(())
    })?;
    let entry = entry.expect("the edit succeeded");
    insert_fit(&mut reply, &entry);
    Ok(reply)
}

/// Put the `fit` object beside a version reply: the numbers a switch's Action
/// Log sentence is written from, for one camera. The direct form and the
/// proposal form of `switch_camera_model` both answer with it.
fn insert_fit(
    reply: &mut Value,
    entry: &sfmtool_core::reconstruction::switch_camera_model::CameraSwitch,
) {
    let refit = &entry.refit;
    let constraint = &refit.monotone_constraint;
    let o = &entry.observations;
    let fit = json!({
        "camera_intrinsics_index": entry.camera,
        "camera_model_before": entry.source.model_name(),
        "camera_model_after": refit.camera.model_name(),
        "dropped_per_image_adjustments": entry
            .dropped_image_adjustments
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>(),
        "theta_fit_deg": refit.theta_fit_deg,
        "theta_fit_source": refit.theta_fit_source.as_str(),
        "spline_domain_deg": refit.spline_domain_deg,
        "rms_px": refit.rms_px,
        "max_px": refit.max_px,
        "monotone_constraint": {
            "active": constraint.active,
            "active_angles": constraint.active_angles,
            "range_deg": constraint.range_deg,
        },
        "radial_corrections": super::render::radial_corrections(entry.radial_corrections.as_ref()),
        "observations": o.observations,
        "median_error_before_px": finite(o.before.median_px),
        "median_error_after_px": finite(o.after.median_px),
    });
    reply
        .as_object_mut()
        .expect("a version reply is an object")
        .insert("fit".into(), fit);
}

/// `propose_camera_model`: open or refit the camera model proposal on one
/// camera, as the Camera Intrinsics panel's `Switch Model…` and its controls
/// do, and answer with the `proposed` block. Pushes nothing.
///
/// Every argument takes the default `switch_camera_model` gives it: an omitted
/// `camera_model` is the camera's own, which for a spline camera is the refit
/// of its spline, and an omitted `coeff_count` is the count
/// `RefitTarget::coeff_count_for` gives. A call whose fit inputs equal the open
/// proposal's keeps it and its generation. A model name the core does not
/// know, and a count on a model without a spline, are refused and open
/// nothing; a fit the core refuses opens a proposal carrying the refusal, as
/// the panel shows one.
pub(super) fn propose_camera_model(
    state: &mut AppState,
    label: &str,
    request: &crate::state::edits::SwitchCameraModelRequest,
    preview_retriangulation: Option<bool>,
    animate: Option<bool>,
) -> JsonReply {
    use sfmtool_core::camera::refit_intrinsics::RefitTarget;

    let id = resolve_reconstruction(state, Some(label))?;
    let node = state.node(id).expect("just resolved");
    let cameras = &node.recon().image_set.cameras;
    let source = cameras.get(request.camera).ok_or_else(|| {
        ToolError::new(format!(
            "camera_intrinsics_index {} does not exist; {} has {} camera(s).",
            request.camera,
            node.label,
            cameras.len()
        ))
    })?;
    let named = request
        .camera_model
        .as_deref()
        .unwrap_or(source.model_name());
    let target = RefitTarget::from_name(named, request.coeff_count)
        .map_err(|e| ToolError::new(format!("camera {}: {e}", request.camera)))?;
    if let Some(why) = crate::state::edits::drop_refusal(
        node.recon(),
        request.camera,
        &request.drop_image_adjustments,
    ) {
        return Err(ToolError::new(format!(
            "propose_camera_model drop_per_image_adjustments refused: {why}."
        )));
    }
    let inputs = crate::camera_model_proposal::ProposalInputs {
        camera_model: target.model_name(),
        coeff_count: target.coeff_count_for(source),
        theta_fit_deg: request.theta_fit_deg,
        spline_domain_deg: request.spline_domain_deg,
        drop_image_adjustments: request.drop_image_adjustments.clone(),
    };
    let camera = crate::scene::CameraRef::new(id, request.camera);
    state
        .open_camera_model_proposal(camera, Some(inputs))
        .map_err(ToolError::new)?;
    if let Some(open) = state.camera_model_proposal.as_mut() {
        if let Some(preview) = preview_retriangulation {
            open.preview_retriangulation = preview;
        }
        if let Some(animate) = animate {
            open.animate = animate;
        }
        // Without animation `s` is set to its goal at once, so the reply says
        // where it now stands rather than where the last frame left it.
        if !open.animate {
            open.step_preview(0.0);
        }
    }
    let proposal = state
        .camera_model_proposal_on(id)
        .expect("a proposal was just opened");
    Ok(json!({
        "reconstruction_label": label,
        "proposed": super::render::camera_model_proposal(proposal),
    }))
}

/// `cancel_camera_model_proposal`: drop the proposal open on the node, as its
/// Cancel does.
pub(super) fn cancel_camera_model_proposal(state: &mut AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    if !state.drop_camera_model_proposal(id, crate::camera_model_proposal::Dropped::Cancelled) {
        return Err(ToolError::new(format!(
            "No camera model proposal is open on {label}."
        )));
    }
    Ok(json!({ "reconstruction_label": label, "cancelled": true }))
}

/// `switch_camera_model { proposal: true }`: apply the proposal open on the
/// node, as its Apply does.
///
/// Where the node's observations carry a pixel this is the `Switch camera
/// model` background task, and the reply is a background edit's: the version
/// when it finishes within [`REPLY_DIRECTLY_WITHIN`], and a handle otherwise.
/// On a node whose observations carry none it is the switch alone, on the GUI
/// thread, and the reply is the version at once.
pub(super) fn apply_camera_model_proposal(
    state: &mut AppState,
    label: &str,
    camera: Option<usize>,
) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    if let (Some(named), Some(open)) = (camera, state.camera_model_proposal_on(id)) {
        if named != open.camera {
            return super::Outcome::Done(Err(ToolError::new(format!(
                "The proposal open on {label} is for camera_intrinsics_index {}, not {named}.",
                open.camera
            ))));
        }
    }
    let mut applied = None;
    let reply = edited(state, id, |state| {
        applied = Some(state.apply_camera_model_proposal(id)?);
        Ok(())
    });
    // The switch alone, pushed on the GUI thread: the version at once, with
    // the switch's report as `fit`.
    if let Some(crate::state::edits::ProposalApplied::Pushed(_, entry)) = &applied {
        return super::Outcome::Done(reply.map(|mut reply| {
            insert_fit(&mut reply, entry);
            super::ToolOutput::Json(reply)
        }));
    }
    match applied {
        Some(crate::state::edits::ProposalApplied::Started(task)) => {
            started_or(state, Some(task), super::Answer::SwitchedCamera(id), |_| {
                unreachable!("a task started")
            })
        }
        _ => super::Outcome::Done(reply.map(super::ToolOutput::Json)),
    }
}

/// A number the wire can carry: `null` where it is not finite.
pub(super) fn finite(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

/// `convert_to_embedded_patches`: start the conversion, and answer with its
/// version or with a handle, whichever the clock reaches first.
///
/// The second background operation on the surface, and it replies the way the
/// first one does: it reads a `.sift` file per image twice over, so a large
/// node outlives [`REPLY_DIRECTLY_WITHIN`] and answers with a
/// [`BackgroundReply`] the frame resolves. A refusal to begin -- an already
/// embedded reconstruction, or a node an operation is already running on -- is
/// immediate and in `AppState`'s own words, which are the words the greyed
/// menu entry carries.
pub(super) fn convert_to_embedded_patches(state: &mut AppState, label: &str) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_convert_to_embedded_patches(id) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `convert_to_patch_surfaces` and `drop_patch_surfaces`: the Scene panel's
/// `Convert to Patch Surfaces` and `Drop Patch Surfaces`, started on a worker
/// and answered as `convert_to_embedded_patches` is, with the version or a
/// handle; a refusal to begin is immediate, in the sentence the greyed menu
/// entry carries.
pub(super) fn patch_surfaces(state: &mut AppState, label: &str, drop: bool) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    let started = if drop {
        state.start_drop_patch_surfaces(id)
    } else {
        state.start_convert_to_patch_surfaces(id)
    };
    match started {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// Which of the colour model's three edits a call asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColourModelEdit {
    /// `calibrate_colour_model`: the joint calibration.
    Joint,
    /// `calibrate_uncalibrated_images`: only the images not calibrated.
    ImagesNotCalibrated,
    /// `drop_colour_model`.
    Drop,
}

/// `calibrate_colour_model`, `calibrate_uncalibrated_images` and
/// `drop_colour_model`: the Scene panel's `Calibrate Colour Model`,
/// `Calibrate Images Not Calibrated` and `Drop Colour Model`, started on a
/// worker and answered as `drop_patch_surfaces` is, with the version or a
/// handle; a calibration that leaves the model as it was answers with
/// `changed: false`. A refusal to begin is immediate, in the sentence the
/// greyed menu entry carries.
pub(super) fn colour_model(
    state: &mut AppState,
    label: &str,
    which: ColourModelEdit,
) -> super::Outcome {
    use crate::state::edits::ColourCalibrationKind;
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    let started = match which {
        ColourModelEdit::Joint => {
            state.start_calibrate_colour_model(id, ColourCalibrationKind::Joint)
        }
        ColourModelEdit::ImagesNotCalibrated => {
            state.start_calibrate_colour_model(id, ColourCalibrationKind::ImagesNotCalibrated)
        }
        ColourModelEdit::Drop => state.start_drop_colour_model(id),
    };
    match started {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// `clear_inconsistent_colour`: the Scene panel's `Clear Inconsistent
/// Colour`, started on a worker and answered as `prune_covered_observations`
/// is, with the version or a handle; a run that changes nothing answers with
/// `changed: false`. A refusal to begin is immediate, in the sentence the
/// greyed menu entry carries.
pub(super) fn clear_inconsistent_colour(state: &mut AppState, label: &str) -> super::Outcome {
    let id = match resolve_reconstruction(state, Some(label)) {
        Ok(id) => id,
        Err(error) => return super::Outcome::Done(Err(error)),
    };
    let since = state.action_log.revision();
    match state.start_clear_inconsistent_colour(id) {
        Err(message) => super::Outcome::Done(Err(ToolError::new(message))),
        Ok(started) => started_or(state, started, super::Answer::Version(id), |state| {
            unchanged_reply(state, id, since)
        }),
    }
}

/// The answer of a call that asked for a background task: the deferral the
/// frame turns into a result or a handle when `started` names the task it
/// started, or `fallback`'s answer when the step started nothing.
///
/// The task is the one the start function named, rather than whichever task
/// is running: with two queues, another caller's task may be running beside
/// it, and a step that found nothing to do must not read that task as its own.
/// A task that waits is deferred as one that runs, and the window for a
/// direct answer is measured from when it was queued.
pub(super) fn started_or(
    state: &AppState,
    started: Option<u64>,
    answer: super::Answer,
    fallback: impl FnOnce(&AppState) -> JsonReply,
) -> super::Outcome {
    let (operation, label, queued) = match started.and_then(|id| state.task(id)) {
        Some(TaskState::Running(task)) => (task.operation, &task.label, task.started),
        Some(TaskState::Waiting(task)) => (task.operation, &task.label, task.queued),
        Some(TaskState::Finished(_)) | None => return super::done(fallback(state)),
    };
    super::Outcome::Deferred(Deferred::Background(BackgroundReply {
        operation_id: started.expect("a task was found"),
        operation_name: operation.name,
        queue: operation.queue,
        answer,
        label: label.clone(),
        queued,
    }))
}

/// `cancel_background_tasks`: ask the tasks named, or every running task, to
/// stop, and take the waiting ones named, or every waiting task, out of their
/// queues.
///
/// A task that cannot be stopped -- one whose operation never asks whether it
/// should, or one that is not running or waiting -- is listed under `refused`
/// in the sentence the panel's Cancel tooltip carries, so the window and the
/// wire give one answer, and the others are still asked. A waiting task is
/// listed under `removed`, since it is gone by the time the reply is written.
/// Refused as a whole only when the call names nothing and nothing is running.
pub(super) fn cancel_background_tasks(state: &mut AppState, named: Option<&[u64]>) -> JsonReply {
    let ids: Vec<u64> = match named {
        Some(ids) => ids.to_vec(),
        None => state
            .running_tasks()
            .map(|task| task.id)
            .chain(state.waiting_tasks().map(|task| task.id))
            .collect(),
    };
    if ids.is_empty() {
        return Err(ToolError::new("Nothing is running in the background."));
    }
    let mut cancelling = Vec::new();
    let mut removed = Vec::new();
    let mut refused = Vec::new();
    for id in ids {
        let entry = |state: &AppState| {
            let named = match state.task(id) {
                Some(TaskState::Waiting(task)) => Some((task.operation.name, &task.label)),
                Some(TaskState::Running(task)) => Some((task.operation.name, &task.label)),
                Some(TaskState::Finished(task)) => Some((task.operation.name, &task.label)),
                None => None,
            };
            match named {
                Some((operation, label)) => json!({
                    "operation": operation,
                    "reconstruction_label": label,
                    "operation_id": id,
                }),
                None => json!({ "operation_id": id }),
            }
        };
        if state.waiting_task(id).is_some() {
            removed.push(entry(state));
            state.cancel_background_task(id);
            continue;
        }
        match state.cancel_refusal(id) {
            Some(why) => {
                let mut row = entry(state);
                row.as_object_mut()
                    .expect("the row is an object")
                    .insert("reason".into(), json!(why));
                refused.push(row);
            }
            None => {
                cancelling.push(entry(state));
                state.cancel_background_task(id);
            }
        }
    }
    Ok(json!({ "cancelling": cancelling, "removed": removed, "refused": refused }))
}

/// The `image_adjustments` rows of a `bundle_adjust` reply: one per camera of
/// the solve that released a per-image parameter, with the spread of its
/// images' adjustments and the prior they were solved under. A width or spread
/// the solve has none of (a parameter not released per image, or not derived)
/// is `null`, which is how JSON writes the report's `NaN`. A camera that
/// released its images' rolling-shutter rates also says the scanlines they
/// were solved on, and `scanlines_race` the two solves that chose them where
/// they were not known, `null` where they were given or stored.
pub(crate) fn image_adjustments_json(
    cameras: &[sfmtool_core::CameraAdjustment],
) -> Vec<serde_json::Value> {
    let number = |x: f64| if x.is_finite() { json!(x) } else { json!(null) };
    let widths = |w: &sfmtool_core::geometry::ImagePriorWidths| {
        json!({
            "focal": number(w.focal),
            "principal_point": number(w.principal_point),
            "radial_bspline": number(w.radial_bspline),
            "rolling_shutter": number(w.rolling_shutter),
        })
    };
    cameras
        .iter()
        .filter_map(|c| {
            let spread = c.image_adjustments.as_ref()?;
            let race = c.scanlines_race.map(|race| {
                json!({
                    "rows_cost": number(race.rows_cost),
                    "columns_cost": number(race.columns_cost),
                    "observations": race.observations,
                    "sigma_px": number(race.sigma_px),
                    "stopped_early": race.stopped_early,
                    "stop": race.stop.map(|stop| json!({
                        "stopped": stop.stopped.as_str(),
                        "round": stop.round,
                        "iteration": stop.iteration,
                        "gap": number(stop.gap),
                        "winner_cost": number(stop.winner_cost),
                    })),
                })
            });
            Some(json!({
                "camera_intrinsics_index": c.camera,
                "release_image_focal": c.image_focal_released,
                "release_image_principal_point": c.image_principal_point_released,
                "release_image_radial_bspline": c.image_radial_bspline_released,
                "release_image_rolling_shutter": c.image_rolling_shutter_released,
                "rolling_shutter_scanlines": c.rolling_shutter_scanlines.map(|s| s.as_str()),
                "scanlines_race": race,
                "images": spread.images,
                "focal_mean": spread.focal_mean,
                "focal_std": spread.focal_std,
                "principal_point_mean_px": spread.principal_point_mean,
                "principal_point_std_px": spread.principal_point_std,
                "radial_bspline_mean": spread.radial_bspline_mean,
                "radial_bspline_std": spread.radial_bspline_std,
                "rolling_shutter_mean": spread.rolling_shutter_mean,
                "rolling_shutter_std": spread.rolling_shutter_std,
                "prior": widths(&spread.prior),
                "prior_derived": spread.prior_derived,
                "spread": widths(&spread.spread),
                "near_prior": spread
                    .near_prior
                    .iter()
                    .map(|n| json!({
                        "image_index": n.image,
                        "parameter": n.parameter.name(),
                        "widths": n.widths,
                    }))
                    .collect::<Vec<_>>(),
            }))
        })
        .collect()
}

/// The `passes` object of a `bundle_adjust` reply: whether the decision steps
/// ran, how the passes ended and at what noise level, and every observation
/// and point they left set aside and every image they left stuck or
/// unconstrained. The version the call pushed holds every one, and each index
/// is an index in it.
fn passes_json(passes: &crate::state::edits::AdjustedPasses) -> serde_json::Value {
    json!({
        "decision_steps": passes.decision_steps,
        "end": passes.end_name(),
        "passes": passes.passes,
        "sigma_px": passes.sigma_px,
        "set_aside_observations": passes
            .set_aside_observations
            .iter()
            .map(|&(image, point)| json!({ "image_index": image, "point_index": point }))
            .collect::<Vec<_>>(),
        "set_aside_points": passes.set_aside_points,
        "stuck_images": passes.stuck,
        "unconstrained_images": passes.unconstrained,
    })
}

/// Whether a deferred `bundle_adjust` can be answered yet, and with what.
///
/// `None` means "ask again next frame", which is the only thing this waits by:
/// the frame moves on, the window redraws, and the operation goes on running.
///
/// Three cases, in the order they are asked. The operation has finished, and
/// the answer is its result. It is still running or waiting, queued longer
/// than [`REPLY_DIRECTLY_WITHIN`] ago, and the answer is the handle, with
/// `waiting: true` when it has not started. It is still running or waiting
/// and was queued more recently, and there is no answer yet.
pub(super) fn background_reply(
    state: &AppState,
    pending: &BackgroundReply,
) -> Option<super::Reply> {
    let mut waiting = false;
    let finished = match state.task(pending.operation_id) {
        Some(TaskState::Waiting(_)) => {
            waiting = true;
            None
        }
        Some(TaskState::Running(_)) => None,
        Some(TaskState::Finished(outcome)) => Some(outcome),
        // The operation finished and later ones pushed its record out of the
        // ring, which takes more tasks landing between two frames than the ring
        // holds and so should not be reachable from here. Answered anyway
        // rather than left pending: a call nothing ever replies to is a client
        // waiting out its own timeout, which is the failure this whole path
        // exists to end.
        None => {
            return Some(Err(ToolError::new(format!(
                "{} of {} has finished, and later operations have displaced its outcome. \
                 get_action_log carries it.",
                pending.operation_name, pending.label
            ))))
        }
    };
    if let Some(outcome) = finished {
        return Some(match (&pending.answer, &outcome.outcome) {
            // A Create Track Here answers with the point it committed or the
            // cascade's refusal, which the record carries beside the row's
            // sentence, whichever way the row went.
            (&super::Answer::CreatedTrack(node), result) => super::bench::created_track_reply(
                state,
                node,
                result,
                outcome.created_track.as_ref(),
            ),
            // A Find Nearby Tracks answers with what it found and what became
            // of each track, whether or not it pushed a version.
            (&super::Answer::FoundNearby(node), result) => super::bench::found_nearby_reply(
                state,
                node,
                result,
                outcome.found_nearby.as_deref(),
            ),
            // An operation that finished with a report either pushed a
            // version or ended in `Finished::NoChange`, which pushes none and
            // answers with the version the node still stands at; a run that
            // was cancelled or refused is the `Err` arm. So the field is here
            // for the reason it is on every other edit reply -- one question,
            // one answer, whichever family the caller is in.
            // A proposal's Apply answers as a version, with the switch's
            // report beside it as `fit`, as the direct switch answers.
            (&super::Answer::SwitchedCamera(node), Ok(report)) => {
                version_reply(state, node, Some(report.clone())).map(|mut reply| {
                    reply
                        .as_object_mut()
                        .expect("a version reply is an object")
                        .insert("changed".into(), json!(outcome.changed));
                    if let Some(entry) = outcome.switched_camera.as_deref() {
                        insert_fit(&mut reply, entry);
                    }
                    super::ToolOutput::Json(reply)
                })
            }
            (&super::Answer::Version(node), Ok(report)) => {
                version_reply(state, node, Some(report.clone())).map(|mut reply| {
                    let object = reply.as_object_mut().expect("a version reply is an object");
                    object.insert("changed".into(), json!(outcome.changed));
                    // A bundle adjustment that released something per image
                    // says, per such camera, how its images' adjustments ended
                    // and under what prior.
                    let spreads = outcome
                        .adjusted_cameras
                        .as_deref()
                        .map(image_adjustments_json)
                        .unwrap_or_default();
                    if !spreads.is_empty() {
                        object.insert("image_adjustments".into(), json!(spreads));
                    }
                    // A bundle adjustment says how its passes ended and what
                    // they set aside.
                    if let Some(passes) = outcome.adjusted_passes.as_deref() {
                        object.insert("passes".into(), passes_json(passes));
                    }
                    // A retriangulation by the consensus fit says what it
                    // found and what it selected.
                    if let Some(found) = outcome.consensus_found.as_deref() {
                        object.insert("consensus".into(), consensus_json(found));
                    }
                    // A run of Fill Surface Gaps says what it found and lists
                    // its fill-ins, worst first, whether or not it wrote one.
                    if let (Some(filled), Some(node)) =
                        (outcome.filled_surface_gaps.as_ref(), state.node(node))
                    {
                        object.insert(
                            "fill_surface_gaps".into(),
                            super::fill_surface_gaps::landed_report(node, filled),
                        );
                    }
                    super::ToolOutput::Json(reply)
                })
            }
            // A `find_points` answers with the page of what its run found, read
            // from the track table cache the run filled.
            (super::Answer::FoundPoints(page), Ok(_)) => {
                super::find_points::found_points_reply(state, page, outcome.found_points.as_deref())
            }
            (&super::Answer::Opened { already_open }, Ok(_)) => {
                super::write::opened_reply(state, outcome.opened, already_open)
                    .map(super::ToolOutput::Json)
            }
            (_, Err(message)) => Err(ToolError::new(message.clone())),
        });
    }
    if pending.queued.elapsed() < REPLY_DIRECTLY_WITHIN {
        return None;
    }
    let mut handle = json!({
        // The discriminator: present and true only where the operation
        // outlived the window, so a reader tests one field rather than
        // inspecting the shape.
        "running": true,
        "operation": pending.operation_name,
        "queue": pending.queue.name(),
        "reconstruction_label": pending.label,
        "operation_id": pending.operation_id,
    });
    // Absent rather than false once it has started, as on every other reply
    // that names a task.
    if waiting {
        handle
            .as_object_mut()
            .expect("the handle is an object")
            .insert("waiting".into(), json!(true));
    }
    Some(Ok(super::ToolOutput::Json(handle)))
}

// ── The display transform ───────────────────────────────────────────────

/// `set_reconstruction_transform`: one node's display transform set outright,
/// as a reframe.
///
/// The same call the Scene panel's `Reset Transform` makes when the transform
/// is the identity, so the log reads the same whoever asked.
pub(super) fn set_reconstruction_transform(
    state: &mut AppState,
    label: &str,
    rotation_wxyz: [f64; 4],
    translation: [f64; 3],
    scale: f64,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let transform = sfmtool_core::Se3Transform::new(
        sfmtool_core::RotQuaternion::from_wxyz_array(rotation_wxyz),
        nalgebra::Vector3::from_row_slice(&translation),
        scale,
    );
    edited(state, id, |state| state.set_node_transform(id, transform))
}

/// `set_reconstruction_transform_from_patch`: the viewport patch menu's four
/// entries, as one tool with a `mode`.
pub(super) fn set_reconstruction_transform_from_patch(
    state: &mut AppState,
    label: &str,
    mode: crate::display_transform::PatchReframe,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    edited(state, id, |state| state.reframe_on_patch(id, mode))
}

/// `bake_reconstruction_transform`: the Scene panel's `Bake Transform`.
pub(super) fn bake_reconstruction_transform(state: &mut AppState, label: &str) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    edited(state, id, |state| state.bake_node_transform(id))
}

/// `scale_reconstruction_to_median_measurement`: the Scale to Median
/// Measurement dialog's `Apply`, in `unit` or the unit the dialog opens on.
pub(super) fn scale_reconstruction_to_median_measurement(
    state: &mut AppState,
    label: &str,
    unit: Option<sfmtool_core::LengthUnit>,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(label))?;
    let unit = unit.unwrap_or_else(|| {
        crate::measurement_scale_prompt::default_unit(state.node(id).expect("just resolved"))
    });
    // The edit refuses in the words the greyed menu entry and the dialog's
    // greyed Apply carry.
    edited(state, id, |state| {
        state.scale_node_to_median_measurement(id, unit)
    })
}

// ── What an edit and a cursor move answer with ──────────────────────────

/// Run one edit and report the version it pushed.
pub(super) fn edited(
    state: &mut AppState,
    id: ReconId,
    edit: impl FnOnce(&mut AppState) -> Result<(), String>,
) -> JsonReply {
    let before = state.action_log.revision();
    let was = cursor_of(state, id);
    edit(state).map_err(ToolError::new)?;
    let report = recorded_text(state, before);
    let mut reply = version_reply(state, id, report)?;
    // Whether a version was pushed, read off the cursor rather than taken from
    // the step: every step reports what it did in its own shape, and "did the
    // history move" is one question with one answer for all of them.
    reply
        .as_object_mut()
        .expect("a version reply is an object")
        .insert("changed".into(), json!(cursor_of(state, id) != was));
    Ok(reply)
}

/// The serial at `id`'s cursor, or `None` for a node that is no longer loaded.
fn cursor_of(state: &AppState, id: ReconId) -> Option<VersionSerial> {
    Some(state.node(id)?.history.current_version().serial)
}

/// Move the cursor and report the version it landed on.
fn moved(
    state: &mut AppState,
    id: ReconId,
    step: impl FnOnce(&mut AppState) -> Result<(), String>,
) -> JsonReply {
    step(state).map_err(ToolError::new)?;
    version_reply(state, id, None)
}

/// The version at `id`'s cursor, and -- for an edit -- the sentence it recorded.
///
/// The sentence is handed in rather than looked up here, because the two
/// callers find it in different places: an edit that ran inside the call reads
/// the newest entry it wrote, and a background operation kept its own
/// ([`AppState::finished_task`]) rather than trusting that nothing was
/// recorded in the minutes it was running.
pub(super) fn version_reply(state: &AppState, id: ReconId, report: Option<String>) -> JsonReply {
    let node = state
        .node(id)
        .ok_or_else(|| ToolError::new(crate::state::NOT_LOADED))?;
    let version = node.history.current_version();
    let mut reply = json!({
        "reconstruction_label": node.label,
        "cursor": version.serial.to_string(),
        "serial": version.serial.to_string(),
        "label": version.label,
        "dirty": node.is_dirty(),
    });
    if let Some(report) = report {
        reply
            .as_object_mut()
            .expect("a version reply is an object")
            .insert("report".into(), json!(report));
    }
    Ok(reply)
}

/// The version the node stands at, for a step that pushed none.
///
/// `changed: false` and the step's **own** sentence, read back from `since`: a
/// step that found nothing to do wrote a no-effect row, and a reply that carried
/// no report would leave an agent reading the previous step's `label` instead.
pub(super) fn unchanged_reply(state: &AppState, id: ReconId, since: u64) -> JsonReply {
    let mut reply = version_reply(state, id, recorded_text(state, since))?;
    reply
        .as_object_mut()
        .expect("a version reply is an object")
        .insert("changed".into(), json!(false));
    Ok(reply)
}

/// The last thing the edit recorded, which is its own report of what it did.
///
/// An edit's numbers live in that sentence and nowhere else -- the `AppState`
/// methods return `Result<(), String>` and hand their reports to the Action Log
/// -- so reading it back is what puts them on the wire without a second
/// rendering that could come to disagree with the one the human sees.
///
/// **A row the viewer wrote on its own is not the edit's.** A step can set
/// something else off -- putting the first item on a bench opens the node's
/// default SIFT index, which writes a row of its own after the step's --
/// and the reply would then carry that row's sentence under the step's own
/// label. Those rows are [`Actor::Viewer`]'s, because nobody asked for them,
/// and skipping them here is what keeps a reply saying what the call did.
///
/// **Nor is where the edit left the selection.** A commit of a bench track
/// selects the point it wrote, which is a row of its own after the step's and
/// in the caller's name; what the call *did* is the sentence before it.
fn recorded_text(state: &AppState, since: u64) -> Option<String> {
    state
        .action_log
        .since(since)
        .filter(|entry| {
            !entry.failed && entry.actor != Actor::Viewer && entry.kind != Kind::Selection
        })
        .last()
        .map(|entry| entry.text.clone())
}

/// The version of `node` a call named, by the spelling the Edit History panel
/// and the Action Log both show.
///
/// `"v12"` rather than a bare number, because that is the form a human reads
/// off a row and off `Go to: … (v11 → v12)`, and the surface should take back
/// what it hands out. Looked up in the node's own list, so a serial from
/// another node is refused here rather than jumped to.
fn resolve_serial(node: &SceneNode, serial: &str) -> Result<VersionSerial, ToolError> {
    node.history
        .versions()
        .iter()
        .map(|version| version.serial)
        .find(|candidate| candidate.to_string() == serial)
        .ok_or_else(|| {
            ToolError::new(format!(
                "{serial:?} is not a version of {}; get_reconstruction_history lists its \
                 versions, spelled as \"v12\".",
                node.label
            ))
        })
}
