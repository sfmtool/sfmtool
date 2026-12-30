// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The JSON the read tools emit, and the blocks the write tools echo back.
//!
//! Every shape an agent sees is built here, once. Several tools return the same
//! block — all seven selection tools return [`selection`], `get_scene` and
//! `open_reconstruction` both return a [`reconstruction`] entry — and a block
//! that two tools rendered separately would eventually disagree with itself
//! about a field name, which is the drift the wire vocabulary exists to
//! prevent (see `specs/gui/mcp-server.md`).
//!
//! Nothing here reads the wire: these functions take the viewer's own types and
//! produce [`serde_json::Value`]. Parsing the other direction is
//! [`super::tools`].

use nalgebra::{Point3, Vector3};
use serde_json::{json, Value};
use sfmtool_core::numeric::{median_in_place, quantile_in_place};
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::SfmrReconstruction;

use crate::scene::{self, ReconId, SceneNode};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

/// The whole `get_scene` reply.
pub(super) fn scene(state: &AppState, viewer: &Viewer3D) -> Value {
    json!({
        "scene": state
            .scene
            .iter()
            .map(|node| {
                reconstruction(node, state.solo, super::bench::index_files(state, node.id))
            })
            .collect::<Vec<_>>(),
        "selection": selection(state),
        "solo": state.solo.and_then(|id| label_of(state, id)),
        "view": view(state, viewer),
        "status_message": state.status_message(),
        // What the viewer is busy with: every running task, empty when
        // nothing is. Beside `status_message` for the reason the revision is:
        // an agent already polling this should not need a second call to learn
        // that an edit it is about to send would be refused. Deliberately the
        // short form -- the phase table is `get_background_tasks`'s
        // (§ "get_background_tasks").
        "background_tasks": super::read::background_summary(state),
        // The Action Log's clock, so an agent that already reads `get_scene`
        // knows whether anything has happened since its last `get_action_log`
        // without a second call. `status_message` stays beside it: the status
        // line is one row of the log, which is a different thing from the log.
        "action_log_revision": state.action_log.revision(),
        "window_title": state.window_title(),
        // The window itself, from the snapshot the frame refreshes — `null`
        // before there is a window to observe. Beside `window_title`, which it
        // subsumes, and it saves an agent a `get_window` before deciding
        // whether a screenshot is worth taking at all.
        "window": state
            .window
            .as_ref()
            .map(|info| super::window::block(info, None)),
    })
}

/// One scene entry: what a reconstruction is, how much of it there is, and how
/// it is being drawn.
///
/// `path` is `null` for a node that came from no file, which only a test
/// makes: demo data is opened from the `demo.sfmr` its load wrote.
///
/// `index_files` is handed in rather than read here, because the files live
/// on `AppState` and one caller holds the node mutably while it builds this
/// entry. It is [`super::bench::index_files`]'s object either way, so the
/// scene reply and `get_bench` say the same thing about the same files.
pub(super) fn reconstruction(node: &SceneNode, solo: Option<ReconId>, index_files: Value) -> Value {
    let recon = node.recon();
    json!({
        "label": node.label,
        "path": node.path.as_ref().map(|p| p.display().to_string()),
        // The hash the version's own point ids are minted from
        // (`scene::version_hash_prefix`), so an agent holding this field and an
        // agent holding an id read off a point are holding the same digits.
        "content_hash": scene::version_hash_prefix(node),
        "counts": {
            "points": node.point_count(),
            // Read the way `scene::visible_stats` reads it, so this number and
            // the one in the viewport's stats overlay are the same number — an
            // agent comparing a reply against a screenshot should not find two.
            "points_at_infinity": node.infinity_point_count(),
            "camera_images": node.image_count(),
            "camera_intrinsics": recon.image_set.cameras.len(),
            // Through the overlay, as `points` is: a deleted point takes its
            // whole track with it and a committed one brings its own, so the
            // base's count is what the file held before the session started
            // rather than what this version holds.
            "observations": node.edited().observation_count(),
        },
        "display": {
            "visible": node.visible,
            // The composition `visible && (no solo, or the solo is me)` —
            // `scene::is_visible`, the single definition the draw loop uses.
            // Reported alongside `visible` rather than instead of it: an agent
            // needs to tell a node it hid from one hidden by another node's
            // solo, and only the pair says which.
            "drawn": scene::is_visible(node, solo),
            "interactive": node.interactive,
            "show_points": node.show_points,
            "show_camera_images": node.show_camera_images,
            "point_style": node.point_style.wire_name(),
            "show_points_at_infinity": node.show_points_at_infinity,
            "tint": tint_name(node),
        },
        // The unit the file declares its lengths in, null for scene units.
        // The unit the *view* is in is the view block's, since the display
        // transform can draw this node at another scale.
        "world_space_unit": recon.metadata.world_space_unit,
        // How many measurements of each kind the version on screen stores,
        // which list_measurements lists.
        "measurement_counts": super::measurements::counts(node.edited()),
        // The same for the stored annotations, which list_annotations lists.
        "annotation_counts": super::annotations::counts(node.edited()),
        "transformed": node.has_transform(),
        // The display transform in force, always present and reading as the
        // identity for a node that carries none, so an agent that wants the
        // numbers never branches on `transformed` first. Named for
        // `Se3Transform`'s own three fields, the rotation in the `_wxyz` order
        // every other quaternion on this surface is in.
        "transform": transform(node.transform()),
        // How every observation is located: `"sift_files"` names a feature in
        // a `.sift` file beside the workspace, `"embedded_patches"` carries a
        // keypoint inline against a per-point patch frame. It is what
        // convert_to_embedded_patches changes, and what every tool that needs
        // one mode or the other is gated on.
        "feature_source": node.recon().point_set.observations.name(),
        // Narrower than `feature_source`: whether the node also carries the
        // reference bitmaps the surfel renderer textures its patches with. An
        // `embedded_patches` node converted in the viewer has frames and no
        // bitmaps, so this stays false.
        "has_patch_data": node.has_patch_data(),
        // Whether the node holds patch surfaces, every point measured or
        // unmeasured: the mode convert_to_patch_surfaces converts it into and
        // drop_patch_surfaces takes it out of, and the one in which
        // refine_all_normals with masked_plane_normal stores what it measures.
        "patch_surfaces": node.edited().has_patch_surface(),
        // What the colour model holds: how many images are calibrated, how
        // many cameras' responses are, the held-out leftover of the last
        // joint calibration, null where no image is, and how many points have
        // a view-direction term. What calibrate_colour_model,
        // calibrate_uncalibrated_images and drop_colour_model change.
        "colour_model": colour_model(node),
        // The workspace's SIFT index of this node's images and the cluster
        // patches of its images, in the shape `get_bench` reports them:
        // the files a bench search reads are a fact about the reconstruction,
        // so the scene entry is where an agent finds out whether they are there.
        "index_files": index_files,
    })
}

/// A similarity as `set_reconstruction_transform` takes it back.
fn transform(transform: &sfmtool_core::Se3Transform) -> Value {
    json!({
        "rotation_wxyz": transform.rotation.to_wxyz_array(),
        "translation": vector(&transform.translation),
        "scale": transform.scale,
    })
}

/// A scene entry's `colour_model` block: `calibrated_images`, how many images
/// the model holds as calibrated, `cameras_with_response`, how many cameras
/// it holds a calibrated response for, `held_out_leftover_stops_rgb`, the
/// last joint calibration's held-out leftover per channel in stops, `null`
/// where the model holds no calibration record, which is exactly where no
/// image is calibrated, and `points_with_view_direction_term`, how many live
/// points have a term.
fn colour_model(node: &SceneNode) -> Value {
    let model = node.recon().image_set.colour_model_in_step();
    let edited = node.edited();
    let has_term = |&index: &u32| {
        (edited.point(index)).is_some_and(|point| point.view_direction_term().is_some())
    };
    let points_with_term = if edited.has_view_direction_terms() {
        edited.live_indexes().filter(has_term).count()
    } else {
        0
    };
    let calibrated = (model.model().images().iter())
        .filter(|record| record.calibrated)
        .count();
    let cameras_with_response = (model.model().response().iter())
        .filter(|response| response.calibrated)
        .count();
    json!({
        "calibrated_images": calibrated,
        "cameras_with_response": cameras_with_response,
        "held_out_leftover_stops_rgb": model
            .calibration()
            .map(|record| record.held_out_leftover_stops_rgb),
        "points_with_view_direction_term": points_with_term,
    })
}

/// The palette name of a node's tint, or `None` when it is drawn in its own
/// colors.
///
/// The name rather than the RGB triple, because a name is what
/// `set_reconstruction_display` accepts back and what the `Tint` menu shows the
/// human — the two of them have to be able to say the same word.
fn tint_name(node: &SceneNode) -> Option<String> {
    match node.tint {
        scene::NodeTint::Original => None,
        scene::NodeTint::Tint(color) => Some(color.name.to_string()),
    }
}

/// The `selection` block, which all seven selection tools return and `get_scene`
/// embeds.
///
/// Each of the three finer selections is rendered whole rather than as a bare
/// index, because a selection can belong to a reconstruction other than the
/// one the agent named — `select_point` on a qualified point id moves the
/// selected reconstruction with it — so each says which one it is in.
pub(super) fn selection(state: &AppState) -> Value {
    json!({
        "reconstruction_label": state.selected_recon.and_then(|id| label_of(state, id)),
        "camera_image": state.selected_image.map(|image| json!({
            "reconstruction_label": label_of(state, image.recon),
            "index": image.index(),
            "name": state
                .node(image.recon)
                .and_then(|node| node.recon().image_set.images.get(image.index()))
                .map(|im| im.name.clone()),
        })),
        "camera_intrinsics": state.selected_camera.map(|camera| json!({
            "reconstruction_label": label_of(state, camera.recon),
            "camera_intrinsics_index": camera.index(),
        })),
        "point": state.selected_point.map(|point| json!({
            "reconstruction_label": label_of(state, point.recon),
            "index": point.index(),
            "id": state
                .node(point.recon)
                .map(|node| scene::point_id(node, point.index())),
        })),
        "measurement": state.selected_measurement().map(|measurement| json!({
            "reconstruction_label": label_of(state, measurement.recon),
            "measurement_kind": measurement.kind.name(),
            "measurement_index": measurement.index(),
        })),
        // `a` or `b`, the endpoint of the selected measurement a click on its
        // block selected, or null.
        "measurement_endpoint": state.selected_endpoint.map(|side| side.wire_name()),
        "annotation": state.selected_annotation().map(|annotation| json!({
            "reconstruction_label": label_of(state, annotation.recon),
            "annotation_kind": annotation.kind.name(),
            "annotation_index": annotation.index(),
        })),
        // The index of the focused edge item's selected vertex, or null.
        "edge_vertex": state
            .focused_item()
            .and_then(|focused| state.selected_edge_vertex(focused.node)),
    })
}

/// The reply every selection tool returns: the resulting `selection` block.
///
/// All seven return it after the fact, so the agent sees what the coupling
/// rules in `AppState` did to its request.
pub(super) fn selection_reply(state: &AppState) -> super::JsonReply {
    Ok(json!({ "selection": selection(state) }))
}

/// The `view` block: the viewport camera's stored state, with everything
/// computable from it under `derived`.
///
/// The split is the point. The six stored fields are what `set_view`'s exact
/// form writes back, so a view read here round-trips; `derived` saves the agent
/// the arithmetic and is ignored on the way in. See "The view block" in
/// `specs/gui/mcp-server.md` for why the camera is stored this way.
pub(super) fn view(state: &AppState, viewer: &Viewer3D) -> Value {
    let camera = &viewer.camera;
    let orientation = camera.camera.orientation;
    let position = camera.camera.position;
    let forward = camera.camera.forward();
    let up = camera.camera.up();
    let target = camera.camera.target();
    let [width, height] = viewer.panel_size;
    // Before the 3D panel has been laid out once there is no aspect ratio, so
    // the two fixed-axis fields are absent rather than zero.
    let (fov_horizontal, fov_vertical) = match viewer.panel_aspect() {
        Some(aspect) => {
            let vertical = camera.vertical_fov(aspect);
            let horizontal = ((vertical / 2.0).tan() * aspect).atan() * 2.0;
            (Some(horizontal.to_degrees()), Some(vertical.to_degrees()))
        }
        None => (None, None),
    };

    json!({
        "position": point(&position),
        "quaternion_wxyz": [orientation.w, orientation.i, orientation.j, orientation.k],
        "target_distance": camera.camera.target_distance,
        "world_up": vector(&camera.world_up),
        "fov_short_axis_deg": camera.fov.to_degrees(),
        "near": camera.near,
        // What the lengths above are in, and what `set_view`'s `move`
        // converts a stated unit to: null for scene units.
        "world_space_unit": view_world_space_unit(state).ok(),
        "derived": {
            "target": point(&target),
            "forward": vector(&forward),
            "up": vector(&up),
            "viewport_px": [width, height],
            "fov_horizontal_deg": fov_horizontal,
            "fov_vertical_deg": fov_vertical,
        },
        "looking_through": viewer.camera_view.as_ref().map(|camera_view| json!({
            "reconstruction_label": label_of(state, camera_view.image.recon),
            "camera_image_index": camera_view.image.index(),
            "name": state
                .node(camera_view.image.recon)
                .and_then(|node| node.recon().image_set.images.get(camera_view.image.index()))
                .map(|im| im.name.clone()),
        })),
    })
}

/// Why the view is in scene units: what is wrong, and the label of the selected
/// reconstruction it is wrong about, if there is one.
pub(super) struct NoViewUnit {
    /// Words that follow "the view is in scene units:".
    pub(super) reason: String,
    /// The selected reconstruction, for a refusal to name what to fix.
    pub(super) label: Option<String>,
}

/// The physical unit the viewport's world is in: the **selected**
/// reconstruction's, as that reconstruction is drawn.
///
/// The viewport's world is shared, and each reconstruction is drawn in it
/// through its display transform, a similarity whose scale `s` stretches every
/// length. So for a selected reconstruction that declares unit `U`, one length
/// of the world is `metres(U) / s` metres. That is the view's unit when it is
/// one of the format's five units, which at `s = 1` it always is, and a scale
/// that maps one unit onto another (`mm` drawn at 0.001 is `m`) names the unit
/// it lands on. A scale that lands between the units, no selection, and a
/// selection that declares no unit are scene units, `null` on the wire.
///
/// A rescaled selection is reported as `null` rather than as a factor, because
/// the field is a unit name on every other reply of this surface and an agent
/// reading it should not have to tell a name from a number; the refusal a
/// physical `move.unit` gets then says what the scale is.
pub(super) fn view_world_space_unit(state: &AppState) -> Result<&'static str, NoViewUnit> {
    let Some(node) = state.selected_recon.and_then(|id| state.node(id)) else {
        return Err(NoViewUnit {
            reason: "no reconstruction is selected".to_string(),
            label: None,
        });
    };
    let label = node.label.as_str();
    let no_unit = |reason: String| NoViewUnit {
        reason,
        label: Some(label.to_string()),
    };
    let Some(unit) = node.recon().metadata.world_space_unit.as_deref() else {
        return Err(no_unit(format!(
            "the selected reconstruction, {label}, declares no world_space_unit"
        )));
    };
    let Some(metres) = sfmtool_core::world_space_unit_in_metres(unit) else {
        return Err(no_unit(format!(
            "the selected reconstruction, {label}, declares world_space_unit {unit:?}, which \
             is not one of {}",
            super::tools::world_space_unit_names()
        )));
    };
    let scale = node.transform().scale;
    let length = metres / scale;
    // The same length, allowing for the rounding a scale such as 0.001 picks up.
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs());
    sfmtool_core::WORLD_SPACE_UNITS
        .iter()
        .find(|&&(_, metres)| length.is_finite() && same(metres, length))
        .map(|&(name, _)| name)
        .ok_or_else(|| {
            no_unit(format!(
                "the selected reconstruction, {label}, is in {unit} but drawn at a display \
                 scale of {scale}, which makes one length of the view {length} m, none of {}",
                super::tools::world_space_unit_names()
            ))
        })
}

/// One row of `list_camera_images`.
pub(super) fn camera_image_row(
    recon: &SfmrReconstruction,
    index: usize,
    observations: usize,
) -> Value {
    let image = &recon.image_set.images[index];
    json!({
        "index": index,
        "name": image.name,
        "camera_intrinsics_index": image.camera_index as usize,
        "center": point(&image.camera_center()),
        "observations": observations,
    })
}

/// A camera intrinsics record as a name to value map, plus the camera model
/// and sensor size.
///
/// The parameters are a map rather than the model's positional vector, and in
/// [`sfmtool_core::CameraIntrinsics::parameters`] declaration order: a
/// positional vector cannot be read without also shipping the model's
/// parameter order, and an agent will get that wrong. The order matches what
/// `sfm inspect` prints and what the Camera Intrinsics panel shows, so the
/// three can be diffed against each other.
pub(super) fn camera_intrinsics(camera: &sfmtool_core::CameraIntrinsics) -> Value {
    let params: serde_json::Map<String, Value> = camera
        .parameters()
        .into_iter()
        .map(|(name, value)| (name.into_owned(), json!(value)))
        .collect();
    json!({
        "camera_model": camera.model.model_name(),
        "width": camera.width,
        "height": camera.height,
        "params": params,
    })
}

/// The `proposed` block: an open camera model proposal as `get_camera_intrinsics`
/// and `propose_camera_model` report it.
///
/// What the proposal was fitted from (`request`, with `null` where the default
/// holds), its `generation`, and either the proposed `camera` and the `fit`
/// report or the fit's `refusal`. `fit_report` is the one line the panel
/// shows under its controls.
pub(super) fn camera_model_proposal(
    proposal: &crate::camera_model_proposal::CameraModelProposal,
) -> Value {
    let inputs = &proposal.inputs;
    let (camera, fit, refusal) = match &proposal.fit {
        Ok(refit) => {
            let constraint = &refit.monotone_constraint;
            let fit = json!({
                "camera_model_before": proposal.source.model_name(),
                "camera_model_after": refit.camera.model_name(),
                "theta_fit_deg": refit.theta_fit_deg,
                "theta_fit_source": refit.theta_fit_source.as_str(),
                "spline_domain_deg": refit.spline_domain_deg,
                "rms_px": refit.rms_px,
                "radial_rms_px": refit.radial_rms_px,
                "max_px": refit.max_px,
                "dropped": refit.dropped.iter().map(ToString::to_string).collect::<Vec<_>>(),
                "monotone_constraint": {
                    "active": constraint.active,
                    "active_angles": constraint.active_angles,
                    "range_deg": constraint.range_deg,
                },
                "radial_corrections": radial_corrections(proposal.radial_corrections.as_ref()),
            });
            (camera_intrinsics(&refit.camera), fit, Value::Null)
        }
        Err(why) => (Value::Null, Value::Null, json!(why)),
    };
    json!({
        "camera_intrinsics_index": proposal.camera,
        "camera_model": inputs.camera_model,
        "refit_spline": proposal.is_spline_refit(inputs.camera_model),
        "request": {
            "camera_model": inputs.camera_model,
            "coeff_count": inputs.coeff_count,
            "theta_fit_deg": inputs.theta_fit_deg,
            "spline_domain_deg": inputs.spline_domain_deg,
            "drop_per_image_adjustments": inputs
                .drop_image_adjustments
                .iter()
                .map(|p| p.name())
                .collect::<Vec<_>>(),
        },
        // The strip's Drop per image row: one entry per parameter the camera
        // varies.
        "per_image_adjustment_drops": proposal
            .drop_choices(inputs)
            .iter()
            .map(|choice| json!({
                "parameter": choice.parameter.name(),
                "drop": inputs.drop_image_adjustments.contains(&choice.parameter),
                "required": !choice.carried,
                "refitted": choice.refitted,
            }))
            .collect::<Vec<_>>(),
        "generation": proposal.generation,
        "camera": camera,
        "fit": fit,
        "fit_report": proposal.fit_line(),
        "refusal": refusal,
        "observation_comparison": observation_comparison(proposal),
        "preview_retriangulation": proposal.preview_retriangulation,
        "animate": proposal.animate,
        "s": proposal.motion.s,
        "triangulation": triangulation(proposal),
    })
}

/// A fit's `radial_corrections`: the images' radial corrections refitted to a
/// moved spline domain end, with how far their curves moved (`rms_px`,
/// `max_px`, the image `max_image` it belongs to, how many images the
/// monotonicity constraint changed, and each image's new coefficients and
/// distances); `null` where the switch refits none.
pub(super) fn radial_corrections(
    refitted: Option<&sfmtool_core::reconstruction::switch_camera_model::RefittedRadialCorrections>,
) -> Value {
    let Some(refitted) = refitted else {
        return Value::Null;
    };
    json!({
        "rms_px": refitted.rms_px,
        "max_px": refitted.max_px,
        "max_image": refitted.max_image,
        "monotone_constrained_images": refitted.monotone_constrained_images,
        "images": refitted
            .images
            .iter()
            .map(|(image, r)| json!({
                "image": image,
                "radial_bspline": r.radial_bspline,
                "rms_px": r.rms_px,
                "max_px": r.max_px,
                "monotone_constraint_active": r.monotone_constraint.active,
            }))
            .collect::<Vec<_>>(),
    })
}

/// The `proposed` block's `observation_comparison`: the errors of the
/// camera's observations under each model over one fixed set, and over those
/// past the current camera's trusted bound, as the job's switch measured them;
/// `{ "refusal": … }` where the switch refused, and `null` until it has
/// returned or for a refused fit.
fn observation_comparison(proposal: &crate::camera_model_proposal::CameraModelProposal) -> Value {
    use super::edit::finite;
    let summary = |s: &sfmtool_core::reconstruction::switch_camera_model::ErrorSummary| {
        json!({
            "median_px": finite(s.median_px),
            "p90_px": finite(s.p90_px),
            "max_px": finite(s.max_px),
        })
    };
    match proposal.current_comparison() {
        None => Value::Null,
        Some(Err(why)) => json!({ "refusal": why }),
        Some(Ok(entry)) => {
            let o = &entry.observations;
            json!({
                "observations": o.observations,
                "unmeasured": o.unmeasured,
                "max_theta_deg": finite(o.max_theta_deg),
                "before": summary(&o.before),
                "after": summary(&o.after),
                "changed_over_1px": o.changed_over_1px,
                "trusted_deg": o.trusted_deg,
                "past_trusted": o.past_trusted,
                "past_trusted_before": summary(&o.past_trusted_before),
                "past_trusted_after": summary(&o.past_trusted_after),
            })
        }
    }
}

/// The `proposed` block's `triangulation`: where the preview's
/// retriangulation stands for the proposal's current `generation`, with the
/// banner's counts and every point that loses its position once it is
/// `ready`.
fn triangulation(proposal: &crate::camera_model_proposal::CameraModelProposal) -> Value {
    use crate::camera_model_proposal::TriangulationState;
    let state = proposal.triangulation_state();
    let mut block = json!({
        "state": state.name(),
        "generation": proposal.generation,
    });
    let fields = block.as_object_mut().expect("an object");
    match state {
        TriangulationState::Off | TriangulationState::Pending => {}
        TriangulationState::Refused(why) => {
            fields.insert("refusal".into(), json!(why));
        }
        TriangulationState::Ready(answer) => {
            let c = &answer.counts;
            let lost: Vec<Value> = c
                .lost_points
                .iter()
                .map(|p| {
                    json!({
                        "index": p.index,
                        "verdict": p.verdict.code(),
                        "reason": p.verdict.label(),
                    })
                })
                .collect();
            let by_verdict: Vec<Value> = c
                .lost_by_verdict
                .iter()
                .map(|(verdict, n)| {
                    json!({
                        "verdict": verdict.code(),
                        "reason": crate::camera_model_proposal::preview::lost_reason(*verdict),
                        "count": n,
                    })
                })
                .collect();
            for (key, value) in [
                ("tracks", json!(c.tracks)),
                ("move", json!(c.moves)),
                ("lose_position", json!(c.lost())),
                ("lose_position_by_verdict", json!(by_verdict)),
                ("kept", json!(c.kept)),
                ("held", json!(c.held)),
                ("median_shift", json!(c.median_shift)),
                ("p90_shift", json!(c.p90_shift)),
                ("lost_points", json!(lost)),
            ] {
                fields.insert(key.into(), value);
            }
        }
    }
    block
}

/// How many track observations each image carries, by image index.
///
/// One pass over `tracks` rather than a filter per image: `list_camera_images`
/// reports the count for every image it returns, and a per-image scan would
/// make listing a reconstruction quadratic in its observation count.
pub(super) fn observations_per_image(recon: &SfmrReconstruction) -> Vec<usize> {
    let mut counts = vec![0usize; recon.image_set.images.len()];
    for observation in &recon.point_set.tracks {
        if let Some(slot) = counts.get_mut(observation.image_index as usize) {
            *slot += 1;
        }
    }
    counts
}

/// Mean, median and 95th percentile of the finite values in a set of
/// per-observation reprojection errors, or `null` when none is finite.
///
/// The median and percentile are `sfmtool_core::numeric`'s: an even count
/// averages the two middle errors and the percentile interpolates linearly,
/// as `numpy.median` and `numpy.percentile` do.
pub(super) fn error_stats(errors: &[f32]) -> Value {
    // A behind-the-camera observation reprojects to NaN
    // (`crate::metrics`), which would poison the mean. Those rows drop out of
    // the statistics and stay in the track, where the agent can see them for
    // what they are.
    let mut finite: Vec<f64> = errors
        .iter()
        .filter(|e| e.is_finite())
        .map(|&e| f64::from(e))
        .collect();
    if finite.is_empty() {
        return Value::Null;
    }
    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
    let median = median_in_place(&mut finite);
    let p95 = quantile_in_place(&mut finite, 0.95);
    json!({ "mean": mean, "median": median, "p95": p95 })
}

/// A reconstruction's label, or `None` if the id has left the scene.
pub(super) fn label_of(state: &AppState, id: ReconId) -> Option<String> {
    state.node(id).map(|node| node.label.clone())
}

/// A 3D position as a three-element array.
pub(super) fn point(p: &Point3<f64>) -> Value {
    json!([p.x, p.y, p.z])
}

/// A 3D direction as a three-element array.
pub(super) fn vector(v: &Vector3<f64>) -> Value {
    json!([v.x, v.y, v.z])
}

/// A patch frame, as `get_point` and `get_bench_track` both report it,
/// or null where there is none.
///
/// The axes are unit and `half_extent` is the world half-size along each, so a
/// committed point and the bench track it came from read the same numbers.
/// `normal` is stated rather than left to `u_axis × v_axis`, because it is the
/// outward normal `tilt_bench_patch` takes, and a caller can hand it straight
/// back. For a point at infinity `center` is a bearing and the patch is tangent
/// to the direction sphere; the `at_infinity` beside the block says which.
pub(super) fn patch_frame(patch: Option<&OrientedPatch>) -> Value {
    let Some(patch) = patch else {
        return Value::Null;
    };
    json!({
        "center": point(&patch.center),
        "u_axis": vector(&patch.u_axis),
        "v_axis": vector(&patch.v_axis),
        "normal": vector(&patch.normal()),
        "half_extent": patch.half_extent,
    })
}
