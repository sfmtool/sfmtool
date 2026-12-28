// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The reads that answer a question about one entity or about the session, and
//! change nothing.
//!
//! (`get_scene` is [`super::render::scene`] directly — it has no arguments to
//! resolve and nothing to look up — and the layout read is
//! [`super::layout::get_window_layout`], which needs a window host.)
//!
//! Each takes `&mut AppState` rather than `&AppState`, which for a read looks
//! wrong and is not: resolving a `.sfmr` observation to a pixel means reading
//! the `.sift` file it points into, and the viewer memoizes that in
//! `AppState::sift_cache`. Reading through the cache is what makes the number
//! reported here the same number Track View shows, rather than a
//! second implementation of it.

use std::time::Duration;

use serde_json::{json, Value};
use sfmtool_core::progress::{Level, Progress};
use sfmtool_core::reconstruction::{
    view_direction_term_range_stops, view_direction_term_size_stops, view_direction_term_values,
    ImageSet, PointView,
};

use super::find_points::shortest;
use super::{
    render, resolve_camera_image, resolve_camera_intrinsics, resolve_point, CameraImageSel,
    JsonReply, ToolError,
};
use crate::action_log::{ActionLog, Actor, Breakdown};
use crate::background::{BackgroundTask, FinishedTask, Queue, TaskState, WaitingTask};
use crate::progress::{Count, Detail};
use crate::scene::{point_id, ImageRef};
use crate::state::{ensure_sift_cached, AppState};

/// How many camera images one `list_camera_images` call will return, whatever
/// it asked for.
///
/// The surface is not a data channel: a caller that wants every row of a
/// thousand-image reconstruction should page, and one that wants the data
/// should read the `.sfmr`.
pub(super) const MAX_LIMIT: usize = 500;

/// The default page, when the call names no limit.
pub(super) const DEFAULT_LIMIT: usize = 50;

/// How many Action Log entries one `get_action_log` returns by default.
///
/// Larger than a camera-image page because the log is read as a transcript:
/// an agent that stepped away wants the run of what happened, not a window
/// onto it, and an entry is a line rather than a record.
pub(super) const ACTION_LOG_DEFAULT_LIMIT: usize = 200;

/// The most one `get_action_log` will return, whatever it asked for.
pub(super) const ACTION_LOG_MAX_LIMIT: usize = 1_000;

/// `get_action_log`: what happened from a revision onward, oldest first.
///
/// The log's own clock rather than a timestamp decides what "onward" means
/// (`ActionLog::since`), because two entries can share an instant and a
/// coalescing fold moves an entry's time — so a reader sent a revision back is
/// told about the fold as well as about the new lines.
pub(super) fn get_action_log(
    state: &mut AppState,
    since_revision: u64,
    limit: usize,
    actors: &[Actor],
    detail: bool,
) -> JsonReply {
    let log = &state.action_log;
    let limit = limit.min(ACTION_LOG_MAX_LIMIT);
    let mut matching = log
        .since(since_revision)
        .filter(|entry| actors.contains(&entry.actor));
    let entries: Vec<Value> = matching
        .by_ref()
        .take(limit)
        .map(|e| entry(log, e, detail))
        .collect();
    Ok(json!({
        "revision": log.revision(),
        "oldest_revision": log.oldest_revision(),
        // Asked of the iterator rather than counted: whether anything is left
        // is the whole question, and counting the rest would walk entries the
        // reply does not carry.
        "truncated": matching.next().is_some(),
        "entries": entries,
    }))
}

/// One Action Log row on the wire.
///
/// `tool` rides beside `kind` on a query row rather than inside it, so that
/// `kind` stays a closed vocabulary while the tool table grows.
///
/// `detail` is what the call asked for: the breakdown is several times the
/// size of the row it hangs off, and an agent reading the log to find out what
/// happened does not want it.
fn entry(log: &ActionLog, entry: &crate::action_log::Entry, detail: bool) -> Value {
    let mut row = json!({
        "revision": entry.revision,
        "at": log.format_rfc3339(entry.at),
        "actor": entry.actor.wire_name(),
        "kind": entry.kind.wire_name(),
        "failed": entry.failed,
        "text": entry.text,
    });
    let fields = row.as_object_mut().expect("a log row is an object");
    // Absent rather than null while an action has not been drawn yet, and
    // absent forever on a row whose run folded under it. A reader that wants
    // the number can ask again; one that does not is not handed a null to
    // special-case.
    if let Some(took) = entry.took {
        fields.insert("took_ms".into(), json!(milliseconds(took)));
    }
    if detail {
        // Beside `took_ms` and absent for the same reason it is: an entry with
        // no cost yet has no account to close. It is what makes the breakdown
        // reconcile with the headline, so the stage nobody has named reads as
        // a gap rather than as silence.
        if let Some(elsewhere) = ActionLog::elsewhere(entry) {
            fields.insert("elsewhere_ms".into(), json!(milliseconds(elsewhere)));
        }
        fields.insert("detail".into(), breakdown(&Breakdown::of(entry)));
    }
    if let crate::action_log::Kind::Query(tool) = entry.kind {
        fields.insert("tool".into(), json!(tool));
    }
    row
}

/// One breakdown as an array of rows, in the order the panel draws them.
///
/// The one spelling both readers of a breakdown use: an Action Log entry's,
/// and a background operation's while it is still reporting. Two spellings
/// would be two things that can drift, and a reader comparing a solve it
/// watched against the row it left would be comparing two claims.
fn breakdown(breakdown: &Breakdown<'_>) -> Value {
    let rows: Vec<Value> = ActionLog::detail_in_draw_order(breakdown)
        .map(detail_row)
        .collect();
    json!(rows)
}

/// One row of an entry's breakdown: a stage and what it cost, or something the
/// operation said.
///
/// `cpu_ms`, `note` and `runs` are carried only where they apply, which is the
/// same thing the panel does with the columns it draws them in: a stage that
/// ran once carries no count, and one that reported no thread-summed time
/// carries no CPU figure rather than a zero.
fn detail_row(detail: &Detail) -> Value {
    match detail {
        Detail::Phase {
            name,
            depth,
            took,
            cpu,
            note,
            note_last,
            runs,
        } => {
            let mut row = json!({
                "kind": "phase",
                "name": name,
                "depth": depth,
                "ms": milliseconds(*took),
            });
            let fields = row.as_object_mut().expect("a detail row is an object");
            if let Some(cpu) = cpu {
                fields.insert("cpu_ms".into(), json!(milliseconds(*cpu)));
            }
            // Both ends where a folded row's runs disagreed, through the
            // panel's own spelling of it: one end on its own is a claim about
            // the row that only one of its runs supports.
            if let Some(note) = ActionLog::note_text(note.as_deref(), note_last.as_deref()) {
                fields.insert("note".into(), json!(note));
            }
            if *runs > 1 {
                fields.insert("runs".into(), json!(runs));
            }
            row
        }
        Detail::Message { level, depth, text } => json!({
            "kind": "message",
            "level": match level {
                Level::Info => "info",
                Level::Warn => "warn",
            },
            "depth": depth,
            "text": text,
        }),
    }
}

/// A duration as the wire spells one: milliseconds, fractional.
fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// `get_background_tasks`: what each queue is running, what waits in it and
/// what each ran last, or, with an `operation_id`, what became of that one
/// task.
///
/// One shape for a task whether it is running or finished, discriminated by
/// `running`, with `waiting` marking one that has not started, because the question an agent brings here is a single one asked
/// at an unknown moment: "the solve I started -- is it still going, and what
/// has it cost?" A tool that answered only about a live operation would have
/// to be paired with a second one for the answer, and the agent would have to
/// know which to call before knowing whether it had finished.
pub(super) fn get_background_tasks(state: &AppState, operation_id: Option<u64>) -> JsonReply {
    let Some(id) = operation_id else {
        let mut queues = serde_json::Map::new();
        for queue in Queue::ALL {
            queues.insert(
                queue.name().into(),
                json!({
                    // Quiet tasks are the viewer's own work and are not
                    // reported: `running` is null while one runs.
                    "running": state
                        .running_in(queue)
                        .map_or(Value::Null, running_task),
                    "waiting": state
                        .waiting_in(queue)
                        .map(waiting_task)
                        .collect::<Vec<_>>(),
                    "last_finished": state
                        .last_finished_in(queue)
                        .map_or(Value::Null, finished_task),
                }),
            );
        }
        return Ok(Value::Object(queues));
    };
    match state.task(id) {
        Some(TaskState::Waiting(task)) => Ok(waiting_task(task)),
        Some(TaskState::Running(task)) => Ok(running_task(task)),
        Some(TaskState::Finished(task)) => Ok(finished_task(task)),
        // Ids are handed out in order and never reused, so one below the next
        // was a task whose record the ring has since let go of.
        None if id < state.next_operation_id => Err(ToolError::new(format!(
            "Background task {id} has finished, and its record is no longer kept; \
             get_action_log carries its row."
        ))),
        None => Err(ToolError::new(format!(
            "No background task has operation_id {id}."
        ))),
    }
}

/// One running task, in full: the summary `get_scene` carries, and then what
/// can be cancelled, the count, the status, the open phase and the phases so
/// far.
fn running_task(task: &BackgroundTask) -> Value {
    let live = task.collector.live();
    let mut reply = task_summary(task);
    let fields = reply.as_object_mut().expect("the block is an object");
    fields.insert("cancellable".into(), json!(task.operation.cancellable));
    // Absent rather than null, as every optional field on this surface is: a
    // kernel that reports no count has not reported a count of nothing.
    if let Some(count) = task.collector.count() {
        fields.insert("progress".into(), progress(count));
    }
    if let Some(status) = task.collector.status() {
        fields.insert("status".into(), json!(status));
    }
    // The innermost stage that has been entered and not left, which is what
    // the panel's phase table marks. A message row is not a phase, so a `live.open`
    // index landing on one leaves this out rather than reporting its text as a
    // stage.
    if let Some(Detail::Phase { name, .. }) = live.open.last().and_then(|&row| live.rows.get(row)) {
        fields.insert("phase".into(), json!(name));
    }
    fields.insert(
        "phases".into(),
        breakdown(&Breakdown::running(&ActionLog::capped_recent(live.rows))),
    );
    reply
}

/// One finished task, from the ring of finished tasks.
///
/// The record rather than nothing at all, for the reason the Background Tasks
/// panel's idle form shows it: the agent that took a handle comes back for the
/// answer after the operation is gone, and "what did it cost" is the question
/// it brings.
fn finished_task(task: &FinishedTask) -> Value {
    let (failed, text) = match &task.outcome {
        Ok(text) => (false, text),
        Err(message) => (true, message),
    };
    json!({
        "running": false,
        "finished": true,
        "operation": task.operation.name,
        "queue": task.operation.queue.name(),
        "reconstruction_label": task.label,
        "operation_id": task.id,
        // The same field as a running operation's, which is what makes one
        // shape out of two: seconds so far while it runs, seconds in total
        // once it is over.
        "elapsed_s": task.took.as_secs_f64(),
        // The Action Log's own two fields for how a row ended, in its words,
        // so the sentence here and the sentence there are one sentence.
        "failed": failed,
        "text": text,
        "phases": breakdown(&Breakdown::running(&ActionLog::capped_recent(task.detail.clone()))),
    })
}

/// The `background_tasks` list `get_scene` carries: every running task, the
/// slow queue's first, then every waiting task in the order each queue will
/// start them, empty when nothing runs.
///
/// **Deliberately not the whole of `get_background_tasks`.** `get_scene` is
/// the most-polled tool on this surface, and the reason this list is here at
/// all is that an agent polling it should learn the viewer is busy without a
/// second call. That question is answered by a handful of scalars per task
/// whose size does not depend on the operation. The phase table does depend on
/// it -- a three-round, sixty-iteration adjustment reports hundreds of rows --
/// so it belongs to the tool an agent asks when it wants it, and the open phase
/// and the status line go with it because they are narrative rather than
/// something a caller acts on.
///
/// Running and waiting tasks only, rather than the last ones too, for the
/// same reason: a list that went on describing a solve that ended half an
/// hour ago would be carried by every poll for the rest of the session, and a
/// non-empty list would stop meaning "the viewer is busy", which is the one
/// thing it is read for.
pub(super) fn background_summary(state: &AppState) -> Value {
    Value::Array(
        state
            .running_tasks()
            .map(task_summary)
            .chain(state.waiting_tasks().map(waiting_task))
            .collect(),
    )
}

/// One waiting task: its entry in `get_scene`'s list and in its queue's
/// `waiting` list, and the whole of `get_background_tasks`'s answer about it.
///
/// `running` is true, as on every task that has not finished, and `waiting`
/// says it has not started. No elapsed, no fraction and no phases: it has
/// done no work yet.
fn waiting_task(task: &WaitingTask) -> Value {
    json!({
        "running": true,
        "waiting": true,
        "operation": task.operation.name,
        "queue": task.operation.queue.name(),
        "reconstruction_label": task.label,
        "operation_id": task.id,
    })
}

/// One running task's summary, which is its entry in `get_scene`'s list and
/// the start of its `get_background_tasks` reply.
fn task_summary(task: &BackgroundTask) -> Value {
    let mut block = json!({
        // The discriminator `bundle_adjust`'s handle uses, so the two replies
        // an agent sees about one operation are read the same way.
        "running": true,
        "operation": task.operation.name,
        "queue": task.operation.queue.name(),
        "reconstruction_label": task.label,
        "operation_id": task.id,
        "elapsed_s": task.started.elapsed().as_secs_f64(),
    });
    // One number for "how far along", rather than the kernel's own count,
    // which needs three fields and a unit only that kernel defines. It is the
    // mapped sum of what the stages reported and is therefore measured: a
    // silent stage does not move it, and nothing here interpolates across one.
    let fields = block.as_object_mut().expect("the block is an object");
    if let Some(fraction) = task.collector.fraction() {
        fields.insert("fraction".into(), json!(fraction));
    }
    // Present only once a cancel has been asked for, until the task lands: a
    // poll that sees it knows the request was made and the stop is on its way,
    // which a second cancel would not hurry.
    if task.stopping() {
        fields.insert("cancelling".into(), json!(true));
    }
    block
}

/// A kernel's own count of what it is through: `{ done, total, unit }`, with
/// `total` absent where the operation does not know how many there are.
fn progress(count: Count) -> Value {
    let mut block = json!({ "done": count.done, "unit": count.unit });
    if let Some(total) = count.total {
        block
            .as_object_mut()
            .expect("the block is an object")
            .insert("total".into(), json!(total));
    }
    block
}

pub(super) fn list_camera_images(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    offset: usize,
    limit: usize,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    let total = recon.image_set.images.len();
    let limit = limit.min(MAX_LIMIT);
    let end = offset.saturating_add(limit).min(total);
    let observations = render::observations_per_image(recon);
    let rows: Vec<Value> = (offset.min(total)..end)
        .map(|index| render::camera_image_row(recon, index, observations[index]))
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "total": total,
        "offset": offset,
        "camera_images": rows,
    }))
}

pub(super) fn get_camera_image(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    selector: &CameraImageSel,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    let image_ref = resolve_camera_image(state, id, selector)?;
    let index = image_ref.index();
    let reproj_error = image_error_stats(state, image_ref);

    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    let image = &recon.image_set.images[index];
    // The shared camera names the model and the size; the image's own
    // intrinsics, the camera with the image's intrinsic adjustment applied,
    // give the focal, the principal point, the spline (its radial correction
    // added) and the rolling shutter it was taken with.
    let camera = &recon.image_set.cameras[image.camera_index as usize];
    let intrinsics = recon.image_set.image_intrinsics(index);
    let (fx, fy) = intrinsics.focal_lengths();
    let (cx, cy) = intrinsics.principal_point();
    let adjustment = image.intrinsic_adjustment;
    let quaternion = image.quaternion_wxyz;
    Ok(json!({
        "reconstruction_label": node.label,
        "index": index,
        "name": image.name,
        "camera_intrinsics_index": image.camera_index as usize,
        "camera_intrinsics": {
            "camera_model": camera.model.model_name(),
            "width": camera.width,
            "height": camera.height,
        },
        "intrinsic_adjustment": {
            "focal": adjustment.focal,
            "principal_point": adjustment.principal_point,
            "radial_bspline": adjustment.radial_bspline,
            "rolling_shutter": adjustment.rolling_shutter,
        },
        "image_intrinsics": {
            "focal_lengths": [fx, fy],
            "principal_point": [cx, cy],
            "params": render::camera_intrinsics(&intrinsics)["params"],
            "rolling_shutter": intrinsics.rolling_shutter.map(|rolling_shutter| json!({
                "scanlines": rolling_shutter.scanlines.as_str(),
                "rates": rolling_shutter.rates,
            })),
        },
        "quaternion_wxyz": [quaternion.w, quaternion.i, quaternion.j, quaternion.k],
        "translation_xyz": render::vector(&image.translation_xyz),
        "center": render::point(&image.camera_center()),
        "observations": render::observations_per_image(recon)[index],
        "reproj_error": reproj_error,
        // Whether the reconstruction's colour model holds this image as
        // calibrated (calibrate_colour_model, calibrate_uncalibrated_images).
        "colour_calibrated": recon
            .image_set
            .colour_model_in_step()
            .model()
            .images()
            .get(index)
            .is_some_and(|record| record.calibrated),
    }))
}

/// This image's reprojection-error summary, or `null` when the numbers are not
/// available.
///
/// The source is `compute_observation_reprojection_errors`, which is what the
/// Image Detail panel's error heatmap reads — so a figure the agent is told
/// matches the colour the human is looking at. It reads the observed pixels
/// from the reconstruction's inline keypoints when it carries them (every
/// `embedded_patches` one does), and otherwise from the image's `.sift` file,
/// which is why this can come back `null`: a `sift_files` one with no inline
/// copy whose workspace has moved cannot find it. A missing summary is not a
/// failed call — the pose and the observation count are still
/// the answer to the question that was asked.
fn image_error_stats(state: &AppState, image: ImageRef) -> Value {
    let Some(node) = state.node(image.recon) else {
        return Value::Null;
    };
    match node
        .recon()
        .compute_observation_reprojection_errors(image.index())
    {
        Ok(errors) => {
            let errors: Vec<f32> = errors.into_iter().map(|(_, error)| error).collect();
            render::error_stats(&errors)
        }
        Err(e) => {
            log::debug!(
                "MCP: no reprojection errors for {} image {}: {e}",
                node.label,
                image.index()
            );
            Value::Null
        }
    }
}

pub(super) fn get_camera_intrinsics(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    index: usize,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    resolve_camera_intrinsics(state, id, index)?;
    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    // The shared camera, as the Camera Intrinsics panel shows it; each image's
    // own intrinsics are `get_camera_image`'s `image_intrinsics`.
    let camera = &recon.image_set.cameras[index];
    let users: Vec<usize> = recon
        .image_set
        .images
        .iter()
        .enumerate()
        .filter(|(_, image)| image.camera_index as usize == index)
        .map(|(i, _)| i)
        .collect();
    let mut out = render::camera_intrinsics(camera);
    let object = out.as_object_mut().expect("camera_intrinsics is an object");
    object.insert("reconstruction_label".into(), json!(node.label));
    object.insert("camera_intrinsics_index".into(), json!(index));
    object.insert("camera_image_indices".into(), json!(users));
    // Which of the camera's parameters vary per image, by name, in the order
    // the `.sfmr` file lists them: empty when every image reads the camera as
    // it is.
    let varies = recon.image_set.camera_per_image_adjustments(index);
    object.insert("per_image_adjustments".into(), json!(varies.names()));
    // Whether the camera's sensor reads rows or columns, which its images'
    // rolling-shutter rates are read on: null where the file records none.
    object.insert(
        "rolling_shutter_scanlines".into(),
        json!(varies.rolling_shutter_scanlines.map(|s| s.as_str())),
    );
    // The statistics of those per-image values, the numbers the Camera
    // Intrinsics panel states beside the parameters they adjust.
    object.insert(
        "per_image_statistics".into(),
        per_image_statistics(recon, index),
    );
    // How far out this camera's photographs reach, beside the spline domain
    // an agent may set from it. The detected keypoint reads the images'
    // `.sift` positions, a few milliseconds per camera, so it is read on
    // every call rather than cached.
    let reach = |r: Option<&sfmtool_core::reconstruction::outermost_keypoint::KeypointReach>| {
        r.map(|r| {
            json!({
                "radius_px": r.radius_px,
                "theta_deg": r.theta_deg.is_finite().then_some(r.theta_deg),
                "camera_image_index": r.image,
                "xy": [r.xy[0], r.xy[1]],
            })
        })
    };
    if let Some(outermost) =
        sfmtool_core::reconstruction::outermost_keypoint::outermost_keypoints(recon, &[index], true)
            .first()
    {
        object.insert(
            "outermost_keypoint".into(),
            json!({
                "observed": reach(outermost.observed.as_ref()),
                "detected": reach(outermost.detected.as_ref()),
                "detected_camera_images": outermost.detected_images,
            }),
        );
    }
    // The camera model proposal open on this camera, beside the camera it
    // would replace.
    if let Some(proposal) = state
        .camera_model_proposal_on(id)
        .filter(|proposal| proposal.camera == index)
    {
        object.insert("proposed".into(), render::camera_model_proposal(proposal));
    }
    Ok(out)
}

/// `get_camera_intrinsics`'s `per_image_statistics`: per parameter camera
/// `index` varies per image, its statistics over the camera's images in the
/// unit the file stores it in, with the unit the Camera Intrinsics panel shows
/// it in and the factor between them, and each component's histogram as the
/// panel bins it; `null` for a camera that varies nothing per image, and
/// `null` for a parameter it does not vary.
fn per_image_statistics(recon: &sfmtool_core::SfmrReconstruction, index: usize) -> Value {
    use sfmtool_core::reconstruction::image_adjustment_statistics::{
        image_adjustment_statistics, ComponentStatistics,
    };
    let varies = recon.image_set.camera_per_image_adjustments(index);
    let Ok(statistics) = image_adjustment_statistics(&recon.image_set, index) else {
        return Value::Null;
    };
    if !varies.any() {
        return Value::Null;
    }
    let camera = &recon.image_set.cameras[index];
    let short_side = f64::from(camera.width.min(camera.height));
    // Component `k` of the parameter `value` reads, as the panel bins it:
    // in its display unit, with its edges put back into the stored one.
    let histogram = |s: &ComponentStatistics,
                     value: &dyn Fn(&sfmtool_core::IntrinsicAdjustment) -> f64,
                     display_scale: f64,
                     log_space: bool| {
        let values = statistics
            .images
            .iter()
            .map(|&i| (i, value(&recon.image_set.images[i].intrinsic_adjustment)));
        let shown = crate::histogram::Histogram::of_component(values, s, display_scale, log_space);
        json!({
            "edges": shown.edges.iter().map(|e| e / display_scale).collect::<Vec<_>>(),
            "counts": shown.counts(),
        })
    };
    let block = |components: Option<&[ComponentStatistics]>,
                 unit: &str,
                 display_unit: &str,
                 display_scale: f64,
                 value: &dyn Fn(&sfmtool_core::IntrinsicAdjustment, usize) -> f64,
                 log_space: bool| {
        components.map(|components| {
            json!({
                "unit": unit,
                "display_unit": display_unit,
                "display_scale": display_scale,
                "components": components
                    .iter()
                    .enumerate()
                    .map(|(k, s)| json!({
                        "mean": s.mean,
                        "standard_deviation": s.std,
                        "min": s.min,
                        "max": s.max,
                        "beyond_two_standard_deviations": s.beyond_two_std,
                        "histogram": histogram(s, &|a| value(a, k), display_scale, log_space),
                    }))
                    .collect::<Vec<_>>(),
            })
        })
    };
    json!({
        "camera_image_indices": statistics.images,
        "focal": block(
            statistics.focal.as_ref().map(std::slice::from_ref),
            "focal scale",
            "%",
            100.0,
            &|a, _| a.focal,
            true,
        ),
        "principal_point": block(
            statistics.principal_point.as_ref().map(|c| &c[..]),
            "short side",
            "px",
            short_side,
            &|a, k| a.principal_point[k],
            false,
        ),
        "radial_bspline": block(
            statistics.radial_bspline.as_ref().map(|c| &c[..]),
            "normalized radius",
            "normalized radius",
            1.0,
            &|a, k| a.radial_bspline[k],
            false,
        ),
        "rolling_shutter": block(
            statistics.rolling_shutter.as_ref().map(|c| &c[..]),
            "rad per short side",
            "mrad per short side",
            1000.0,
            &|a, k| a.rolling_shutter[k],
            false,
        ),
    })
}

pub(super) fn get_intrinsic_adjustments(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    index: usize,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    resolve_camera_intrinsics(state, id, index)?;
    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    let varies = recon.image_set.camera_per_image_adjustments(index);
    let counted =
        sfmtool_core::reconstruction::image_adjustment_statistics::image_adjustment_statistics(
            &recon.image_set,
            index,
        )
        .map(|s| s.images)
        .unwrap_or_default();
    let rows: Vec<Value> = recon
        .image_set
        .images
        .iter()
        .enumerate()
        .filter(|(_, image)| image.camera_index as usize == index)
        .map(|(i, image)| {
            let adjustment = image.intrinsic_adjustment;
            json!({
                "index": i,
                "name": image.name,
                "in_statistics": counted.binary_search(&i).is_ok(),
                "intrinsic_adjustment": {
                    "focal": adjustment.focal,
                    "principal_point": adjustment.principal_point,
                    "radial_bspline": adjustment.radial_bspline,
                    "rolling_shutter": adjustment.rolling_shutter,
                },
            })
        })
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "camera_intrinsics_index": index,
        "per_image_adjustments": varies.names(),
        "rolling_shutter_scanlines": varies.rolling_shutter_scanlines.map(|s| s.as_str()),
        "camera_images": rows,
    }))
}

pub(super) fn get_point(state: &mut AppState, query: &crate::goto_point::PointQuery) -> JsonReply {
    let point_ref = resolve_point(state, query)?;
    let point_index = point_ref.index();
    let recon_id = point_ref.recon;

    // The per-observation pixel lives in the `.sift` file for a `sift_files`
    // reconstruction, so the track is read through the same cache the Point
    // Track panel fills. Warmed before the immutable borrow below, one image at
    // a time, because `ensure_sift_cached` needs `&mut` on the cache while the
    // reconstruction it reads is borrowed out of the same `AppState`.
    warm_track_sift_cache(state, point_ref);
    // A call earlier in the same batch may have moved the selection, and the
    // panel only asks for the viewed track when it draws.
    if state.viewed_track_shown() {
        state.refresh_viewed_track();
    }

    let node = state
        .node(recon_id)
        .ok_or_else(|| ToolError::new(crate::state::NOT_LOADED))?;
    let recon = node.recon();
    // The point and its track come through the overlay, so an agent is told
    // what the panels show; the images and cameras are the base's.
    let view = node.edited().point(point_ref.point).ok_or_else(|| {
        ToolError::new("That point is not in this version of the reconstruction.")
    })?;
    let point = view.point();
    let feature_indexes = view.feature_indexes();

    let track: Vec<Value> = view
        .observations()
        .iter()
        .enumerate()
        .map(|(k, observation)| {
            let image_index = observation.image_index as usize;
            let image = &recon.image_set.images[image_index];
            let camera = recon.image_set.image_intrinsics(image_index);
            let xy = observation_xy(
                state,
                recon_id,
                image_index,
                feature_indexes.map(|f| f[k] as usize),
                view.keypoint_xy(k),
            );
            let (reproj_error, _) =
                crate::metrics::compute_observation_metrics(point, image, &camera, xy);
            let mut entry = json!({
                "camera_image_index": image_index,
                "name": image.name,
                "xy": [xy[0], xy[1]],
                // NaN where the point falls behind this camera, which JSON
                // cannot carry — reported as null, which is the honest shape
                // for "this observation has no reprojection error".
                "reproj_error": reproj_error.is_finite().then_some(reproj_error),
            });
            if let Some(readings) = view.observation_readings() {
                entry["stored_reading"] = stored_reading_json(&readings[k]);
            }
            entry
        })
        .collect();

    let mut reply = json!({
        "id": point_id(node, point_index),
        "reconstruction_label": node.label,
        "index": point_index,
        "position": render::point(&point.position),
        "color": point.color,
        "rms_error_px": point.rms_reprojection_error,
        "at_infinity": point.is_at_infinity(),
        "patch_frame": render::patch_frame(view.patch_frame().as_ref()),
        "normal_confidence": view.normal_confidence(),
        "view_direction_term": view_direction_term_json(&recon.image_set, &view),
        "track": track,
    });
    if let Some(evaluation) = viewed_evaluation(state, point_ref) {
        reply["evaluation"] = evaluation;
    }
    Ok(reply)
}

/// A point's view-direction term as `get_point` reports it, `null` where it
/// has none: its coefficients, their size, and its range over the point's
/// views of calibrated images, `null` with no such view. The last two are
/// `find_points`' two columns of the term, spelled as it spells them.
fn view_direction_term_json(image_set: &ImageSet, view: &PointView<'_>) -> Option<Value> {
    let coefficients = view.view_direction_term()?;
    let intrinsics = image_set.all_image_intrinsics();
    let range = view_direction_term_values(image_set, &intrinsics, view)
        .and_then(|values| view_direction_term_range_stops(&values));
    Some(json!({
        "coefficients_stops": coefficients.map(shortest),
        "size_stops": shortest(view_direction_term_size_stops(coefficients)),
        "range_stops": range.map(shortest),
    }))
}

/// One observation's stored readings as `get_point` reports them, under the
/// `.sfmr` column names without the `tracks/` prefix: what the reconstruction
/// records of the observation's own render. A value not measured or not read
/// (`NaN`) is null.
fn stored_reading_json(row: &sfmtool_core::reconstruction::ObservationReading) -> Value {
    let f = |v: f32| (!v.is_nan()).then_some(v);
    json!({
        "zncc_self_similarity_ellipse_axes": row.ellipse_axes.map(f),
        "zncc_self_similarity_ellipse_axes_is_at_least": row.ellipse_axes_is_at_least,
        "zncc_self_similarity_ellipse_major_angle": f(row.ellipse_major_angle),
        "zncc_self_similarity_cos_view_angle": f(row.cos_view_angle),
        "zncc_self_similarity_tilt_angle": f(row.tilt_angle),
        "zncc_self_similarity_zoom": row.zoom.map(f),
        "plain_bitmap_zncc": f(row.plain_bitmap_zncc),
        "blur_matched_bitmap_zncc": f(row.blur_matched_bitmap_zncc),
    })
}

/// The `evaluation` block of `get_point` for the viewed point: the viewed
/// track's rows in `get_bench_track`'s shape, where its evaluation stands, the
/// read-only bars, and each row's verdict by those bars (`verdict_by_bars`,
/// null where nothing has measured the row). `None` for any other point.
///
/// While the state is `evaluating` the measurements are the last ones landed,
/// or the stored readings a put carries when none has landed yet.
fn viewed_evaluation(state: &AppState, point: crate::scene::PointRef) -> Option<Value> {
    let viewed = state
        .viewed_track()
        .filter(|viewed| viewed.node == point.recon && viewed.point == point.point)?;
    let verdicts = state.viewed_verdicts()?;
    let mut rows = super::bench::observation_rows(state, viewed.node, &viewed.track);
    for (row, verdict) in rows.iter_mut().zip(verdicts) {
        row["verdict_by_bars"] = json!(verdict.map(|verdict| verdict.to_string()));
    }
    Some(json!({
        "item": viewed.label,
        "state": viewed.evaluation.name(),
        "reason": viewed.evaluation.reason(),
        "running": state.viewed_evaluation_running(),
        "thresholds": super::bench::thresholds(&state.viewed_thresholds),
        // Whether the point has a stored bitmap its rows are scored against;
        // the reference in use, the row that bitmap is rendered from (whose
        // score is 1 and not computed), or null; and the row the
        // reference-view rule picked, or null; as `get_bench_track`'s
        // `stage_data` has them.
        "has_bitmap": viewed.track.track().is_some_and(|p| p.bitmap.is_some()),
        "bitmap_for_judging": viewed.track.track().is_some_and(|p| p.bitmap_for_judging),
        "reference_observation": crate::bench::reference_in_use(&viewed.track),
        "reference_view_observation": crate::bench::reference_view_pick(&viewed.track),
        "observations": rows,
    }))
}

/// Read every `.sift` file this point's track touches into `AppState`'s cache.
///
/// A no-op for an `embedded_patches` reconstruction, whose keypoints are in the
/// file already, and for a track whose features are cached from a previous
/// call or from the panel having shown the same point.
fn warm_track_sift_cache(state: &mut AppState, point: crate::scene::PointRef) {
    let Some(node) = state.node(point.recon) else {
        return;
    };
    if node.recon().feature_indexes().is_none() {
        return;
    }
    let images: Vec<usize> = node.edited().track_image_indices(point.point);
    for image_index in images {
        let read_count = state
            .node(point.recon)
            .map(|node| node.recon().point_set.max_track_feature_index[image_index] as usize + 1)
            .unwrap_or(0);
        // Split the borrow: the cache is `&mut` while the reconstruction it
        // reads from is `&`, which is exactly why `ensure_sift_cached` is a free
        // function over the two rather than a method.
        let AppState {
            scene, sift_cache, ..
        } = state;
        let Some(node) = crate::scene::node_by_id(scene, point.recon) else {
            return;
        };
        // No progress: this warms the cache for one agent's query rather than
        // for a frame, and the tool's own entry is a `<1 ms` row that nothing
        // expands.
        ensure_sift_cached(
            sift_cache,
            node.recon(),
            ImageRef::new(point.recon, image_index),
            read_count,
            &Progress::none(),
        );
    }
}

/// Where `point`'s observation in `image` sits, in that image's own pixels, or
/// `None` when its track holds no sighting there.
///
/// The same reading [`get_point`] reports each row of a track at, so a pixel a
/// caller asks the Image Detail panel to look at is the pixel that tool named.
pub(super) fn point_observation_xy(
    state: &AppState,
    point: crate::scene::PointRef,
    image: ImageRef,
) -> Option<[f32; 2]> {
    let node = state.node(point.recon)?;
    let view = node.edited().point(point.point)?;
    let feature_indexes = view.feature_indexes();
    let k = view
        .observations()
        .iter()
        .position(|observation| observation.image_index as usize == image.index())?;
    Some(observation_xy(
        state,
        point.recon,
        image.index(),
        feature_indexes.map(|f| f[k] as usize),
        view.keypoint_xy(k),
    ))
}

/// The pixel one observation sits at, from whichever source this
/// reconstruction stores it in.
///
/// `(0, 0)` when the `.sift` file could not be read, so an unreadable feature
/// reads as one fixed place rather than as whatever the cache last held.
fn observation_xy(
    state: &AppState,
    recon: crate::scene::ReconId,
    image_index: usize,
    feature_index: Option<usize>,
    keypoint_xy: Option<[f32; 2]>,
) -> [f32; 2] {
    if let Some(feature) = feature_index {
        return state
            .sift_cache
            .get(&ImageRef::new(recon, image_index))
            .and_then(|sift| sift.positions_xy.get(feature))
            .copied()
            .unwrap_or([0.0, 0.0]);
    }
    keypoint_xy.unwrap_or([0.0, 0.0])
}
