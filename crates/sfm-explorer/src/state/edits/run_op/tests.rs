// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An op run through [`AppState::start_op`]: the reconstruction core gives as
//! one version, one that shares the reconstruction for a run that changes
//! nothing, none for a cancelled run, pending edits merged with the selection
//! following the op's map, and the refusals. Prune Covered Observations is the
//! op here; the ops that read photographs have a module each.

use std::sync::Arc;

use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, PruneCoveredOptions,
};
use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{registry, OpMeta, OutputValue, Port, PruneCoveredObservations};
use sfmtool_params::Schema;

mod build_patch_cover;
mod context;
mod expand_all_track_views;
mod fill_surface_gaps;
mod patch_surfaces;
mod refine_all_normals;

pub(crate) use expand_all_track_views::expand_state;
pub(crate) use fill_surface_gaps::gap_state;
#[cfg(feature = "mcp")]
pub(crate) use fill_surface_gaps::{filled_state, mixed_report};
#[cfg(feature = "mcp")]
pub(crate) use refine_all_normals::unturnable_state;

use super::*;
use crate::action_log::Entry;
use crate::scene::PointRef;
use crate::scene_graph::tests::{prunable_node, resectable_node};

const PRUNE: &dyn DynOp = &PruneCoveredObservations;

/// A state holding one node the prune runs on.
fn prunable_state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    (state, id)
}

fn prune(params: Value) -> ConfiguredOp {
    ConfiguredOp::new(PRUNE, params).expect("the op takes the settings")
}

/// What core's prune gives for the value `state` shows.
fn by_core(state: &AppState, options: PruneCoveredOptions) -> (EditedReconstruction, PointMap) {
    let edited = state.scene[0].edited();
    let (next, map, report) = prune_covered_observations(edited, &options, &Progress::none())
        .expect("the fixture carries frames, pixels and poses");
    assert!(report.changed, "the fixture has nothing to retire");
    (next, map)
}

fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().next_back().expect("an entry")
}

fn versions(state: &AppState) -> usize {
    state.scene[0].history.versions().len()
}

/// The version holds what core gives at the same settings, which are not the
/// defaults, and the history and the log say what ran in the op's words.
#[test]
fn a_run_pushes_the_reconstruction_core_gives_as_one_version() {
    let (mut state, id) = prunable_state();
    let options = PruneCoveredOptions {
        ratio: 4.0,
        ..Default::default()
    };
    let (expected, _) = by_core(&state, options);
    let (at_defaults, _) = by_core(&state, PruneCoveredOptions::default());
    assert!(expected != at_defaults, "the setting makes no difference");
    let before = Arc::clone(&state.scene[0].edited().base);

    state
        .start_op(id, &prune(json!({ "ratio": 4.0 })))
        .expect("the fixture carries frames, pixels and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    let node = &state.scene[0];
    assert!(*node.edited() == expected);
    assert!(!Arc::ptr_eq(&before, &node.edited().base));
    let label = "Pruned covered observations in run_a";
    assert_eq!(node.history.current_version().label, label);
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let outcome = entry.text.strip_prefix(&format!("{label}: "));
    let outcome = outcome.unwrap_or_else(|| panic!("{}", entry.text));
    assert!(outcome.contains("observations retired"), "{outcome}");
}

/// Its version is labelled with the sentence and has the reconstruction of the
/// one before it, so a clean node stays clean and the selection is where it
/// was; one Undo takes back the run and no more.
#[test]
fn a_run_that_changes_nothing_pushes_a_version_of_the_same_reconstruction() {
    let (mut state, id) = prunable_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    let selected = Some(PointRef::new(id, 2));
    state.selected_point = selected;
    // A footprint of a fiftieth of the projected radius reaches nothing.
    state
        .start_op(id, &prune(json!({ "footprint_fraction": 0.02 })))
        .expect("the fixture carries frames, pixels and poses");
    state.finish_background_tasks();

    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let said = "Pruned covered observations in run_a: no effect, no observation is covered by a \
                finer one";
    let history = &state.scene[0].history;
    let [from, to] = [0, 1].map(|at| history.versions()[at].serial);
    assert_eq!(entry.text, format!("{said} ({from} \u{2192} {to})"));
    let labels: Vec<_> = history.versions().iter().map(|v| v.label.clone()).collect();
    assert_eq!(labels.len(), 2);
    assert_eq!(labels[1], said);
    let version = history.current_version();
    assert_eq!(version.document_serial, history.versions()[0].serial);
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
    assert!(!history.is_dirty());
    assert_eq!(state.selected_point, selected);

    state.undo(id).expect("the run to take back");
    let undone = state.undo(id);
    assert!(undone.is_err(), "one run made two versions");
}

#[test]
fn a_cancelled_run_is_reported_as_cancelled_and_pushes_no_version() {
    let (mut state, id) = prunable_state();
    let before = state.scene[0].edited().clone();
    state
        .start_op(id, &ConfiguredOp::at_defaults(PRUNE))
        .expect("the fixture carries frames, pixels and poses");
    state.cancel_background_tasks();
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    assert!(*state.scene[0].edited() == before);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    let cancelled = "Prune covered observations of run_a cancelled";
    assert!(entry.text.contains(cancelled), "{}", entry.text);
}

/// The run merges the pending edits, and the selection moves by the op's map
/// from an index of the value the run was given.
#[test]
fn the_selection_follows_the_map_through_pending_edits() {
    let (mut state, id) = prunable_state();
    state.delete_point(PointRef::new(id, 1)).expect("a point");
    let (expected, map) = by_core(&state, PruneCoveredOptions::default());
    let count = state.scene[0].edited().base.point_count() as u32;
    let (selected, after) = (2..count)
        .rev()
        .find_map(|p| Some((p as usize, map.forward(p)? as usize)))
        .expect("a point is kept");
    assert_ne!(selected, after, "the run moved no index");
    state.selected_point = Some(PointRef::new(id, selected));

    state
        .start_op(id, &ConfiguredOp::at_defaults(PRUNE))
        .expect("the fixture carries frames, pixels and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 3);
    assert!(*state.scene[0].edited() == expected);
    assert!(state.scene[0].edited().deleted_points.is_empty());
    assert_eq!(state.selected_point, Some(PointRef::new(id, after)));
}

/// The refusal to begin is the op's own, a sentence, the same one that greys
/// the menu entry, and one failed row; a busy node is refused before it.
#[test]
fn a_refused_run_says_why_in_the_op_s_words() {
    let mut state = AppState::new();
    state.append_node(resectable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let op = ConfiguredOp::at_defaults(PRUNE);
    let checked = PRUNE.check(&[input_of(&state.scene[0])], &op.params);
    let reason = checked.expect_err("no patch frame").to_string();
    let why = op_refusal(&state.scene[0], None, &op).expect("refused");
    assert_eq!(why.to_lowercase(), format!("{}.", reason.to_lowercase()));
    assert!(why.starts_with(char::is_uppercase), "{why}");

    let rows = state.action_log.entries().len();
    let refused = state.start_op(id, &op).expect_err("no patch frame");
    assert_eq!(
        refused,
        format!("Prune covered observations of run_a refused: {why}")
    );
    assert_eq!(state.action_log.entries().len(), rows + 1);
    assert!(newest(&state).failed);
    assert_eq!(newest(&state).text, refused);
    assert_eq!(versions(&state), 1);

    let busy = op_refusal(&state.scene[0], Some("run_a is busy"), &op);
    assert_eq!(busy.as_deref(), Some("run_a is busy"));
}

/// The prune, declared as it is, whose run gives a new object in place of its
/// next version.
struct GivesNewObject;

impl DynOp for GivesNewObject {
    fn id(&self) -> &'static str {
        PRUNE.id()
    }
    fn meta(&self) -> OpMeta {
        PRUNE.meta()
    }
    fn params_schema(&self) -> Schema {
        PRUNE.params_schema()
    }
    fn values_schema(&self) -> Schema {
        PRUNE.values_schema()
    }
    fn inputs(&self) -> &'static [Port] {
        PRUNE.inputs()
    }
    fn outputs(&self) -> &'static [Port] {
        PRUNE.outputs()
    }
    fn check_params(&self, params: &Value) -> Result<(), OpError> {
        PRUNE.check_params(params)
    }
    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError> {
        PRUNE.check(inputs, params)
    }
    fn run(
        &self,
        inputs: &[ObjectValue],
        params: &Value,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<DynRun, OpError> {
        let run = PRUNE.run(inputs, params, ctx, progress)?;
        let outputs = vec![OutputValue::New(inputs.to_vec())];
        Ok(DynRun { outputs, ..run })
    }
}

/// A run that gives a new object, which this path has no place for, fails with
/// a sentence that names the op and the port, and pushes no version.
#[test]
fn a_run_that_gives_a_new_object_fails_and_pushes_no_version() {
    let (mut state, id) = prunable_state();
    state
        .start_op(id, &ConfiguredOp::at_defaults(&GivesNewObject))
        .expect("the fixture carries frames, pixels and poses");
    state.finish_background_tasks();
    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    let why =
        "Prune covered observations of run_a refused: The op prune_covered_observations gave \
               1 new object(s) on its output port `reconstruction`";
    assert!(entry.text.contains(why), "{}", entry.text);
}

/// An op this path does not take is refused by the ports it declares, before
/// its own check: one that takes a track.
#[test]
fn an_op_is_refused_by_what_it_declares() {
    let (mut state, id) = prunable_state();
    let op = registry::op("grown_plane_normal").expect("registered");
    let refused = operation_of(op).expect_err("not taken");
    assert!(refused.contains("one reconstruction"), "{refused}");
    let op = ConfiguredOp::at_defaults(op);
    let refusal = op_refusal(&state.scene[0], None, &op);
    assert_eq!(refusal.as_deref(), Some(refused));
    assert!(state.start_op(id, &op).is_err());
    assert!(state.running_tasks().next().is_none());
}
