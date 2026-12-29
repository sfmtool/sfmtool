// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine All Normals through [`AppState::start_op`]: one version per run of
//! each step, that of a run that turns nothing holding the reconstruction it
//! was given with the pending edits merged, Undo back out of it, the overlay
//! folded in with the selection following it, the phases of a run and that it
//! gives what core gives on photographs decoded beforehand, the failed entries of a cancel and of an unreadable
//! photograph, and the refusal in the menu's words. The Action Log's sentence
//! is the op's, and is tested with it
//! (`crates/sfmtool-ops/tests/run_contract.rs`).
//!
//! The step on each point is core's, and is tested there
//! (`crates/sfmtool-core/src/bench/tests/refine_normals.rs`). The fixture is
//! Refit All Points', whose photographs are a pattern in screen space rather
//! than views of one surface, so which outcome each point gets is not
//! asserted here.

use std::collections::BTreeSet;
use std::sync::Arc;

use sfmtool_core::bench::{refine_normals, RefineNormalsOptions, RefineNormalsStep};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;
use sfmtool_ops::{Op, RefineAllNormals};

use super::{newest, versions};
use crate::background::Finished;
use crate::normal_step::NormalStep;
use crate::progress::Collector;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::edits::refit_all_points::tests::refit_state;
use crate::state::AppState;
use crate::test_support::{phase_note, phase_rows};

/// Starts Refine All Normals of `id` by `step`.
fn start(state: &mut AppState, id: ReconId, step: NormalStep) -> Result<u64, String> {
    state.start_op(id, &step.refine_all().expect("the defaults are taken"))
}

#[test]
fn a_refinement_pushes_one_version_with_a_new_base_and_undo_restores_the_old_one() {
    let (mut state, id) = refit_state(None);
    let before = Arc::clone(&state.scene[0].edited().base);
    let count = state.scene[0].point_count();
    state.selected_point = Some(PointRef::new(id, 5));

    start(&mut state, id, NormalStep::grown_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(versions(&state), 2);
    assert!(
        !Arc::ptr_eq(&before, &node.edited().base),
        "a bulk edit reused its input's base"
    );
    assert!(node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty());
    assert_eq!(node.point_count(), count, "no point was deleted or created");
    assert_eq!(
        node.history.current_version().label,
        "Refined the normals of demo with the grown-plane normal"
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, 5)));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Refined the normals of demo with the grown-plane normal: "),
        "{}",
        entry.text
    );
    assert!(
        entry.text.contains(" finite points turned"),
        "{}",
        entry.text
    );
    // A third of the fixture's points have one observation, which the step
    // refuses, and the entry says so.
    assert!(
        entry.text.contains("with too few observations"),
        "{}",
        entry.text
    );

    state.undo(id).expect("one version to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the refinement"
    );
}

#[test]
fn a_pending_point_edit_is_folded_in_and_the_selection_follows_it() {
    let (mut state, id) = refit_state(None);
    let count = state.scene[0].point_count();
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 5));

    start(&mut state, id, NormalStep::grown_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert_eq!(versions(&state), 3);
    assert!(
        node.edited().deleted_points.is_empty(),
        "the overlay was kept"
    );
    assert_eq!(node.edited().base.point_count(), count - 1);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 4)));
    assert!(!newest(&state).failed, "{}", newest(&state).text);
}

/// The job asks for the photographs inside the op's run: its phases are the
/// decode, the merge of the pending edits, core's two stages and what the reads
/// cost. What it gives is what core's refinement gives on the merged value with
/// the photographs decoded beforehand.
#[test]
fn a_refinement_loads_its_photographs_and_gives_what_core_gives_on_decoded_ones() {
    let (mut state, id) = refit_state(None);
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    let (merged, _) = state.scene[0].edited().materialize();
    let every: Vec<usize> = (0..merged.image_count()).collect();
    let tracks = merged.point_set.tracks.iter();
    let observed: BTreeSet<u32> = tracks.map(|t| t.image_index).collect();
    let decoded = (state.view_sources_for(id, &every))
        .and_then(|sources| sources.decode(&Progress::none()))
        .expect("every photograph is cached");
    let (expected, report) = refine_normals(
        &merged,
        &decoded.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::GrownPlane(Default::default()),
            point_indexes: None,
        },
        &Progress::none(),
    )
    .expect("the fixture carries keypoints, frames and poses");

    let refine = NormalStep::grown_plane().refine_all();
    let (_, job) = state
        .op_job(id, &refine.expect("the defaults are taken"))
        .expect("the gate reads no photograph");
    let collector = Collector::new(false);
    let Finished::RanOp(ran) = job(&collector.progress()) else {
        panic!("the run finished");
    };
    let detail = collector.take();
    let phases: Vec<&str> = (phase_rows(&detail).iter())
        .filter(|(_, depth, _)| *depth == 0)
        .map(|(name, _, _)| *name)
        .collect();
    assert_eq!(
        phases,
        [
            "decode images",
            "materialise",
            "refine normals",
            "write back",
            "read regions"
        ]
    );
    let note = phase_note(&detail, "decode images").expect("a note");
    let found = format!(
        "0 read from disk, {} reused from the cache, cache ",
        observed.len()
    );
    assert!(note.starts_with(&found), "{note}");

    let (next, _) = ran.next.expect("a point turned");
    let content = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
    assert_eq!(content(&next), content(&expected));
    let said = RefineAllNormals::text(&Default::default(), &report).outcome;
    assert!(ran.text.ends_with(&said), "{} / {said}", ran.text);
}

/// [`refit_state`] with the points that two or more images observe deleted, as
/// one version whose deletions stay pending, and the points left. Every normal
/// step refuses a point with fewer observations, so a refinement of what is
/// left writes nothing.
pub(crate) fn unturnable_state() -> (AppState, ReconId, Vec<u32>) {
    let (mut state, id) = refit_state(None);
    let edited = state.scene[0].edited();
    let (turnable, left): (Vec<u32>, Vec<u32>) = (edited.live_indexes())
        .partition(|&i| edited.point(i).expect("a live point").observations().len() >= 2);
    assert!(!turnable.is_empty() && !left.is_empty());
    state
        .delete_points(id, &turnable)
        .expect("live points of an editable node");
    (state, id, left)
}

/// A refinement that turns no normal, of a node with pending deletions, pushes a
/// version of its own that is those deletions merged. The selected point, the
/// origin of a track on the bench and the id of a point go through the map; the
/// label and the row in the Action Log say what the run found and that edits were
/// merged; and one Undo takes back the run and brings the deletions back pending.
#[test]
fn a_refinement_that_turns_nothing_merges_the_pending_edits() {
    let (mut state, id, left) = unturnable_state();
    let benched = left[left.len() - 2];
    let item = state
        .put_point_on_bench(PointRef::new(id, benched as usize), None)
        .expect("a live point");
    // The merge gives this point another index.
    let selected = PointRef::new(id, *left.last().expect("a point left") as usize);
    assert!(selected.point as usize >= left.len());
    state.selected_point = Some(selected);
    let before = state.scene[0].edited().clone();
    let copied = crate::point_ids::mint(&state.scene[0], selected.point).expect("an id");
    let (_, copied) = copied.rsplit_once("pt3d_").expect("an id");
    let (hash, row) = copied.split_once('_').expect("a hash and an index");
    let made = versions(&state);

    start(&mut state, id, NormalStep::grown_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), made + 1);
    let last = left.len() as u32 - 1;
    let node = &state.scene[0];
    assert!(!node.edited().has_edits());
    let content = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
    assert_eq!(
        content(&node.edited().base),
        content(&before.materialize().0)
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, last as usize)));
    let id_of = crate::point_ids::resolve(node, hash, row.parse().unwrap());
    assert_eq!(id_of, Ok(last));
    let origin = |state: &AppState| {
        let node = &state.scene[0];
        let track = node.history.current_bench().track(&item);
        state.resolved_origin(node, track.expect("the track on the bench"))
    };
    assert_eq!(origin(&state), Some(last - 1));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let count = left.len();
    let said = format!(
        "Refined the normals of demo with the grown-plane normal: 0 of {count} finite \
         points turned, {count} points left as they were ({count} with too few observations); \
         pending edits merged"
    );
    let history = &state.scene[0].history;
    let [from, to] = [made - 1, made].map(|at| history.versions()[at].serial);
    assert_eq!(entry.text, format!("{said} ({from} \u{2192} {to})"));
    let version = history.current_version();
    assert_eq!(version.label, said);
    assert_eq!(version.document_serial, version.serial);

    state.undo(id).expect("the run to take back");
    let after = state.scene[0].edited();
    assert!(Arc::ptr_eq(&before.base, &after.base));
    assert_eq!(after.deleted_points, before.deleted_points);
    assert_eq!(after.live_indexes().collect::<Vec<_>>(), left);
    assert_eq!(state.selected_point, Some(selected));
    assert_eq!(origin(&state), Some(benched));
}

/// Of each step.
#[test]
fn a_cancelled_refinement_pushes_no_version_and_writes_a_failed_entry() {
    for step in [NormalStep::grown_plane(), NormalStep::masked_plane()] {
        let (mut state, id) = refit_state(None);
        let before = Arc::clone(&state.scene[0].edited().base);
        start(&mut state, id, step.clone())
            .expect("the fixture carries keypoints, frames and poses");
        state.cancel_background_tasks();
        state.finish_background_tasks();

        assert_eq!(versions(&state), 1, "{step:?}");
        assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
        let entry = newest(&state);
        assert!(entry.failed, "{}", entry.text);
        assert!(
            entry.text.contains("Refine all normals of demo cancelled"),
            "{}",
            entry.text
        );
    }
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let (mut state, id) = refit_state(Some(1));
    let name = state.scene[0].recon().image_set.images[1].name.clone();
    start(&mut state, id, NormalStep::grown_plane()).expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert_eq!(
        entry.text,
        format!("Refine all normals of demo refused: Cannot read {name}.")
    );
}

#[test]
fn a_photograph_that_is_not_its_cameras_size_fails_the_run_and_names_the_image() {
    let (mut state, id) = refit_state(None);
    let recon = state.scene[0].recon();
    let name = recon.image_set.images[1].name.clone();
    let camera = &recon.image_set.cameras[0];
    let (w, h) = (camera.width, camera.height);
    let halved = ImageU8::new(w / 2, h / 2, 3, vec![90; (w / 2 * (h / 2) * 3) as usize]).unwrap();
    state.insert_photograph(id, 1, halved);
    start(&mut state, id, NormalStep::grown_plane()).expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    let why = format!(
        "{name} is {} x {} px, but its camera is {w} x {h} px.",
        w / 2,
        h / 2
    );
    assert!(entry.text.ends_with(&why), "{}", entry.text);
}

#[test]
fn a_reconstruction_with_no_keypoints_is_refused_in_the_menu_s_own_words() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(
        crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(16)),
    ));
    let id = state.selected_recon.expect("a selected reconstruction");
    let refine = (NormalStep::grown_plane().refine_all()).expect("the defaults are taken");
    let why =
        super::op_refusal(&state.scene[0], None, &refine).expect("the value carries no keypoints");
    assert!(why.contains("convert it to embedded patches"), "{why}");
    assert!(why.starts_with("Refining the normals"), "{why}");
    let refused = start(&mut state, id, NormalStep::grown_plane())
        .expect_err("with no keypoints there is nothing to refine");
    assert!(
        refused.starts_with("Refine all normals of demo refused: "),
        "{refused}"
    );
    assert!(refused.contains(&why), "{refused}");
    assert_eq!(versions(&state), 1);
    assert!(newest(&state).failed);
}

/// The submenu's *Masked Plane* runs the masked-plane normal on every point
/// at Track View's options: one version, labelled with that step, that Undo
/// takes back.
#[test]
fn a_masked_plane_refinement_pushes_one_version_named_for_its_step() {
    let entry = NormalStep::masked_plane()
        .configured()
        .expect("the defaults are taken");
    assert_eq!(
        format!("{entry:?}"),
        format!(
            "{:?}",
            sfmtool_core::bench::MaskedPlaneNormalOptions::default()
        ),
        "the entry runs the masked-plane normal at its defaults"
    );
    let (mut state, id) = refit_state(None);
    let before = Arc::clone(&state.scene[0].edited().base);
    start(&mut state, id, NormalStep::masked_plane())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Refined the normals of demo with the masked-plane normal"
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Refined the normals of demo with the masked-plane normal: "),
        "{}",
        entry.text
    );
    state.undo(id).expect("one version to take back");
    assert!(Arc::ptr_eq(&before, &state.scene[0].edited().base));
}
