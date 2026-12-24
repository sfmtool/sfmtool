// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views in the viewer: one version per run that adds an
//! observation and none for a run that adds nothing, Undo back out of it,
//! the overlay folded in with the selection following it, the failed entry
//! of an unreadable photograph, the refusals in the menu's words and by the
//! setting's path, and the Action Log's sentence.
//!
//! The run on each point is core's, and is tested there
//! (`crates/sfmtool-core/src/bench/tests/expand_track_views.rs`). The fixture
//! is the op's tests' (`crates/sfmtool-ops/tests/expand_ops.rs`): six points
//! of the seoul_bull ground truth with one observation taken out of three of
//! the tracks, read in place with its photographs and never written.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use sfmtool_core::bench::{
    ExpandTrackViewsOptions, ExpandTrackViewsOutcome, ExpandTrackViewsReport, ExpandTrackViewsSkip,
    ExpandedTrack, GeometryViewSourceOptions,
};
use sfmtool_core::progress::Progress;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use crate::action_log::Entry;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;

/// How many points the fixture keeps.
const POINTS: usize = 6;

/// How many of them have an observation taken out, the first ones.
const SHORTENED: usize = 3;

/// Six points of the seoul_bull ground truth, the first three with one
/// observation taken out of their tracks, and the image each of those was
/// taken out of. Its workspace is the checked-in directory, so its
/// photographs are read from there.
fn shortened() -> &'static (SfmrReconstruction, Vec<u32>) {
    static ONCE: OnceLock<(SfmrReconstruction, Vec<u32>)> = OnceLock::new();
    ONCE.get_or_init(|| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "../../test-data/images/seoul_bull_sculpture/\
             seoul_bull_sculpture_ground_truth_v01.sfmr",
        );
        let truth =
            SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads");
        // The first six points with at least eight observations, and no
        // other point.
        let offsets = &truth.point_set.observation_offsets;
        let kept: Vec<u32> = (0..truth.point_count())
            .filter(|&p| offsets[p + 1] - offsets[p] >= 8)
            .take(POINTS)
            .map(|p| p as u32)
            .collect();
        assert_eq!(kept.len(), POINTS);
        let dropped: Vec<u32> = (0..truth.point_count() as u32)
            .filter(|p| !kept.contains(p))
            .collect();
        let mut edited = EditedReconstruction::new(Arc::new(truth));
        edited.delete_points(&dropped).expect("live points");
        // Out of each of the first three, the last observation that is not
        // the point's reference observation.
        let mut removed = Vec::new();
        for &point in &kept[..SHORTENED] {
            let mut record = edited.point(point).expect("a kept point").to_record();
            let reference = record.reference_observation.unwrap_or(-1);
            let last = record.observations.len() as i32 - 1;
            let take = if reference == last { last - 1 } else { last };
            removed.push(record.observations.remove(take as usize).image_index);
            if reference > take {
                record.reference_observation = Some(reference - 1);
            }
            edited
                .replace_point(point, record)
                .expect("a shorter track");
        }
        let (recon, _) = edited.materialize();
        assert_eq!(recon.point_count(), POINTS);
        (recon, removed)
    })
}

/// A state holding one node, `demo`, of [`shortened`]'s reconstruction, and
/// the image taken out of each of its first three tracks.
pub(crate) fn expand_state() -> (AppState, ReconId, &'static [u32]) {
    let (recon, removed) = shortened();
    let (state, id) = state_of(recon.clone());
    (state, id, removed)
}

fn state_of(recon: SfmrReconstruction) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    (state, id)
}

/// The newest Action Log entry.
fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().next_back().expect("an entry")
}

fn versions(state: &AppState) -> usize {
    state.scene[0].history.versions().len()
}

/// The images point `p` of `recon` is observed in.
fn images_of(recon: &SfmrReconstruction, p: usize) -> Vec<u32> {
    let set = &recon.point_set;
    (set.observation_offsets[p]..set.observation_offsets[p + 1])
        .map(|row| set.tracks[row].image_index)
        .collect()
}

/// The count the sentence `text` gives in front of `words`.
#[track_caller]
fn count_before(text: &str, words: &str) -> usize {
    let (head, _) = text
        .split_once(words)
        .unwrap_or_else(|| panic!("no {words:?} in {text:?}"));
    let number = head.rsplit([' ', ':']).next().expect("a word");
    number
        .parse()
        .unwrap_or_else(|_| panic!("no count before {words:?} in {text:?}"))
}

fn bar(min_relative_zncc: f64) -> ExpandTrackViewsOptions {
    ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            min_relative_zncc,
            ..Default::default()
        },
    }
}

/// A run that adds observations pushes one version with a new base, whose
/// tracks hold every observation they had and the ones the entry counts,
/// among them an image taken out of a shortened track; a second run, which
/// finds nothing to add, pushes none and says so; and Undo restores the
/// value from before.
#[test]
fn an_expansion_pushes_one_version_and_a_run_that_adds_nothing_pushes_none() {
    let (mut state, id, removed) = expand_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_expand_all_track_views(id, &ExpandTrackViewsOptions::default())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    let node = &state.scene[0];
    let after = Arc::clone(&node.edited().base);
    assert!(
        !Arc::ptr_eq(&before, &after),
        "a bulk edit reused its input's base"
    );
    assert!(node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty());
    assert_eq!(
        node.point_count(),
        POINTS,
        "no point was deleted or created"
    );
    assert_eq!(
        node.history.current_version().label,
        "Expanded the track views of demo"
    );
    // No index moved, so the selection is where it was.
    assert_eq!(state.selected_point, Some(PointRef::new(id, 5)));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.starts_with("Expanded the track views of demo: "),
        "{}",
        entry.text
    );
    assert!(
        entry
            .text
            .contains(", from the geometry at a minimum relative ZNCC of 0.7"),
        "{}",
        entry.text
    );
    // The entry's counts are the value's: every observation the input had
    // is there, and as many more as the entry says were added.
    let added = after.observation_count() - before.observation_count();
    assert!(added > 0, "{}", entry.text);
    let said = count_before(&entry.text, " observation");
    assert_eq!(said, added, "{}", entry.text);
    let mut gained = 0;
    let mut given_back = 0;
    for p in 0..POINTS {
        let (had, has) = (images_of(&before, p), images_of(&after, p));
        assert!(had.iter().all(|image| has.contains(image)), "point {p}");
        gained += usize::from(has.len() > had.len());
        given_back += usize::from(removed.get(p).is_some_and(|image| has.contains(image)));
    }
    assert_eq!(
        count_before(&entry.text, &format!(" of {POINTS} points searched")),
        gained,
        "{}",
        entry.text
    );
    assert!(given_back > 0, "no shortened track gained back its image");

    // A second run finds no image the tracks do not observe already that
    // their thresholds take in.
    state
        .start_expand_all_track_views(id, &ExpandTrackViewsOptions::default())
        .expect("the expanded value can be expanded again");
    state.finish_background_tasks();
    assert_eq!(versions(&state), 2, "a run that added nothing pushed");
    assert!(Arc::ptr_eq(&after, &state.scene[0].edited().base));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.starts_with(&format!(
            "Expanded the track views of demo: 0 observations added to 0 of {POINTS} points \
             searched, out of "
        )),
        "{}",
        entry.text
    );

    state.undo(id).expect("one version to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the expansion"
    );
}

/// The geometry's bar reaches the run: at a bar of zero the geometry admits
/// more candidates than at a bar of one, and the entry names the bar.
#[test]
fn the_setting_reaches_the_run() {
    let candidates = |min_relative_zncc: f64| {
        let (mut state, id, _) = expand_state();
        state
            .start_expand_all_track_views(id, &bar(min_relative_zncc))
            .expect("a bar in range is taken");
        state.finish_background_tasks();
        let entry = newest(&state);
        assert!(!entry.failed, "{}", entry.text);
        // A run that pushed a version ends with its serials, and one that
        // added nothing ends with the bar.
        let said = format!(", from the geometry at a minimum relative ZNCC of {min_relative_zncc}");
        assert!(
            entry.text.ends_with(&said) || entry.text.contains(&format!("{said} (")),
            "{}",
            entry.text
        );
        count_before(&entry.text, " candidate")
    };
    let (strict, loose) = (candidates(1.0), candidates(0.0));
    assert!(strict < loose, "{strict} at a bar of 1, {loose} at 0");
}

#[test]
fn a_pending_point_edit_is_folded_in_and_the_selection_follows_it() {
    let (mut state, id, _) = expand_state();
    // A point whose track was not shortened, so the shortened ones are
    // still there to gain an observation.
    state
        .delete_point(PointRef::new(id, 4))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_expand_all_track_views(id, &ExpandTrackViewsOptions::default())
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert!(!newest(&state).failed, "{}", newest(&state).text);
    assert_eq!(versions(&state), 3);
    assert!(
        node.edited().deleted_points.is_empty(),
        "the overlay was kept"
    );
    assert_eq!(node.edited().base.point_count(), POINTS - 1);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 4)));
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let mut recon = shortened().0.clone();
    // An image no track of the fixture need observe: the run reads every
    // image, since a point's search renders its patch in each that could
    // see it.
    let name = "no_such_photograph.jpg".to_string();
    recon.image_set.images[1].name = name.clone();
    let (mut state, id) = state_of(recon);
    state
        .start_expand_all_track_views(id, &ExpandTrackViewsOptions::default())
        .expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Expand all track views of demo refused: "),
        "{}",
        entry.text
    );
    assert!(
        entry.text.contains(&format!("Cannot read {name}.")),
        "{}",
        entry.text
    );
}

#[test]
fn a_reconstruction_with_no_keypoints_is_refused_in_the_menu_s_own_words() {
    let (mut state, id) = state_of(crate::test_support::without_inline_keypoints(
        SfmrReconstruction::demo(16),
    ));
    let why = state
        .expand_refusal(id)
        .expect("the value carries no keypoints");
    assert!(why.contains("Convert to Embedded Patches"), "{why}");
    assert!(why.contains("an added observation"), "{why}");
    let refused = state
        .start_expand_all_track_views(id, &ExpandTrackViewsOptions::default())
        .expect_err("with no keypoints there is no observation to add");
    assert!(
        refused.starts_with("Expand all track views of demo refused: "),
        "{refused}"
    );
    assert!(refused.contains(&why), "{refused}");
    assert_eq!(versions(&state), 1);
    assert!(newest(&state).failed);
}

/// Settings the op refuses are refused before anything starts, by the
/// setting's path, as a failed entry.
#[test]
fn every_source_off_is_refused_by_the_switch_s_path() {
    let (mut state, id, _) = expand_state();
    let off = ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled: false,
            ..Default::default()
        },
    };
    let refused = state
        .start_expand_all_track_views(id, &off)
        .expect_err("there is no source to ask");
    assert!(
        refused.starts_with("Expand all track views of demo refused: `geometry.enabled`: "),
        "{refused}"
    );
    assert!(state.running_tasks().next().is_none());
    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed && entry.text == refused, "{}", entry.text);
}

fn searched(candidates: usize, added: usize) -> ExpandTrackViewsOutcome {
    ExpandTrackViewsOutcome::Searched {
        candidates,
        added,
        added_images: (0..added as u32).collect(),
    }
}

fn report_of(outcomes: Vec<ExpandTrackViewsOutcome>) -> ExpandTrackViewsReport {
    ExpandTrackViewsReport::of_points(
        outcomes
            .into_iter()
            .enumerate()
            .map(|(k, outcome)| ExpandedTrack {
                index: k as u32,
                outcome,
            })
            .collect(),
    )
}

#[test]
fn the_entry_counts_what_happened_to_each_point() {
    let skipped = |why| ExpandTrackViewsOutcome::Skipped { why };
    let report = report_of(vec![
        searched(3, 2),
        searched(1, 1),
        searched(2, 0),
        searched(0, 0),
        skipped(ExpandTrackViewsSkip::NoObservations),
        skipped(ExpandTrackViewsSkip::NoPatchFrame),
        skipped(ExpandTrackViewsSkip::NoPatchFrame),
        skipped(ExpandTrackViewsSkip::SearchRefused("no keypoint".into())),
        skipped(ExpandTrackViewsSkip::EvaluationRefused("too large".into())),
        skipped(ExpandTrackViewsSkip::ObservationTurnedOut),
        skipped(ExpandTrackViewsSkip::NoBitmap),
        skipped(ExpandTrackViewsSkip::CommitRefused("refused".into())),
    ]);
    assert_eq!(
        super::expand_summary(&report),
        "3 observations added to 2 of 4 points searched, out of 6 candidates, 8 points \
         skipped (1 with no observations, 2 with no patch frame, 1 whose search was refused, \
         1 whose evaluation was refused, 1 with an observation the evaluation turned out, \
         1 with no bitmap to commit, 1 whose commit was refused)"
    );
    assert_eq!(
        super::sources_clause(&bar(0.5)),
        ", from the geometry at a minimum relative ZNCC of 0.5"
    );
}

/// The counts of one are singular, and a run that skipped no point says
/// nothing of skipped points.
#[test]
fn a_run_of_one_point_is_said_in_the_singular() {
    assert_eq!(
        super::expand_summary(&report_of(vec![searched(1, 1)])),
        "1 observation added to 1 of 1 point searched, out of 1 candidate"
    );
    assert_eq!(
        super::expand_summary(&report_of(vec![
            searched(0, 0),
            ExpandTrackViewsOutcome::Skipped {
                why: ExpandTrackViewsSkip::NoBitmap
            },
        ])),
        "0 observations added to 0 of 1 point searched, out of 0 candidates, 1 point skipped \
         (1 with no bitmap to commit)"
    );
}
