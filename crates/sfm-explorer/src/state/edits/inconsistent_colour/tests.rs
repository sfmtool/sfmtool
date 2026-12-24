// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Clear Inconsistent Colour`: the version a run pushes, its label and
//! Action Log sentence, undo and redo, a dropped point and the selection, an
//! image no point observes, a run that changes nothing, the
//! refusals, a photograph that cannot be read, and the sentence's words for
//! one and for many. The runs are on the demo scene with its colour model
//! calibrated, as the colour model's edits are tested, and no colour test
//! stored in it.

use std::sync::Arc;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::reconstruction::inconsistent_colour::{
    ClearInconsistentColourReport, ColourDecision, ColourDecisionCounts, NullSource,
    ObservationColourDecision, ReferenceChange, ReferenceOutcome, RemadeBitmaps,
    ViewDirectionTermReport,
};
use sfmtool_core::SfmrReconstruction;

use super::{clear_inconsistent_colour_label, clear_inconsistent_colour_text};
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state, colour_state_of, exposed_photograph, with_images_not_calibrated,
};
use crate::state::AppState;

/// The calibrated demo with no colour test stored in its colour model, as a
/// file older than `.sfmr` version 21 holds it: the step reads its own test
/// from the photographs each test paints, as these tests expect.
fn demo() -> &'static SfmrReconstruction {
    static DEMO: std::sync::OnceLock<SfmrReconstruction> = std::sync::OnceLock::new();
    DEMO.get_or_init(|| {
        let recon = calibrated_demo();
        let model = recon.colour_model().with_colour_test(None).unwrap();
        recon.with_colour_model(model).unwrap()
    })
}

/// The newest Action Log entry's text and whether it failed.
fn newest(state: &AppState) -> (String, bool) {
    let entry = state.action_log.entries().next_back().expect("an entry");
    (entry.text.clone(), entry.failed)
}

/// Start the step on `id` and drive it to its end.
fn run(state: &mut AppState, id: ReconId) {
    state
        .start_clear_inconsistent_colour(id)
        .expect("not refused");
    state.finish_background_tasks();
}

/// The images of a value's observations, in track order, and each
/// observation's keypoint, for comparing two values' observations bit for
/// bit.
fn observations(recon: &SfmrReconstruction) -> (Vec<(u32, u32)>, Vec<u32>) {
    let tracks = (recon.point_set.tracks.iter())
        .map(|t| (t.point_index, t.image_index))
        .collect();
    let keypoints = recon.keypoints_xy().expect("inline keypoints");
    (tracks, keypoints.iter().map(|v| v.to_bits()).collect())
}

/// How many observations of `recon` are in each of its images.
fn per_image(recon: &SfmrReconstruction) -> Vec<usize> {
    let mut counts = vec![0; recon.image_count()];
    for t in &recon.point_set.tracks {
        counts[t.image_index as usize] += 1;
    }
    counts
}

/// The demo's photograph `image` with a square of 40 pixels of `rgb` painted
/// over the keypoint of each of its observations of the points `paint` picks,
/// which covers the patch of each of those views.
fn painted(
    recon: &SfmrReconstruction,
    image: u32,
    paint: impl Fn(u32) -> bool,
    rgb: [u8; 3],
) -> ImageU8 {
    let mut photograph = exposed_photograph(image as usize);
    let (w, h) = (photograph.width() as i64, photograph.height() as i64);
    let keypoints = recon.keypoints_xy().expect("inline keypoints");
    let data = photograph.data_mut();
    for (row, t) in recon.point_set.tracks.iter().enumerate() {
        if t.image_index != image || !paint(t.point_index) {
            continue;
        }
        let (x, y) = (keypoints[[row, 0]] as i64, keypoints[[row, 1]] as i64);
        for py in (y - 20).max(0)..(y + 20).min(h) {
            for px in (x - 20).max(0)..(x + 20).min(w) {
                let k = ((py * w + px) * 3) as usize;
                data[k..k + 3].copy_from_slice(&rgb);
            }
        }
    }
    photograph
}

/// The calibrated demo's state with a grey square painted in photograph 0
/// over each of its views of the first 40 points.
fn blocked_state() -> (AppState, ReconId) {
    let recon = demo();
    let (state, id) = colour_state_of(recon.clone());
    state.insert_photograph(id, 0, painted(recon, 0, |p| p < 40, [240; 3]));
    (state, id)
}

/// The calibrated demo's state with both views of one point seen only in
/// photographs 0 and 1 painted over, grey in one and green in the other, so
/// that a run retires a view of it and drops the point. One point and no more: the
/// demo has no near-identical pairs, so the step reads its bar from every
/// view, and more painted views than this raise the bar over themselves.
fn dropping_state() -> (AppState, ReconId) {
    let recon = demo();
    let set = &recon.point_set;
    let both = (0..recon.point_count() as u32)
        .find(|&p| {
            let rows = set.observation_offsets[p as usize]..set.observation_offsets[p as usize + 1];
            let images: Vec<u32> = set.tracks[rows].iter().map(|t| t.image_index).collect();
            images == [0, 1] || images == [1, 0]
        })
        .expect("a point photographs 0 and 1 alone see");
    let (state, id) = colour_state_of(recon.clone());
    state.insert_photograph(id, 0, painted(recon, 0, |p| p == both, [250; 3]));
    state.insert_photograph(id, 1, painted(recon, 1, |p| p == both, [0, 250, 0]));
    (state, id)
}

/// Views a block covers in photograph 0 are retired: one version whose label
/// counts them and whose entry carries the bar, the decisions and the
/// serials; only image 0 loses observations; undo gives back every
/// observation and keypoint bit for bit, and redo the cleared value.
#[test]
fn a_run_retires_the_views_a_block_covers_as_an_undoable_version() {
    let (mut state, id) = blocked_state();
    let before = state.scene[0].recon().clone();
    run(&mut state, id);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    let versions = state.scene[0].history.versions();
    assert_eq!(versions.len(), 2);
    let label = state.scene[0].history.current_version().label.clone();
    let observations_before = before.point_set.tracks.len();
    let prefix = "Cleared inconsistent colour in demo: ";
    let suffix = format!(" of {observations_before} judged views retired");
    assert!(
        label.starts_with(prefix) && label.ends_with(&suffix),
        "{label}"
    );
    let retired: usize = label[prefix.len()..label.len() - suffix.len()]
        .parse()
        .expect("a count");
    assert!(retired >= 1, "{label}");
    assert!(
        text.starts_with(&format!("{label}; bar "))
            && text.contains(", read from ")
            && text.contains(&format!(
                "; judged {observations_before} of {observations_before} views: "
            ))
            && text.contains(&format!(" kept whole, {retired} retired; flagged "))
            && text.ends_with(&format!(
                " ({} \u{2192} {})",
                versions[0].serial, versions[1].serial
            )),
        "{text}"
    );
    let after = state.scene[0].recon().clone();
    assert_eq!(after.point_set.tracks.len(), observations_before - retired);
    let (was, is) = (per_image(&before), per_image(&after));
    assert_eq!(is[0], was[0] - retired, "{was:?} {is:?}");
    assert_eq!(is[1..], was[1..]);

    state.undo(id).expect("one version to undo");
    assert_eq!(observations(state.scene[0].recon()), observations(&before));
    state.redo(id).expect("one version to redo");
    assert_eq!(observations(state.scene[0].recon()), observations(&after));
}

/// A run that drops a point renumbers the points after it: a selected point
/// after the dropped one follows it down by one through the run, back up
/// through undo and down again through redo, one before it keeps its index,
/// and a selected point that was dropped is let go.
#[test]
fn a_dropped_point_renumbers_the_rest_and_the_selection_follows() {
    let (mut state, id) = dropping_state();
    let before = state.scene[0].recon().clone();
    run(&mut state, id);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(
        text.contains("; dropped 1 point left with fewer than two observations"),
        "{text}"
    );
    let after = state.scene[0].recon().clone();
    assert_eq!(after.point_count() + 1, before.point_count());
    let position = |recon: &SfmrReconstruction, p: usize| recon.point_set.points[p].position;
    let dropped = (0..after.point_count())
        .find(|&p| position(&before, p) != position(&after, p))
        .unwrap_or(after.point_count());
    assert!(
        dropped > 0 && dropped + 1 < before.point_count(),
        "{dropped}"
    );

    state.undo(id).expect("one version to undo");
    let later = PointRef::new(id, dropped + 1);
    state.select_point(later);
    state.redo(id).expect("one version to redo");
    assert_eq!(state.selected_point, Some(PointRef::new(id, dropped)));
    assert_eq!(
        position(state.scene[0].recon(), dropped),
        position(&before, dropped + 1)
    );
    state.undo(id).expect("one version to undo");
    assert_eq!(state.selected_point, Some(later));

    let earlier = PointRef::new(id, dropped - 1);
    state.select_point(earlier);
    state.redo(id).expect("one version to redo");
    assert_eq!(state.selected_point, Some(earlier));

    state.undo(id).expect("one version to undo");
    state.select_point(PointRef::new(id, dropped));
    state.redo(id).expect("one version to redo");
    assert_eq!(state.selected_point, None);
}

/// An image that no point observes is given the placeholder view rather than
/// none, so a run that chooses a reference again renders the stored bitmaps
/// of those points again rather than dropping the column.
#[test]
fn an_image_no_point_observes_leaves_the_stored_bitmaps_rendered_again() {
    use sfmtool_core::progress::Progress;
    let recon = demo();
    let set = &recon.point_set;
    let keep_observation: Vec<bool> = set.tracks.iter().map(|t| t.image_index != 4).collect();
    let keep_point: Vec<bool> = (0..recon.point_count())
        .map(|p| {
            let rows = set.observation_offsets[p]..set.observation_offsets[p + 1];
            keep_observation[rows].iter().filter(|&&k| k).count() >= 2
        })
        .collect();
    let unobserved = recon
        .filter_observations_by_mask(&keep_point, &keep_observation, &Progress::none())
        .expect("every kept point keeps two observations");
    let (mut state, id) = colour_state_of(unobserved.clone());
    let paint = |p: u32| p < 40;
    state.insert_photograph(id, 0, painted(&unobserved, 0, paint, [240; 3]));
    run(&mut state, id);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(text.contains("; reference view flagged: "), "{text}");
    assert!(!text.contains("stored bitmaps dropped"), "{text}");
    let after = state.scene[0].recon();
    assert_eq!(per_image(after)[4], 0);
    assert!(after.point_set.patch_bitmaps_y_x_rgba.is_some());
}

/// A run with one image calibrated judges no view, since no point has two
/// views in calibrated images: it pushes no version, and its entry says
/// nothing changed and why no view was judged.
#[test]
fn a_run_that_changes_nothing_pushes_no_version() {
    let one_calibrated = with_images_not_calibrated(demo(), &[1, 2, 3, 4]);
    let (mut state, id) = colour_state_of(one_calibrated);
    run(&mut state, id);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!(
        text.starts_with(
            "Cleared inconsistent colour in demo: nothing changed; no bar, since no null view \
             could be read, so no texel was flagged; "
        ),
        "{text}"
    );
    assert!(
        text.contains("; judged 0 of ")
            && text.contains(" views: 0 clean, 0 kept whole, 0 retired; not judged: ")
            && text.contains(" views (image not calibrated ")
            && text.contains(", too few calibrated views "),
        "{text}"
    );
}

/// The step is refused, in the sentence its greyed menu entry carries, on a
/// colour model that calibrates no image and on a node with no inline
/// keypoints; a refused start logs a failure and pushes nothing.
#[test]
fn the_step_is_refused_in_its_greyed_entry_s_sentence() {
    let (mut state, id) = colour_state();
    let why = state
        .clear_inconsistent_colour_refusal(id)
        .expect("the identity model calibrates no image");
    assert_eq!(
        why,
        "The colour model of demo calibrates no image, and clearing inconsistent colour \
         compares the views of a point through it. Calibrate Colour Model first."
    );
    let refused = state
        .start_clear_inconsistent_colour(id)
        .expect_err("refused");
    assert_eq!(
        refused,
        format!("Clear inconsistent colour of demo refused: {why}")
    );
    assert!(newest(&state).1, "the refusal is logged as a failure");
    assert_eq!(state.scene[0].history.versions().len(), 1);

    let (state, id) = colour_state_of(demo().clone());
    assert_eq!(state.clear_inconsistent_colour_refusal(id), None);

    let mut no_keypoints = demo().clone();
    no_keypoints.point_set.keypoints_xy = None;
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(no_keypoints));
    let id = state.scene[0].id;
    assert_eq!(
        state.clear_inconsistent_colour_refusal(id).as_deref(),
        Some(
            "This reconstruction's observations are .sift feature indexes with no inline \
             keypoints, and clearing inconsistent colour renders each view at its keypoint. \
             Convert to Embedded Patches first."
        )
    );
}

/// A photograph that cannot be read fails the run, naming the image, and
/// pushes no version.
#[test]
fn a_photograph_that_cannot_be_read_fails_the_run() {
    let (mut state, id) = colour_state_of(demo().clone());
    // An empty cache, and the demo's workspace holds no files.
    state.photographs = Arc::new(sfmtool_core::camera::PhotographCache::new(
        sfmtool_core::camera::PhotographCacheOptions::default(),
    ));
    run(&mut state, id);
    let (text, failed) = newest(&state);
    assert!(failed, "{text}");
    assert!(
        text.starts_with("Clear inconsistent colour of demo refused: Cannot read "),
        "{text}"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

/// A report of `judged` views of `views`, with `retired` of them retired and
/// `kept_whole` kept whole, every other judged view clean, read from
/// near-identical pairs, without running the step.
fn report(
    views: usize,
    judged: usize,
    kept_whole: usize,
    retired: usize,
) -> ClearInconsistentColourReport {
    let counts = ColourDecisionCounts {
        judged,
        clean: judged - kept_whole - retired,
        kept_whole,
        retired,
        not_judged: [0; 6],
        read_texels: 0,
        flagged_texels: 0,
        brighter: kept_whole + retired,
        darker: 0,
        chroma: 0,
    };
    ClearInconsistentColourReport {
        bar: 3.25,
        min_region_texels: 9,
        null: NullSource::NearIdenticalPairs,
        null_pair_count: 40,
        null_view_count: 80,
        noise_floors_levels: [[1.0, 0.0]; 3],
        noise_floors_fitted: true,
        view_direction_term: None,
        observations: vec![
            ObservationColourDecision {
                point: 0,
                image: 0,
                decision: ColourDecision::Clean,
                read_texels: 0,
                flagged_texels: 0,
                direction: None,
            };
            views
        ],
        counts,
        flat: counts,
        surface: ColourDecisionCounts::default(),
        images: Vec::new(),
        points: Vec::new(),
        reference_changes: Vec::new(),
        dropped_points: Vec::new(),
        remade: RemadeBitmaps::NothingToRemake,
        changed: retired > 0,
    }
}

/// A reference change of `point` with `outcome`.
fn change(point: u32, outcome: ReferenceOutcome) -> ReferenceChange {
    ReferenceChange {
        point,
        from_image: 0,
        from_flagged_share: 0.2,
        to_image: Some(1),
        outcome,
    }
}

/// The label and the sentence, for one and for many: every clause that has
/// something to count, each reason and each outcome in its words and its
/// order, each clause with nothing to count left out, and a run that changed
/// nothing.
#[test]
fn the_sentence_reads_for_one_and_for_many() {
    // Many: every clause.
    let mut many = report(120, 100, 3, 2);
    many.counts.not_judged = [4, 0, 3, 0, 0, 2];
    many.counts.darker = 1;
    many.counts.brighter = 3;
    many.counts.chroma = 1;
    many.reference_changes = vec![
        change(4, ReferenceOutcome::Kept),
        change(1, ReferenceOutcome::ReplacedByUnflagged),
        change(9, ReferenceOutcome::ReplacedByUnflagged),
        change(7, ReferenceOutcome::NoReference),
    ];
    many.dropped_points = vec![7, 11];
    many.remade = RemadeBitmaps::Cleared;
    many.view_direction_term = Some(ViewDirectionTermReport {
        point_count: 1021,
        coefficient_spread_stops: 0.3949,
        leftover_common_stops: 0.0741,
    });
    assert_eq!(
        clear_inconsistent_colour_label("bull", &many),
        "Cleared inconsistent colour in bull: 2 of 100 judged views retired"
    );
    assert_eq!(
        clear_inconsistent_colour_text("bull", &many),
        "Cleared inconsistent colour in bull: 2 of 100 judged views retired; bar 3.25, \
         minimum region 9 texels, read from 80 null views of 40 near-identical pairs; noise \
         floors fitted; view-direction term at 1021 points: coefficients spread by 0.39 \
         stops, common leftover 0.074 stops; judged 100 of 120 views: 95 clean, 3 kept whole, \
         2 retired; flagged 5 views: 3 brighter, 1 darker, 1 mostly chroma; not judged: 9 views (image not \
         calibrated 4, no patch frame 3, no texel read 2); reference view flagged: 4 points \
         (replaced by a view with no flagged texel 2, kept 1, left with no reference 1); \
         dropped 2 points left with fewer than two observations; stored bitmaps dropped, and \
         the readings of the points given another reference view cleared: an image has no \
         photograph"
    );

    // One: the bars read from every view, the floors not fitted, and the
    // other reasons and outcomes.
    let mut one = report(1, 1, 0, 1);
    one.null = NullSource::AllViews;
    one.null_pair_count = 1;
    one.null_view_count = 1;
    one.min_region_texels = 1;
    one.noise_floors_fitted = false;
    one.counts.not_judged = [0, 1, 0, 1, 1, 0];
    one.reference_changes = vec![
        change(0, ReferenceOutcome::ReplacedByLeastFlagged),
        change(2, ReferenceOutcome::ReplacedByNotJudged),
    ];
    one.dropped_points = vec![0];
    one.remade = RemadeBitmaps::RenderedAgain;
    one.view_direction_term = Some(ViewDirectionTermReport {
        point_count: 0,
        coefficient_spread_stops: 0.0,
        leftover_common_stops: 0.17,
    });
    assert_eq!(
        clear_inconsistent_colour_text("bull", &one),
        "Cleared inconsistent colour in bull: 1 of 1 judged view retired; bar 3.25, minimum \
         region 1 texel, read from 1 view against their consensus, with 1 near-identical \
         pair, too few to read them from; noise floors not fitted, too few compared texels; \
         view-direction term at no point; judged 1 of 1 view: 0 clean, 0 kept whole, 1 retired; flagged 1 view: 1 brighter, 0 \
         darker, 0 mostly chroma; not judged: 3 views (no photograph 1, point held or ranged \
         1, too few calibrated views 1); reference view flagged: 2 points (replaced by the \
         least flagged view 1, replaced by a view not judged 1); dropped 1 point left with \
         fewer than two observations"
    );

    // Nothing changed: no flagged view, nothing not judged, no reference
    // changed and nothing dropped, so those clauses are left out.
    let none = report(10, 10, 0, 0);
    assert_eq!(
        clear_inconsistent_colour_text("bull", &none),
        "Cleared inconsistent colour in bull: nothing changed; bar 3.25, minimum region 9 \
         texels, read from 80 null views of 40 near-identical pairs; noise floors fitted; \
         judged 10 of 10 views: 10 clean, 0 kept whole, 0 retired"
    );

    // A changed run that retired nothing, its references chosen again.
    let mut rechosen = report(10, 10, 1, 0);
    rechosen.changed = true;
    rechosen.reference_changes = vec![change(3, ReferenceOutcome::ReplacedByUnflagged)];
    assert_eq!(
        clear_inconsistent_colour_text("bull", &rechosen),
        "Cleared inconsistent colour in bull: 0 of 10 judged views retired; bar 3.25, minimum \
         region 9 texels, read from 80 null views of 40 near-identical pairs; noise floors \
         fitted; judged 10 of 10 views: 9 clean, 1 kept whole, 0 retired; flagged 1 view: 1 brighter, 0 darker, 0 \
         mostly chroma; reference view flagged: 1 point (replaced by a view with no flagged \
         texel 1)"
    );
}
