// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of what Track View shows of a point's view-direction term: the line
//! under the header with the term's two numbers or why there is none, the
//! picture it opens, with its marks standing for the rows, and the *View
//! Direction* box, whose tiles are brought to the reference's direction.
//!
//! They run on the calibrated demo scene of the *Colour Correction* tests. The
//! picture's geometry is tested in `term_picture/tests.rs`.

use std::sync::Arc;

use egui::accesskit::Role;
use sfmtool_core::bench::{
    committed_view_direction_term, BenchItem, EditableTrack, MaskedPlaneCellClass, Provenance,
    Stage, StageKind, Verdict,
};
use sfmtool_core::reconstruction::{
    view_direction_in_patch_frame, view_direction_term_range_stops, view_direction_term_size_stops,
    view_direction_term_stops, view_direction_term_values, PointConstraintColumns,
    ViewDirectionTermValue,
};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use super::super::patch::PATCH_RES;
use super::super::table::{ColumnLayout, TILE_SIZE};
use super::super::term_picture::{
    HOVERED_MARK_RADIUS, MARK_FILL, MARK_RADIUS, NOT_IN_STRENGTH, PICTURE_NAME,
};
use super::super::{
    BodyMode, TileColour, TrackBody, TrackBodyResponse, COLOUR_CORRECTION_LABEL,
    VIEW_DIRECTION_LABEL, VIEW_DIRECTION_NO_TERM, VIEW_DIRECTION_WITHOUT_CORRECTION,
};
use super::colour_correction::{
    click_at, colours, drawn_tile, encoded, frames, image_of, on_the_bench, other_than_reference,
    reference_of, reference_reading, rendered_and_common, track,
};
use super::colour_residual::{residual, with_residuals};
use super::masked_plane_cells::{a_state, hover_bullets};
use super::region_reads::Uploaded;
use super::{input, menu_entry_pos, row_y};
use crate::bench::masked_plane_states::{CellRow, MaskedPlaneCells};
use crate::click::{Click, RowClick};
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_direction_terms, with_images_not_calibrated,
};
use crate::state::AppState;
use crate::test_support::FormDriver;

/// The term the tests give their point: exact as `float16`, and large enough
/// that two views differ by many levels.
pub(super) const TERM: [f32; 3] = [1.5, -0.75, 0.5];

/// The point [`on_the_bench`] takes: the demo's first seen in three images.
pub(super) fn point() -> usize {
    let recon = calibrated_demo();
    (0..recon.point_count())
        .find(|&p| recon.point_set.track_image_indices(p).unwrap().len() >= 3)
        .expect("a point seen three times")
}

/// The calibrated demo with [`TERM`] on [`point`].
pub(super) fn termed() -> SfmrReconstruction {
    with_direction_terms(calibrated_demo(), &[(point(), TERM)])
}

/// `recon` in a state that views `point`, as a click on it does.
pub(super) fn viewing(recon: SfmrReconstruction, point: usize) -> (AppState, ReconId) {
    let (mut state, id) = colour_state_of(recon);
    state.select_point(PointRef::new(id, point));
    state.refresh_viewed_track();
    (state, id)
}

/// The line under the header of a frame of `state`, which paints one at most.
fn line(state: &AppState) -> Option<String> {
    let texts = super::painted(
        &mut TrackBody::new(),
        &egui::Context::default(),
        state,
        Vec::new(),
    );
    let mut lines = texts
        .into_iter()
        .filter(|t| t.starts_with("View direction"));
    let line = lines.next();
    assert_eq!(lines.next(), None, "one line");
    line
}

/// The line of a viewed point.
fn viewed_line(recon: SfmrReconstruction, point: usize) -> Option<String> {
    line(&viewing(recon, point).0)
}

/// Core's values of the term of `point` of `recon`, one per observation.
fn values(recon: &SfmrReconstruction, point: usize) -> Vec<Option<ViewDirectionTermValue>> {
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let view = edited.point(point as u32).unwrap();
    let intrinsics = recon.image_set.all_image_intrinsics();
    view_direction_term_values(&recon.image_set, &intrinsics, &view).expect("a term")
}

/// Put `track` in place of the bench's `label`, as a step does.
pub(super) fn install(state: &mut AppState, label: &str, track: EditableTrack) {
    let history = &mut state.scene[0].history;
    let bench = history.current_bench();
    let bench = bench.replace(label, BenchItem::Track(Arc::new(track)));
    history.push_bench(Arc::new(bench.unwrap()), "an edit");
}

/// The bench's track with its patch changed by `change`.
fn with_patch(
    track: &EditableTrack,
    change: impl FnOnce(&mut sfmtool_core::patch::cloud::OrientedPatch),
) -> EditableTrack {
    let mut track = track.clone();
    let Stage::Track(payload) = &mut track.stage else {
        panic!("a track-stage track");
    };
    change(payload.patch_frame.as_mut().expect("a patch frame"));
    track
}

/// A panel driven through a [`FormDriver`], whose widgets are found by name,
/// with the response of its last frame.
pub(super) struct Driven {
    pub(super) panel: TrackBody,
    pub(super) driver: FormDriver,
    response: TrackBodyResponse,
}

impl Driven {
    /// The panel over `state` after two frames, with the picture open.
    pub(super) fn open(state: &AppState) -> Self {
        Self::open_at(state, 1400.0)
    }

    /// [`Self::open`], `width` points wide.
    pub(super) fn open_at(state: &AppState, width: f32) -> Self {
        let mut driven = Self {
            panel: TrackBody::new(),
            driver: FormDriver::new(egui::vec2(width, 900.0)),
            response: TrackBodyResponse::default(),
        };
        driven.panel.term_open = true;
        driven.frame(state, Vec::new());
        driven.frame(state, Vec::new());
        driven
    }

    pub(super) fn frame(&mut self, state: &AppState, events: Vec<egui::Event>) {
        let (panel, response) = (&mut self.panel, &mut self.response);
        self.driver.frame(events, &mut |ui| {
            *response = panel.show(ui, state);
        });
    }

    /// Where the mark of `image` answers the pointer.
    #[track_caller]
    pub(super) fn mark(&self, image: usize) -> egui::Pos2 {
        let start = format!("View direction of image {image} ");
        let mut found = (self.driver.widgets.iter())
            .filter(|w| w.role == Role::Button && w.name.starts_with(&start));
        let mark = found.next().expect("a mark").rect.center();
        assert!(found.next().is_none(), "one mark of image {image}");
        mark
    }

    /// Whether the picture was drawn.
    fn has_picture(&self) -> bool {
        self.driver.widgets.iter().any(|w| w.name == PICTURE_NAME)
    }

    /// Click at `pos` with `modifiers`, and hand back the click's response.
    fn click(
        &mut self,
        state: &AppState,
        pos: egui::Pos2,
        modifiers: egui::Modifiers,
    ) -> TrackBodyResponse {
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers,
        };
        self.frame(state, vec![egui::Event::PointerMoved(pos)]);
        let held = egui::Event::ModifiersChanged(modifiers);
        self.frame(state, vec![held, button(true), button(false)]);
        let response = self.response.clone();
        let released = egui::Event::ModifiersChanged(egui::Modifiers::NONE);
        self.frame(state, vec![released]);
        response
    }

    /// The marks the picture draws: how many filled circles, empty circles,
    /// filled triangles and empty triangles, at a mark's size, how many
    /// marks are drawn at the size of the hovered one, and how many filled
    /// circles are faint.
    pub(super) fn drawn_marks(&mut self, state: &AppState) -> [usize; 6] {
        let mut output = self.driver.ctx.run_ui(input(Vec::new()), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                self.panel.show(ui, state);
            });
        });
        output.textures_delta.clear();
        let mut counts = [0; 6];
        let faint = MARK_FILL.gamma_multiply(NOT_IN_STRENGTH);
        let ink = |stroke: egui::Stroke| stroke.color == MARK_FILL;
        for clipped in &output.shapes {
            match &clipped.shape {
                egui::Shape::Circle(c) if c.radius == HOVERED_MARK_RADIUS => {
                    counts[4] += usize::from(c.fill == MARK_FILL || ink(c.stroke));
                }
                egui::Shape::Circle(c) if c.radius == MARK_RADIUS => {
                    counts[0] += usize::from(c.fill == MARK_FILL);
                    counts[1] += usize::from(ink(c.stroke));
                    counts[5] += usize::from(c.fill == faint);
                }
                egui::Shape::Path(p) if p.closed && p.points.len() == 3 => {
                    let line = matches!(p.stroke.color,
                        egui::epaint::ColorMode::Solid(color) if color == MARK_FILL);
                    counts[2] += usize::from(p.fill == MARK_FILL);
                    counts[3] += usize::from(line);
                }
                _ => {}
            }
        }
        counts
    }
}

/// The line states the size of the point's term and its range over the views,
/// core's two numbers for the stored point, whether the point is viewed or
/// its track on the bench; with no view of a calibrated image it states the
/// size alone.
#[test]
fn the_line_states_the_size_and_the_range_of_the_term() {
    let recon = termed();
    let size = view_direction_term_size_stops(TERM);
    let range = view_direction_term_range_stops(&values(&recon, point())).unwrap();
    assert!(range > 0.1, "the views differ: {range}");
    let expected = format!("View direction: {size:.2} stops, {range:.2} over the views");
    assert_eq!(viewed_line(recon.clone(), point()), Some(expected.clone()));
    let (state, id, label) = on_the_bench(recon.clone());
    assert_eq!(line(&state), Some(expected));

    // An observation turned out leaves the range.
    let track = track(&state, id, &label);
    let mut fewer = (*track).clone();
    let kept = other_than_reference(&track);
    for (o, row) in fewer.observations.iter_mut().enumerate() {
        if o != kept {
            row.verdict = Verdict::Out;
        }
    }
    let mut state = state;
    install(&mut state, &label, fewer);
    let one = format!("View direction: {size:.2} stops, 0.00 over the views");
    assert_eq!(line(&state), Some(one));

    let seen: Vec<usize> = (0..track.observations.len())
        .map(|o| image_of(&track, o))
        .collect();
    let none = with_images_not_calibrated(&recon, &seen);
    assert_eq!(
        viewed_line(none, point()),
        Some(format!("View direction: {size:.2} stops"))
    );
}

/// A point with no term says why, where what the version stores says so.
#[test]
fn a_point_with_no_term_says_why() {
    let other = (0..).find(|&p| p != point()).unwrap();
    let recon = termed();
    let reason = |recon: SfmrReconstruction, point: usize| {
        let line = viewed_line(recon, point).expect("a line");
        line.strip_prefix("View direction: no term")
            .map(str::to_string)
    };
    let views = |p: usize| recon.point_set.track_image_indices(p).unwrap().len();
    let few = (0..recon.point_count())
        .find(|&p| p != point() && views(p) < 4)
        .expect("a point of fewer than 4 views");
    assert_eq!(
        reason(recon.clone(), few),
        Some(format!(
            ", {} views of calibrated images, where a calibration asks 4",
            views(few)
        ))
    );

    let mut infinite = calibrated_demo().clone();
    let stored = &mut infinite.point_set.points[other];
    stored.position = nalgebra::Point3::from(stored.position.coords.normalize());
    stored.w = 0.0;
    infinite.rebuild_derived_fields();
    assert_eq!(
        reason(infinite, other),
        Some(", a point at infinity".to_string())
    );

    let bare = crate::test_support::demo_scene().recon.clone();
    assert_eq!(
        reason(bare, other),
        Some(", no calibrated image".to_string())
    );

    let mut flat = calibrated_demo().clone();
    for column in [
        &mut flat.point_set.patch_u_halfvec_xyz,
        &mut flat.point_set.patch_v_halfvec_xyz,
    ] {
        column.as_mut().unwrap().row_mut(other).fill(0.0);
    }
    flat.rebuild_derived_fields();
    assert_eq!(reason(flat, other), Some(", no patch normal".to_string()));

    let mut held = calibrated_demo().clone();
    let mut constraints = PointConstraintColumns::all_free(held.point_count());
    constraints.point_constraints[other] = sfmtool_sfmr_format::POINT_CONSTRAINT_HELD;
    held.point_set.point_constraints = Some(constraints);
    assert_eq!(
        reason(held, other),
        Some(", a constraint holds the point".to_string())
    );

    // A calibration that fitted no terms states no number of views, and
    // nothing stored says why this point has none.
    assert_eq!(
        reason(calibrated_demo().clone(), other),
        Some(String::new())
    );
}

/// A finite track whose stored point is at infinity, or has no patch normal,
/// says that of the point, and not that a constraint holds it, which it says
/// only of a point with one.
#[test]
fn a_track_changed_from_its_stored_point_says_what_the_point_is() {
    let base = calibrated_demo().clone();
    let (state, id, label) = on_the_bench(base.clone());
    let finite = (*track(&state, id, &label)).clone();
    let shown = |recon: SfmrReconstruction| {
        let (mut state, id) = colour_state_of(recon);
        let label = state
            .put_point_on_bench(PointRef::new(id, point()), None)
            .expect("a live point");
        install(&mut state, &label, finite.clone());
        line(&state).unwrap()
    };

    let mut infinite = base.clone();
    let stored = &mut infinite.point_set.points[point()];
    stored.position = nalgebra::Point3::from(stored.position.coords.normalize());
    stored.w = 0.0;
    infinite.rebuild_derived_fields();
    assert_eq!(
        shown(infinite),
        "View direction: no term, the stored point is at infinity"
    );

    let mut flat = base.clone();
    for column in [
        &mut flat.point_set.patch_u_halfvec_xyz,
        &mut flat.point_set.patch_v_halfvec_xyz,
    ] {
        column.as_mut().unwrap().row_mut(point()).fill(0.0);
    }
    flat.rebuild_derived_fields();
    assert_eq!(
        shown(flat),
        "View direction: no term, the stored point has no patch normal"
    );

    let mut held = base;
    let mut constraints = PointConstraintColumns::all_free(held.point_count());
    constraints.point_constraints[point()] = sfmtool_sfmr_format::POINT_CONSTRAINT_RANGED;
    held.point_set.point_constraints = Some(constraints);
    assert_eq!(
        shown(held),
        "View direction: no term, a constraint holds the point"
    );
}

/// While a track is edited the term is the one a commit would write: turned
/// with the patch, dropped by a change of its size and by a track that takes
/// another point's sighting, and none for a track that is not a point.
#[test]
fn an_edited_track_shows_the_term_a_commit_would_write() {
    let (state, id, label) = on_the_bench(termed());
    let mut state = state;
    let put = track(&state, id, &label);
    let shown = |state: &AppState| {
        let driven = Driven::open(state);
        let view = driven.panel.term_view().expect("the track stage").clone();
        assert!(driven.driver.paints(&view.line));
        (view.term, view.line.clone())
    };
    let before = line(&state).unwrap();
    assert_eq!(shown(&state), (Some(TERM), before.clone()));

    // A quarter turn about the normal: what was along `u` is along `-v`.
    let turned = with_patch(&put, |patch| {
        (patch.u_axis, patch.v_axis) = (patch.v_axis, -patch.u_axis);
    });
    install(&mut state, &label, turned.clone());
    let (term, after) = shown(&state);
    let edited = state.scene[0].edited();
    assert_eq!(term, committed_view_direction_term(edited, &turned));
    let term = term.expect("a turn keeps the term");
    let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
    assert!(
        near(term[0], TERM[1]) && near(term[1], -TERM[0]) && near(term[2], TERM[2]),
        "{term:?}"
    );
    assert_eq!(after, before, "the patch is as bright from every view");

    let grown = with_patch(&put, |patch| {
        patch.half_extent = patch.half_extent.map(|h| h * 2.0);
    });
    let dropped = "View direction: no term, a commit of the edited track drops it";
    install(&mut state, &label, grown);
    assert_eq!(shown(&state), (None, dropped.to_string()));

    let mut merged = (*put).clone();
    let other = u32::from(point() == 0);
    merged.observations[0].provenance = Provenance::Point { point: other };
    install(&mut state, &label, merged);
    assert_eq!(shown(&state), (None, dropped.to_string()));

    let mut new = (*put).clone();
    new.origin = None;
    install(&mut state, &label, new);
    let line = "View direction: no term, a track that is not a point yet";
    assert_eq!(shown(&state), (None, line.to_string()));
}

/// The picture is closed at first. A click on the line opens it, it stays open
/// for another point, one with no term included, and a second click closes it.
/// The line of a point at infinity opens none, and a cluster has no line.
#[test]
fn the_line_opens_the_picture_and_keeps_it_open() {
    let other = (0..).find(|&p| p != point()).unwrap();
    let mut recon = termed();
    let far = (0..).find(|&p| p != point() && p != other).unwrap();
    let stored = &mut recon.point_set.points[far];
    stored.position = nalgebra::Point3::from(stored.position.coords.normalize());
    stored.w = 0.0;
    recon.rebuild_derived_fields();
    let (mut state, id) = viewing(recon, point());
    let mut driven = Driven::open(&state);
    driven.panel = TrackBody::new();
    driven.frame(&state, Vec::new());
    driven.frame(&state, Vec::new());
    assert!(!driven.has_picture(), "closed at first");
    let press = |driven: &mut Driven, state: &AppState| {
        let line = driven.panel.term_view().unwrap().line.clone();
        let at = driven.driver.the(Role::DisclosureTriangle, &line).rect;
        driven.click(state, at.center(), egui::Modifiers::NONE);
        // The picture unfolds over a few frames.
        for _ in 0..20 {
            driven.frame(state, Vec::new());
        }
    };
    press(&mut driven, &state);
    assert!(driven.has_picture(), "a click opens it");

    let view = |driven: &mut Driven, state: &mut AppState, point: usize| {
        state.select_point(PointRef::new(id, point));
        state.refresh_viewed_track();
        driven.frame(state, Vec::new());
        driven.frame(state, Vec::new());
    };
    view(&mut driven, &mut state, other);
    assert_eq!(driven.panel.term_view().unwrap().term, None);
    assert!(driven.has_picture(), "a point with no term has the picture");
    view(&mut driven, &mut state, far);
    assert!(driven.driver.paints("a point at infinity"));
    assert!(!driven.has_picture(), "a point at infinity has none");
    view(&mut driven, &mut state, point());
    assert!(driven.has_picture(), "still open");
    press(&mut driven, &state);
    assert!(!driven.has_picture(), "a second click closes it");

    let (mut state, id, label) = on_the_bench(termed());
    assert!(line(&state).is_some());
    state
        .start_bench_stage(id, &label, StageKind::Cluster)
        .expect("not refused");
    state.finish_background_tasks();
    assert_eq!(track(&state, id, &label).stage_kind(), StageKind::Cluster);
    assert_eq!(line(&state), None, "a cluster has no line");
}

/// A view of a calibrated image is a filled circle, one of an image that is
/// not calibrated an empty one, and one from behind the patch a triangle.
#[test]
fn a_marks_shape_says_what_its_view_is() {
    let (state, id, label) = on_the_bench(termed());
    let put = track(&state, id, &label);
    let rows = put.observations.len();
    let uncalibrated = image_of(&put, other_than_reference(&put));
    let recon = with_images_not_calibrated(&termed(), &[uncalibrated]);
    let (state, _) = viewing(recon.clone(), point());
    let drawn = Driven::open(&state).drawn_marks(&state);
    assert_eq!(drawn, [rows - 1, 1, 0, 0, 0, 0]);

    // The patch turned over: every camera is behind it.
    let (mut state, id, label) = on_the_bench(recon);
    let over = with_patch(&track(&state, id, &label), |patch| {
        patch.u_axis = -patch.u_axis;
    });
    install(&mut state, &label, over);
    let drawn = Driven::open(&state).drawn_marks(&state);
    assert_eq!(drawn, [0, 0, rows - 1, 1, 0, 0]);

    // The mark of the image hovered in any panel is drawn larger.
    let (mut state, id) = viewing(termed(), point());
    state.hovered_image = Some(ImageRef::new(id, uncalibrated));
    let drawn = Driven::open(&state).drawn_marks(&state);
    assert_eq!(drawn, [rows - 1, 0, 0, 0, 1, 0]);

    // The mark of a row that is out is drawn fainter.
    let (mut state, _, label) = on_the_bench(termed());
    let mut out = (*put).clone();
    out.observations[other_than_reference(&put)].verdict = Verdict::Out;
    install(&mut state, &label, out);
    let drawn = Driven::open(&state).drawn_marks(&state);
    assert_eq!(drawn, [rows - 1, 0, 0, 0, 0, 1]);
}

/// Each mark is placed by the direction core gives for the row's keypoint as
/// it stands: `u` to the right and `v` up from the picture's centre, 72 points
/// for 90 degrees. A tile's gain reads the same direction.
#[test]
fn a_mark_is_placed_by_its_rows_keypoint() {
    let (mut state, id, label) = on_the_bench(termed());
    let mut moved = (*track(&state, id, &label)).clone();
    for (o, row) in moved.observations.iter_mut().enumerate() {
        let measured = row.track.as_mut().expect("a measured row");
        let [x, y] = measured.keypoint.expect("a keypoint");
        // Each by its own amount, so that no two rows' moves cancel.
        measured.keypoint = Some([x + 60.0, y - 40.0 - 25.0 * o as f32]);
    }
    install(&mut state, &label, moved.clone());
    let recon = state.node(id).unwrap().recon();
    let patch = moved.track().unwrap().patch_frame.as_ref().unwrap();
    let direction = |o: usize, keypoint| {
        let image = image_of(&moved, o);
        let camera = recon.image_set.image_intrinsics(image);
        view_direction_in_patch_frame(&recon.image_set, &camera, patch, image, keypoint).unwrap()
    };
    let place = |[u, v, n]: [f64; 3]| {
        let radius = 72.0 * n.acos().to_degrees() / 90.0;
        egui::vec2(
            (radius * u / u.hypot(v)) as f32,
            (-radius * v / u.hypot(v)) as f32,
        )
    };
    let driven = Driven::open(&state);
    let centre = driven.driver.the(Role::Image, PICTURE_NAME).rect.center();
    let view = driven.panel.term_view().unwrap();
    let reference = reference_of(&moved);
    let stops = |o: usize| {
        let term = view.term.expect("a term");
        view_direction_term_stops(term, direction(o, moved.observations[o].site()))
    };
    for o in 0..moved.observations.len() {
        let expected = place(direction(o, moved.observations[o].site()));
        assert!(expected.y.abs() > 2.0, "row {o} is off the u axis");
        let unmoved = place(direction(o, None));
        assert!((expected - unmoved).length() > 1.0, "row {o} is moved");
        let at = driven.mark(image_of(&moved, o)) - centre;
        assert!(
            (at - expected).length() < 0.1,
            "row {o}: {at:?}, not {expected:?}"
        );
        let gain = f64::from(view.tile_gain(o, reference).unwrap());
        let of_core = (stops(reference) - stops(o)).exp2();
        assert!((gain / of_core - 1.0).abs() < 1e-5, "{gain}, not {of_core}");
    }
}

/// A line cut short with an ellipsis, with a term or without one, has the
/// whole of it as its hover text, and one with room for all of it has none.
#[test]
fn a_cut_line_is_whole_in_its_hover() {
    for recon in [termed(), calibrated_demo().clone()] {
        let (mut state, id, label) = on_the_bench(recon.clone());
        if recon.point_set.view_direction_term(point()).is_none() {
            // A line of a reason, which is longer.
            let mut new = (*track(&state, id, &label)).clone();
            new.origin = None;
            install(&mut state, &label, new);
        }
        for (width, tooltips) in [(210.0, 1), (1400.0, 0)] {
            let mut driven = Driven::open_at(&state, width);
            let line = driven.panel.term_view().unwrap().line.clone();
            let at = driven.driver.the(Role::DisclosureTriangle, &line).rect;
            assert!(at.width() <= width);
            let whole = |driven: &Driven| {
                let texts = driven.driver.texts.iter();
                texts.filter(|text| text.contains(&line)).count()
            };
            let before = whole(&driven);
            for _ in 0..3 {
                driven.frame(&state, vec![egui::Event::PointerMoved(at.center())]);
            }
            assert_eq!(whole(&driven), before + tooltips, "{line} at {width}");
        }
    }
}

/// With a term and no view of a calibrated image the scale's zero is the
/// term's, there being no mean.
#[test]
fn the_scale_names_a_mean_only_where_there_is_one() {
    let (state, id) = viewing(termed(), point());
    let mean = "0, the mean of the views";
    assert!(Driven::open(&state).driver.paints(mean));
    let recon = state.node(id).unwrap().recon();
    let seen = recon.point_set.track_image_indices(point()).unwrap();
    let none = with_images_not_calibrated(recon, &seen);
    let (state, _) = viewing(none, point());
    let driven = Driven::open(&state);
    assert!(driven.driver.paints("0, the term's zero"));
    assert!(!driven.driver.paints("mean"));
}

/// Each text of the scale is on one line at every width of the panel, clear of
/// the picture and of the others, in both modes and with a mean or without. The
/// scale is beside the picture where there is room and below it where there is
/// not. No text goes past the panel's edge, or past the picture's in a panel
/// narrower than the picture.
#[test]
fn the_scales_texts_are_whole_at_every_width() {
    let (state, id) = viewing(termed(), point());
    let recon = state.node(id).unwrap().recon();
    let seen = recon.point_set.track_image_indices(point()).unwrap();
    let none = with_images_not_calibrated(recon, &seen);
    let (without_mean, _) = viewing(none, point());
    for (state, zero) in [
        (state, "0, the mean of the views"),
        (on_the_bench(termed()).0, "0, the mean of the views"),
        (without_mean, "0, the term's zero"),
    ] {
        let mut driven = Driven::open(&state);
        let mut placed = Vec::new();
        for width in [150.0, 177.0, 246.0, 330.0, 345.0, 1400.0] {
            driven.driver.size.x = width;
            driven.frame(&state, Vec::new());
            driven.frame(&state, Vec::new());
            let picture = driven.driver.the(Role::Image, PICTURE_NAME).rect;
            let texts = driven.driver.widgets.iter().filter(|w| {
                w.role == Role::Label && (w.name == zero || w.name.ends_with(" stops"))
            });
            let rects: Vec<_> = texts.map(|w| w.rect).collect();
            assert_eq!(rects.len(), 3, "{rects:?} at {width}");
            let edge = picture.right().max(width - 8.0);
            let row = driven.driver.ctx.global_style().text_styles[&egui::TextStyle::Body].size;
            for (k, rect) in rects.iter().enumerate() {
                assert!(rect.height() < 2.0 * row, "{rect:?} at {width}");
                assert!(rect.right() <= edge, "{rect:?} at {width}");
                assert!(rect.top() >= picture.top(), "{rect:?} at {width}");
                assert!(!rect.intersects(picture), "{rect:?} at {width}");
                for other in &rects[..k] {
                    assert!(!rect.intersects(*other), "{rect:?}, {other:?} at {width}");
                }
            }
            placed.push(rects[0].left() > picture.right());
        }
        assert!(placed.is_sorted(), "below, then beside: {placed:?}");
        assert!(!placed[0] && placed[placed.len() - 1], "{placed:?}");
    }
}

/// The pointer on a mark reports its image as hovered, which highlights its
/// row, and shows the image's name, the viewing angle and the prediction.
#[test]
fn the_pointer_on_a_mark_is_on_its_image() {
    let (state, id) = viewing(termed(), point());
    let recon = state.node(id).unwrap().recon();
    let images = recon.point_set.track_image_indices(point()).unwrap();
    let mut driven = Driven::open(&state);
    assert_eq!(driven.response.hovered_image, None);
    let stops = values(recon, point());
    let mean = stops.iter().flatten().map(|v| v.stops).sum::<f64>() / stops.len() as f64;
    for (k, &image) in images.iter().enumerate() {
        let at = driven.mark(image);
        for _ in 0..3 {
            driven.frame(&state, vec![egui::Event::PointerMoved(at)]);
        }
        assert_eq!(driven.response.hovered_image, Some(image));
        assert!(driven.driver.paints(&recon.image_set.images[image].name));
        assert!(driven.driver.paints("Viewing angle: "));
        let predicted = stops[k].unwrap().stops - mean;
        let sign = if predicted < 0.0 { '\u{2212}' } else { '+' };
        assert!(predicted.abs() > 0.005, "a value with a sign");
        let line = format!("Predicted: {sign}{:.2} stops", predicted.abs());
        assert!(
            driven.driver.paints(&line),
            "{line}: {:?}",
            driven.driver.texts
        );
    }
}

/// A click on a mark is a click on its row: in Viewed mode it selects or, with
/// Ctrl, toggles the image and asks for the observation, and a double-click
/// enters camera view; in Edited mode it picks the row or, with Ctrl, adds it.
#[test]
fn a_click_on_a_mark_is_a_click_on_its_row() {
    let ctrl = egui::Modifiers::COMMAND;
    let (state, id) = viewing(termed(), point());
    let recon = state.node(id).unwrap().recon();
    let images = recon.point_set.track_image_indices(point()).unwrap();
    let image = images[1];
    let mut driven = Driven::open(&state);
    let at = driven.mark(image);
    // The row at the same image, clicked, says what a click on it does.
    let mut row = None;
    for step in 0..90 {
        let pos = egui::pos2(700.0, 895.0 - 10.0 * step as f32);
        driven.frame(&state, vec![egui::Event::PointerMoved(pos)]);
        if driven.response.hovered_image == Some(image) {
            row = Some(pos);
            break;
        }
    }
    let row = row.expect("the image's row");
    assert!(row.y > at.y, "a row, not the mark");
    for (modifiers, click) in [
        (egui::Modifiers::NONE, Click::Select),
        (ctrl, Click::Toggle),
    ] {
        let of_row = Driven::open(&state).click(&state, row, modifiers);
        let of_mark = Driven::open(&state).click(&state, at, modifiers);
        assert_eq!(of_mark.select_image, Some(image));
        assert_eq!(of_mark.click, click);
        assert!(of_mark.reveal_feature.is_some());
        assert_eq!(of_mark, of_row);
    }
    let mut twice = Driven::open(&state);
    twice.click(&state, at, egui::Modifiers::NONE);
    let second = twice.click(&state, at, egui::Modifiers::NONE);
    assert_eq!(second.request_camera_view, Some(image));

    let (state, id, label) = on_the_bench(termed());
    let track = track(&state, id, &label);
    let observation = (0..track.observations.len())
        .find(|&o| image_of(&track, o) == image)
        .unwrap();
    let at = Driven::open(&state).mark(image);
    for (modifiers, click) in [
        (egui::Modifiers::NONE, RowClick::Select),
        (ctrl, RowClick::Toggle),
        // A mark is in no order, so it takes no range (G12).
        (egui::Modifiers::SHIFT, RowClick::Select),
    ] {
        let response = Driven::open(&state).click(&state, at, modifiers);
        assert_eq!(response.select_image, Some(image));
        let pick = response.pick_row.expect("a row picked");
        assert_eq!((pick.observation, pick.click), (observation, click));
    }
}

/// The *View Direction* box takes a click only while *Colour Correction* is
/// ticked and the track has a term, and says which is missing. It starts clear
/// and keeps what it holds while it is greyed.
#[test]
fn the_box_needs_colour_correction_and_a_term() {
    let (state, id, label) = on_the_bench(termed());
    let recon = state.node(id).unwrap().recon();
    let track = track(&state, id, &label);
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(!panel.view_direction, "the box starts clear");
    let at = menu_entry_pos(&mut panel, &ctx, &state, VIEW_DIRECTION_LABEL);
    click_at(&mut panel, &ctx, &state, at, &mut uploaded);
    assert!(!panel.view_direction, "a greyed box took the click");
    assert_eq!(
        panel.view_direction_refusal(recon, &track),
        Some(VIEW_DIRECTION_WITHOUT_CORRECTION)
    );
    let correction = menu_entry_pos(&mut panel, &ctx, &state, COLOUR_CORRECTION_LABEL);
    click_at(&mut panel, &ctx, &state, correction, &mut uploaded);
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert_eq!(panel.view_direction_refusal(recon, &track), None);
    click_at(&mut panel, &ctx, &state, at, &mut uploaded);
    assert!(panel.view_direction, "a click ticks the box");
    click_at(&mut panel, &ctx, &state, correction, &mut uploaded);
    assert!(panel.view_direction, "kept while greyed");
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));

    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let recon = state.node(id).unwrap().recon();
    let track = self::track(&state, id, &label);
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    frames(&mut panel, &ctx, &state, &mut Uploaded::new());
    let at = menu_entry_pos(&mut panel, &ctx, &state, VIEW_DIRECTION_LABEL);
    click_at(&mut panel, &ctx, &state, at, &mut Uploaded::new());
    assert!(!panel.view_direction, "a greyed box took the click");
    assert_eq!(
        panel.view_direction_refusal(recon, &track),
        Some(VIEW_DIRECTION_NO_TERM)
    );
}

/// With both boxes ticked each corrected tile is what *Colour Correction*
/// draws with its light multiplied, in the common colour space, by
/// `2^(b · (d_ref − d_j))` of core's values, on the very frame of the click;
/// the reference's row and that of an image that is not calibrated are drawn
/// as they were; the hover view's middle is the tile; no reading or verdict
/// changes; and another term maps the tiles again.
#[test]
fn the_box_brings_each_tile_to_the_references_direction() {
    let base = termed();
    let (state, id, label) = on_the_bench(base.clone());
    let uncalibrated = {
        let track = track(&state, id, &label);
        image_of(&track, other_than_reference(&track))
    };
    let recon = with_images_not_calibrated(&base, &[uncalibrated]);
    let stops = values(&recon, point());
    let (mut state, id, label) = on_the_bench(recon.clone());
    let track = track(&state, id, &label);
    let reference = reference_of(&track);
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let without: Vec<egui::ColorImage> = (0..track.observations.len())
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    let mut rows = panel.rows().to_vec();
    let at = menu_entry_pos(&mut panel, &ctx, &state, VIEW_DIRECTION_LABEL);
    click_at(&mut panel, &ctx, &state, at, &mut uploaded);

    let check = |panel: &TrackBody, uploaded: &Uploaded, state: &AppState, scale: f64| {
        let recon = state.node(id).unwrap().recon();
        let (record, positions) = reference_reading(recon, &track);
        let mut corrected = 0;
        for o in 0..track.observations.len() {
            let drawn = drawn_tile(panel, uploaded, o);
            if o == reference || image_of(&track, o) == uncalibrated {
                assert!(*drawn == without[o], "row {o} is drawn as rendered");
                continue;
            }
            assert_eq!(colours(panel)[o], TileColour::CorrectedToReferenceDirection);
            let (rendered, common) = rendered_and_common(state, id, &track, o);
            let difference = stops[reference].unwrap().stops - stops[o].unwrap().stops;
            assert!(difference.abs() > 0.1, "row {o}: {difference} stops");
            let gain = (scale * difference).exp2() as f32;
            let expected = encoded(&common.expect("calibrated"), &rendered, |k, linear| {
                record.from_common_linear(linear.map(|c| gain * c), positions[k])
            });
            assert!(*drawn == expected, "row {o} is not at the gain {gain}");
            assert!(*drawn != without[o], "row {o} did not change");
            corrected += 1;
        }
        assert!(corrected >= 1);
    };
    check(&panel, &uploaded, &state, 1.0);
    for row in &mut rows {
        if row.tile_colour == TileColour::Corrected {
            row.tile_colour = TileColour::CorrectedToReferenceDirection;
        }
    }
    assert_eq!(panel.rows(), rows, "only the drawing changes");

    // The hover view of a tile, in the same light: its middle is the tile.
    let o = (0..track.observations.len())
        .find(|&o| o != reference && image_of(&track, o) != uncalibrated)
        .unwrap();
    let node_recon = state.node(id).unwrap().recon();
    let reference_colour = panel.correction_reference(node_recon, &track).unwrap();
    let correction = super::super::row_correction(
        node_recon,
        &track,
        o,
        reference_colour,
        panel.term_in_effect(),
    )
    .unwrap();
    let photograph = state.cached_photograph(id, image_of(&track, o)).unwrap();
    let context = super::super::tile::corrected_context(
        node_recon,
        &track,
        o,
        None,
        &photograph,
        &super::pool(),
        &correction,
    )
    .unwrap()
    .unwrap();
    let (wide, side) = (context.image.resolution()[0], PATCH_RES as usize);
    let first = (wide - side) / 2;
    let tile = drawn_tile(&panel, &uploaded, o);
    for (y, x) in [(0, 0), (side / 2, side / 2), (side - 1, side - 1)] {
        assert_eq!(
            context.image.pixels()[(first + y) * wide + first + x],
            tile.pixels()[y * side + x]
        );
    }

    // Half the term, with the track, the model's records and the reference
    // as they were.
    let half = with_direction_terms(&recon, &[(point(), TERM.map(|b| b / 2.0))]);
    state.scene[0].history.push(
        EditedReconstruction::new(Arc::new(half)),
        crate::document::PointMap::Removed(Vec::new()),
        "another term",
    );
    assert!(Arc::ptr_eq(&self::track(&state, id, &label), &track));
    frames(&mut panel, &ctx, &state, &mut uploaded);
    check(&panel, &uploaded, &state, 0.5);
}

/// A row's *Heights* cell draws no photograph, so *Colour Correction* and
/// *View Direction* leave its marks as they are. Its hover view is the
/// tile's, in the light the tile is drawn in, and says so.
#[test]
fn the_heights_marks_keep_their_colours_and_their_hover_view_is_the_tiles() {
    let (mut state, id, label) = on_the_bench(termed());
    let track = track(&state, id, &label);
    let row = other_than_reference(&track);
    let keypoint = track.observations[row].site().expect("a keypoint");
    let at = keypoint.map(|c| c as f32);
    // The middle cell is above the plane, and the one beside it below.
    let mut heights = [0.0; 9];
    (heights[4], heights[5]) = (0.2, -0.2);
    let mut positions = vec![[f32::NAN; 2]; 9];
    (positions[4], positions[5]) = (at, [at[0] + 1.0, at[1]]);
    let cells = MaskedPlaneCells {
        state: a_state([MaskedPlaneCellClass::Member; 9], heights),
        rows: vec![CellRow {
            image: track.observations[row].image,
            keypoint: Some(keypoint),
            positions,
        }],
    };
    (state.masked_plane_states).keep(id, &label, &track, Some(cells.clone()));

    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    ctx.all_styles_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.tooltip_grace_time = 0.0;
    });
    frames(&mut panel, &ctx, &state, &mut Uploaded::new());
    let y = row_y(&mut panel, &ctx, &state, image_of(&track, row));
    let x = ColumnLayout::new(BodyMode::Edited).heights_x().unwrap();
    let cell = egui::pos2(x + TILE_SIZE / 2.0 + 8.0, y + 20.0);
    // The discs drawn in the row's *Heights* cell.
    let discs =
        |panel: &mut TrackBody, state: &AppState| -> Vec<(egui::Pos2, f32, egui::Color32)> {
            let mut output = ctx.run_ui(input(Vec::new()), |ui| {
                panel.show(ui, state);
            });
            output.textures_delta.clear();
            (output.shapes.iter())
                .filter(|s| s.clip_rect.contains(cell) && s.clip_rect.width() < TILE_SIZE + 1.0)
                .filter_map(|s| match &s.shape {
                    egui::Shape::Circle(c) => Some((c.center, c.radius, c.fill)),
                    _ => None,
                })
                .collect()
        };
    let before = discs(&mut panel, &state);
    assert_eq!(before.len(), 2, "a disc per matched cell: {before:?}");
    assert_ne!(before[0].2, before[1].2, "red above the plane, blue below");

    panel.colour_correction = true;
    panel.view_direction = true;
    frames(&mut panel, &ctx, &state, &mut Uploaded::new());
    assert_eq!(
        colours(&panel)[row],
        TileColour::CorrectedToReferenceDirection
    );
    assert_eq!(discs(&mut panel, &state), before);

    let bullets = hover_bullets(&mut panel, &ctx, &state, cell);
    let of_cells = panel.cell_marks(row).expect("the row's marks").caption();
    let of_colour = TileColour::CorrectedToReferenceDirection.caption().unwrap();
    for bullet in [of_cells.as_str(), of_colour] {
        assert!(bullets.iter().any(|b| b == bullet), "{bullet}: {bullets:?}");
    }
    assert!(matches!(
        panel.corrected_contexts.get(&(row, true)),
        Some(Some(_))
    ));
    assert!(panel.contexts.is_empty(), "the hover view as rendered");

    // A colour residual fills the row's mark in the picture and not these.
    let residual = with_residuals(&track, &[residual(0.9, 0.07); 3]);
    install(&mut state, &label, residual);
    let track = self::track(&state, id, &label);
    (state.masked_plane_states).keep(id, &label, &track, Some(cells));
    frames(&mut panel, &ctx, &state, &mut Uploaded::new());
    let of_row = panel.rows().iter().find(|r| r.observation == row).unwrap();
    assert!(of_row.colour.text.starts_with("+0.90"));
    assert_eq!(discs(&mut panel, &state), before);
}

/// A click on a mark whose row is below the panel selects the image and leaves
/// the table where it is.
#[test]
fn a_click_on_a_mark_does_not_scroll_the_table() {
    let (mut state, id) = viewing(termed(), point());
    let recon = state.node(id).unwrap().recon();
    let images = recon.point_set.track_image_indices(point()).unwrap();
    let image = *images.iter().max().unwrap();
    let mut driven = Driven {
        panel: TrackBody::new(),
        driver: FormDriver::new(egui::vec2(1400.0, 480.0)),
        response: TrackBodyResponse::default(),
    };
    driven.panel.term_open = true;
    driven.frame(&state, Vec::new());
    driven.frame(&state, Vec::new());
    let at = driven.mark(image);
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    driven.frame(&state, vec![egui::Event::PointerMoved(at)]);
    driven.frame(&state, vec![button(true), button(false)]);
    // Selected before the next frame, as the dock does.
    let response = driven.response.clone();
    assert_eq!(response.select_image, Some(image));
    state.select_image(Some(ImageRef::new(id, image)));
    for _ in 0..3 {
        driven.frame(&state, Vec::new());
    }
    assert_eq!(driven.panel.scroll_offset.y, 0.0);
    // Selected in another panel, the same image scrolls to its row.
    state.select_image(None);
    driven.frame(&state, Vec::new());
    state.select_image(Some(ImageRef::new(id, image)));
    driven.frame(&state, Vec::new());
    assert!(driven.panel.scroll_offset.y > 0.0);
}
