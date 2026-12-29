// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the colour residual in Track View: the *Colour* column's cells,
//! their hover texts and the order the column puts the rows in, and the marks
//! of the view-direction term's picture, which the residual fills.
//!
//! They run on the calibrated demo scene of the *Colour Correction* tests. The
//! residual is core's, tested there; what a mark works out is tested in
//! `term_picture/tests.rs`.

use std::sync::Arc;

use sfmtool_core::bench::{EditableTrack, StageKind, Verdict};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::reconstruction::colour_model::{srgb_decode, srgb_encode};
use sfmtool_core::reconstruction::inconsistent_colour::{ColourResidual, NoColourResidualReason};
use sfmtool_core::reconstruction::{view_direction_in_patch_frame, view_direction_term_stops};

use super::super::colour_residual::{colour_cell, shows_readings};
use super::super::table::{SortColumn, TableSort};
use super::super::term_picture::{
    largest_shade, shade_colour, TermView, MARK_FILL, MARK_RADIUS, NOT_IN_STRENGTH,
};
use super::super::{BodyMode, TrackBody};
use super::colour_correction::{image_of, on_the_bench, other_than_reference, track};
use super::view_direction::{install, point, termed, viewing, Driven, TERM};
use super::{at_pointer, input, row_y, run_frame};
use crate::bench::live::Evaluation;
use crate::scene::ReconId;
use crate::state::edits::colour_model_tests::{calibrated_demo, exposed_photograph};
use crate::state::AppState;

pub(super) type Residual = Option<Result<ColourResidual, NoColourResidualReason>>;

/// A residual of `level ± uncertainty` stops, over 5 views.
pub(super) fn residual(level: f32, uncertainty: f32) -> Residual {
    Some(Ok(ColourResidual {
        stops_rgb: [level + 0.03, level - 0.01, level - 0.02],
        level_stops: level,
        chroma_stops: 0.03,
        level_uncertainty_stops: uncertainty,
        chroma_uncertainty_stops: 0.05,
        read_texels: 576,
        view_count: 5,
    }))
}

/// `track` with `residuals` on its first rows and none read on the others.
pub(super) fn with_residuals(track: &EditableTrack, residuals: &[Residual]) -> EditableTrack {
    let mut track = track.clone();
    for (o, row) in track.observations.iter_mut().enumerate() {
        let measured = row.track.as_mut().expect("a measured row");
        measured.colour_residual = residuals.get(o).copied().flatten();
    }
    track
}

/// `photograph` with its light times `2^stops`.
fn brighter(photograph: &ImageU8, stops: f32) -> ImageU8 {
    let data = (photograph.data().iter())
        .map(|&v| {
            srgb_encode(srgb_decode(v) * stops.exp2())
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect();
    ImageU8::new(
        photograph.width(),
        photograph.height(),
        photograph.channels(),
        data,
    )
    .unwrap()
}

/// A frame of `state` and what it printed in the *Colour* cells, by
/// observation.
fn cells(panel: &mut TrackBody, ctx: &egui::Context, state: &AppState) -> Vec<String> {
    run_frame(panel, ctx, state);
    let mut rows: Vec<_> = panel.rows().iter().collect();
    rows.sort_by_key(|row| row.observation);
    rows.iter().map(|row| row.colour.text.clone()).collect()
}

/// The hover text of the *Colour* cell of `observation`, as drawn last.
fn hover(panel: &TrackBody, observation: usize) -> Option<String> {
    let mut rows = panel.rows().iter();
    let row = rows.find(|row| row.observation == observation).unwrap();
    row.colour.hover.clone()
}

/// The residuals `track` carries, by observation.
fn carried(state: &AppState, id: ReconId, label: &str) -> Vec<Residual> {
    (track(state, id, label).observations.iter())
        .map(|row| row.track.as_ref().and_then(|m| m.colour_residual))
        .collect()
}

/// The live evaluation reads the residuals of the track as it stands: a
/// photograph a stop brighter than its record says is about a stop above the
/// prediction and the others near it, and a row turned out is no longer among
/// the views the others are compared with.
#[test]
fn the_evaluation_reads_the_residuals_of_the_track_as_it_stands() {
    let (mut state, id, label) = on_the_bench(calibrated_demo().clone());
    let (mut panel, ctx) = (TrackBody::new(), egui::Context::default());
    let put = track(&state, id, &label);
    let count = put.observations.len();
    assert!(count >= 3, "{count}");
    assert_eq!(cells(&mut panel, &ctx, &state), vec!["-"; count]);
    let unread = hover(&panel, 0).expect("a hover text");
    assert!(unread.contains("not been read"), "{unread}");

    let row = other_than_reference(&put);
    let image = image_of(&put, row);
    state.insert_photograph(id, image, brighter(&exposed_photograph(image), 1.0));
    state.settle_bench_evaluation();
    let read = carried(&state, id, &label);
    for (o, residual) in read.iter().enumerate() {
        let residual = residual.expect("read").expect("a residual");
        assert_eq!(residual.view_count as usize, count, "row {o}");
        let expected = if o == row { 0.8..1.2 } else { -0.3..0.3 };
        assert!(
            expected.contains(&residual.level_stops),
            "row {o}: {residual:?}"
        );
    }
    let texts = cells(&mut panel, &ctx, &state);
    assert!(texts[row].starts_with('+'), "{texts:?}");

    let verdict = Verdict::Out;
    state.set_bench_verdict(id, &label, row, verdict).unwrap();
    state.settle_bench_evaluation();
    let after = carried(&state, id, &label);
    for (o, residual) in after.iter().enumerate() {
        let residual = residual.expect("read").expect("a residual");
        assert_eq!(residual.view_count as usize, count - 1, "row {o}");
    }
    cells(&mut panel, &ctx, &state);
    let of_out = hover(&panel, row).unwrap();
    assert!(of_out.contains("is not among them"), "{of_out}");
}

/// A cell prints the level with its sign over the chroma, each with its
/// uncertainty, inside its column, and its hover text the channels and the
/// number of views.
#[test]
fn a_cell_prints_the_level_over_the_chroma() {
    let (mut state, id, label) = on_the_bench(termed());
    let read = with_residuals(
        &track(&state, id, &label),
        &[residual(0.124, 0.07), residual(-0.4, 0.07)],
    );
    install(&mut state, &label, read);
    let mut driven = Driven::open_at(&state, 1700.0);
    let mut rows: Vec<_> = driven.panel.rows().to_vec();
    rows.sort_by_key(|row| row.observation);
    let first = "+0.12 \u{b1} 0.07 level\n0.03 \u{b1} 0.05 chroma";
    assert_eq!(rows[0].colour.text, first);
    assert!(rows[1]
        .colour
        .text
        .starts_with("\u{2212}0.40 \u{b1} 0.07 level"));
    let hover = rows[0].colour.hover.as_deref().unwrap();
    for part in [
        "level +0.12 \u{b1} 0.07\nchroma 0.03 \u{b1} 0.05\nR +0.15, G +0.11, B +0.10",
        "over 5 views",
    ] {
        assert!(hover.contains(part), "{part}: {hover}");
    }

    let texts = crate::test_support::painted_text_rects(
        &driven.driver.ctx,
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1700.0, 900.0),
            )),
            ..Default::default()
        },
        |ui| {
            driven.panel.show(ui, &state);
        },
    );
    let the = |start: &str| {
        let found = texts.iter().find(|t| t.text.starts_with(start));
        found.unwrap_or_else(|| panic!("{start} is not drawn")).rect
    };
    let heading = |title: &str| {
        let found = texts.iter().find(|t| t.text == title);
        found.unwrap_or_else(|| panic!("{title} is not drawn")).rect
    };
    let (cell, before, after) = (
        the("\u{2212}0.40 \u{b1} 0.07 level"),
        heading("Self-similarity"),
        heading("Proj. err"),
    );
    assert!(heading("Colour").left() > before.right());
    assert!((heading("Colour").left() - cell.left()).abs() < 2.0);
    assert!(cell.right() < after.left(), "{cell:?} runs past its column");
}

/// The tooltip of a *Colour* cell says why its view has no residual, each
/// reason in its own words, and the cell reads `-`. A cluster has no reading
/// and says nothing.
#[test]
fn a_view_with_no_residual_says_why() {
    let (mut state, id, label) = on_the_bench(termed());
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    ctx.all_styles_mut(|style| style.interaction.tooltip_delay = 0.0);
    let put = track(&state, id, &label);
    for (reason, says) in [
        (
            NoColourResidualReason::ImageNotCalibrated,
            "this image is not calibrated in the colour model",
        ),
        (
            NoColourResidualReason::NoPhotograph,
            "no photograph to hand",
        ),
        (NoColourResidualReason::NoPatch, "the track has no patch"),
        (
            NoColourResidualReason::TooFewCalibratedViews,
            "fewer than two views of calibrated images",
        ),
        (NoColourResidualReason::NoTexelRead, "no texel of the patch"),
    ] {
        install(
            &mut state,
            &label,
            with_residuals(&put, &[Some(Err(reason))]),
        );
        assert_eq!(cells(&mut panel, &ctx, &state)[0], "-");
        let text = hover(&panel, 0).expect("a hover text");
        assert!(text.starts_with("No colour residual: "), "{text}");
        assert!(text.contains(says), "{reason:?}: {text}");
    }

    // The last of them, as the pointer finds it.
    let y = row_y(&mut panel, &ctx, &state, image_of(&put, 0));
    let x = (super::super::table::ColumnLayout::new(BodyMode::Edited).headers())
        .into_iter()
        .find(|&(_, heading, _)| heading == "Colour")
        .unwrap()
        .0;
    at_pointer(
        &mut panel,
        &ctx,
        &state,
        egui::pos2(x + 14.0, y + 16.0),
        false,
    );
    for _ in 0..12 {
        run_frame(&mut panel, &ctx, &state);
    }
    let texts = super::painted(&mut panel, &ctx, &state, Vec::new());
    assert!(
        texts
            .iter()
            .any(|t| t.starts_with("No colour residual: no texel")),
        "{texts:?}"
    );

    state
        .start_bench_stage(id, &label, StageKind::Cluster)
        .expect("not refused");
    state.finish_background_tasks();
    assert_eq!(cells(&mut panel, &ctx, &state)[0], "-");
    assert_eq!(hover(&panel, 0), None);
}

/// The readings of a track that could not be evaluated are of another track,
/// so its cells print `-` and its marks are not filled by them.
#[test]
fn a_refused_evaluation_shows_no_residual() {
    let (state, id, label) = on_the_bench(termed());
    let read = with_residuals(&track(&state, id, &label), &[residual(0.5, 0.07)]);
    let refused = Evaluation::Refused("no photographs".to_string());
    for (evaluation, shown) in [(Evaluation::Current, true), (refused, false)] {
        let cell = colour_cell(&read.observations[0], StageKind::Track, &evaluation);
        assert_eq!(cell.text != "-", shown, "{cell:?}");
        assert_eq!(cell.hover.is_some(), shown, "{cell:?}");
        assert_eq!(shows_readings(&evaluation), shown);
        let edited = state.node(id).unwrap().edited();
        let view = TermView::of(edited, &read, &evaluation).unwrap();
        let name = view.mark_name(0, 0, "a.jpg");
        assert_eq!(name.contains("residual"), shown, "{name}");
    }
}

/// While an evaluation of the track's inputs is on its way the rows carry the
/// residuals of the inputs before them. No mark is filled by one, and neither
/// its name nor its hover text states one: both say it is being evaluated. They
/// stop saying so once the evaluation has failed, and the marks of an
/// evaluated track show its residuals. One panel follows the state through all
/// three on one track, whose value does not change between them.
#[test]
fn a_mark_shows_no_residual_from_before_an_edit() {
    let (mut state, id, label) = on_the_bench(termed());
    let put = track(&state, id, &label);
    let count = put.observations.len();
    let read = with_residuals(&put, &vec![residual(0.55, 0.07); count]);
    install(&mut state, &label, read.clone());
    let image = image_of(&read, 0);
    let put = track(&state, id, &label);
    let mut driven = Driven::open(&state);
    let failed = "no photographs".to_string();
    for (outcome, evaluation) in [
        (None, Evaluation::Evaluating),
        (Some(Err(failed.clone())), Evaluation::Failed(failed)),
        (Some(Ok(())), Evaluation::Current),
    ] {
        let shown = evaluation == Evaluation::Current;
        let awaits = evaluation == Evaluation::Evaluating;
        if let Some(outcome) = outcome {
            state.mark_bench_evaluated(id, &label, outcome);
        }
        assert_eq!(state.bench_evaluation(id, &label), Some(evaluation));
        assert!(Arc::ptr_eq(&track(&state, id, &label), &put));
        driven.frame(&state, vec![egui::Event::PointerGone]);
        driven.frame(&state, Vec::new());
        let at = driven.mark(image);
        let yellow = fill_at(&mut driven, &state, at) == MARK_FILL;
        assert_eq!(yellow, !shown);
        let start = format!("View direction of image {image} ");
        let mut widgets = driven.driver.widgets.iter();
        let mark = widgets.find(|w| w.name.starts_with(&start)).unwrap();
        assert_eq!(mark.name.contains("0.55"), shown, "{}", mark.name);
        let awaited = mark.name.ends_with(", residual being evaluated");
        assert_eq!(awaited, awaits, "{}", mark.name);

        (driven.driver.ctx).all_styles_mut(|style| style.interaction.tooltip_delay = 0.0);
        driven.frame(&state, vec![egui::Event::PointerMoved(at)]);
        for _ in 0..12 {
            driven.frame(&state, Vec::new());
        }
        let line = |start: &str| {
            let mut texts = driven.driver.texts.iter();
            texts.any(|text| text.starts_with(start))
        };
        let texts = &driven.driver.texts;
        assert_eq!(line("Residual: +0.55"), shown, "{texts:?}");
        assert_eq!(line("Residual: being evaluated"), awaits, "{texts:?}");
    }
}

/// Of a reconstruction whose colour model has no calibrated image every view
/// says its own is not calibrated, once the evaluation has run.
#[test]
fn a_colour_model_with_no_calibrated_image_gives_no_residual() {
    let bare = crate::test_support::demo_scene().recon.clone();
    let (mut state, id, label) = on_the_bench(bare);
    state.settle_bench_evaluation();
    let read = carried(&state, id, &label);
    let not_calibrated = Some(Err(NoColourResidualReason::ImageNotCalibrated));
    assert_eq!(read, vec![not_calibrated; read.len()]);
    let (mut panel, ctx) = (TrackBody::new(), egui::Context::default());
    assert_eq!(cells(&mut panel, &ctx, &state), vec!["-"; read.len()]);
}

/// The column orders the rows by the size of the level over its uncertainty,
/// whatever its sign, largest first, and the rows with no residual last.
#[test]
fn the_column_orders_by_the_level_over_its_uncertainty() {
    let (mut state, id, label) = on_the_bench(termed());
    let put = track(&state, id, &label);
    // 2, 10 and 1 times their uncertainties, in no order of their levels.
    let all = [residual(0.8, 0.4), residual(-0.2, 0.02), residual(0.9, 0.9)];
    let (mut panel, ctx) = (TrackBody::new(), egui::Context::default());
    let mut order = |residuals: &[Residual], descending| {
        install(&mut state, &label, with_residuals(&put, residuals));
        panel.sort = TableSort {
            column: SortColumn::Colour,
            descending,
        };
        run_frame(&mut panel, &ctx, &state);
        let rows = panel.rows().iter();
        rows.map(|row| row.observation).collect::<Vec<_>>()
    };
    assert_eq!(order(&all, true), [1, 0, 2]);
    assert_eq!(order(&all, false), [2, 0, 1]);
    let one_without = [None, all[1], all[2]];
    assert_eq!(order(&one_without, true), [1, 2, 0]);
    assert_eq!(order(&one_without, false), [2, 1, 0]);
}

/// The fill of the mark drawn at `at`.
#[track_caller]
fn fill_at(driven: &mut Driven, state: &AppState, at: egui::Pos2) -> egui::Color32 {
    let mut output = driven.driver.ctx.run_ui(input(Vec::new()), |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            driven.panel.show(ui, state);
        });
    });
    output.textures_delta.clear();
    let fills: Vec<_> = (output.shapes.iter())
        .filter_map(|s| match &s.shape {
            egui::Shape::Circle(c) if c.radius == MARK_RADIUS && c.center.distance(at) < 0.1 => {
                Some(c.fill)
            }
            _ => None,
        })
        .collect();
    let [fill] = fills[..] else {
        panic!("one mark at {at:?}: {fills:?}");
    };
    fill
}

/// The picture's marks are filled in the disc's ramp by what each view shows:
/// the term's value from its direction, less the mean over the views, plus the
/// level of its residual. A view with none keeps the marks' yellow, an `out`
/// one is fainter, and with no term every mark is yellow.
#[test]
fn a_mark_is_filled_by_what_its_view_shows() {
    let (mut state, id, label) = on_the_bench(termed());
    let put = track(&state, id, &label);
    let levels = [0.25, -0.75];
    let mut read = with_residuals(&put, &levels.map(|level| residual(level, 0.07)));
    read.observations[1].verdict = Verdict::Out;
    install(&mut state, &label, read.clone());
    state.mark_bench_evaluated(id, &label, Ok(()));
    let recon = state.node(id).unwrap().recon();
    let patch = read.track().unwrap().patch_frame.as_ref().unwrap();
    let stops: Vec<f64> = (0..read.observations.len())
        .map(|o| {
            let image = image_of(&read, o);
            let camera = recon.image_set.image_intrinsics(image);
            let site = read.observations[o].site();
            let direction =
                view_direction_in_patch_frame(&recon.image_set, &camera, patch, image, site);
            view_direction_term_stops(TERM, direction.unwrap())
        })
        .collect();
    let kept: Vec<f64> = (0..stops.len())
        .filter(|&o| o != 1)
        .map(|o| stops[o])
        .collect();
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    assert!(mean.abs() > 0.2, "{mean}");
    let end = largest_shade(TERM, mean);
    let mut driven = Driven::open(&state);
    for (o, value) in stops.iter().enumerate() {
        let expected = match levels.get(o) {
            Some(&level) => shade_colour(value - mean + f64::from(level), end),
            None => MARK_FILL,
        };
        let strength = if o == 1 { NOT_IN_STRENGTH } else { 1.0 };
        let at = driven.mark(image_of(&read, o));
        let fill = fill_at(&mut driven, &state, at);
        let wanted = expected.gamma_multiply(strength).to_array();
        for (got, wanted) in fill.to_array().into_iter().zip(wanted) {
            assert!(
                got.abs_diff(wanted) <= 1,
                "row {o}: {fill:?}, not {expected:?}"
            );
        }
    }

    let other = (0..).find(|&p| p != point()).unwrap();
    let (mut state, _) = viewing(termed(), other);
    state.settle_bench_evaluation();
    let rows = state.viewed_track().unwrap().track.observations.len();
    let read = |r: &EditableTrack| {
        (r.observations.iter())
            .all(|o| matches!(o.track.as_ref().unwrap().colour_residual, Some(Ok(_))))
    };
    assert!(
        read(&state.viewed_track().unwrap().track),
        "a viewed point is read too"
    );
    let drawn = Driven::open(&state).drawn_marks(&state);
    assert_eq!(drawn, [rows, 0, 0, 0, 0, 0], "no term, no ramp");
}
