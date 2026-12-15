// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for the *Common colour* box: with it ticked each row of a calibrated
//! image draws its tile through its photograph's colour record, as core's
//! `tile_in_common_colour` maps it, and a row of an image that is not
//! calibrated draws its tile as rendered with the `not calibrated` mark; no
//! reading changes; the box is greyed where no image is calibrated; and the
//! mapped tiles follow the colour model through a drop, an undo and a
//! calibration of the images that were not calibrated.
//!
//! They run on the demo scene's photographs, each given an exposure of its
//! own, with the colour model a joint calibration of them finds
//! (`calibrated_demo`), so the records are far from the identity.

use std::sync::Arc;

use sfmtool_core::bench::{EditableTrack, Stage};
use sfmtool_core::patch::normal_refine::{ProjectedImage, TileRender};
use sfmtool_core::patch::reference_view::{view_tile_sample_positions, ViewTile};
use sfmtool_core::reconstruction::colour_model::{
    tile_in_common_colour, ColourModel, ImageColourRecord, StoredColourModel,
};
use sfmtool_core::SfmrReconstruction;

use super::super::patch::{FALLBACK_SAMPLER, PATCH_RES};
use super::super::tile::{self, render_surface};
use super::super::{
    TileColour, TrackBody, COMMON_COLOUR_LABEL, COMMON_COLOUR_NONE_CALIBRATED, NOT_CALIBRATED_MARK,
};
use super::region_reads::{frame, Uploaded};
use super::{at_pointer, menu_entry_pos, painted, pool};
use crate::scene::{PointRef, ReconId};
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_images_not_calibrated,
};
use crate::state::edits::ColourCalibrationKind;
use crate::state::AppState;

/// `recon`, a value of the demo scene, in a state with the scene's exposed
/// photographs, its first point seen in at least three images on the bench
/// and focused, and that track's label.
fn on_the_bench(recon: SfmrReconstruction) -> (AppState, ReconId, String) {
    let point = (0..recon.point_count())
        .find(|&p| recon.point_set.track_image_indices(p).len() >= 3)
        .expect("a point seen three times");
    let (mut state, id) = colour_state_of(recon);
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    (state, id, label)
}

/// The focused track.
fn track(state: &AppState, id: ReconId, label: &str) -> Arc<EditableTrack> {
    Arc::clone(state.bench_track(id, label).expect("on the bench"))
}

/// The image `observation` of `track` names.
fn image_of(track: &EditableTrack, observation: usize) -> usize {
    track.observations[observation].image as usize
}

/// The tile [`tile::image`] renders for `observation`, as rendered, and the
/// same tile as core's `tile_in_common_colour` maps it through the colour
/// record of the row's photograph in the node's model, at the positions
/// `view_tile_sample_positions` gives for the tile's warp, encoded by
/// `encoded_rgb` and rounded and clamped to a level; `None` for the second
/// where the row's image is not calibrated.
fn rendered_and_common(
    state: &AppState,
    id: ReconId,
    track: &EditableTrack,
    observation: usize,
) -> (egui::ColorImage, Option<egui::ColorImage>) {
    let recon = state.node(id).expect("loaded").recon();
    let image = image_of(track, observation);
    let src = state.cached_photograph(id, image).expect("a photograph");
    let surface = render_surface(recon, track);
    let rendered = tile::image(recon, track, observation, surface.as_ref(), &src, &pool())
        .unwrap()
        .expect("a tile");
    let model = recon.colour_model().model();
    if !model.images()[image].calibrated {
        return (rendered, None);
    }
    let camera_index = recon.image_set.images[image].camera_index as usize;
    let camera = &recon.image_set.cameras[camera_index];
    let record = model
        .photograph_record(image, camera_index, camera.width, camera.height)
        .unwrap();
    let Stage::Track(payload) = &track.stage else {
        panic!("a track-stage track");
    };
    let patch_frame = payload.patch_frame.as_ref().expect("a patch frame");
    let keypoint = crate::bench::observation_site(&track.observations[observation])
        .expect("a site")
        .pixel;
    let intrinsics = crate::scene::image_intrinsics(&recon.image_set, image).unwrap();
    let pose = crate::scene::cam_from_world(&recon.image_set.images[image]);
    let view = ProjectedImage {
        camera: &intrinsics,
        cam_from_world: &pose,
        source: &src,
    };
    assert!(surface.is_none(), "the demo scene holds no patch surfaces");
    let positions =
        view_tile_sample_positions(patch_frame, None, &view, Some(keypoint), PATCH_RES as usize);
    let side = PATCH_RES as usize;
    let mut samples = ndarray::Array3::<u8>::zeros((side, side, 3));
    for (k, pixel) in rendered.pixels().iter().enumerate() {
        for c in 0..3 {
            samples[[k / side, k % side, c]] = pixel.to_array()[c];
        }
    }
    let tile = ViewTile {
        samples,
        valid: vec![true; side * side],
        patch_frame: patch_frame.clone(),
        jacobian: None,
        sampler: FALLBACK_SAMPLER,
        coverage: 1.0,
        clipped_share: None,
        viewing_angle: None,
        render: TileRender::FlatSquare,
    };
    let common = tile_in_common_colour(&tile, &positions, &record).unwrap();
    let encoded = common.encoded_rgb();
    let pixels = (0..side * side)
        .map(|k| {
            if !common.valid[k] {
                return rendered.pixels()[k];
            }
            let level = |c: usize| encoded[[k / side, k % side, c]].round().clamp(0.0, 255.0) as u8;
            egui::Color32::from_rgb(level(0), level(1), level(2))
        })
        .collect();
    (
        rendered.clone(),
        Some(egui::ColorImage::new([side, side], pixels)),
    )
}

/// The picture the *Patch* cell of `observation` drew on the last frame, as
/// uploaded.
fn drawn_tile<'a>(
    panel: &TrackBody,
    uploaded: &'a Uploaded,
    observation: usize,
) -> &'a egui::ColorImage {
    let row = panel
        .rows()
        .iter()
        .find(|row| row.observation == observation)
        .expect("a row");
    let cache = match row.tile_colour {
        TileColour::Common => &panel.common_tiles,
        TileColour::AsRendered | TileColour::NotCalibrated => &panel.tiles,
    };
    let texture = cache[&observation].as_ref().expect("a tile").id();
    &uploaded[&texture]
}

/// Two frames with the pointer at `at`, the second clicking there, adding
/// what they uploaded to `uploaded`: the click lands on the second frame,
/// which is the last one drawn.
fn click_at(
    panel: &mut TrackBody,
    ctx: &egui::Context,
    state: &AppState,
    at: egui::Pos2,
    uploaded: &mut Uploaded,
) {
    frame(
        panel,
        ctx,
        state,
        vec![egui::Event::PointerMoved(at)],
        uploaded,
    );
    let mut events = vec![egui::Event::PointerMoved(at)];
    for pressed in [true, false] {
        events.push(egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        });
    }
    frame(panel, ctx, state, events, uploaded);
}

/// How each row's tile was coloured on the last frame, in observation order.
fn colours(panel: &TrackBody) -> Vec<TileColour> {
    let mut rows: Vec<_> = panel.rows().iter().collect();
    rows.sort_by_key(|row| row.observation);
    rows.iter().map(|row| row.tile_colour).collect()
}

/// Two frames of the panel, adding what they uploaded to `uploaded`.
fn frames(panel: &mut TrackBody, ctx: &egui::Context, state: &AppState, uploaded: &mut Uploaded) {
    for _ in 0..2 {
        frame(panel, ctx, state, Vec::new(), uploaded);
    }
}

/// With the box ticked, a row of a calibrated image draws its tile as core's
/// `tile_in_common_colour` maps it through the row's colour record, which is
/// not the tile as rendered, and a row of an image that is not calibrated
/// draws its tile as rendered under the `not calibrated` mark; the box is
/// clear when the panel starts and a click ticks it.
#[test]
fn a_calibrated_row_draws_its_tile_in_the_common_colour_space_and_the_others_are_marked() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let uncalibrated = image_of(&track, 1);
    let recon = with_images_not_calibrated(calibrated_demo(), &[uncalibrated]);
    let (state, id, label) = on_the_bench(recon);
    let track = self::track(&state, id, &label);

    let mut panel = TrackBody::new();
    assert!(!panel.common_colour, "the box starts clear");
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    let at = menu_entry_pos(&mut panel, &ctx, &state, COMMON_COLOUR_LABEL);
    click_at(&mut panel, &ctx, &state, at, &mut uploaded);
    assert!(panel.common_colour, "a click ticks the box");
    frames(&mut panel, &ctx, &state, &mut uploaded);

    let mut marked = 0;
    for observation in 0..track.observations.len() {
        let (rendered, common) = rendered_and_common(&state, id, &track, observation);
        let drawn = drawn_tile(&panel, &uploaded, observation);
        let colour = colours(&panel)[observation];
        match common {
            Some(common) => {
                assert_eq!(colour, TileColour::Common, "row {observation}");
                assert!(*drawn == common, "row {observation} is the mapped tile");
                assert!(*drawn != rendered, "row {observation} changed nothing");
            }
            None => {
                marked += 1;
                assert_eq!(image_of(&track, observation), uncalibrated);
                assert_eq!(colour, TileColour::NotCalibrated, "row {observation}");
                assert!(*drawn == rendered, "row {observation} is drawn as rendered");
            }
        }
    }
    assert_eq!(marked, 1);
    let texts = painted(&mut panel, &ctx, &state, Vec::new());
    assert_eq!(
        texts.iter().filter(|t| *t == NOT_CALIBRATED_MARK).count(),
        marked,
        "{texts:?}"
    );
}

/// Ticking the box changes no reading, verdict, bar or cell: every row's
/// summary but how its tile is coloured is the same with it clear and
/// ticked, on an evaluated track.
#[test]
fn the_box_changes_no_reading() {
    let recon = with_images_not_calibrated(calibrated_demo(), &[0]);
    let (mut state, id, label) = on_the_bench(recon);
    state.settle_bench_evaluation();
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let clear = panel.rows().to_vec();
    let clear_response = super::run_frame(&mut panel, &ctx, &state);

    panel.common_colour = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let ticked_response = super::run_frame(&mut panel, &ctx, &state);
    let mut ticked = panel.rows().to_vec();
    assert!(
        ticked
            .iter()
            .any(|row| row.tile_colour == TileColour::Common),
        "no row was drawn in the common colour space"
    );
    assert!(clear
        .iter()
        .all(|row| row.cells[4] != super::super::EVALUATING_LABEL));
    for row in &mut ticked {
        row.tile_colour = TileColour::AsRendered;
    }
    assert_eq!(clear, ticked);
    assert_eq!(clear_response, ticked_response);
    assert!(state.bench_track(id, &label).is_some());
}

/// With no image calibrated the box is greyed with why, a click leaves it
/// clear, and a box ticked before stays ticked and draws every tile as
/// rendered, unmarked.
#[test]
fn the_box_is_greyed_while_no_image_is_calibrated() {
    let identity = calibrated_demo().drop_colour_model().0;
    let (state, id, label) = on_the_bench(identity);
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let at = menu_entry_pos(&mut panel, &ctx, &state, COMMON_COLOUR_LABEL);
    at_pointer(&mut panel, &ctx, &state, at, true);
    assert!(!panel.common_colour, "a greyed box took the click");

    panel.common_colour = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(panel.common_colour);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    assert!(panel.common_tiles.is_empty());
    let texts = painted(
        &mut panel,
        &ctx,
        &state,
        vec![egui::Event::PointerMoved(at)],
    );
    assert!(!texts.iter().any(|t| t == NOT_CALIBRATED_MARK), "{texts:?}");
    let recon = state.node(id).expect("loaded").recon();
    let track = track(&state, id, &label);
    assert_eq!(
        super::super::common_colour_refusal(recon, &track),
        Some(COMMON_COLOUR_NONE_CALIBRATED)
    );
}

/// A record that is the identity on a calibrated image maps its tile to
/// itself: the decode, the gain of one and the encode give every level back.
#[test]
fn an_identity_record_draws_the_tile_as_rendered() {
    let stored = calibrated_demo().colour_model();
    let images = stored.model().images().len();
    let cameras = stored.model().vignetting().len();
    let identity = ColourModel::new(
        vec![
            ImageColourRecord {
                calibrated: true,
                ..ImageColourRecord::IDENTITY
            };
            images
        ],
        ColourModel::identity(images, cameras).vignetting().to_vec(),
    )
    .unwrap();
    let model = StoredColourModel::new(
        identity,
        stored.image_record_standard_errors_stops_rgb().to_vec(),
        stored.calibration().cloned(),
    )
    .unwrap();
    let recon = calibrated_demo().with_colour_model(model).unwrap();
    let (state, id, label) = on_the_bench(recon);
    let track = track(&state, id, &label);
    let mut panel = TrackBody::new();
    panel.common_colour = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for observation in 0..track.observations.len() {
        assert_eq!(colours(&panel)[observation], TileColour::Common);
        let (rendered, _) = rendered_and_common(&state, id, &track, observation);
        assert!(
            *drawn_tile(&panel, &uploaded, observation) == rendered,
            "row {observation}"
        );
    }
}

/// `recon`'s colour model with every calibrated image's exposure raised by
/// `stops`, its other parts as they were: a model no calibration would find,
/// so a joint calibration replaces every record.
fn with_exposures_raised(recon: &SfmrReconstruction, stops: f32) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let records = (stored.model().images().iter())
        .map(|record| ImageColourRecord {
            exposure_offset: record.exposure_offset + if record.calibrated { stops } else { 0.0 },
            ..*record
        })
        .collect();
    let model = ColourModel::new(records, stored.model().vignetting().to_vec()).unwrap();
    let raised = StoredColourModel::new(
        model,
        stored.image_record_standard_errors_stops_rgb().to_vec(),
        stored.calibration().cloned(),
    )
    .unwrap();
    recon.with_colour_model(raised).unwrap()
}

/// The mapped tiles follow the box and the colour model, on a bench track
/// that keeps its `Arc` through each change, so only the model says they
/// are stale: clearing and ticking the box again draws the same textures
/// without mapping again; a joint calibration draws every row through its
/// new record; a drop draws every tile as rendered; and its undo the
/// calibrated model's tiles again.
#[test]
fn the_mapped_tiles_follow_the_box_and_the_colour_model() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let uncalibrated = image_of(&track(&state, id, &label), 1);
    let start = with_exposures_raised(
        &with_images_not_calibrated(calibrated_demo(), &[uncalibrated]),
        0.5,
    );
    let (mut state, id, label) = on_the_bench(start);
    let track = self::track(&state, id, &label);
    let rows = track.observations.len();
    let mut panel = TrackBody::new();
    panel.common_colour = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let before: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    let textures: Vec<_> = (0..rows)
        .map(|o| panel.common_tiles.get(&o).map(|t| t.as_ref().unwrap().id()))
        .collect();

    // The box: clear draws the tiles as rendered, ticked again the same
    // mapped textures.
    panel.common_colour = false;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for o in 0..rows {
        let (rendered, _) = rendered_and_common(&state, id, &track, o);
        assert!(
            *drawn_tile(&panel, &uploaded, o) == rendered,
            "row {o} clear"
        );
    }
    panel.common_colour = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for (o, texture) in textures.iter().enumerate() {
        assert_eq!(
            panel.common_tiles.get(&o).map(|t| t.as_ref().unwrap().id()),
            *texture,
            "row {o} mapped again"
        );
    }

    let same_track = |state: &AppState| Arc::ptr_eq(&self::track(state, id, &label), &track);
    // A joint calibration: every row through its new record, none as before.
    state
        .start_calibrate_colour_model(id, ColourCalibrationKind::Joint)
        .expect("not refused");
    state.finish_background_tasks();
    assert!(same_track(&state));
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::Common));
    let calibrated: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    for (o, picture) in before.iter().enumerate() {
        let (_, common) = rendered_and_common(&state, id, &track, o);
        assert!(
            calibrated[o] == common.expect("calibrated"),
            "row {o} recalibrated"
        );
        assert!(
            calibrated[o] != *picture,
            "row {o} kept the old model's tile"
        );
    }

    // A drop: no image calibrated, every tile as rendered.
    state.start_drop_colour_model(id).expect("not refused");
    state.finish_background_tasks();
    assert!(same_track(&state));
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    for o in 0..rows {
        let (rendered, _) = rendered_and_common(&state, id, &track, o);
        assert!(
            *drawn_tile(&panel, &uploaded, o) == rendered,
            "row {o} dropped"
        );
    }

    // Its undo: the calibrated model's tiles again.
    state.undo(id).expect("a version to undo");
    assert!(same_track(&state));
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for (o, picture) in calibrated.iter().enumerate() {
        assert!(
            *drawn_tile(&panel, &uploaded, o) == *picture,
            "row {o} undone"
        );
    }
}

/// The frame whose click ticks the box draws the tiles of the model the
/// node holds then, even where the box was ticked before, cleared, and the
/// model changed while it was clear: the click ticks the box partway through
/// the frame, after the panel looked at the model, and egui need not draw
/// another frame after it.
#[test]
fn the_frame_that_ticks_the_box_draws_the_current_model() {
    let start = with_exposures_raised(calibrated_demo(), 0.5);
    let (mut state, id, label) = on_the_bench(start);
    let track = track(&state, id, &label);
    let rows = track.observations.len();
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let at = menu_entry_pos(&mut panel, &ctx, &state, COMMON_COLOUR_LABEL);
    let click = |panel: &mut TrackBody, state: &AppState, uploaded: &mut Uploaded| {
        click_at(panel, &ctx, state, at, uploaded);
    };

    click(&mut panel, &state, &mut uploaded);
    assert!(panel.common_colour, "the click ticks the box");
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let before: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    click(&mut panel, &state, &mut uploaded);
    assert!(!panel.common_colour, "the click clears the box");

    state
        .start_calibrate_colour_model(id, ColourCalibrationKind::Joint)
        .expect("not refused");
    state.finish_background_tasks();
    assert!(Arc::ptr_eq(&self::track(&state, id, &label), &track));

    click(&mut panel, &state, &mut uploaded);
    assert!(panel.common_colour, "the click ticks the box again");
    for (o, old) in before.iter().enumerate() {
        assert_eq!(colours(&panel)[o], TileColour::Common, "row {o}");
        let (_, common) = rendered_and_common(&state, id, &track, o);
        let drawn = drawn_tile(&panel, &uploaded, o);
        assert!(
            *drawn == common.expect("calibrated"),
            "row {o} on the click frame"
        );
        assert!(*drawn != *old, "row {o} drew the old model's tile");
    }
}
