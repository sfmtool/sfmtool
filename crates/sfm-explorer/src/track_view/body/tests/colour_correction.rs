// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for the *Colour Correction* box: with it ticked each row of a
//! calibrated image other than the reference's draws its tile in the
//! reference photograph's colours, as core's `tile_in_common_colour` maps it
//! through the row's colour record with the reference's gain taken out again,
//! the reference's own row draws its tile as rendered, and a row of an image
//! that is not calibrated draws its tile as rendered with the
//! `not calibrated` mark; no reading changes; the box is greyed where no image
//! is calibrated, where the reference's image is not and where the track has
//! no reference; and the mapped tiles follow the colour model and the
//! reference.
//!
//! They run on the demo scene's photographs, each given an exposure of its
//! own, with the colour model a joint calibration of them finds
//! (`calibrated_demo`), so the records are far from the identity.

use std::sync::Arc;

use sfmtool_core::bench::{EditableTrack, Stage};
use sfmtool_core::patch::normal_refine::TileRender;
use sfmtool_core::patch::reference_view::{view_tile_sample_positions, ViewTile};
use sfmtool_core::reconstruction::colour_model::{
    srgb_encode, tile_in_common_colour, ColourModel, ImageColourRecord, PhotographColourRecord,
    StoredColourModel,
};
use sfmtool_core::SfmrReconstruction;

use super::super::patch::{FALLBACK_SAMPLER, PATCH_RES};
use super::super::tile::{self, render_surface};
use super::super::{
    TileColour, TrackBody, COLOUR_CORRECTION_LABEL, COLOUR_CORRECTION_NONE_CALIBRATED,
    COLOUR_CORRECTION_NO_REFERENCE, COLOUR_CORRECTION_REFERENCE_NOT_CALIBRATED,
    NOT_CALIBRATED_MARK,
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
/// and focused, and that track's label. The track has a reference
/// observation, the row its stored bitmap is rendered from.
fn on_the_bench(recon: SfmrReconstruction) -> (AppState, ReconId, String) {
    let point = (0..recon.point_count())
        .find(|&p| recon.point_set.track_image_indices(p).len() >= 3)
        .expect("a point seen three times");
    let (mut state, id) = colour_state_of(recon);
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    let track = track(&state, id, &label);
    assert!(
        crate::bench::reference_in_use(&track).is_some(),
        "the point stores the render of a reference observation"
    );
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

/// The track's reference observation.
fn reference_of(track: &EditableTrack) -> usize {
    crate::bench::reference_in_use(track).expect("a reference")
}

/// The first row of `track` that is not its reference.
fn other_than_reference(track: &EditableTrack) -> usize {
    let reference = reference_of(track);
    (0..track.observations.len())
        .find(|&o| o != reference)
        .expect("another row")
}

/// The colour record of image `image`'s photograph in `recon`'s model, or
/// `None` where the image is not calibrated.
fn record_of(recon: &SfmrReconstruction, image: usize) -> Option<PhotographColourRecord> {
    let model = recon.colour_model().model();
    if !model.images()[image].calibrated {
        return None;
    }
    let camera_index = recon.image_set.images[image].camera_index as usize;
    let camera = &recon.image_set.cameras[camera_index];
    Some(
        model
            .photograph_record(image, camera_index, camera.width, camera.height)
            .unwrap(),
    )
}

/// Where `observation`'s view of `track` reads each texel of its tile, by
/// `view_tile_sample_positions` at the observation's own keypoint.
fn positions_of(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
) -> Vec<Option<[f32; 2]>> {
    let Stage::Track(payload) = &track.stage else {
        panic!("a track-stage track");
    };
    let patch_frame = payload.patch_frame.as_ref().expect("a patch frame");
    let image = image_of(track, observation);
    let keypoint = crate::bench::observation_site(&track.observations[observation])
        .expect("a site")
        .pixel;
    let intrinsics = crate::scene::image_intrinsics(&recon.image_set, image).unwrap();
    let pose = crate::scene::cam_from_world(&recon.image_set.images[image]);
    view_tile_sample_positions(
        patch_frame,
        None,
        &intrinsics,
        &pose,
        Some(keypoint),
        PATCH_RES as usize,
    )
}

/// The tile [`tile::image`] renders for `observation`, as rendered, and the
/// tile in the common colour space as core's `tile_in_common_colour` maps it
/// through the colour record of the row's photograph, at the positions
/// `view_tile_sample_positions` gives for the tile's warp; `None` for the
/// second where the row's image is not calibrated.
fn rendered_and_common(
    state: &AppState,
    id: ReconId,
    track: &EditableTrack,
    observation: usize,
) -> (
    egui::ColorImage,
    Option<sfmtool_core::reconstruction::colour_model::CommonColourTile>,
) {
    let recon = state.node(id).expect("loaded").recon();
    let image = image_of(track, observation);
    let src = state.cached_photograph(id, image).expect("a photograph");
    let surface = render_surface(recon, track);
    assert!(surface.is_none(), "the demo scene holds no patch surfaces");
    let rendered = tile::image(recon, track, observation, surface.as_ref(), &src, &pool())
        .unwrap()
        .expect("a tile");
    let Some(record) = record_of(recon, image) else {
        return (rendered, None);
    };
    let Stage::Track(payload) = &track.stage else {
        panic!("a track-stage track");
    };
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
        patch_frame: payload.patch_frame.clone().expect("a patch frame"),
        jacobian: None,
        sampler: FALLBACK_SAMPLER,
        coverage: 1.0,
        clipped_share: None,
        viewing_angle: None,
        render: TileRender::FlatSquare,
    };
    let positions = positions_of(recon, track, observation);
    let common = tile_in_common_colour(&tile, &positions, &record).unwrap();
    (rendered, Some(common))
}

/// `common`, a tile in the common colour space, encoded for display as it
/// stands, rounded and clamped to a level, with `rendered`'s texel where it
/// carries no data.
fn encoded(
    common: &sfmtool_core::reconstruction::colour_model::CommonColourTile,
    rendered: &egui::ColorImage,
    gain_log2: impl Fn(usize) -> [f32; 3],
) -> egui::ColorImage {
    let side = rendered.resolution()[0];
    let pixels = (0..side * side)
        .map(|k| {
            if !common.valid[k] {
                return rendered.pixels()[k];
            }
            let gains = gain_log2(k);
            let level = |c: usize| {
                let linear = common.linear_rgb[[k / side, k % side, c]] * gains[c].exp2();
                srgb_encode(linear).round().clamp(0.0, 255.0) as u8
            };
            egui::Color32::from_rgb(level(0), level(1), level(2))
        })
        .collect();
    egui::ColorImage::new([side, side], pixels)
}

/// What a row of `track` is expected to draw with the box ticked, computed
/// from core's functions apart from the panel's: its tile as rendered, and
/// for a row of a calibrated image other than the reference's, the tile in
/// the reference photograph's colours: `tile_in_common_colour` through the
/// row's record, each texel times the reference photograph's gain at the
/// position the reference view reads it at (the reference's keypoint where
/// it reads it nowhere or off its photograph), then the sRGB encode, rounded
/// and clamped. `None` for the second on the reference's row and a row of an
/// image that is not calibrated. Also the tile in the common colour space,
/// encoded as it stands, for a row with one.
fn expected(
    state: &AppState,
    id: ReconId,
    track: &EditableTrack,
    observation: usize,
) -> (
    egui::ColorImage,
    Option<egui::ColorImage>,
    Option<egui::ColorImage>,
) {
    let recon = state.node(id).expect("loaded").recon();
    let (rendered, common) = rendered_and_common(state, id, track, observation);
    let reference = reference_of(track);
    let Some(common) = common else {
        return (rendered, None, None);
    };
    let in_common = encoded(&common, &rendered, |_| [0.0; 3]);
    if observation == reference {
        return (rendered, None, Some(in_common));
    }
    let image = image_of(track, reference);
    let record = record_of(recon, image).expect("the reference is calibrated");
    let camera = &recon.image_set.cameras[recon.image_set.images[image].camera_index as usize];
    let (w, h) = (camera.width as f32, camera.height as f32);
    let keypoint = crate::bench::observation_site(&track.observations[reference])
        .expect("a site")
        .pixel;
    let keypoint = [keypoint[0] as f32, keypoint[1] as f32];
    let positions = positions_of(recon, track, reference);
    let corrected = encoded(&common, &rendered, |k| {
        let at = match positions[k] {
            Some([x, y]) if (0.0..=w).contains(&x) && (0.0..=h).contains(&y) => [x, y],
            _ => keypoint,
        };
        record.log2_gains(at)
    });
    (rendered, Some(corrected), Some(in_common))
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
        TileColour::Corrected => &panel.corrected_tiles,
        TileColour::AsRendered | TileColour::Reference | TileColour::NotCalibrated => &panel.tiles,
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

/// The largest difference of one channel between two pictures of one size,
/// in levels.
fn largest_difference(a: &egui::ColorImage, b: &egui::ColorImage) -> u8 {
    (a.pixels().iter().zip(b.pixels()))
        .flat_map(|(p, q)| {
            let (p, q) = (p.to_array(), q.to_array());
            (0..3).map(move |c| p[c].abs_diff(q[c]))
        })
        .max()
        .unwrap_or(0)
}

/// With the box ticked, the reference's own row draws its tile as rendered;
/// another row of a calibrated image draws its tile in the reference
/// photograph's colours, its own record applied and the reference's taken
/// out again, which is neither the tile as rendered nor the tile in the
/// common colour space, the reference's record being far from the identity;
/// and a row of an image that is not calibrated draws its tile as rendered
/// under the `not calibrated` mark. The box is clear when the panel starts
/// and a click ticks it.
#[test]
fn the_rows_are_drawn_in_the_reference_photographs_colours() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let uncalibrated = image_of(&track, other_than_reference(&track));
    let recon = with_images_not_calibrated(calibrated_demo(), &[uncalibrated]);
    let (state, id, label) = on_the_bench(recon);
    let track = self::track(&state, id, &label);
    let reference = reference_of(&track);
    let recon = state.node(id).expect("loaded").recon();
    let reference_record = recon.colour_model().model().images()[image_of(&track, reference)];
    assert!(
        reference_record.exposure_offset.abs() > 0.1,
        "the reference's exposure is {} stops",
        reference_record.exposure_offset
    );

    let mut panel = TrackBody::new();
    assert!(!panel.colour_correction, "the box starts clear");
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    let at = menu_entry_pos(&mut panel, &ctx, &state, COLOUR_CORRECTION_LABEL);
    click_at(&mut panel, &ctx, &state, at, &mut uploaded);
    assert!(panel.colour_correction, "a click ticks the box");
    frames(&mut panel, &ctx, &state, &mut uploaded);

    let (mut marked, mut corrected) = (0, 0);
    for observation in 0..track.observations.len() {
        let (rendered, expected, in_common) = expected(&state, id, &track, observation);
        let drawn = drawn_tile(&panel, &uploaded, observation);
        let colour = colours(&panel)[observation];
        if observation == reference {
            assert_eq!(colour, TileColour::Reference);
            assert!(
                *drawn == rendered,
                "the reference's row is drawn as rendered"
            );
            let in_common = in_common.expect("the reference is calibrated");
            assert!(
                largest_difference(&in_common, &rendered) > 8,
                "the reference's tile in the common colour space is near its render"
            );
        } else if let Some(expected) = expected {
            corrected += 1;
            assert_eq!(colour, TileColour::Corrected, "row {observation}");
            assert!(*drawn == expected, "row {observation} is the mapped tile");
            assert!(*drawn != rendered, "row {observation} changed nothing");
            let in_common = in_common.expect("calibrated");
            assert!(
                largest_difference(drawn, &in_common) > 8,
                "row {observation} is drawn near the common colour space"
            );
        } else {
            marked += 1;
            assert_eq!(image_of(&track, observation), uncalibrated);
            assert_eq!(colour, TileColour::NotCalibrated, "row {observation}");
            assert!(*drawn == rendered, "row {observation} is drawn as rendered");
        }
    }
    assert_eq!((marked, corrected), (1, track.observations.len() - 2));
    let texts = painted(&mut panel, &ctx, &state, Vec::new());
    assert_eq!(
        texts.iter().filter(|t| *t == NOT_CALIBRATED_MARK).count(),
        marked,
        "{texts:?}"
    );
}

/// Three photographs of one uniform surface that differ only by their colour
/// records, each with a vignetting that varies across it, come out equal to
/// within the rounding of a level once each is drawn in the colours of one of
/// them: the two others match each other and that one's own picture, which
/// they differ from by many levels as photographed.
#[test]
fn views_differing_only_by_their_records_match_the_reference() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let Stage::Track(payload) = &track.stage else {
        panic!("a track-stage track");
    };
    let patch_frame = payload.patch_frame.as_ref().expect("a patch frame");
    let model = calibrated_demo().colour_model().model();
    let (width, height) = (400, 300);
    let records: Vec<PhotographColourRecord> = (0..3)
        .map(|image| model.photograph_record(image, 0, width, height).unwrap())
        .collect();
    let side = 16;
    // Each photograph sees the patch at a place of its own, so the
    // vignetting differs from texel to texel and from view to view.
    let positions: Vec<Vec<Option<[f32; 2]>>> = (0..3)
        .map(|view| {
            (0..side * side)
                .map(|k| {
                    let (x, y) = ((k % side) as f32, (k / side) as f32);
                    Some([
                        20.0 + 110.0 * view as f32 + 6.0 * x,
                        15.0 + 70.0 * view as f32 + 5.0 * y,
                    ])
                })
                .collect()
        })
        .collect();
    let surface = [0.18f32, 0.25, 0.12];
    let photographed: Vec<egui::ColorImage> = (0..3)
        .map(|view| {
            let pixels = (0..side * side)
                .map(|k| {
                    let gains = records[view].log2_gains(positions[view][k].unwrap());
                    let level = |c: usize| {
                        srgb_encode(surface[c] * gains[c].exp2())
                            .round()
                            .clamp(0.0, 255.0) as u8
                    };
                    egui::Color32::from_rgb(level(0), level(1), level(2))
                })
                .collect();
            egui::ColorImage::new([side, side], pixels)
        })
        .collect();
    let reference = 0;
    let reference_gains: Vec<[f32; 3]> = (positions[reference].iter())
        .map(|p| records[reference].log2_gains(p.unwrap()))
        .collect();
    for view in 1..3 {
        assert!(
            largest_difference(&photographed[view], &photographed[reference]) > 8,
            "view {view} as photographed is near the reference"
        );
        let drawn = tile::in_reference_colour(
            &photographed[view],
            &positions[view],
            &records[view],
            &reference_gains,
            patch_frame,
        );
        assert!(
            largest_difference(&drawn, &photographed[reference]) <= 1,
            "view {view} differs from the reference by more than a level"
        );
    }
}

/// Ticking the box changes no reading, verdict, bar or cell: every row's
/// summary but how its tile is coloured is the same with it clear and
/// ticked, on an evaluated track.
#[test]
fn the_box_changes_no_reading() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let uncalibrated = image_of(
        &track(&state, id, &label),
        other_than_reference(&track(&state, id, &label)),
    );
    let recon = with_images_not_calibrated(calibrated_demo(), &[uncalibrated]);
    let (mut state, id, label) = on_the_bench(recon);
    state.settle_bench_evaluation();
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let clear = panel.rows().to_vec();
    let clear_response = super::run_frame(&mut panel, &ctx, &state);

    panel.colour_correction = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let ticked_response = super::run_frame(&mut panel, &ctx, &state);
    let mut ticked = panel.rows().to_vec();
    for colour in [
        TileColour::Corrected,
        TileColour::Reference,
        TileColour::NotCalibrated,
    ] {
        assert!(
            ticked.iter().any(|row| row.tile_colour == colour),
            "no row was drawn as {colour:?}"
        );
    }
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
    let at = menu_entry_pos(&mut panel, &ctx, &state, COLOUR_CORRECTION_LABEL);
    at_pointer(&mut panel, &ctx, &state, at, true);
    assert!(!panel.colour_correction, "a greyed box took the click");

    panel.colour_correction = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(panel.colour_correction);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    assert!(panel.corrected_tiles.is_empty());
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
        super::super::colour_correction_refusal(recon, &track),
        Some(COLOUR_CORRECTION_NONE_CALIBRATED)
    );
}

/// With the reference's image not calibrated, and others calibrated, there
/// are no reference colours: the box is greyed with why, a click leaves it
/// clear, and a box ticked before draws every tile as rendered, unmarked,
/// the row of the reference's image included.
#[test]
fn the_box_is_greyed_while_the_reference_image_is_not_calibrated() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let reference_image = image_of(&track, reference_of(&track));
    let recon = with_images_not_calibrated(calibrated_demo(), &[reference_image]);
    assert!(tile::any_image_calibrated(&recon));
    let (state, id, label) = on_the_bench(recon);
    let track = self::track(&state, id, &label);
    assert_eq!(image_of(&track, reference_of(&track)), reference_image);
    let recon = state.node(id).expect("loaded").recon();
    assert_eq!(
        super::super::colour_correction_refusal(recon, &track),
        Some(COLOUR_CORRECTION_REFERENCE_NOT_CALIBRATED)
    );

    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let at = menu_entry_pos(&mut panel, &ctx, &state, COLOUR_CORRECTION_LABEL);
    at_pointer(&mut panel, &ctx, &state, at, true);
    assert!(!panel.colour_correction, "a greyed box took the click");

    panel.colour_correction = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(colours(&panel).iter().all(|&c| c == TileColour::AsRendered));
    assert!(panel.corrected_tiles.is_empty());
    let texts = painted(&mut panel, &ctx, &state, Vec::new());
    assert!(!texts.iter().any(|t| t == NOT_CALIBRATED_MARK), "{texts:?}");
}

/// A track whose bitmap is the render of no row, and a track with no bitmap,
/// have no reference photograph, and the box is greyed for them with why.
#[test]
fn the_box_is_greyed_for_a_track_with_no_reference() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let recon = state.node(id).expect("loaded").recon();
    let track = track(&state, id, &label);
    assert_eq!(super::super::colour_correction_refusal(recon, &track), None);
    let with = |change: fn(&mut sfmtool_core::bench::TrackPayload)| {
        let mut changed = (*track).clone();
        let Stage::Track(payload) = &mut changed.stage else {
            panic!("a track-stage track");
        };
        change(payload);
        changed
    };
    let fused = with(|payload| payload.reference = None);
    let no_bitmap = with(|payload| payload.bitmap = None);
    for changed in [&fused, &no_bitmap] {
        assert_eq!(crate::bench::reference_in_use(changed), None);
        assert_eq!(
            super::super::colour_correction_refusal(recon, changed),
            Some(COLOUR_CORRECTION_NO_REFERENCE)
        );
    }
}

/// A record that is the identity on every calibrated image maps every tile to
/// itself: the decode, the gains of one and the encode give every level back.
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
    let reference = reference_of(&track);
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for observation in 0..track.observations.len() {
        let colour = if observation == reference {
            TileColour::Reference
        } else {
            TileColour::Corrected
        };
        assert_eq!(colours(&panel)[observation], colour);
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

/// `recon`'s colour model with image `image`'s exposure raised by `stops`,
/// every other part as it was.
fn with_exposure_raised(
    recon: &SfmrReconstruction,
    image: usize,
    stops: f32,
) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let mut records = stored.model().images().to_vec();
    records[image].exposure_offset += stops;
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
    let uncalibrated = image_of(
        &track(&state, id, &label),
        other_than_reference(&track(&state, id, &label)),
    );
    let start = with_exposures_raised(
        &with_images_not_calibrated(calibrated_demo(), &[uncalibrated]),
        0.5,
    );
    // Raised further on the reference alone, so the reference's record moves
    // against the others' and every other row's tile with it.
    let reference_image = {
        let (state, id, label) = on_the_bench(start.clone());
        let track = track(&state, id, &label);
        image_of(&track, reference_of(&track))
    };
    let start = with_exposure_raised(&start, reference_image, 0.5);
    let (mut state, id, label) = on_the_bench(start);
    let track = self::track(&state, id, &label);
    let reference = reference_of(&track);
    let rows = track.observations.len();
    let corrected_rows: Vec<usize> = (0..rows)
        .filter(|&o| o != reference && image_of(&track, o) != uncalibrated)
        .collect();
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let before: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    let textures: Vec<_> = (0..rows)
        .map(|o| {
            panel
                .corrected_tiles
                .get(&o)
                .map(|t| t.as_ref().unwrap().id())
        })
        .collect();

    // The box: clear draws the tiles as rendered, ticked again the same
    // mapped textures.
    panel.colour_correction = false;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for o in 0..rows {
        let (rendered, _) = rendered_and_common(&state, id, &track, o);
        assert!(
            *drawn_tile(&panel, &uploaded, o) == rendered,
            "row {o} clear"
        );
    }
    panel.colour_correction = true;
    frames(&mut panel, &ctx, &state, &mut uploaded);
    for (o, texture) in textures.iter().enumerate() {
        assert_eq!(
            panel
                .corrected_tiles
                .get(&o)
                .map(|t| t.as_ref().unwrap().id()),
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
    let calibrated: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    for (o, drawn) in calibrated.iter().enumerate() {
        let (rendered, expected, _) = expected(&state, id, &track, o);
        if o == reference {
            assert_eq!(colours(&panel)[o], TileColour::Reference);
            assert!(*drawn == rendered, "row {o} recalibrated");
        } else {
            assert_eq!(colours(&panel)[o], TileColour::Corrected);
            assert!(
                *drawn == expected.expect("calibrated"),
                "row {o} recalibrated"
            );
        }
    }
    for &o in &corrected_rows {
        assert!(
            calibrated[o] != before[o],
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

/// *Set as reference* on another row redraws the rows in the new reference
/// photograph's colours on the first frame after it lands: the new
/// reference's row as rendered, and the old one's in the new reference's
/// colours.
#[test]
fn a_change_of_reference_redraws_the_rows_on_the_frame_it_lands() {
    let (mut state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let old = reference_of(&track);
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let new = (0..track.observations.len())
        .find(|&o| o != old && super::super::table::set_reference_offer(&track, o) == Some(Ok(())))
        .expect("a row that can be the reference");
    let before = drawn_tile(&panel, &uploaded, new).clone();
    assert_eq!(colours(&panel)[new], TileColour::Corrected);

    state
        .set_bench_reference(id, &label, new)
        .expect("an in row with a keypoint");
    state.settle_bench_evaluation();
    let track = self::track(&state, id, &label);
    assert_eq!(reference_of(&track), new);
    frame(&mut panel, &ctx, &state, Vec::new(), &mut uploaded);
    assert_eq!(colours(&panel)[new], TileColour::Reference);
    assert_eq!(colours(&panel)[old], TileColour::Corrected);
    for o in 0..track.observations.len() {
        let (rendered, expected, _) = expected(&state, id, &track, o);
        let drawn = drawn_tile(&panel, &uploaded, o);
        match expected {
            Some(expected) => assert!(*drawn == expected, "row {o}"),
            None => assert!(*drawn == rendered, "row {o}"),
        }
    }
    assert!(*drawn_tile(&panel, &uploaded, new) != before);
}

/// The mapped pictures are kept against the reference they were mapped to:
/// the check that runs before anything is drawn keeps them for the track
/// they were mapped on and drops them for the same track with another
/// reference, even where nothing else about the track moved.
#[test]
fn a_change_of_reference_alone_drops_the_mapped_tiles() {
    let (state, id, label) = on_the_bench(calibrated_demo().clone());
    let track = track(&state, id, &label);
    let mut panel = TrackBody::new();
    panel.colour_correction = true;
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    assert!(!panel.corrected_tiles.is_empty());
    let recon = state.node(id).expect("loaded").recon();
    panel.recolour_if_stale(recon, &track);
    assert!(!panel.corrected_tiles.is_empty(), "the same reference");

    let mut moved = (*track).clone();
    let Stage::Track(payload) = &mut moved.stage else {
        panic!("a track-stage track");
    };
    payload.reference = Some(other_than_reference(&track));
    panel.recolour_if_stale(recon, &moved);
    assert!(panel.corrected_tiles.is_empty(), "another reference");
    assert!(panel.corrected_contexts.is_empty());
}

/// The frame whose click ticks the box draws the tiles of the model the
/// node holds then, even where the box was ticked before, cleared, and the
/// model changed while it was clear: the click ticks the box partway through
/// the frame, after the panel looked at the model, and egui need not draw
/// another frame after it.
#[test]
fn the_frame_that_ticks_the_box_draws_the_current_model() {
    let start = with_exposures_raised(calibrated_demo(), 0.5);
    // Raised further on the reference alone, so the calibration moves the
    // reference's record against the others' and every other row's tile with
    // it.
    let reference_image = {
        let (state, id, label) = on_the_bench(start.clone());
        let track = track(&state, id, &label);
        image_of(&track, reference_of(&track))
    };
    let (mut state, id, label) = on_the_bench(with_exposure_raised(&start, reference_image, 0.5));
    let track = track(&state, id, &label);
    let reference = reference_of(&track);
    let rows = track.observations.len();
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    let mut uploaded = Uploaded::new();
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let at = menu_entry_pos(&mut panel, &ctx, &state, COLOUR_CORRECTION_LABEL);
    let click = |panel: &mut TrackBody, state: &AppState, uploaded: &mut Uploaded| {
        click_at(panel, &ctx, state, at, uploaded);
    };

    click(&mut panel, &state, &mut uploaded);
    assert!(panel.colour_correction, "the click ticks the box");
    frames(&mut panel, &ctx, &state, &mut uploaded);
    let before: Vec<egui::ColorImage> = (0..rows)
        .map(|o| drawn_tile(&panel, &uploaded, o).clone())
        .collect();
    click(&mut panel, &state, &mut uploaded);
    assert!(!panel.colour_correction, "the click clears the box");

    state
        .start_calibrate_colour_model(id, ColourCalibrationKind::Joint)
        .expect("not refused");
    state.finish_background_tasks();
    assert!(Arc::ptr_eq(&self::track(&state, id, &label), &track));

    click(&mut panel, &state, &mut uploaded);
    assert!(panel.colour_correction, "the click ticks the box again");
    for (o, old) in before.iter().enumerate() {
        if o == reference {
            continue;
        }
        assert_eq!(colours(&panel)[o], TileColour::Corrected, "row {o}");
        let (_, expected, _) = expected(&state, id, &track, o);
        let drawn = drawn_tile(&panel, &uploaded, o);
        assert!(
            *drawn == expected.expect("calibrated"),
            "row {o} on the click frame"
        );
        assert!(*drawn != *old, "row {o} drew the old model's tile");
    }
}
