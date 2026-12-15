// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for the tiles of a track whose patch surface is measured: each row's
//! tile is its render through the surface, with no colour where the view does
//! not see it, lined up with the *Visibility* overlay; the hover view holds
//! that tile in its middle and the patch's plane around it, with its marks
//! read onto the surface; and a track whose tiles are the flat square's draws
//! exactly the flat warp.

use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use sfmtool_core::bench::{EditableTrack, RenderSurface};
use sfmtool_core::camera::sampler::{render_source_tile, ViewRegions};
use sfmtool_core::camera::{CameraIntrinsics, CameraModel, TiledPhotograph, WarpMap};
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::stored_bitmap::render_observation_tile;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::PatchSurfaceHeights;
use sfmtool_core::{PatchSurfaceStatus, SfmrReconstruction};
use sfmtool_sfmr_format::{pack_visibility_bits, PATCH_HEIGHT_EXCLUDED};

use super::super::patch::PATCH_RES;
use super::super::patch_surface::{shown_surface, visibility_image, UNSEEN_TINT};
use super::super::tile::{self, render_surface, surface_place, tile_sampler};
use super::super::TrackBody;
use super::{cache_photographs, input, pool, POINT};
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;

/// How a fixture's point holds its patch surface.
#[derive(Clone, Copy, PartialEq)]
enum Surface {
    /// The node holds no patch surfaces.
    None,
    /// The node holds patch surfaces and the point's is unmeasured.
    Unmeasured,
    /// The point's surface is measured but flat: every texel included at
    /// height 0, and every view sees all of it.
    MeasuredFlat,
    /// The point's surface is measured: its top row runs from excluded at
    /// texel 0 through heights of `±1` half-extent, the rest slopes gently,
    /// and its first observation (image 0) does not see texels 5 and 6.
    Measured,
}

/// The demo node with [`POINT`] holding `surface`, its photographs cached,
/// [`POINT`] selected and its viewed track built.
fn node(surface: Surface) -> (AppState, ReconId) {
    let mut recon: SfmrReconstruction = crate::state::edits::tests::projected_embedded_demo(12);
    if surface != Surface::None {
        recon = recon
            .to_patch_surfaces(&Progress::none())
            .expect("a framed value");
    }
    if matches!(surface, Surface::MeasuredFlat | Surface::Measured) {
        let point_set = &mut recon.point_set;
        let first = point_set.observation_offsets[POINT as usize];
        let columns = Arc::make_mut(point_set.patch_surface.as_mut().expect("surfaces"));
        let r = columns.resolution;
        let p = POINT as usize;
        columns.status[p] = PatchSurfaceStatus::Measured.code();
        if surface == Surface::Measured {
            for y in 0..r {
                for x in 0..r {
                    columns.height_codes_y_x[[p, y, x]] = (4 * x as i32 - 2 * y as i32) as i8;
                }
            }
            columns.height_codes_y_x[[p, 0, 0]] = PATCH_HEIGHT_EXCLUDED;
            columns.height_codes_y_x[[p, 0, 1]] = 127;
            columns.height_codes_y_x[[p, 0, 2]] = -127;
            let mut seen = vec![true; r * r];
            seen[0] = false;
            seen[5] = false;
            seen[6] = false;
            columns
                .visibility_y_x_bits
                .row_mut(first)
                .assign(&ndarray::Array1::from(pack_visibility_bits(&seen)));
        }
    }
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    cache_photographs(&mut state, id);
    state.select_point(PointRef::new(id, POINT as usize));
    state.refresh_viewed_track();
    (state, id)
}

/// The viewed track of `state`.
fn viewed(state: &AppState) -> Arc<EditableTrack> {
    Arc::clone(&state.viewed_track().expect("a viewed track").track)
}

/// The cached photograph of `observation`'s image.
fn photograph(
    state: &AppState,
    id: ReconId,
    track: &EditableTrack,
    observation: usize,
) -> Arc<TiledPhotograph> {
    let image = track.observations[observation].image as usize;
    state
        .cached_photograph(id, image)
        .expect("a cached photograph")
}

/// The flat tile of `observation` as the panel drew every track-stage tile
/// before tiles followed a surface: the patch slid onto the observation's
/// keypoint, warped by `WarpMap::from_patch` at [`PATCH_RES`] with the row's
/// sampler, every texel opaque.
fn flat_tile(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    src: &TiledPhotograph,
) -> egui::ColorImage {
    let row = &track.observations[observation];
    let site = crate::bench::observation_site(row).expect("a site");
    let payload = track.track().expect("the track stage");
    let camera = crate::scene::image_intrinsics(&recon.image_set, row.image as usize).unwrap();
    let pose = crate::scene::cam_from_world(&recon.image_set.images[row.image as usize]);
    let frame =
        payload
            .patch_frame
            .as_ref()
            .unwrap()
            .seen_at_keypoint(&camera, &pose, Some(site.pixel));
    let mut map = WarpMap::from_patch(&frame, &camera, &pose, PATCH_RES);
    let rendered = render_source_tile(
        &mut ViewRegions::new(src, &pool()),
        &mut map,
        tile_sampler(recon, track, observation, None),
        &Progress::none(),
    )
    .unwrap();
    let rgba: Vec<u8> = rendered
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|px| [px[0], px[1], px[2], 255])
        .collect();
    let side = PATCH_RES as usize;
    egui::ColorImage::from_rgba_unmultiplied([side, side], &rgba)
}

/// The alpha of every pixel of `image`.
fn alphas(image: &egui::ColorImage) -> Vec<u8> {
    image.pixels().iter().map(|p| p.a()).collect()
}

/// Each row's tile of a measured track is the row's render through the
/// surface, core's `render_observation_tile` at the tile's resolution with the
/// bench's sampler rule, which chooses from the Jacobian of the map through
/// the surface: equal colour at every sample that render carries data at, and
/// no colour (alpha 0) at every sample it carries none at. The view that does
/// not see texels 5 and 6 loses them as well as the excluded texel 0, the
/// other views only texel 0, and the heights move the samples off the flat
/// tile's.
#[test]
fn a_measured_tracks_tile_is_its_render_through_the_surface() {
    let (state, id) = node(Surface::Measured);
    let track = viewed(&state);
    let recon = state.node(id).expect("loaded").recon();
    let surface = render_surface(recon, &track).expect("the track follows its surface");
    let payload = track.track().expect("the track stage");
    let mut unseen = Vec::new();
    for observation in 0..track.observations.len() {
        let row = &track.observations[observation];
        let src = photograph(&state, id, &track, observation);
        let drawn = tile::image(recon, &track, observation, Some(&surface), &src, &pool())
            .unwrap()
            .expect("a tile");
        let camera = crate::scene::image_intrinsics(&recon.image_set, row.image as usize).unwrap();
        let pose = crate::scene::cam_from_world(&recon.image_set.images[row.image as usize]);
        let view = ProjectedImage {
            camera: &camera,
            cam_from_world: &pose,
            source: &src,
        };
        let pool = pool();
        let want = render_observation_tile(
            payload.patch_frame.as_ref().unwrap(),
            Some(&surface.of_image(row.image)),
            &view,
            &mut ViewRegions::new(&src, &pool),
            Some(crate::bench::observation_site(row).unwrap().pixel),
            PATCH_RES as usize,
            crate::bench::sampler_choice(),
            &Progress::none(),
        )
        .unwrap();
        let side = PATCH_RES as usize;
        assert_eq!(drawn.resolution(), [side, side]);
        for k in 0..side * side {
            let [r, g, b, a] = drawn.pixels()[k].to_array();
            if want.valid[k] {
                let (y, x) = (k / side, k % side);
                assert_eq!(
                    [r, g, b, a],
                    [
                        want.samples[[y, x, 0]],
                        want.samples[[y, x, 1]],
                        want.samples[[y, x, 2]],
                        255
                    ],
                    "observation {observation}, sample {k}"
                );
            } else {
                assert_eq!(a, 0, "observation {observation}, sample {k} has colour");
            }
        }
        let flat = flat_tile(recon, &track, observation, &src);
        assert!(
            (0..side * side)
                .any(|k| drawn.pixels()[k].a() == 255 && drawn.pixels()[k] != flat.pixels()[k]),
            "observation {observation}'s tile is the flat square's"
        );
        unseen.push(alphas(&drawn).iter().filter(|&&a| a == 0).count());
    }
    // Texel 0 is 1/144 of the tile; texels 5 and 6 are two more.
    assert!(unseen[1] > 0, "the excluded texel has colour: {unseen:?}");
    assert_eq!(unseen[1], unseen[2], "{unseen:?}");
    assert!(
        unseen[0] > 2 * unseen[1],
        "image 0's unseen texels have colour: {unseen:?}"
    );
}

/// The *Visibility* overlay lines up with the tile: under every sample of the
/// tile, the overlay's texel is the one the tile reads, so a sample has no
/// colour exactly where the overlay tints its texel unseen or its texel is
/// excluded, and is opaque everywhere the overlay leaves clear.
#[test]
fn the_visibility_overlay_lines_up_with_the_texels_the_tile_leaves_without_colour() {
    let (state, id) = node(Surface::Measured);
    let track = viewed(&state);
    let recon = state.node(id).expect("loaded").recon();
    let surface = render_surface(recon, &track).expect("the track follows its surface");
    let rows = shown_surface(recon, &track).expect("a shown surface");
    let r = rows.resolution;
    let heights = PatchSurfaceHeights::from_codes(&rows.height_codes_y_x, r).unwrap();
    for observation in 0..track.observations.len() {
        let image = track.observations[observation].image;
        let src = photograph(&state, id, &track, observation);
        let drawn = tile::image(recon, &track, observation, Some(&surface), &src, &pool())
            .unwrap()
            .expect("a tile");
        let overlay = visibility_image(&rows, image);
        let n = overlay.resolution()[0];
        let k = n / r;
        let side = PATCH_RES as usize;
        let mut tinted = 0;
        for (i, pixel) in drawn.pixels().iter().enumerate() {
            // The overlay's pixel under the sample's centre, both drawn over
            // the same square.
            let at = |c: usize| (((c as f64 + 0.5) / side as f64) * n as f64) as usize;
            let (x, y) = (at(i % side), at(i / side));
            let texel = (y / k) * r + x / k;
            let under = overlay.pixels()[y * n + x];
            let excluded = heights.texel_height(texel).is_none();
            tinted += usize::from(under == UNSEEN_TINT);
            assert_eq!(
                pixel.a() == 0,
                under == UNSEEN_TINT || excluded,
                "observation {observation}, sample {i} under texel {texel}"
            );
        }
        assert_eq!(tinted > 0, observation == 0, "observation {observation}");
    }
}

/// A track whose tiles are the flat square's draws exactly the flat warp, as
/// the panel drew every tile before tiles followed a surface: on a node with no
/// patch surfaces, for an unmeasured surface, and for a measured surface that
/// is flat and seen whole, whose render is the flat render. The hover view of
/// the last says its box holds the patch surface, as it does: the measured
/// surface the row's readings were taken through.
#[test]
fn a_track_whose_tiles_are_flat_draws_the_flat_warp() {
    for surface in [Surface::None, Surface::Unmeasured, Surface::MeasuredFlat] {
        let (state, id) = node(surface);
        let track = viewed(&state);
        let recon = state.node(id).expect("loaded").recon();
        let render = render_surface(recon, &track);
        assert_eq!(
            render.is_some(),
            surface == Surface::MeasuredFlat,
            "which tracks carry a render surface"
        );
        for observation in 0..track.observations.len() {
            let src = photograph(&state, id, &track, observation);
            let drawn = tile::image(recon, &track, observation, render.as_ref(), &src, &pool())
                .unwrap()
                .expect("a tile");
            assert!(
                drawn == flat_tile(recon, &track, observation, &src),
                "observation {observation}'s tile is not the flat warp"
            );
            let context = tile::context(recon, &track, observation, render.as_ref(), &src, &pool())
                .unwrap()
                .expect("a context");
            let flat = tile::context(recon, &track, observation, None, &src, &pool())
                .unwrap()
                .expect("a context");
            assert!(
                context.image == flat.image,
                "observation {observation}'s hover view"
            );
            assert_eq!(context.keypoint, flat.keypoint);
            assert_eq!(context.projection, flat.projection);
            // A measured surface, flat or not, is the surface the row's
            // readings were taken through, and its hover view says so.
            assert_eq!(context.on_surface, surface == Surface::MeasuredFlat);
        }
    }
}

/// The hover view of a measured track's tile holds the tile in its box, texel
/// for texel and without colour where the tile has none, and around the box
/// the patch's plane, the flat hover view's picture; its caption says so.
#[test]
fn the_hover_view_holds_the_surface_tile_in_its_box_and_the_plane_around_it() {
    let (state, id) = node(Surface::Measured);
    let track = viewed(&state);
    let recon = state.node(id).expect("loaded").recon();
    let surface = render_surface(recon, &track).expect("the track follows its surface");
    let observation = 0;
    let src = photograph(&state, id, &track, observation);
    let drawn = tile::image(recon, &track, observation, Some(&surface), &src, &pool())
        .unwrap()
        .expect("a tile");
    let context = tile::context(recon, &track, observation, Some(&surface), &src, &pool())
        .unwrap()
        .expect("a context");
    let flat = tile::context(recon, &track, observation, None, &src, &pool())
        .unwrap()
        .expect("a context");
    let side = context.image.resolution()[0];
    let (x0, y0) = (
        context.patch_box.min.x as usize,
        context.patch_box.min.y as usize,
    );
    let w = drawn.resolution()[0];
    assert_eq!(context.patch_box.width() as usize, w);
    let mut differs_outside = 0;
    for y in 0..side {
        for x in 0..side {
            let at = context.image.pixels()[y * side + x];
            if (x0..x0 + w).contains(&x) && (y0..y0 + w).contains(&y) {
                assert_eq!(
                    at,
                    drawn.pixels()[(y - y0) * w + (x - x0)],
                    "({x}, {y}) in the box"
                );
            } else {
                differs_outside += usize::from(at != flat.image.pixels()[y * side + x]);
            }
        }
    }
    assert_eq!(
        differs_outside, 0,
        "the picture around the box is not the plane"
    );
    assert!(context.on_surface);

    // The dot sits where the tile shows the keypoint: the surface's point
    // under it projects onto the keypoint.
    let row = &track.observations[observation];
    let pixel = crate::bench::observation_site(row).unwrap().pixel;
    let camera = crate::scene::image_intrinsics(&recon.image_set, row.image as usize).unwrap();
    let pose = crate::scene::cam_from_world(&recon.image_set.images[row.image as usize]);
    let frame = track
        .track()
        .unwrap()
        .patch_frame
        .as_ref()
        .unwrap()
        .seen_at_keypoint(&camera, &pose, Some(pixel));
    let heights = surface.of_image(row.image).heights;
    let dot = context.keypoint.expect("a dot");
    let half = side as f64 / 2.0;
    let k = side as f64 / w as f64;
    let s = (f64::from(dot.x) - half) / half * k;
    let t = (half - f64::from(dot.y)) / half * k;
    let (h, _) = heights.height_at(s, t).expect("the dot is on the surface");
    let lift = frame.normal() * (frame.half_extent[0] * frame.half_extent[1]).sqrt();
    let world = frame.center
        + frame.u_axis * (s * frame.half_extent[0])
        + frame.v_axis * (t * frame.half_extent[1])
        + lift * h;
    let seen = camera
        .project_homogeneous(&pose, world.coords, frame.w)
        .unwrap();
    assert!(
        (seen[0] - pixel[0]).hypot(seen[1] - pixel[1]) < 1e-3,
        "the dot's surface point projects to {seen:?}, not the keypoint {pixel:?}"
    );
    assert!(
        h != 0.0,
        "the surface is at height 0 under the dot, which proves less"
    );
    let caption = tile::context_caption(&context);
    assert!(caption.contains("patch surface"), "{caption}");
    assert!(!tile::context_caption(&flat).contains("patch surface"));
}

/// A pinhole camera at the origin looking down `+z` (a half turn about `x`
/// from the identity, which looks down `-z`), and a patch at `z = 5` turned
/// 40° about its `v` axis, so a height along its normal moves where a place on
/// it projects.
fn oblique_view() -> (CameraIntrinsics, RigidTransform, OrientedPatch) {
    let camera = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 400.0,
            focal_length_y: 400.0,
            principal_point_x: 200.0,
            principal_point_y: 200.0,
        },
        width: 400,
        height: 400,
        rolling_shutter: None,
    };
    let pose = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0; 3]);
    let angle = 40f64.to_radians();
    let patch = OrientedPatch::new(
        Point3::new(0.1, -0.05, 5.0),
        Vector3::new(angle.cos(), 0.0, angle.sin()),
        -Vector3::y(),
        [0.5, 0.5],
    );
    (camera, pose, patch)
}

/// A pixel read onto a sloped surface lands where the surface's point that
/// projects to it lies, not where the pixel meets the patch's plane; a pixel
/// whose place is excluded, or a point at infinity, keeps the plane's place.
#[test]
fn a_pixel_is_read_onto_the_surface_where_the_surface_shows_it() {
    let (camera, pose, patch) = oblique_view();
    let r = 6;
    let mut codes: Vec<i8> = (0..r * r)
        .map(|i| (20 * (i % r) as i32 - 40) as i8)
        .collect();
    codes[0] = PATCH_HEIGHT_EXCLUDED;
    let heights = PatchSurfaceHeights::from_codes(&codes, r).unwrap();
    let lift = patch.normal() * (patch.half_extent[0] * patch.half_extent[1]).sqrt();
    let on_surface = |s: f64, t: f64| {
        let (h, _) = heights.height_at(s, t).unwrap();
        let world = patch.center
            + patch.u_axis * (s * patch.half_extent[0])
            + patch.v_axis * (t * patch.half_extent[1])
            + lift * h;
        camera
            .project_homogeneous(&pose, world.coords, 1.0)
            .unwrap()
    };
    let on_plane = |pixel: [f64; 2]| {
        let offset = patch.keypoint_plane_offset(&camera, &pose, pixel).unwrap();
        [
            offset.dot(&patch.u_axis) / patch.half_extent[0],
            offset.dot(&patch.v_axis) / patch.half_extent[1],
        ]
    };
    for (s, t) in [(0.0, 0.0), (0.4, -0.3), (-0.5, 0.6), (0.8, 0.1)] {
        let pixel = on_surface(s, t);
        let start = on_plane(pixel);
        assert!(
            (start[0] - s).abs() > 0.01,
            "the plane already finds ({s}, {t}): {start:?}"
        );
        let (found_s, found_t) =
            surface_place(&patch, &heights, &camera, &pose, pixel).expect("on the surface");
        assert!(
            (found_s - s).abs() < 1e-6 && (found_t - t).abs() < 1e-6,
            "({s}, {t}) read as ({found_s}, {found_t})"
        );
    }
    // Texel 0, the top-left corner, is excluded.
    let excluded = [-0.9, 0.9];
    let world = patch.center
        + patch.u_axis * (excluded[0] * patch.half_extent[0])
        + patch.v_axis * (excluded[1] * patch.half_extent[1]);
    let pixel = camera
        .project_homogeneous(&pose, world.coords, 1.0)
        .unwrap();
    assert_eq!(surface_place(&patch, &heights, &camera, &pose, pixel), None);
    let mut far = patch.clone();
    far.w = 0.0;
    assert_eq!(surface_place(&far, &heights, &camera, &pose, pixel), None);
}

/// In whole frames, the texture the panel uploads for each row of a measured
/// track is that row's surface tile, which has samples without colour, and
/// for an unmeasured track the flat tile, opaque throughout.
#[test]
fn the_panel_uploads_the_surface_tile_of_a_measured_track() {
    for surface in [Surface::Measured, Surface::Unmeasured] {
        let (state, id) = node(surface);
        let track = viewed(&state);
        let recon = state.node(id).expect("loaded").recon();
        let render: Option<RenderSurface> = render_surface(recon, &track);
        let mut panel = TrackBody::new();
        let ctx = egui::Context::default();
        let mut uploaded = std::collections::HashMap::new();
        for _ in 0..2 {
            let mut output = ctx.run_ui(input(Vec::new()), |ui| {
                panel.show(ui, &state);
            });
            for (texture, deltas) in &output.textures_delta.set {
                for delta in deltas {
                    let egui::ImageData::Color(image) = &delta.image;
                    uploaded.insert(*texture, Arc::clone(image));
                }
            }
            output.textures_delta.clear();
        }
        assert_eq!(panel.tiles.len(), track.observations.len());
        for observation in 0..track.observations.len() {
            let texture = panel.tiles[&observation].as_ref().expect("a tile").id();
            let shown = &uploaded[&texture];
            let src = photograph(&state, id, &track, observation);
            let want = tile::image(recon, &track, observation, render.as_ref(), &src, &pool())
                .unwrap()
                .expect("a tile");
            assert!(**shown == want, "observation {observation}'s uploaded tile");
            assert_eq!(
                shown.pixels().iter().any(|p| p.a() == 0),
                surface == Surface::Measured,
                "observation {observation}"
            );
        }
    }
}
