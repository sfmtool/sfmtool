// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for the pictures of a track's patch surface: the height field the
//! header draws and the visibility bits over each row's tile, built headless
//! from hand-made rows, and the header and rows drawn in whole frames on a
//! node that holds a measured surface, an unmeasured one, or none.

use std::sync::Arc;

use sfmtool_core::bench::TrackPatchSurface;
use sfmtool_core::reconstruction::StoredPatchFrame;
use sfmtool_core::{PatchSurfaceStatus, SfmrReconstruction};
use sfmtool_sfmr_format::{pack_visibility_bits, PATCH_HEIGHT_EXCLUDED};

use super::super::patch_surface::{
    height_image, on_hatch, picture_scale, unseen_texels, visibility_image, EXCLUDED_STRIPE_ALPHA,
    UNSEEN_TINT, VISIBILITY_LABEL,
};
use super::super::TrackBody;
use super::{cache_photographs, input, run_frame, POINT};
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;

/// The blue end, the pale middle and the red end of the height ramp.
const BLUE: egui::Color32 = egui::Color32::from_rgb(33, 102, 172);
const MIDDLE: egui::Color32 = egui::Color32::from_rgb(236, 236, 236);
const RED: egui::Color32 = egui::Color32::from_rgb(178, 24, 43);

/// A measured 4 × 4 surface: texel 0 excluded, texel 1 at `+1`, texel 2 at
/// `−1`, texel 3 at `+0.5` or so, and the rest at `0`. Image 7 sees every
/// included texel but 5 and 6; image 9 has no bits of its own.
fn rows() -> TrackPatchSurface {
    let mut codes = vec![0i8; 16];
    codes[0] = PATCH_HEIGHT_EXCLUDED;
    codes[1] = 127;
    codes[2] = -127;
    codes[3] = 80;
    let mut seen = vec![true; 16];
    seen[0] = false;
    seen[5] = false;
    seen[6] = false;
    TrackPatchSurface {
        frame: StoredPatchFrame {
            position: [0.0, 0.0, 0.0],
            w: 1.0,
            u: [1.0, 0.0, 0.0],
            v: [0.0, 1.0, 0.0],
        },
        status: PatchSurfaceStatus::Measured,
        resolution: 4,
        height_codes_y_x: codes,
        visibility_y_x_bits: vec![(7, pack_visibility_bits(&seen))],
    }
}

/// The pixels of `image` that lie in texel `texel` of a surface of `r` texels
/// a side, each with its picture coordinates.
fn texel_pixels(
    image: &egui::ColorImage,
    r: usize,
    texel: usize,
) -> Vec<(usize, usize, egui::Color32)> {
    let k = image.resolution()[0] / r;
    let (tx, ty) = (texel % r, texel / r);
    let mut out = Vec::new();
    for y in ty * k..(ty + 1) * k {
        for x in tx * k..(tx + 1) * k {
            out.push((x, y, image.pixels()[y * image.resolution()[0] + x]));
        }
    }
    out
}

/// The single colour every pixel of texel `texel` is drawn in.
fn texel_colour(image: &egui::ColorImage, r: usize, texel: usize) -> egui::Color32 {
    let pixels = texel_pixels(image, r, texel);
    let first = pixels[0].2;
    assert!(
        pixels.iter().all(|&(_, _, c)| c == first),
        "texel {texel} is not one colour"
    );
    first
}

/// Each included texel takes its height's colour on a ramp scaled to the
/// largest height, `+1` red, `−1` blue and `0` the pale middle, and the
/// scale is that largest height; an excluded texel is hatched, grey on the
/// stripes and transparent between them.
#[test]
fn the_height_field_colours_heights_symmetrically_and_hatches_excluded_texels() {
    let rows = rows();
    let (image, scale) = height_image(&rows);
    assert_eq!(scale, 1.0);
    let k = picture_scale(4);
    assert_eq!(image.resolution(), [4 * k, 4 * k]);
    assert!(4 * k >= 64, "the picture is {} pixels across", 4 * k);
    assert_eq!(texel_colour(&image, 4, 1), RED);
    assert_eq!(texel_colour(&image, 4, 2), BLUE);
    assert_eq!(texel_colour(&image, 4, 4), MIDDLE);
    let half = texel_colour(&image, 4, 3);
    assert!(
        half.r() > MIDDLE.r() - 40 && half.b() < MIDDLE.b() - 40,
        "a height of about +0.5 is not between the middle and red: {half:?}"
    );
    let excluded = texel_pixels(&image, 4, 0);
    assert!(excluded.iter().any(|&(x, y, _)| on_hatch(x, y)));
    assert!(excluded.iter().any(|&(x, y, _)| !on_hatch(x, y)));
    for (x, y, colour) in excluded {
        let expected = if on_hatch(x, y) {
            egui::Color32::from_gray(128)
        } else {
            egui::Color32::TRANSPARENT
        };
        assert_eq!(colour, expected, "pixel ({x}, {y}) of the excluded texel");
    }

    // A measured surface that is flat everywhere it is included draws every
    // included texel at the ramp's middle, with a scale of 0.
    let mut flat = rows;
    flat.height_codes_y_x = vec![0; 16];
    let (image, scale) = height_image(&flat);
    assert_eq!(scale, 0.0);
    for texel in 0..16 {
        assert_eq!(texel_colour(&image, 4, texel), MIDDLE);
    }
}

/// A view's overlay tints the included texels it does not see, leaves the ones
/// it sees clear, and hatches the excluded ones in black; an image with no
/// bits of its own sees every included texel.
#[test]
fn the_visibility_overlay_tints_unseen_texels_and_hatches_excluded_ones() {
    let rows = rows();
    let image = visibility_image(&rows, 7);
    for texel in [5, 6] {
        assert_eq!(texel_colour(&image, 4, texel), UNSEEN_TINT, "texel {texel}");
    }
    for texel in [1, 2, 3, 4, 7, 15] {
        assert_eq!(
            texel_colour(&image, 4, texel),
            egui::Color32::TRANSPARENT,
            "texel {texel}"
        );
    }
    for (x, y, colour) in texel_pixels(&image, 4, 0) {
        let expected = if on_hatch(x, y) {
            egui::Color32::from_black_alpha(EXCLUDED_STRIPE_ALPHA)
        } else {
            egui::Color32::TRANSPARENT
        };
        assert_eq!(colour, expected, "pixel ({x}, {y}) of the excluded texel");
    }
    assert_eq!(unseen_texels(&rows, 7), 2);

    let default = visibility_image(&rows, 9);
    for texel in 1..16 {
        assert_eq!(
            texel_colour(&default, 4, texel),
            egui::Color32::TRANSPARENT,
            "texel {texel} of an image with no bits"
        );
    }
    assert_eq!(unseen_texels(&rows, 9), 0);
}

/// The demo node with patch surfaces, [`POINT`]'s surface measured when
/// `measured`: its texel 0 excluded, texel 1 at `+1` and texel 2 at `−1`, and
/// its first observation blind to texels 5 and 6. With `surfaces` false the
/// node holds none. [`POINT`] is selected and its viewed track built.
fn node_with_surface(surfaces: bool, measured: bool) -> (AppState, ReconId) {
    let mut recon: SfmrReconstruction = crate::state::edits::tests::projected_embedded_demo(12);
    if surfaces {
        recon = recon
            .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
            .expect("a framed value");
    }
    if measured {
        let point_set = &mut recon.point_set;
        let first = point_set.observation_offsets[POINT as usize];
        let columns = Arc::make_mut(point_set.patch_surface.as_mut().expect("surfaces"));
        let r = columns.resolution;
        let p = POINT as usize;
        columns.status[p] = PatchSurfaceStatus::Measured.code();
        columns.height_codes_y_x[[p, 0, 0]] = PATCH_HEIGHT_EXCLUDED;
        columns.height_codes_y_x[[p, 0, 1]] = 127;
        columns.height_codes_y_x[[p, 0, 2]] = -127;
        let mut seen = vec![true; r * r];
        seen[0] = false;
        seen[5] = false;
        seen[6] = false;
        let bits = pack_visibility_bits(&seen);
        columns
            .visibility_y_x_bits
            .row_mut(first)
            .assign(&ndarray::Array1::from(bits));
    }
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    cache_photographs(&mut state, id);
    state.select_point(PointRef::new(id, POINT as usize));
    state.refresh_viewed_track();
    (state, id)
}

/// What one frame of `panel` painted and the labels of the check boxes it
/// drew.
fn frame(
    panel: &mut TrackBody,
    ctx: &egui::Context,
    state: &AppState,
) -> (Vec<String>, Vec<String>) {
    let texts = crate::test_support::painted_texts(ctx, input(Vec::new()), |ui| {
        panel.show(ui, state);
    });
    let output = ctx.run_ui(input(Vec::new()), |ui| {
        panel.show(ui, state);
    });
    let boxes = output
        .platform_output
        .accesskit_update
        .expect("AccessKit is on")
        .nodes
        .iter()
        .filter(|(_, node)| node.role() == egui::accesskit::Role::CheckBox)
        .filter_map(|(_, node)| node.label().map(str::to_string))
        .collect();
    (texts, boxes)
}

/// On a node with a measured surface the viewed point's header paints the
/// height field's scale and the *Visibility* box, and the rows upload an overlay for
/// each tile; clearing *Visibility* uploads none. An unmeasured surface paints
/// "unmeasured" and no box, and a node with no patch surfaces paints neither.
#[test]
fn the_header_draws_the_surface_a_node_holds_and_the_rows_their_visibility() {
    let (state, _) = node_with_surface(true, true);
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    run_frame(&mut panel, &ctx, &state);
    let (texts, boxes) = frame(&mut panel, &ctx, &state);
    assert!(texts.iter().any(|t| t == "\u{b1}1.00"), "{texts:?}");
    assert!(boxes.iter().any(|b| b == VISIBILITY_LABEL), "{boxes:?}");
    let rows = panel.rows().len();
    assert!(rows > 0, "the table drew no rows");
    assert!(!panel.overlays.is_empty(), "no tile carries an overlay");
    assert_eq!(
        panel.overlays.len(),
        panel.tiles.values().filter(|tile| tile.is_some()).count(),
        "each drawn tile carries an overlay"
    );

    panel.show_visibility = false;
    panel.overlays.clear();
    run_frame(&mut panel, &ctx, &state);
    assert!(
        panel.overlays.is_empty(),
        "an overlay was uploaded with Visibility clear"
    );

    let (state, _) = node_with_surface(true, false);
    let mut panel = TrackBody::new();
    run_frame(&mut panel, &ctx, &state);
    let (texts, boxes) = frame(&mut panel, &ctx, &state);
    assert!(texts.iter().any(|t| t == "unmeasured"), "{texts:?}");
    assert!(!boxes.iter().any(|b| b == VISIBILITY_LABEL), "{boxes:?}");
    assert!(panel.overlays.is_empty());

    let (state, _) = node_with_surface(false, false);
    let mut panel = TrackBody::new();
    run_frame(&mut panel, &ctx, &state);
    let (texts, boxes) = frame(&mut panel, &ctx, &state);
    assert!(
        !texts
            .iter()
            .any(|t| t == "unmeasured" || t.starts_with('\u{b1}')),
        "{texts:?}"
    );
    assert!(!boxes.iter().any(|b| b == VISIBILITY_LABEL), "{boxes:?}");
}
