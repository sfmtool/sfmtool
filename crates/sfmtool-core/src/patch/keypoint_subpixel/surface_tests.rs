// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The refiner through a measured patch surface, on a synthetic relief: the
//! slide Jacobian against finite differences of the render, recovery of the
//! true keypoints where the flat square is biased, the texels a view does not
//! see left out of its fit, and views with no surface refined as before.

use super::kernels::{render_surface_core, render_surface_core_with_jg, surface_slide_jacobian};
use super::*;
use crate::camera::image::{Gamma, ImageU8Pyramid};
use crate::camera::sampler::SamplerChoice;
use crate::camera::TiledPhotograph;
use crate::patch::normal_refine::Sampler;
use crate::patch::relief_scene::{
    heights, patch, render_relief, surface, truth, Scene, HALF, IMG_H, IMG_W, RES,
};

fn params() -> KeypointSubpixelParams {
    KeypointSubpixelParams {
        resolution: RES,
        ..KeypointSubpixelParams::default()
    }
}

/// Refine every view from its true keypoint moved by `nudge` (the reference,
/// view 0, unmoved), each view rendered through `surface_of(view)`, and give
/// each view's distance from its true keypoint.
fn errors<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
) -> Vec<f64> {
    errors_with(scene, nudge, surface_of, &params())
}

/// [`errors`] under `params`.
fn errors_with<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
    params: &KeypointSubpixelParams,
) -> Vec<f64> {
    let views = scene.views();
    let truth = truth(&views);
    let seeds: Vec<Option<[f64; 2]>> = truth
        .iter()
        .enumerate()
        .map(|(k, t)| {
            Some(if k == 0 {
                *t
            } else {
                [t[0] + nudge[0], t[1] + nudge[1]]
            })
        })
        .collect();
    let out = refine_patch_keypoints(
        &patch(),
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2, 3],
        Some(&seeds),
        Some(0),
        surface_of,
        params,
        &Progress::none(),
    )
    .unwrap();
    out.keypoints
        .iter()
        .zip(&truth)
        .map(|(k, t)| (k[0] - t[0]).hypot(k[1] - t[1]))
        .collect()
}

/// Through the surface the refiner brings every view back to within 0.01 px
/// of its true keypoint from 0.5 px off it (0.003 to 0.004 px here), where
/// the flat square, which the relief does not lie on, leaves the off-axis
/// views 0.3 to 0.55 px from theirs.
#[test]
fn the_surface_recovers_the_true_keypoints_the_flat_square_misses() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let flat = errors(&scene, nudge, |_| None);
    let through = errors(&scene, nudge, |_| Some(&measured));
    assert_eq!(flat[0], 0.0);
    assert_eq!(through[0], 0.0);
    let worst_flat = flat[1..].iter().cloned().fold(0.0, f64::max);
    let worst_through = through[1..].iter().cloned().fold(0.0, f64::max);
    assert!(worst_through < 0.01, "through the surface {through:?}");
    assert!(
        worst_flat > 4.0 * worst_through && worst_flat > 0.25,
        "flat {flat:?}, through the surface {through:?}"
    );
}

/// The slide Jacobian composed with the image gradient is the derivative of
/// the render through the surface as the frame slides: it matches central
/// differences of the rendered values at offsets a thousandth of a grid px
/// either side, and on this relief differs from the map's grid Jacobian,
/// which follows the change in height from texel to texel.
#[test]
fn the_slide_derivative_matches_finite_differences_of_the_render() {
    let scene = Scene::new();
    let views = scene.views();
    let view = &views[1];
    let heights = heights();
    let p = patch();
    let support = crate::patch::normal_refine::build_support(params().window, RES);
    let n = support.pixels.len();
    let wpp = 2.0 * HALF / RES as f64;
    let mut regions = crate::camera::sampler::test_regions(view.source);
    let mut img = crate::camera::image::ImageF32WithGrad::empty();
    let at = |au: f64, av: f64, regions: &mut ViewRegions<'_>, img: &mut _| {
        let (mut g, mut ju, mut jv) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        assert!(render_surface_core_with_jg(
            &p,
            &heights,
            view,
            regions,
            au,
            av,
            wpp,
            wpp,
            RES,
            Sampler::Bilinear,
            &support,
            1,
            &mut g,
            &mut ju,
            &mut jv,
            img,
            &Progress::none(),
        )
        .unwrap());
        (g, ju, jv)
    };
    let (au, av) = (0.31, -0.17);
    let eps = 1e-3;
    let (_, ju, jv) = at(au, av, &mut regions, &mut img);
    let (up, ..) = at(au + eps, av, &mut regions, &mut img);
    let (um, ..) = at(au - eps, av, &mut regions, &mut img);
    let (vp, ..) = at(au, av + eps, &mut regions, &mut img);
    let (vm, ..) = at(au, av - eps, &mut regions, &mut img);
    // A bilinear read's gradient jumps where a sample crosses a pixel
    // boundary, so a few pixels whose sample sits within `eps` of one differ;
    // the rest agree to the rounding of the `f32` values.
    let mut agree = 0;
    let mut scale = 0.0f64;
    for k in 0..n {
        let fd_u = (f64::from(up[k]) - f64::from(um[k])) / (2.0 * eps);
        let fd_v = (f64::from(vp[k]) - f64::from(vm[k])) / (2.0 * eps);
        scale = scale.max(fd_u.abs()).max(fd_v.abs());
        let tol = 0.02 * (fd_u.abs() + fd_v.abs()) + 0.05;
        if (fd_u - f64::from(ju[k])).abs() < tol && (fd_v - f64::from(jv[k])).abs() < tol {
            agree += 1;
        }
    }
    assert!(scale > 10.0, "the texture has gradient: {scale}");
    assert!(agree as f64 >= 0.97 * n as f64, "{agree} of {n} agree");

    // The map's own grid Jacobian is another derivative on this relief: it
    // also follows the change in height from texel to texel.
    let mut frame = p.clone();
    frame.center = crate::patch::keypoint_localize::shifted_center(&p, au, av, wpp, wpp);
    let mut map = WarpMap::from_patch_surface(
        &frame,
        Some(&heights),
        view.camera,
        view.cam_from_world,
        RES,
    );
    let slide = surface_slide_jacobian(&p, &heights, view, &map, au, av, wpp, wpp, RES, &support)
        .expect("every pixel lands");
    map.compute_jacobians();
    let r = RES as usize;
    let apart = support
        .pixels
        .iter()
        .zip(&slide)
        .map(|(&q, d)| {
            let j = map.get_jacobian((q % r) as u32, (q / r) as u32).unwrap();
            (0..2)
                .flat_map(|a| (0..2).map(move |b| (a, b)))
                .map(|(a, b)| (f64::from(j[a][b]) - d[a][b]).abs())
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    assert!(
        apart > 0.1,
        "the grid Jacobian differs by {apart} px per grid px"
    );
}

/// Texels a view does not see take no part in its fit: with the texels the
/// view is marked not to see covered by another texture in its photograph,
/// the refiner reaches the keypoint it reaches when the photograph is clean,
/// and with every texel marked seen it does not.
#[test]
fn texels_a_view_does_not_see_take_no_part_in_its_fit() {
    let scene = Scene::new();
    let views = scene.views();
    let truth = truth(&views);
    // Cover the left quarter of the patch in view 1 with a striped occluder,
    // drawn into its photograph where those texels project.
    // The occluder covers the five left columns; the view's bits mark the
    // eight left columns unseen, a margin the slide cannot carry the
    // occluder's edge across.
    let hidden = |col: usize, _row: usize| col < 5;
    let unseen = |col: usize, _row: usize| col < 8;
    let heights = heights();
    let map = WarpMap::from_patch_surface(
        &patch(),
        Some(&heights),
        views[1].camera,
        views[1].cam_from_world,
        RES * 4,
    );
    let mut covered = render_relief([-0.8, 0.0, 0.0]);
    let (w, h) = (IMG_W as i64, IMG_H as i64);
    for row in 0..RES * 4 {
        for col in 0..RES * 4 {
            if !hidden((col / 4) as usize, (row / 4) as usize) {
                continue;
            }
            let (x, y) = map.get(col, row).unwrap();
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (px, py) = (x as i64 + dx, y as i64 + dy);
                    if (0..w).contains(&px) && (0..h).contains(&py) {
                        let stripe = 127.0 + 100.0 * ((px + py) as f64 * 0.7).sin();
                        covered.data_mut()[(py * w + px) as usize] = stripe as u8;
                    }
                }
            }
        }
    }
    let covered = TiledPhotograph::cut(
        &ImageU8Pyramid::build(&covered, 5, Gamma::SRGB).unwrap(),
        crate::camera::PHOTOGRAPH_TILE_SIZE,
    );
    let mut covered_views = scene.views();
    covered_views[1].source = &covered;
    let seen_all = surface(|_, _| false);
    let marked = surface(unseen);
    let seeds: Vec<Option<[f64; 2]>> = truth
        .iter()
        .enumerate()
        .map(|(k, t)| Some(if k == 0 { *t } else { [t[0] + 0.4, t[1] - 0.3] }))
        .collect();
    let run = |views: &[ProjectedImage<'_>], surfaces: [Option<&BitmapSurface>; 2]| {
        refine_patch_keypoints(
            &patch(),
            views,
            crate::camera::sampler::test_pool(),
            &[0, 1],
            Some(&seeds[..2]),
            Some(0),
            |k| surfaces[k],
            &params(),
            &Progress::none(),
        )
        .unwrap()
        .keypoints[1]
    };
    let apart = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let clean = run(&views, [Some(&seen_all), Some(&marked)]);
    let masked = run(&covered_views, [Some(&seen_all), Some(&marked)]);
    let unmasked = run(&covered_views, [Some(&seen_all), Some(&seen_all)]);
    assert!(
        apart(clean, truth[1]) < 0.1,
        "clean {clean:?}, truth {:?}",
        truth[1]
    );
    assert!(
        apart(masked, clean) < 0.005,
        "masked {masked:?}, clean {clean:?}"
    );
    assert!(
        apart(unmasked, clean) > 0.1,
        "unmasked {unmasked:?}, clean {clean:?}"
    );
}

/// A view with no surface beside views with one is refined exactly as it is
/// when no view has one, so long as the reference has none: its template is
/// the reference's over the whole window and its renders the flat square's,
/// both read with the round window.
#[test]
fn a_view_on_the_flat_square_is_refined_as_before() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let flat = errors(&scene, nudge, |_| None);
    let mixed = errors(&scene, nudge, |k| (k == 2).then_some(&measured));
    assert_eq!(flat[1], mixed[1]);
    assert_eq!(flat[3], mixed[3]);
    assert_ne!(flat[2], mixed[2]);
}

/// A view on the flat square of a point whose reference is rendered through
/// its surface is refined over the texels the reference shows with the round
/// window, since one of the two renders is flat: its supports are those of
/// flat renders, which the readers of its flat renders check in a debug
/// build. It is refined to its true keypoint, and differs from the view with
/// a surface beside it.
#[test]
fn a_flat_view_of_a_measured_reference_is_refined_with_the_round_window() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let mixed = errors(&scene, nudge, |k| (k != 1).then_some(&measured));
    assert!(mixed[1] < 0.6, "{mixed:?}");
    let through = errors(&scene, nudge, |_| Some(&measured));
    assert_ne!(mixed[1], through[1]);
}

/// The value core through the surface at an offset is the render the stored
/// tile machinery makes of the frame slid there: at offset zero, the view's
/// tile through the surface at the seed keypoint.
#[test]
fn the_core_through_the_surface_is_the_observation_tile() {
    let scene = Scene::new();
    let views = scene.views();
    let view = &views[2];
    let truth = truth(&views);
    let measured = surface(|_, _| false);
    let p = patch();
    let frame = p.seen_at_keypoint(view.camera, view.cam_from_world, Some(truth[2]));
    let support = crate::patch::normal_refine::build_support(params().window, RES);
    let n = support.pixels.len();
    let mut out = vec![0f32; n];
    let wpp = 2.0 * HALF / RES as f64;
    let sampler = SamplerChoice::Fixed(Sampler::Bilinear);
    assert!(render_surface_core(
        &frame,
        &measured.heights,
        view,
        &mut crate::camera::sampler::test_regions(view.source),
        0.0,
        0.0,
        wpp,
        wpp,
        RES,
        Sampler::Bilinear,
        &support,
        1,
        &mut out,
        &Progress::none(),
    )
    .unwrap());
    let tile = crate::patch::stored_bitmap::render_observation_tile(
        &p,
        Some(&measured),
        view,
        &mut crate::camera::sampler::test_regions(view.source),
        Some(truth[2]),
        RES as usize,
        sampler,
        &Progress::none(),
    )
    .unwrap();
    let r = RES as usize;
    for (k, &q) in support.pixels.iter().enumerate() {
        assert_eq!(
            out[k],
            f32::from(tile.samples[[q / r, q % r, 0]]),
            "pixel {q}"
        );
    }
}
