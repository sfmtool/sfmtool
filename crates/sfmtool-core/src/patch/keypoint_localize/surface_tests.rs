// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The localizer's sub-pixel step through a measured patch surface, on the
//! synthetic relief the refiner's tests use: recovery of the true keypoints
//! where the flat square is biased, the step on a flat surface landing where
//! the flat step does, views with no surface localized as on the flat
//! square, and a view of a surface that is not flat placed by that step
//! alone, within its reach of one grid px.

use super::*;
use crate::patch::relief_scene::{surface, truth, Scene, RES};
use crate::reconstruction::PatchSurfaceHeights;

fn params() -> KeypointLocalizeParams {
    KeypointLocalizeParams {
        resolution: RES,
        ..KeypointLocalizeParams::default()
    }
}

/// [`localize_views`], with every view kept.
fn localize<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
) -> KeypointLocalization {
    let out = localize_views(scene, nudge, surface_of, &params());
    assert_eq!(out.views, vec![0, 1, 2, 3], "every view is kept");
    out
}

/// [`localize`] on the flat square, every view read with a measured point's
/// weights: every sample that carries data weighs the same.
fn localize_flat_uniform(scene: &Scene, nudge: [f64; 2]) -> KeypointLocalization {
    let params = KeypointLocalizeParams {
        window: PatchWindow::Uniform,
        ..params()
    };
    let out = localize_views(scene, nudge, |_| None, &params);
    assert_eq!(out.views, vec![0, 1, 2, 3], "every view is kept");
    out
}

/// Localize every view from its true keypoint moved by `nudge` (the
/// reference, view 0, unmoved), each view's sub-pixel step read through
/// `surface_of(view)`.
fn localize_views<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
    params: &KeypointLocalizeParams,
) -> KeypointLocalization {
    let views = scene.views();
    let seeds: Vec<Option<[f64; 2]>> = truth(&views)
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
    localize_patch_keypoints(
        &crate::patch::relief_scene::patch(),
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2, 3],
        Some(&seeds),
        Some(0),
        surface_of,
        params,
        &Progress::none(),
    )
    .expect("the localization runs")
}

/// Each view's distance from its true keypoint.
fn errors(scene: &Scene, out: &KeypointLocalization) -> Vec<f64> {
    let truth = truth(&scene.views());
    out.keypoints
        .iter()
        .zip(&truth)
        .map(|(k, t)| (k[0] - t[0]).hypot(k[1] - t[1]))
        .collect()
}

/// Through the surface, the quadratic through the integer peak's scores puts
/// every view within 0.06 px of its true keypoint from 0.5 px off it (0.02 to
/// 0.05 px here), where the flat square, which the relief does not lie on,
/// leaves the off-axis views 0.34 to 0.54 px from theirs. The agreement gates
/// read the surface too: each
/// off-axis view's blur-matched score through it is higher than on the flat
/// square, since its render through the true relief matches the reference's.
#[test]
fn the_surface_step_recovers_the_true_keypoints_the_flat_step_misses() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let flat = localize(&scene, nudge, |_| None);
    let through = localize(&scene, nudge, |_| Some(&measured));
    let (flat_err, through_err) = (errors(&scene, &flat), errors(&scene, &through));
    assert_eq!(flat_err[0], 0.0);
    assert_eq!(through_err[0], 0.0);
    let worst_flat = flat_err[1..].iter().cloned().fold(0.0, f64::max);
    let worst_through = through_err[1..].iter().cloned().fold(0.0, f64::max);
    assert!(worst_through < 0.06, "through the surface {through_err:?}");
    assert!(
        worst_flat > 4.0 * worst_through && worst_flat > 0.25,
        "flat {flat_err:?}, through the surface {through_err:?}"
    );
    for k in 1..4 {
        assert!(
            through.blur_matched_zncc[k] > flat.blur_matched_zncc[k],
            "view {k}: through {:?}, flat {:?}",
            through.blur_matched_zncc,
            flat.blur_matched_zncc
        );
        assert!(
            through.zncc[k] != flat.zncc[k],
            "view {k}: the peak score is read through the surface"
        );
    }
}

/// On a surface whose every texel is included at height `0` and seen, the
/// renders through it are the flat square's, so the step through it lands
/// near where the flat step does with every sample weighted equally. The two
/// differ by the integer search before the step, which reads the flat
/// square with the round window for the surface and with every sample
/// weighted equally for the flat point, so they may fit their quadratics
/// about different cells.
#[test]
fn on_a_flat_surface_the_surface_step_lands_where_the_flat_step_does() {
    let scene = Scene::new();
    let r = RES as usize;
    let level = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&vec![0i8; r * r], r).expect("a field"),
        visible: vec![true; r * r],
    };
    let nudge = [0.4, -0.3];
    let flat = localize_flat_uniform(&scene, nudge);
    let through = localize(&scene, nudge, |_| Some(&level));
    for k in 1..4 {
        let (a, b) = (flat.keypoints[k], through.keypoints[k]);
        assert!(
            (a[0] - b[0]).hypot(a[1] - b[1]) < 0.05,
            "view {k}: flat {a:?}, through a flat surface {b:?}"
        );
        assert!(
            (flat.zncc[k] - through.zncc[k]).abs() < 0.01,
            "view {k}: flat {}, through a flat surface {}",
            flat.zncc[k],
            through.zncc[k]
        );
    }
}

/// A view with no surface beside views with one is localized exactly as it is
/// when no view has one, with the round window, so long as the reference has
/// none: its renders are on the flat square. The view with a surface is not.
#[test]
fn a_view_on_the_flat_square_is_localized_as_before() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let flat = localize(&scene, nudge, |_| None);
    let mixed = localize(&scene, nudge, |k| (k == 2).then_some(&measured));
    for k in [1, 3] {
        assert_eq!(flat.keypoints[k], mixed.keypoints[k], "view {k}");
        assert_eq!(flat.zncc[k], mixed.zncc[k], "view {k}");
        assert_eq!(
            flat.blur_matched_zncc[k], mixed.blur_matched_zncc[k],
            "view {k}"
        );
    }
    assert_ne!(flat.keypoints[2], mixed.keypoints[2]);
}

/// A view whose surface shares fewer than eight texels with the reference's
/// cannot be scored through the surface, and is dropped, as a view the search
/// cannot score is; the other views are kept.
#[test]
fn a_view_that_shares_too_few_texels_with_the_reference_is_dropped() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    // Five texels of the top row seen, every other one unseen.
    let glimpsed = surface(|col, row| !(row == 0 && col < 5));
    let out = localize_views(
        &scene,
        [0.4, -0.3],
        |k| Some(if k == 2 { &glimpsed } else { &measured }),
        &params(),
    );
    assert_eq!(out.views, vec![0, 1, 3]);
}

/// A measured reference whose surface shows fewer than eight texels gives
/// nothing to align to: there is no reference, and every view keeps its
/// start, unscored.
#[test]
fn a_reference_that_shows_too_few_texels_aligns_nothing() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let glimpsed = surface(|col, row| !(row == 0 && col < 5));
    let nudge = [0.4, -0.3];
    let out = localize(&scene, nudge, |k| {
        Some(if k == 0 { &glimpsed } else { &measured })
    });
    assert_eq!(out.reference, None);
    let truth = truth(&scene.views());
    for k in 0..4 {
        let start = if k == 0 {
            truth[0]
        } else {
            [truth[k][0] + nudge[0], truth[k][1] + nudge[1]]
        };
        assert_eq!(out.keypoints[k], start, "view {k} keeps its start");
        assert!(
            out.zncc[k].is_nan(),
            "view {k} is unscored: {}",
            out.zncc[k]
        );
    }
}

/// A view with no surface of a point whose reference has one is re-scored
/// over the texels the reference shows, against the reference's render
/// through its surface: its keypoint and score are not those of the flat
/// localization with the same weights.
#[test]
fn a_flat_view_of_a_measured_reference_is_scored_against_its_surface() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = [0.4, -0.3];
    let flat = localize_flat_uniform(&scene, nudge);
    let mixed = localize(&scene, nudge, |k| (k != 1).then_some(&measured));
    assert_ne!(flat.keypoints[1], mixed.keypoints[1]);
    assert_ne!(flat.zncc[1], mixed.zncc[1]);
}

/// The start of each view but the reference: its true keypoint moved by
/// `grid` grid px along the patch's `u` axis.
fn grid_nudge(scene: &Scene, grid: f64) -> [f64; 2] {
    let views = scene.views();
    let truth = truth(&views);
    let patch = crate::patch::relief_scene::patch();
    let step = grid * 2.0 * patch.half_extent[0] / RES as f64;
    let [x, y] = views[0]
        .camera
        .project_homogeneous(
            views[0].cam_from_world,
            (patch.center + patch.u_axis * step).coords,
            1.0,
        )
        .expect("in front");
    [x - truth[0][0], y - truth[0][1]]
}

/// A view of a surface that is not flat is placed by the step through the
/// surface alone, about its start: three grid px from its true keypoint, the
/// lock is past the step's reach, so the view moves one grid px toward it,
/// is held there and is listed as clamped. The same views on the flat square,
/// and through a flat surface, are searched first, and found.
#[test]
fn a_measured_view_is_placed_by_the_surface_step_alone() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let r = RES as usize;
    let level = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&vec![0i8; r * r], r).expect("a field"),
        visible: vec![true; r * r],
    };
    let nudge = grid_nudge(&scene, 3.0);
    for (name, surface_of) in [("flat square", None), ("flat surface", Some(&level))] {
        let out = localize_views(&scene, nudge, |_| surface_of, &params());
        assert_eq!(out.views, vec![0, 1, 2, 3], "{name}");
        assert!(out.clamped_at_reach.is_empty(), "{name}");
        // Found from 3.25 px off, within the flat square's bias on the relief.
        let err = errors(&scene, &out);
        assert!(err.iter().all(|&e| e < 1.2), "{name}: {err:?}");
    }
    let out = localize_views(&scene, nudge, |_| Some(&measured), &params());
    assert_eq!(out.views, vec![0, 1, 2, 3]);
    assert_eq!(out.clamped_at_reach, vec![1, 2, 3]);
    let views = scene.views();
    let truth = truth(&views);
    let grid = grid_nudge(&scene, 1.0);
    let grid_px = grid[0].hypot(grid[1]);
    let err = errors(&scene, &out);
    for k in 1..4 {
        let start = [truth[k][0] + nudge[0], truth[k][1] + nudge[1]];
        let kp = out.keypoints[k];
        let moved = (kp[0] - start[0]).hypot(kp[1] - start[1]);
        assert!(
            moved > 0.8 * grid_px && moved < 1.5 * grid_px,
            "view {k} moved {moved} px, a grid px {grid_px}"
        );
        assert!(
            err[k] < nudge[0].hypot(nudge[1]) - 0.5 * grid_px,
            "view {k}: {err:?}"
        );
    }
}

/// Within its reach, the step through a surface that is not flat places the
/// view at the vertex of its fit, and the view is not listed as clamped.
#[test]
fn a_measured_view_within_reach_is_placed() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let nudge = grid_nudge(&scene, 0.4);
    let out = localize_views(&scene, nudge, |_| Some(&measured), &params());
    assert_eq!(out.views, vec![0, 1, 2, 3]);
    assert!(out.clamped_at_reach.is_empty());
    let err = errors(&scene, &out);
    assert!(err.iter().all(|&e| e < 0.1), "{err:?}");
}

/// The scores of a 3×3 neighbourhood laid out `[row][col]` from the top-left
/// cell, `(dx, dy) = (-1, -1)`.
fn cells(rows: [[f64; 3]; 3]) -> super::surface::CellScores {
    rows.map(|row| row.map(Some))
}

/// On an axis whose scores curve upward about the start, a parabola's
/// vertex is a minimum and points away from the better neighbour; the step
/// goes to the better neighbour instead, held at the reach.
#[test]
fn a_convex_axis_moves_to_the_better_neighbour() {
    let step = super::surface::step_from_scores(&cells([
        [0.2, 0.3, 0.2],
        [0.45, 0.5, 0.9],
        [0.2, 0.3, 0.2],
    ]))
    .expect("the start is scored");
    assert_eq!(step.offset, [1.0, 0.0]);
    assert!(step.at_reach);
    assert_eq!(step.score, 0.9);
}

/// A start that is not the maximum of the cells read moves to the best cell.
#[test]
fn a_start_that_is_not_the_maximum_moves_to_the_best_cell() {
    let step = super::surface::step_from_scores(&cells([
        [0.4, 0.4, 0.8],
        [0.4, 0.6, 0.4],
        [0.4, 0.4, 0.4],
    ]))
    .expect("the start is scored");
    assert_eq!(step.offset, [1.0, -1.0]);
    assert!(step.at_reach);
    assert_eq!(step.score, 0.8);
}

/// A peak to second order about the start whose vertex lies past the reach
/// is held at the reach on each axis it passes.
#[test]
fn a_concave_fit_past_the_reach_is_held_at_the_reach() {
    let step = super::surface::step_from_scores(&cells([
        [0.627, 0.808, 0.231],
        [0.693, 0.842, 0.235],
        [0.071, 0.815, 0.528],
    ]))
    .expect("the start is scored");
    assert_eq!(step.offset, [-1.0, -1.0]);
    assert!(step.at_reach);
    assert_eq!(step.score, 0.842);
}

/// A peak to second order about the start whose vertex lies inside the reach
/// gives the vertex, a sub-pixel position.
#[test]
fn a_concave_fit_inside_the_reach_gives_its_vertex() {
    let f = |dx: f64, dy: f64| 1.0 - (dx - 0.3).powi(2) - (dy + 0.2).powi(2);
    let rows = [-1.0, 0.0, 1.0].map(|dy| [-1.0, 0.0, 1.0].map(|dx| f(dx, dy)));
    let step = super::surface::step_from_scores(&cells(rows)).expect("the start is scored");
    assert!((step.offset[0] - 0.3).abs() < 1e-9, "{step:?}");
    assert!((step.offset[1] + 0.2).abs() < 1e-9, "{step:?}");
    assert!(!step.at_reach);
}
