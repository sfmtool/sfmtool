// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The localizer's sub-pixel step through a measured patch surface, on the
//! synthetic relief the refiner's tests use: recovery of the true keypoints
//! where the flat square is biased, the step on a flat surface landing where
//! the flat step does, and views with no surface localized as before.

use super::*;
use crate::patch::relief_scene::{surface, truth, Scene, RES};
use crate::reconstruction::PatchSurfaceHeights;

fn params() -> KeypointLocalizeParams {
    KeypointLocalizeParams {
        resolution: RES,
        ..KeypointLocalizeParams::default()
    }
}

/// Localize every view from its true keypoint moved by `nudge` (the
/// reference, view 0, unmoved), each view's sub-pixel step read through
/// `surface_of(view)`.
fn localize<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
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
    let out = try_localize_patch_keypoints(
        &crate::patch::relief_scene::patch(),
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2, 3],
        Some(&seeds),
        Some(0),
        surface_of,
        &params(),
        &Progress::none(),
    )
    .expect("the localization runs");
    assert_eq!(out.views, vec![0, 1, 2, 3], "every view is kept");
    out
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
/// every view within 0.05 px of its true keypoint from 0.5 px off it (0.02 to
/// 0.04 px here), where the flat square, which the relief does not lie on,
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
    assert!(worst_through < 0.05, "through the surface {through_err:?}");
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
/// where the flat step does, to the rounding of the two scorers.
#[test]
fn on_a_flat_surface_the_surface_step_lands_where_the_flat_step_does() {
    let scene = Scene::new();
    let r = RES as usize;
    let level = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&vec![0i8; r * r], r).expect("a field"),
        visible: vec![true; r * r],
    };
    let nudge = [0.4, -0.3];
    let flat = localize(&scene, nudge, |_| None);
    let through = localize(&scene, nudge, |_| Some(&level));
    for k in 1..4 {
        let (a, b) = (flat.keypoints[k], through.keypoints[k]);
        assert!(
            (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-3,
            "view {k}: flat {a:?}, through a flat surface {b:?}"
        );
        assert!(
            (flat.zncc[k] - through.zncc[k]).abs() < 1e-4,
            "view {k}: flat {}, through a flat surface {}",
            flat.zncc[k],
            through.zncc[k]
        );
    }
}

/// A view with no surface beside views with one is localized exactly as it is
/// when no view has one, so long as the reference has none; the view with a
/// surface is not.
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
