// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-texel height reading on the synthetic relief, whose true height
//! field is known, and its refusals.

use std::sync::atomic::AtomicBool;

use super::*;
use crate::patch::relief_scene::{heights as relief_heights, patch, truth, Scene, RES};
use crate::reconstruction::data::test_support::with_test_patch_surface;

/// The relief's true height at each texel, decoded from its codes.
fn true_heights() -> Vec<f64> {
    let h = relief_heights();
    (0..h.resolution() * h.resolution())
        .map(|k| h.texel_height(k).expect("every texel included"))
        .collect()
}

/// Each view of `scene` anchored on its true keypoint, seeing every texel.
fn all_views(scene: &Scene) -> Vec<TexelHeightView<'_>> {
    let views = scene.views();
    let keypoints = truth(&views);
    let texels = (RES * RES) as usize;
    views
        .into_iter()
        .zip(keypoints)
        .map(|(view, keypoint)| TexelHeightView {
            view,
            keypoint: Some(keypoint),
            visible: vec![true; texels],
        })
        .collect()
}

fn read(
    heights: &[f64],
    views: &[TexelHeightView<'_>],
    options: &TexelHeightOptions,
) -> TexelHeightReading {
    read_texel_heights(
        &patch(),
        heights,
        views,
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .expect("the relief reads")
}

/// The texels at most `margin` texels from the grid's edge excluded: the
/// window there is cut by the edge, and the side views see past the patch.
fn inner(margin: usize) -> impl Fn(usize) -> bool {
    let r = RES as usize;
    move |k| {
        let (x, y) = (k % r, k / r);
        x >= margin && y >= margin && x + margin < r && y + margin < r
    }
}

/// The share of `values` at most `bound`.
fn share_within(values: &[f64], bound: f64) -> f64 {
    values.iter().filter(|v| v.abs() <= bound).count() as f64 / values.len() as f64
}

#[test]
fn from_a_flat_base_the_offsets_recover_the_relief() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let flat = vec![0.0; r * r];
    let truth = true_heights();
    let reading = read(&flat, &views, &TexelHeightOptions::default());
    let keep = inner(2);
    let errors: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(reading.offsets[k]) - truth[k])
        .collect();
    // The relief spans -0.045 to 0.8 half-extents; the offsets follow it.
    assert!(
        share_within(&errors, 0.05) > 0.9,
        "{:.3} of the offsets within 0.05",
        share_within(&errors, 0.05)
    );
    // The flat base is wrong almost everywhere; the best offset agrees
    // better than the base height wherever the relief is far from it.
    for k in (0..r * r).filter(|&k| keep(k) && truth[k] > 0.3) {
        assert!(
            reading.residuals[k] < reading.base_residuals[k],
            "texel {k}"
        );
    }
}

#[test]
fn at_the_true_heights_the_offsets_sit_near_zero_and_a_bias_comes_back() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let truth = true_heights();
    let keep = inner(2);
    let at_truth = read(&truth, &views, &TexelHeightOptions::default());
    let offsets: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(at_truth.offsets[k]))
        .collect();
    assert!(share_within(&offsets, 0.03) > 0.9);
    // Raised by 0.2 everywhere, the reading brings each texel back down.
    let raised: Vec<f64> = truth.iter().map(|h| h + 0.2).collect();
    let back = read(&raised, &views, &TexelHeightOptions::default());
    let errors: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(back.offsets[k]) + 0.2)
        .collect();
    assert!(share_within(&errors, 0.03) > 0.9);
    // Where the views agree, the residual is the base height's at the
    // truth, and the peak is sharp: σ well under the search step.
    let sigmas: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(at_truth.sigmas[k]))
        .collect();
    assert!(sigmas.iter().all(|s| *s > 0.0));
    assert!(crate::numeric::median(&sigmas) < 0.02);
    for k in (0..r * r).filter(|&k| keep(k)) {
        assert_eq!(at_truth.view_counts[k], 4);
        assert!(at_truth.curvatures[k] > 0.0);
    }
}

#[test]
fn sigma_is_the_parabolas_spread_over_the_windows_degrees_of_freedom() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let reading = read(&true_heights(), &views, &TexelHeightOptions::default());
    // An inner texel's 3 × 3 window has 9 samples each seen by 4 views:
    // 27 degrees of freedom.
    let k = (r / 2 + 5) * r + r / 2 + 3;
    let (res, curv) = (reading.residuals[k], reading.curvatures[k]);
    let want = (2.0 * res / (27.0 * curv)).sqrt();
    assert!(
        (reading.sigmas[k] - want).abs() <= 1e-6 * want,
        "{} {want}",
        reading.sigmas[k]
    );
}

#[test]
fn a_view_takes_part_only_where_its_bits_are_set() {
    let scene = Scene::new();
    let mut views = all_views(&scene);
    let r = RES as usize;
    // View 3 sees nothing, and view 1 sees only the left half.
    views[3].visible.fill(false);
    for k in 0..r * r {
        views[1].visible[k] = k % r < r / 2;
    }
    let reading = read(&true_heights(), &views, &TexelHeightOptions::default());
    let keep = inner(2);
    for k in (0..r * r).filter(|&k| keep(k)) {
        let want = if k % r < r / 2 { 3 } else { 2 };
        assert_eq!(reading.view_counts[k], want, "texel {k}");
        assert!(reading.view_residuals[3 * r * r + k].is_nan());
        assert_eq!(
            reading.view_residuals[r * r + k].is_nan(),
            k % r >= r / 2,
            "texel {k}"
        );
        assert!(reading.view_residuals[k].is_finite());
    }
}

#[test]
fn a_texel_off_the_surface_is_not_read_and_not_sampled() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let truth = true_heights();
    let mut heights = truth.clone();
    // A block of texels off the surface.
    let hole = |k: usize| (10..16).contains(&(k % r)) && (10..16).contains(&(k / r));
    for (k, h) in heights.iter_mut().enumerate() {
        if hole(k) {
            *h = f64::NAN;
        }
    }
    let reading = read(&heights, &views, &TexelHeightOptions::default());
    let whole = read(&truth, &views, &TexelHeightOptions::default());
    for k in 0..r * r {
        if hole(k) {
            assert!(reading.offsets[k].is_nan() && reading.residuals[k].is_nan());
            assert_eq!(reading.view_counts[k], 0);
        }
    }
    // Beside the hole, the window drops its texels: the residual differs from
    // the whole surface's, and the texel is still read.
    let beside = 12 * r + 16;
    assert!(reading.offsets[beside].is_finite());
    assert_ne!(reading.residuals[beside], whole.residuals[beside]);
    // Far from it only the views' normalisation, read over every sample they
    // see, moves, and the offset stays put.
    let far = 30 * r + 30;
    assert!((reading.offsets[far] - whole.offsets[far]).abs() < 1e-3);
}

#[test]
fn a_least_residual_at_the_end_of_the_search_is_not_refined() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    // Raised by 0.5, beyond a search of 0.3.
    let raised: Vec<f64> = true_heights().iter().map(|h| h + 0.5).collect();
    let options = TexelHeightOptions {
        search_half_extents: 0.3,
        ..TexelHeightOptions::default()
    };
    let reading = read(&raised, &views, &options);
    let keep = inner(2);
    let at_end: Vec<usize> = (0..r * r)
        .filter(|&k| keep(k) && reading.offsets[k] == -0.3)
        .collect();
    assert!(at_end.len() * 10 > (r - 4) * (r - 4) * 9);
    for k in at_end {
        assert!(reading.curvatures[k].is_nan() && reading.sigmas[k].is_nan());
        assert!(reading.residuals[k].is_finite());
    }
}

#[test]
fn the_offset_map_is_the_surface_map_at_the_codes_heights() {
    let scene = Scene::new();
    let view = &scene.views()[1];
    let surface = relief_heights();
    let by_codes = WarpMap::from_patch_surface(
        &patch(),
        Some(&surface),
        view.camera,
        view.cam_from_world,
        RES,
    );
    let by_heights = WarpMap::from_patch_texel_heights(
        &patch(),
        &true_heights(),
        view.camera,
        view.cam_from_world,
    )
    .expect("a square of heights");
    for row in 0..RES {
        for col in 0..RES {
            assert_eq!(by_codes.get(col, row), by_heights.get(col, row));
        }
    }
    assert!(WarpMap::from_patch_texel_heights(
        &patch(),
        &[0.0; 5],
        view.camera,
        view.cam_from_world
    )
    .is_none());
}

#[test]
fn bad_input_is_refused() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let pool = RegionPool::for_kernel_call();
    let heights = true_heights();
    let run = |patch: &OrientedPatch, heights: &[f64], views: &[TexelHeightView<'_>], options| {
        read_texel_heights(patch, heights, views, &pool, &options, &Progress::none())
    };
    let options = |search, step| TexelHeightOptions {
        search_half_extents: search,
        step_half_extents: step,
        ..TexelHeightOptions::default()
    };
    for (search, step) in [
        (0.0, 0.05),
        (f64::NAN, 0.05),
        (1.0, 0.0),
        (0.1, 0.2),
        (1.0, 0.0001),
    ] {
        assert!(matches!(
            run(&patch(), &heights, &views, options(search, step)),
            Err(TexelHeightError::Options(_))
        ));
    }
    // 1,001 offsets is the most.
    assert_eq!(options(1.0, 0.002).offsets().map(|o| o.len()), Ok(1001));
    assert!(matches!(
        run(
            &patch(),
            &heights[..5],
            &views,
            TexelHeightOptions::default()
        ),
        Err(TexelHeightError::Heights { len: 5 })
    ));
    assert!(matches!(
        run(&patch(), &[0.0], &views, TexelHeightOptions::default()),
        Err(TexelHeightError::Heights { len: 1 })
    ));
    let mut short = views.clone();
    short[2].visible.pop();
    assert!(matches!(
        run(&patch(), &heights, &short, TexelHeightOptions::default()),
        Err(TexelHeightError::Visibility { view: 2, .. })
    ));
    let mut far = patch();
    far.w = 0.0;
    assert_eq!(
        run(&far, &heights, &views, TexelHeightOptions::default()),
        Err(TexelHeightError::AtInfinity)
    );
    let mut flat = patch();
    flat.half_extent = [0.0, 0.0];
    assert_eq!(
        run(&flat, &heights, &views, TexelHeightOptions::default()),
        Err(TexelHeightError::NoNormal)
    );
}

#[test]
fn a_cancelled_reading_stops() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let cancel = AtomicBool::new(true);
    let sink = |_: crate::progress::Event<'_>| {};
    let progress = Progress::to(&sink).cancelled_by(&cancel);
    assert_eq!(
        read_texel_heights(
            &patch(),
            &true_heights(),
            &views,
            &RegionPool::for_kernel_call(),
            &TexelHeightOptions::default(),
            &progress,
        ),
        Err(TexelHeightError::Cancelled)
    );
}

#[test]
fn a_reconstruction_lists_what_it_does_not_read() {
    let mut recon = SfmrReconstruction::demo(6);
    let none: Vec<Option<ProjectedImage<'_>>> = vec![None; recon.image_count()];
    let pool = RegionPool::for_kernel_call();
    let options = TexelHeightOptions::default();
    let run = |recon: &SfmrReconstruction, views: &[Option<ProjectedImage<'_>>], points| {
        read_reconstruction_texel_heights(
            recon,
            views,
            points,
            &pool,
            &options,
            None,
            &Progress::none(),
        )
    };
    assert_eq!(
        run(&recon, &none, None),
        Err(TexelHeightError::NoPatchSurface)
    );
    // Point 3 at infinity, a unit direction.
    let point = &mut recon.point_set.points[3];
    point.position = nalgebra::Point3::from(point.position.coords.normalize());
    point.w = 0.0;
    with_test_patch_surface(&mut recon, 4);
    assert_eq!(
        run(&recon, &none[..3], None),
        Err(TexelHeightError::ViewCount {
            views: 3,
            images: recon.image_count()
        })
    );
    assert_eq!(
        run(&recon, &none, Some(&[0, 6])),
        Err(TexelHeightError::PointOutOfRange {
            point: 6,
            points: 6
        })
    );
    // Point 2 has no patch frame and point 5, the last, is unmeasured.
    let got = run(&recon, &none, Some(&[5, 0, 2, 3, 1, 0])).expect("the listing reads");
    assert_eq!(got.unmeasured, vec![2, 5]);
    assert_eq!(got.at_infinity, vec![3]);
    let read: Vec<usize> = got.readings.iter().map(|(p, _)| *p).collect();
    assert_eq!(read, vec![0, 1]);
    // With no photograph to hand nothing is read, and each observation has
    // its row of view residuals.
    let offsets = &recon.point_set.observation_offsets;
    for (p, reading) in &got.readings {
        assert!(reading.offsets.iter().all(|o| o.is_nan()));
        assert_eq!(
            reading.view_residuals.len(),
            (offsets[p + 1] - offsets[*p]) * 16
        );
    }
    // Every measured point when none are named.
    let every = run(&recon, &none, None).expect("the listing reads");
    let read: Vec<usize> = every.readings.iter().map(|(p, _)| *p).collect();
    assert_eq!(read, vec![0, 1, 4]);
    assert_eq!(every.at_infinity, vec![3]);
    assert!(every.unmeasured.is_empty());
}
