// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-texel agreement reading on the synthetic relief, whose true height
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
fn all_views(scene: &Scene) -> Vec<TexelAgreementView<'_>> {
    let views = scene.views();
    let keypoints = truth(&views);
    let texels = (RES * RES) as usize;
    views
        .into_iter()
        .zip(keypoints)
        .map(|(view, keypoint)| TexelAgreementView {
            view,
            keypoint: Some(keypoint),
            visible: vec![true; texels],
        })
        .collect()
}

fn read(
    heights: &[f64],
    views: &[TexelAgreementView<'_>],
    options: &TexelAgreementOptions,
) -> TexelAgreement {
    read_texel_agreement(
        &patch(),
        heights,
        views,
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .expect("the relief reads")
}

fn searched() -> TexelAgreementOptions {
    TexelAgreementOptions {
        offset_search: Some(TexelOffsetSearch::default()),
        ..TexelAgreementOptions::default()
    }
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

/// The share of `values` at most `bound` in magnitude.
fn share_within(values: &[f64], bound: f64) -> f64 {
    values.iter().filter(|v| v.abs() <= bound).count() as f64 / values.len() as f64
}

#[test]
fn the_views_agree_better_at_the_true_heights_than_on_a_flat_base() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let truth = true_heights();
    let at_truth = read(&truth, &views, &TexelAgreementOptions::default());
    let flat = read(&vec![0.0; r * r], &views, &TexelAgreementOptions::default());
    // Where the relief stands well off the flat square, the flat base
    // misplaces the views against one another.
    for k in (0..r * r).filter(|&k| inner(2)(k) && truth[k] > 0.3) {
        assert!(
            at_truth.residuals[k] * 10.0 < flat.residuals[k],
            "texel {k}: {} {}",
            at_truth.residuals[k],
            flat.residuals[k]
        );
    }
    // With no search, the reading carries none.
    assert!(at_truth.offset_search.is_none());
}

#[test]
fn the_diagnostic_search_finds_the_relief_from_a_flat_base_and_a_bias_back() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let truth = true_heights();
    let keep = inner(2);
    let flat = read(&vec![0.0; r * r], &views, &searched());
    let search = flat.offset_search.expect("a search was asked for");
    let errors: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(search.offsets[k]) - truth[k])
        .collect();
    // The relief spans -0.045 to 0.8 half-extents; the grid step is 0.05.
    assert!(
        share_within(&errors, 0.05) > 0.9,
        "{}",
        share_within(&errors, 0.05)
    );
    let raised: Vec<f64> = truth.iter().map(|h| h + 0.2).collect();
    let back = read(&raised, &views, &searched());
    let search = back.offset_search.expect("a search was asked for");
    let errors: Vec<f64> = (0..r * r)
        .filter(|&k| keep(k))
        .map(|k| f64::from(search.offsets[k]) + 0.2)
        .collect();
    assert!(share_within(&errors, 0.03) > 0.9);
    // The residual at the heights given is the search's at offset 0, which
    // is no less than its least.
    for k in (0..r * r).filter(|&k| keep(k)) {
        assert!(back.residuals[k] >= search.residuals[k]);
    }
}

#[test]
fn the_degrees_of_freedom_count_each_samples_views_less_one() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let reading = read(&true_heights(), &views, &TexelAgreementOptions::default());
    // An inner texel's 3 × 3 window has 9 samples each seen by 4 views.
    let k = (r / 2 + 5) * r + r / 2 + 3;
    assert_eq!(reading.degrees_of_freedom[k], 27);
    assert_eq!(reading.view_counts[k], 4);
    // A corner texel's window holds 4 samples.
    assert_eq!(reading.degrees_of_freedom[0], 12);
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
    let reading = read(&true_heights(), &views, &TexelAgreementOptions::default());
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
fn the_views_parts_average_to_the_residual_where_every_view_sees_the_window() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let texels = r * r;
    let reading = read(&true_heights(), &views, &TexelAgreementOptions::default());
    for k in (0..texels).filter(|&k| inner(2)(k)) {
        // Each part is scaled by K / (K − 1), so with every view seeing every
        // sample of the window their mean is the pooled residual.
        let mean: f32 = (0..views.len())
            .map(|v| reading.view_residuals[v * texels + k])
            .sum::<f32>()
            / views.len() as f32;
        let residual = reading.residuals[k];
        assert!(
            (mean - residual).abs() <= 1e-4 * residual,
            "texel {k}: {mean} {residual}"
        );
    }
}

#[test]
fn a_texel_off_the_surface_is_not_read_and_not_sampled() {
    let scene = Scene::new();
    let views = all_views(&scene);
    let r = RES as usize;
    let truth = true_heights();
    let mut heights = truth.clone();
    let hole = |k: usize| (10..16).contains(&(k % r)) && (10..16).contains(&(k / r));
    for (k, h) in heights.iter_mut().enumerate() {
        if hole(k) {
            *h = f64::NAN;
        }
    }
    let reading = read(&heights, &views, &TexelAgreementOptions::default());
    let whole = read(&truth, &views, &TexelAgreementOptions::default());
    for k in (0..r * r).filter(|&k| hole(k)) {
        assert!(reading.residuals[k].is_nan());
        assert_eq!(reading.view_counts[k], 0);
        assert_eq!(reading.degrees_of_freedom[k], 0);
    }
    // Beside the hole, the window drops its texels and the texel is still
    // read.
    let beside = 12 * r + 16;
    assert!(reading.residuals[beside].is_finite());
    assert!(reading.degrees_of_freedom[beside] < whole.degrees_of_freedom[beside]);
}

#[test]
fn a_tie_goes_to_the_offset_nearest_zero() {
    // Offsets 0..=4 with the base at 2.
    assert_eq!(least_residual(&[Some(1.0); 5], 2), Some(2));
    assert_eq!(
        least_residual(&[Some(0.5), Some(1.0), Some(2.0), Some(1.0), Some(0.5)], 2),
        Some(0)
    );
    assert_eq!(
        least_residual(&[Some(1.0), Some(0.5), Some(2.0), Some(0.5), Some(1.0)], 2),
        Some(1)
    );
    assert_eq!(
        least_residual(&[None, Some(0.5), None, None, Some(0.4)], 2),
        Some(4)
    );
    assert_eq!(least_residual(&[None, None, None], 1), None);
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
    let run = |patch: &OrientedPatch,
               heights: &[f64],
               views: &[TexelAgreementView<'_>],
               options: TexelAgreementOptions| {
        read_texel_agreement(patch, heights, views, &pool, &options, &Progress::none())
    };
    let options = |search, step| TexelAgreementOptions {
        offset_search: Some(TexelOffsetSearch {
            search_half_extents: search,
            step_half_extents: step,
        }),
        ..TexelAgreementOptions::default()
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
            Err(TexelAgreementError::Options(_))
        ));
    }
    assert_eq!(options(1.0, 0.002).offsets().map(|o| o.len()), Ok(1001));
    assert_eq!(TexelAgreementOptions::default().offsets(), Ok(vec![0.0]));
    assert!(matches!(
        run(
            &patch(),
            &heights[..5],
            &views,
            TexelAgreementOptions::default()
        ),
        Err(TexelAgreementError::Heights { len: 5 })
    ));
    assert!(matches!(
        run(&patch(), &[0.0], &views, TexelAgreementOptions::default()),
        Err(TexelAgreementError::Heights { len: 1 })
    ));
    let mut short = views.clone();
    short[2].visible.pop();
    assert!(matches!(
        run(&patch(), &heights, &short, TexelAgreementOptions::default()),
        Err(TexelAgreementError::Visibility { view: 2, .. })
    ));
    let mut far = patch();
    far.w = 0.0;
    assert_eq!(
        run(&far, &heights, &views, TexelAgreementOptions::default()),
        Err(TexelAgreementError::AtInfinity)
    );
    let mut flat = patch();
    flat.half_extent = [0.0, 0.0];
    assert_eq!(
        run(&flat, &heights, &views, TexelAgreementOptions::default()),
        Err(TexelAgreementError::NoNormal)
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
        read_texel_agreement(
            &patch(),
            &true_heights(),
            &views,
            &RegionPool::for_kernel_call(),
            &TexelAgreementOptions::default(),
            &progress,
        ),
        Err(TexelAgreementError::Cancelled)
    );
}

#[test]
fn a_reconstruction_lists_what_it_does_not_read() {
    let mut recon = SfmrReconstruction::demo(6);
    let none: Vec<Option<ProjectedImage<'_>>> = vec![None; recon.image_count()];
    let pool = RegionPool::for_kernel_call();
    let options = TexelAgreementOptions::default();
    let run = |recon: &SfmrReconstruction, views: &[Option<ProjectedImage<'_>>], points| {
        read_reconstruction_texel_agreement(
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
        Err(TexelAgreementError::NoPatchSurface)
    );
    // Point 3 at infinity, a unit direction.
    let point = &mut recon.point_set.points[3];
    point.position = nalgebra::Point3::from(point.position.coords.normalize());
    point.w = 0.0;
    with_test_patch_surface(&mut recon, 4);
    assert_eq!(
        run(&recon, &none[..3], None),
        Err(TexelAgreementError::ViewCount {
            views: 3,
            images: recon.image_count()
        })
    );
    assert_eq!(
        run(&recon, &none, Some(&[0, 6])),
        Err(TexelAgreementError::PointOutOfRange {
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
        assert!(reading.residuals.iter().all(|o| o.is_nan()));
        assert_eq!(
            reading.view_residuals.len(),
            (offsets[p + 1] - offsets[*p]) * 16
        );
    }
    let every = run(&recon, &none, None).expect("the listing reads");
    let read: Vec<usize> = every.readings.iter().map(|(p, _)| *p).collect();
    assert_eq!(read, vec![0, 1, 4]);
    assert_eq!(every.at_infinity, vec![3]);
    assert!(every.unmeasured.is_empty());
}
