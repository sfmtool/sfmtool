// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`TrackReferences`] and the sub-pixel refiner's one-view step through a
//! measured patch surface, on the synthetic relief the keypoint kernels'
//! tests use: a new view, view 3, is searched, refined and scored against
//! the references, views 0 to 2, with view 0 the reference observation.
//! Through the true surface the new view lands on its true keypoint where the
//! flat square misses it, and a template texel with no colour (alpha `0` in a
//! stored bitmap, through the surface or on the flat square, or excluded or
//! unseen by the reference observation) takes no part in the search, the
//! step or the scores.

use super::*;
use crate::camera::image::{Gamma, ImageU8Pyramid};
use crate::camera::TiledPhotograph;
use crate::patch::keypoint_subpixel::{refine_view_against_reference, KeypointSubpixelParams};
use crate::patch::relief_scene::{heights, patch, render_relief, surface, truth, Scene, RES};
use crate::patch::stored_bitmap::{bitmap_from_tile, render_observation_tile};
use crate::reconstruction::PatchSurfaceHeights;
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

const TARGET: u32 = 3;

fn params() -> KeypointLocalizeParams {
    KeypointLocalizeParams {
        resolution: RES,
        ..KeypointLocalizeParams::default()
    }
}

fn subpixel() -> KeypointSubpixelParams {
    let p = params();
    KeypointSubpixelParams {
        resolution: p.resolution,
        window: p.window,
        sampler: p.sampler,
        min_grazing_cos: p.min_grazing_cos,
        ..KeypointSubpixelParams::default()
    }
}

/// What placing the new view gave: the search's keypoint and peak score, the
/// refined keypoint and its ECC score, the score at the refined keypoint
/// against the template and each reference, and the references' own scores.
#[derive(Debug, PartialEq)]
struct Placed {
    search: [f64; 2],
    peak_zncc: f64,
    refined: [f64; 2],
    ecc: f64,
    zncc: f64,
    pair_zncc: Vec<f64>,
    reference_zncc: Vec<f64>,
    reference_pair_zncc: Vec<f64>,
}

impl Placed {
    /// The refined keypoint's distance from the new view's true keypoint.
    fn error(&self, scene: &Scene) -> f64 {
        let t = truth(&scene.views())[TARGET as usize];
        (self.refined[0] - t[0]).hypot(self.refined[1] - t[1])
    }
}

/// Build the references at their true keypoints, each read through
/// `references(view)`, with `bitmap` as the template where given (the
/// reference observation's render otherwise); search the new view from its
/// true keypoint moved by `[0.4, −0.3]`, refine it from where the search put
/// it and score it there, the new view read through `target`.
fn place<'s>(
    scene: &Scene,
    bitmap: Option<&[u8]>,
    references: impl Fn(usize) -> Option<&'s BitmapSurface>,
    target: Option<&BitmapSurface>,
) -> Placed {
    let views = scene.views();
    let truth = truth(&views);
    let p = params();
    let patch = patch();
    let progress = Progress::none();
    let built = TrackReferences::build(
        &patch,
        &views,
        &mut [0u32, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions(views[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &truth[..3],
        Some(0),
        bitmap,
        references,
        &p,
        &progress,
    )
    .unwrap()
    .expect("three textured references");
    let view = &views[TARGET as usize];
    let mut regions = crate::camera::sampler::test_regions(view.source);
    let t = truth[TARGET as usize];
    let found = built
        .search(
            &patch,
            view,
            &mut regions,
            target,
            Some([t[0] + 0.4, t[1] - 0.3]),
            false,
            &p,
            &progress,
        )
        .unwrap();
    let search = found.keypoint.expect("the search places the view");
    let (refined, ecc) = refine_view_against_reference(
        &patch,
        &views,
        &mut regions,
        built.refine_template(),
        TARGET,
        search,
        target,
        &subpixel(),
        &progress,
    )
    .unwrap()
    .expect("the view refines");
    let score = built
        .score(&patch, view, &mut regions, target, refined, &p, &progress)
        .unwrap()
        .expect("the view scores");
    Placed {
        search,
        peak_zncc: found.peak_zncc,
        refined,
        ecc,
        zncc: score.zncc,
        pair_zncc: score.pair_zncc,
        reference_zncc: built.zncc.clone(),
        reference_pair_zncc: built.pair_zncc.clone(),
    }
}

/// The reference observation's render through `surface` at its true
/// keypoint, as a stored bitmap holds it: alpha `0` where it shows no data.
fn stored_bitmap(scene: &Scene, surface: &BitmapSurface) -> Vec<u8> {
    let views = scene.views();
    bitmap_from_tile(
        &render_observation_tile(
            &patch(),
            Some(surface),
            &views[0],
            &mut crate::camera::sampler::test_regions(views[0].source),
            Some(truth(&views)[0]),
            RES as usize,
            params().sampler,
            &Progress::none(),
        )
        .unwrap(),
    )
}

/// The relief's heights with the texels of the leftmost 16 columns
/// excluded.
fn with_left_excluded() -> BitmapSurface {
    let r = RES as usize;
    let field = heights();
    let codes: Vec<i8> = (0..r * r)
        .map(|k| match field.texel_height(k) {
            Some(_) if k % r < 16 => PATCH_HEIGHT_EXCLUDED,
            Some(h) => encode_patch_height(h).expect("a code"),
            None => PATCH_HEIGHT_EXCLUDED,
        })
        .collect();
    BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&codes, r).expect("a field"),
        visible: (0..r * r).map(|k| k % r >= 16).collect(),
    }
}

/// `scene` with the reference observation's photograph painted with a
/// checkerboard over the part that shows the leftmost six columns of the
/// patch's texels, ten columns from the first texel of the sixteenth.
fn with_reference_painted(scene: &Scene) -> Scene {
    let views = scene.views();
    let view = &views[0];
    let p = patch();
    // Where the patch's grid column `col` (a texel edge) crosses its
    // horizontal mid-line in the reference photograph.
    let column_x = |col: f64| {
        let s = col * 2.0 / f64::from(RES) - 1.0;
        let world = p.center + p.u_axis * (s * p.half_extent[0]);
        view.camera
            .project_homogeneous(view.cam_from_world, world.coords, 1.0)
            .expect("in front")[0]
    };
    let (painted, kept) = (column_x(6.0), column_x(16.0));
    assert!((painted - kept).abs() > 8.0, "{painted} {kept}");
    let mut image = render_relief([0.0, 0.0, 0.0]);
    let width = image.width();
    for (i, value) in image.data_mut().iter_mut().enumerate() {
        let (col, row) = ((i as u32 % width) as f64 + 0.5, (i as u32 / width) as f64);
        if (col - painted) * (kept - painted) < 0.0 {
            *value = if (col as u32 / 3 + row as u32 / 3).is_multiple_of(2) {
                10
            } else {
                245
            };
        }
    }
    let mut sources: Vec<TiledPhotograph> = scene.sources.clone();
    sources[0] = TiledPhotograph::cut(
        &ImageU8Pyramid::build(&image, 5, Gamma::SRGB).unwrap(),
        crate::camera::PHOTOGRAPH_TILE_SIZE,
    );
    Scene {
        cams: scene.cams.clone(),
        poses: scene.poses.clone(),
        sources,
    }
}

/// Through the true surface, with either template, the new view is searched
/// and refined to within 0.01 px of its true keypoint (0.003 px here), where on the
/// flat square, which the relief does not lie on, it lands 0.44 px off.
#[test]
fn a_new_view_lands_on_its_true_keypoint_through_the_surface() {
    let scene = Scene::new();
    let measured = surface(|_, _| false);
    let flat = place(&scene, None, |_| None, None);
    let through = place(&scene, None, |_| Some(&measured), Some(&measured));
    let bitmap = stored_bitmap(&scene, &measured);
    let from_bitmap = place(&scene, Some(&bitmap), |_| Some(&measured), Some(&measured));
    let (flat_err, through_err, bitmap_err) = (
        flat.error(&scene),
        through.error(&scene),
        from_bitmap.error(&scene),
    );
    assert!(through_err < 0.01, "through the surface {through_err}");
    assert!(bitmap_err < 0.01, "against the stored bitmap {bitmap_err}");
    assert!(flat_err > 0.25, "flat {flat_err}");
    assert!(through.zncc > flat.zncc, "{} {}", through.zncc, flat.zncc);
}

/// A stored bitmap's texels with alpha `0` carry no colour, through the
/// surface, whether the reference observation does not see them or they are
/// excluded, and on the flat square: whatever their colour bytes hold, the
/// search, the step and the scores are the same as with those bytes `0`.
#[test]
fn a_stored_bitmaps_texels_with_alpha_0_take_no_part() {
    let scene = Scene::new();
    let whole = surface(|_, _| false);
    let unseen = surface(|col, _| col < 16);
    let excluded = with_left_excluded();
    let r = RES as usize;
    let paint = |bitmap: &[u8]| {
        let colourless: Vec<usize> = (0..r * r).filter(|&k| bitmap[k * 4 + 3] == 0).collect();
        assert!(colourless.len() >= 16 * r, "{}", colourless.len());
        let mut painted = bitmap.to_vec();
        for &k in &colourless {
            let v = if (k % r + k / r).is_multiple_of(2) {
                250
            } else {
                5
            };
            painted[k * 4..k * 4 + 3].fill(v);
        }
        painted
    };
    // Unseen by the reference alone: the new view and the other references
    // see the whole surface.
    let bitmap = stored_bitmap(&scene, &unseen);
    let reference_unseen = |v: usize| Some(if v == 0 { &unseen } else { &whole });
    assert_eq!(
        place(&scene, Some(&bitmap), reference_unseen, Some(&whole)),
        place(
            &scene,
            Some(&paint(&bitmap)),
            reference_unseen,
            Some(&whole)
        ),
    );
    let bitmap = stored_bitmap(&scene, &excluded);
    let through = |b: &[u8]| place(&scene, Some(b), |_| Some(&excluded), Some(&excluded));
    assert_eq!(through(&bitmap), through(&paint(&bitmap)));
    let flat = |b: &[u8]| place(&scene, Some(b), |_| None, None);
    assert_eq!(flat(&bitmap), flat(&paint(&bitmap)));
}

/// Through the surface, the texels the reference observation's render does
/// not show, excluded or unseen, take no part when the template is that
/// render: painting the photograph under them changes nothing. Where they
/// are shown, the same paint moves the view.
#[test]
fn texels_the_reference_does_not_show_take_no_part() {
    let scene = Scene::new();
    let painted = with_reference_painted(&scene);
    let whole = surface(|_, _| false);
    let unseen = surface(|col, _| col < 16);
    let excluded = with_left_excluded();
    // Unseen by the reference alone: the other views see the whole surface.
    let reference_unseen = |v: usize| Some(if v == 0 { &unseen } else { &whole });
    assert_eq!(
        place(&scene, None, reference_unseen, Some(&whole)),
        place(&painted, None, reference_unseen, Some(&whole)),
    );
    assert_eq!(
        place(&scene, None, |_| Some(&excluded), Some(&excluded)),
        place(&painted, None, |_| Some(&excluded), Some(&excluded)),
    );
    assert_ne!(
        place(&scene, None, |_| Some(&whole), Some(&whole)).refined,
        place(&painted, None, |_| Some(&whole), Some(&whole)).refined,
    );
}

/// On the flat square, a stored bitmap with texels at alpha `0` is read over
/// its texels with colour, and a reference scored at its own keypoint
/// ([`TrackReferences::score`]) reads the ZNCC against it that the build read
/// ([`TrackReferences::zncc`]), bit for bit, over those same texels.
#[test]
fn a_reference_scores_against_a_bitmap_with_colourless_texels_as_it_was_read() {
    let scene = Scene::new();
    let bitmap = stored_bitmap(&scene, &with_left_excluded());
    assert!((0..(RES * RES) as usize).any(|k| bitmap[k * 4 + 3] == 0));
    let views = scene.views();
    let truth = truth(&views);
    let p = params();
    let patch = patch();
    let progress = Progress::none();
    let built = TrackReferences::build(
        &patch,
        &views,
        &mut [0u32, 1, 2]
            .iter()
            .map(|&v| {
                (
                    v,
                    crate::camera::sampler::test_regions(views[v as usize].source),
                )
            })
            .collect::<Vec<_>>(),
        &truth[..3],
        Some(0),
        Some(&bitmap),
        |_| None,
        &p,
        &progress,
    )
    .unwrap()
    .expect("three textured references");
    assert_eq!(built.template_kind, TemplateKind::StoredBitmap);
    for (k, &v) in built.references.iter().enumerate() {
        let view = &views[v as usize];
        let mut regions = crate::camera::sampler::test_regions(view.source);
        let score = built
            .score(
                &patch,
                view,
                &mut regions,
                None,
                truth[v as usize],
                &p,
                &progress,
            )
            .unwrap()
            .expect("the reference scores");
        assert!(built.zncc[k].is_finite(), "reference {k}");
        assert_eq!(score.zncc, built.zncc[k], "reference {k}");
    }
}
