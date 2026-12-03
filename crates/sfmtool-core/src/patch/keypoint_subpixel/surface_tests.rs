// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The refiner through a measured patch surface, on a synthetic relief: the
//! slide Jacobian against finite differences of the render, recovery of the
//! true keypoints where the flat square is biased, the texels a view does not
//! see left out of its fit, and views with no surface refined as before.

use nalgebra::{Point3, Vector3};

use super::kernels::{render_surface_core, render_surface_core_with_jg, surface_slide_jacobian};
use super::*;
use crate::camera::image::{ImageU8, ImageU8Pyramid};
use crate::camera::sampler::SamplerChoice;
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::normal_refine::Sampler;
use crate::reconstruction::PatchSurfaceHeights;
use sfmtool_sfmr_format::encode_patch_height;

const PLANE_Z: f64 = 4.0;
const IMG_W: u32 = 320;
const IMG_H: u32 = 240;
const FOCAL: f64 = 260.0;
const HALF: f64 = 0.4;
/// Fine enough that the patch grid samples the photographs at about one grid
/// px per source px, so a view on the flat square gets a render-once tile.
const RES: u32 = 48;

/// The relief, in half-extents toward the cameras, at patch coordinates
/// `(s, t)`: a bowl off the centre, `0` at the centre itself, so the patch
/// centre lies on its frame's plane and its true keypoint in every view is
/// that centre's projection.
fn relief(s: f64, _t: f64) -> f64 {
    0.5 * ((s + 0.3) * (s + 0.3) - 0.09)
}

/// The surface's texture at world `(x, y)`.
fn texture(x: f64, y: f64) -> f64 {
    127.5 + 55.0 * (x * 17.0).sin() + 45.0 * (y * 23.0).cos() + 25.0 * ((x + y) * 31.0).sin()
}

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// A camera at `c` looking down world `+z`.
fn pose(c: [f64; 3]) -> RigidTransform {
    RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [-c[0], c[1], c[2]])
}

/// The patch: centred at `(0, 0, PLANE_Z)` on that plane, its normal toward
/// the cameras (`−z`), `u` along `+x` and `v` along `−y`.
fn patch() -> OrientedPatch {
    OrientedPatch::new(
        Point3::new(0.0, 0.0, PLANE_Z),
        Vector3::x(),
        -Vector3::y(),
        [HALF, HALF],
    )
}

/// The world height of the relief toward the cameras (`−z`) at world
/// `(x, y)`, from [`relief`] at the patch coordinates there.
fn world_height(x: f64, y: f64) -> f64 {
    HALF * relief(x / HALF, -y / HALF)
}

/// What a camera at `c` sees: each pixel's ray cast onto the relief
/// `z = PLANE_Z − world_height(x, y)` by fixed-point iteration, and the
/// texture read there.
fn render_relief(c: [f64; 3]) -> ImageU8 {
    let (cx, cy) = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
    let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for row in 0..IMG_H {
        for col in 0..IMG_W {
            let dx = (col as f64 + 0.5 - cx) / FOCAL;
            let dy = (row as f64 + 0.5 - cy) / FOCAL;
            let mut lambda = PLANE_Z - c[2];
            for _ in 0..40 {
                let (x, y) = (c[0] + lambda * dx, c[1] + lambda * dy);
                lambda = PLANE_Z - world_height(x, y) - c[2];
            }
            let (x, y) = (c[0] + lambda * dx, c[1] + lambda * dy);
            data.push(texture(x, y).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG_W, IMG_H, 1, data)
}

/// [`relief`] at the `RES × RES` texel centres, as height codes, every texel
/// included.
fn heights() -> PatchSurfaceHeights {
    let r = RES as usize;
    let step = 2.0 / RES as f64;
    let codes: Vec<i8> = (0..r * r)
        .map(|k| {
            let s = ((k % r) as f64 + 0.5) * step - 1.0;
            let t = 1.0 - ((k / r) as f64 + 0.5) * step;
            encode_patch_height(relief(s, t)).expect("in the code's range")
        })
        .collect();
    PatchSurfaceHeights::from_codes(&codes, r).expect("a field")
}

/// The surface every texel of which a view sees, or, with `unseen`, every
/// texel but those `unseen` accepts (`(col, row)`).
fn surface(unseen: impl Fn(usize, usize) -> bool) -> BitmapSurface {
    let r = RES as usize;
    BitmapSurface {
        heights: heights(),
        visible: (0..r * r).map(|k| !unseen(k % r, k / r)).collect(),
    }
}

struct Scene {
    cams: Vec<CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    sources: Vec<TiledPhotograph>,
}

impl Scene {
    /// Four cameras at depth `PLANE_Z` from the plane: one on the axis and
    /// three about a fifth of the depth off it.
    fn new() -> Self {
        let centers = [
            [0.0, 0.0, 0.0],
            [-0.8, 0.0, 0.0],
            [0.8, 0.1, 0.0],
            [0.1, 0.8, 0.0],
        ];
        Self {
            cams: centers.iter().map(|_| pinhole()).collect(),
            poses: centers.iter().map(|&c| pose(c)).collect(),
            sources: centers
                .iter()
                .map(|&c| {
                    TiledPhotograph::cut(
                        &ImageU8Pyramid::build(&render_relief(c), 5),
                        crate::camera::PHOTOGRAPH_TILE_SIZE,
                    )
                })
                .collect(),
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cams
            .iter()
            .zip(&self.poses)
            .zip(&self.sources)
            .map(|((camera, cam_from_world), source)| ProjectedImage {
                camera,
                cam_from_world,
                source,
            })
            .collect()
    }
}

fn params() -> KeypointSubpixelParams {
    KeypointSubpixelParams {
        resolution: RES,
        ..KeypointSubpixelParams::default()
    }
}

/// Each view's true keypoint: the patch centre's projection.
fn truth(views: &[ProjectedImage<'_>]) -> Vec<[f64; 2]> {
    let c = patch().center;
    views
        .iter()
        .map(|v| {
            let [x, y] = v
                .camera
                .project_homogeneous(v.cam_from_world, c.coords, 1.0)
                .expect("in front");
            [x, y]
        })
        .collect()
}

/// Refine every view from its true keypoint moved by `nudge` (the reference,
/// view 0, unmoved), each view rendered through `surface_of(view)`, and give
/// each view's distance from its true keypoint.
fn errors<'s>(
    scene: &Scene,
    nudge: [f64; 2],
    surface_of: impl Fn(usize) -> Option<&'s BitmapSurface>,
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
    let out = refine_patch_keypoints_reporting(
        &patch(),
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2, 3],
        Some(&seeds),
        Some(0),
        surface_of,
        &params(),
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
            let j = map.get_jacobian((q % r) as u32, (q / r) as u32);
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
            let (x, y) = map.get(col, row);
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
        &ImageU8Pyramid::build(&covered, 5),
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
        refine_patch_keypoints_reporting(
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
/// the reference's over the whole window, and its renders the flat square's.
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
