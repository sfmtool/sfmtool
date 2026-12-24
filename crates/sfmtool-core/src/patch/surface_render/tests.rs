// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The render of measured patch surfaces into a photograph, on patches set by
//! hand in front of one pinhole camera at the origin looking down `−z`.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::{Array2, Array3, Array4};
use sfmtool_sfmr_format::{
    encode_patch_height, visibility_row_bytes, PatchSurfaceColumns, PatchSurfaceStatus,
    PATCH_HEIGHT_EXCLUDED,
};

use super::*;
use crate::camera::CameraModel;

/// The canvas's side, and the photograph's.
const SIDE: usize = 64;
/// The camera's focal length in pixels.
const FOCAL: f64 = 100.0;
/// The patches' resolution.
const R: usize = 8;
/// The patches' half-extent.
const E: f64 = 0.5;

/// One patch of the scene: its centre, `w`, height codes and bitmap alphas,
/// and whether it is measured.
struct Patch {
    centre: [f64; 3],
    w: f64,
    codes: Vec<i8>,
    alphas: Vec<u8>,
    measured: bool,
}

impl Patch {
    /// A measured patch at `centre` whose field is `height(s, t)` at each
    /// texel centre, every texel coloured.
    fn measured(centre: [f64; 3], height: impl Fn(f64, f64) -> f64) -> Self {
        let codes = (0..R * R)
            .map(|i| {
                let (s, t) = texel_centre(i);
                encode_patch_height(height(s, t)).expect("a height in range")
            })
            .collect();
        Self {
            centre,
            w: 1.0,
            codes,
            alphas: vec![255; R * R],
            measured: true,
        }
    }
}

/// The patch coordinates of texel `i`'s centre.
fn texel_centre(i: usize) -> (f64, f64) {
    let (x, y) = (i % R, i / R);
    (
        (2 * x + 1) as f64 / R as f64 - 1.0,
        1.0 - (2 * y + 1) as f64 / R as f64,
    )
}

/// A reconstruction of the patches, each with its frame `u` along `+x` and
/// `v` along `+y`, both of length [`E`], so its normal `+z` faces the
/// camera, and a bitmap whose red channel is the texel's index and whose
/// green channel is the patch's.
fn scene(patches: &[Patch]) -> SfmrReconstruction {
    let n = patches.len();
    let mut recon = SfmrReconstruction::demo(n);
    recon.image_set.cameras[0] = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: SIDE as f64 / 2.0,
            principal_point_y: SIDE as f64 / 2.0,
        },
        width: SIDE as u32,
        height: SIDE as u32,
        rolling_shutter: None,
    };
    recon.image_set.images[0].quaternion_wxyz = UnitQuaternion::identity();
    recon.image_set.images[0].translation_xyz = Vector3::zeros();
    let set = &mut recon.point_set;
    for (point, patch) in set.points.iter_mut().zip(patches) {
        point.position = Point3::from(patch.centre);
        point.w = patch.w;
    }
    set.infinity_point_count = patches.iter().filter(|p| p.w == 0.0).count();
    set.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((n, 3), |(_, c)| {
        [E as f32, 0.0, 0.0][c]
    }));
    set.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((n, 3), |(_, c)| {
        [0.0, E as f32, 0.0][c]
    }));
    set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::from_shape_fn(
        (n, R, R, 4),
        |(p, y, x, c)| match c {
            0 => (y * R + x) as u8,
            1 => p as u8,
            2 => 7,
            _ => patches[p].alphas[y * R + x],
        },
    )));
    let codes: Vec<i8> = patches.iter().flat_map(|p| p.codes.clone()).collect();
    let row_bytes = visibility_row_bytes(R).expect("a small resolution");
    set.patch_surface = Some(Arc::new(PatchSurfaceColumns {
        resolution: R,
        height_codes_y_x: Array3::from_shape_vec((n, R, R), codes).expect("the rows"),
        visibility_y_x_bits: Array2::from_elem((set.tracks.len(), row_bytes), 0xff),
        status: patches
            .iter()
            .map(|p| {
                if p.measured {
                    PatchSurfaceStatus::Measured
                } else {
                    PatchSurfaceStatus::Unmeasured
                }
                .code()
            })
            .collect::<Vec<_>>()
            .into(),
    }));
    recon
}

fn options(color: bool) -> PatchSurfaceRenderOptions {
    PatchSurfaceRenderOptions {
        width: SIDE,
        height: SIDE,
        color,
        ..PatchSurfaceRenderOptions::default()
    }
}

fn render(recon: &SfmrReconstruction, options: &PatchSurfaceRenderOptions) -> PatchSurfaceRender {
    render_patch_surfaces(recon, 0, options, &Progress::none()).expect("a render")
}

/// The unit ray of canvas pixel `k` at pixel scale 1, in world (= camera)
/// coordinates.
fn pixel_ray(k: usize) -> Vector3<f64> {
    let (x, y) = ((k % SIDE) as f64 + 0.5, (k / SIDE) as f64 + 0.5);
    let c = SIDE as f64 / 2.0;
    Vector3::new((x - c) / FOCAL, -(y - c) / FOCAL, -1.0).normalize()
}

/// The first distance along pixel `k`'s ray at which it passes from above
/// the surface of the patch at `centre` with height field `heights` to on or
/// below it, walked in steps of `step` across the slab of heights `-1` to
/// `1`; `(before, after)`.
fn walked_hit(
    heights: &PatchSurfaceHeights,
    centre: [f64; 3],
    k: usize,
    step: f64,
) -> Option<(f64, f64)> {
    let ray = pixel_ray(k);
    // The ray's distances at the slab's faces, z = centre ± E.
    let (start, end) = ((centre[2] + E) / ray.z, (centre[2] - E) / ray.z);
    let inside = |d: f64| {
        let p = ray * d;
        ((p.x - centre[0]) / E).abs() <= 1.5 && ((p.y - centre[1]) / E).abs() <= 1.5
    };
    if !inside(start) && !inside(end) {
        return None;
    }
    let mut previous = None;
    let mut d = start;
    while d <= end + step {
        let p = ray * d;
        let (s, t) = ((p.x - centre[0]) / E, (p.y - centre[1]) / E);
        let h = (p.z - centre[2]) / E;
        let above = heights.height_at(s, t).map(|(surface, _)| h - surface);
        if let (Some(before), Some(now)) = (previous, above) {
            if before > 0.0 && now <= 0.0 {
                return Some((d - step, d));
            }
        }
        previous = above;
        d += step;
    }
    None
}

/// A curved field with excluded texels and texels whose bitmap alpha is 0:
/// the render hits each pixel's ray where `height_at` puts the surface, a
/// colour render passes through both kinds of hole, and a render without
/// colour passes through the excluded texels only.
#[test]
fn the_render_hits_where_height_at_puts_the_surface_with_holes() {
    let centre = [0.1, -0.05, -4.0];
    let mut patch = Patch::measured(centre, |s, t| 0.4 * s * t + 0.3 * (2.0 * s).sin());
    // Texels 9 and 30 are excluded; the block of texels in rows 4 and 5,
    // columns 4 and 5, has no colour.
    patch.codes[9] = PATCH_HEIGHT_EXCLUDED;
    patch.codes[30] = PATCH_HEIGHT_EXCLUDED;
    let no_color = [36, 37, 44, 45];
    for &i in &no_color {
        patch.alphas[i] = 0;
    }
    let codes = patch.codes.clone();
    let recon = scene(&[patch]);

    for color in [true, false] {
        let out = render(&recon, &options(color));
        assert_eq!(out.surface_points, [0]);
        let mut read = codes.clone();
        if color {
            for &i in &no_color {
                read[i] = PATCH_HEIGHT_EXCLUDED;
            }
        }
        let heights = PatchSurfaceHeights::from_codes(&read, R).unwrap();
        let mut agree = 0;
        let mut differ = Vec::new();
        for k in 0..SIDE * SIDE {
            let hit = out.pixels.binary_search(&k).ok();
            match (hit, walked_hit(&heights, centre, k, 1e-4)) {
                (Some(j), Some((before, after))) => {
                    let d = f64::from(out.distances[j]);
                    assert!(
                        (before - 1e-4..=after + 1e-4).contains(&d),
                        "pixel {k}: the render hits at {d}, the walk between {before} and {after}"
                    );
                    agree += 1;
                }
                (None, None) => {}
                (hit, walked) => differ.push((k, hit, walked)),
            }
        }
        // Rays that graze an edge of the surface may fall either way of the
        // walk's step; there are a handful at most.
        assert!(agree > 500, "only {agree} pixels hit");
        assert!(
            differ.len() <= 3,
            "the render and the walk differ at {differ:?}"
        );
        // Every hit lies on an included texel, and in a colour render on a
        // coloured one: the nearest texel's red channel is its index.
        let ray_texel = |j: usize| {
            let p = pixel_ray(out.pixels[j]) * f64::from(out.distances[j]);
            heights
                .nearest((p.x - centre[0]) / E, (p.y - centre[1]) / E)
                .unwrap()
        };
        let texels: Vec<usize> = (0..out.pixels.len()).map(ray_texel).collect();
        assert!(!texels.contains(&9) && !texels.contains(&30));
        let in_block = texels.iter().filter(|t| no_color.contains(t)).count();
        if color {
            assert_eq!(in_block, 0, "a colour render hits a texel with no colour");
            assert_eq!(out.colors.len(), out.pixels.len());
            // Each hit's colour blends only coloured texels, so its alpha is 1.
            assert!(out.alphas.iter().all(|&a| (a - 1.0).abs() < 1e-6));
        } else {
            assert!(in_block > 4, "the render without colour misses the block");
            assert!(out.colors.is_empty() && out.alphas.is_empty());
        }
    }
}

/// Where two measured patches overlap in the photograph, each pixel shows
/// the nearer, and through a hole in the nearer one the farther.
#[test]
fn each_pixel_shows_the_nearer_surface() {
    let mut near = Patch::measured([0.0, 0.0, -4.0], |s, _| 0.2 * s);
    // A hole of four texels in the middle of the near patch.
    for i in [27, 28, 35, 36] {
        near.codes[i] = PATCH_HEIGHT_EXCLUDED;
    }
    let far = Patch::measured([0.5, 0.0, -6.0], |_, t| 0.2 * t);
    // The far patch first, so the nearer one does not win by its order.
    let recon = scene(&[far, near]);
    let out = render(&recon, &options(false));
    assert_eq!(out.surface_points, [0, 1]);
    let centre_pixel = (SIDE / 2) * SIDE + SIDE / 2;
    let at = |k: usize| out.pixels.binary_search(&k).map(|j| out.points[j]).ok();
    // Through the hole, at the canvas's centre, the far patch shows.
    assert_eq!(at(centre_pixel), Some(0));
    // A little left of the hole, where both patches lie, the near one shows.
    assert_eq!(at(centre_pixel - 6), Some(1));
    // Right of the near patch's edge (its raised edge, 0.5 m across at
    // 3.9 m, is 12.8 px from the centre) the far one shows (to 1 m at 6 m,
    // 16.7 px).
    assert_eq!(at(centre_pixel + 14), Some(0));
    let both: Vec<usize> = (0..out.pixels.len())
        .filter(|&j| out.points[j] == 1)
        .collect();
    assert!(
        both.len() > 400,
        "the near patch shows at {} pixels",
        both.len()
    );
    // Every pixel the near patch shows is nearer than 5 m, every far one
    // farther.
    for j in 0..out.pixels.len() {
        let d = out.distances[j];
        assert_eq!(
            out.points[j] == 1,
            d < 5.0,
            "pixel {} at {d}",
            out.pixels[j]
        );
    }
}

/// The normal at a hit is the surface's: on a field rising along `s` it is
/// tilted by the slope `slope_at` reads there, about `0.6` half-extents per
/// unit of `s` once the codes are decoded, and in the outer half texel, where
/// the reading is clamped and flat, it is the frame's normal.
#[test]
fn normals_come_from_the_surface() {
    let centre = [0.0, 0.0, -4.0];
    let patch = Patch::measured(centre, |s, _| 0.6 * s);
    let heights = PatchSurfaceHeights::from_codes(&patch.codes, R).unwrap();
    let recon = scene(&[patch]);
    let out = render(&recon, &options(false));
    let (mut inner, mut outer) = (0, 0);
    for j in 0..out.pixels.len() {
        let p = pixel_ray(out.pixels[j]) * f64::from(out.distances[j]);
        let (s, t) = ((p.x - centre[0]) / E, (p.y - centre[1]) / E);
        let [ds, dt] = heights.slope_at(s, t).unwrap();
        // Tangents u + ∂h/∂s e n and v + ∂h/∂t e n, with u = E x, v = E y and
        // n = z.
        let want = Vector3::new(E, 0.0, ds * E)
            .cross(&Vector3::new(0.0, E, dt * E))
            .normalize();
        let n = Vector3::from(out.normals[j].map(f64::from));
        assert!(
            (n - want).norm() < 1e-4,
            "pixel {} at s = {s}: normal {n:?}, want {want:?}",
            out.pixels[j]
        );
        if s.abs() < 1.0 - 1.0 / R as f64 - 0.02 {
            assert!((ds - 0.6).abs() < 0.05, "slope {ds} at s = {s}");
            inner += 1;
        } else if s.abs() > 1.0 - 1.0 / R as f64 + 0.02 {
            assert!((n - Vector3::z()).norm() < 1e-6, "normal {n:?} at s = {s}");
            outer += 1;
        }
    }
    assert!(
        inner > 300 && outer > 40,
        "{inner} inner and {outer} outer hits"
    );
}

/// Only a finite, measured patch with a field that is not flat is drawn as
/// its surface; the rest are left to the flat squares. A reconstruction
/// whose bitmaps are at another resolution than its surface draws none.
#[test]
fn only_a_finite_measured_field_that_is_not_flat_is_a_surface() {
    let curved = |s: f64, _: f64| 0.3 * s * s;
    let flat = Patch::measured([0.0, 0.0, -4.0], |_, _| 0.0);
    let mut unmeasured = Patch::measured([0.0, 0.0, -4.0], |_, _| 0.0);
    unmeasured.measured = false;
    let mut at_infinity = Patch::measured([0.0, 0.0, -1.0], curved);
    at_infinity.w = 0.0;
    let mut flat_with_hole = Patch::measured([1.0, 0.0, -4.0], |_, _| 0.0);
    flat_with_hole.codes[0] = PATCH_HEIGHT_EXCLUDED;
    let curved_patch = Patch::measured([-1.0, 0.0, -4.0], curved);
    let mut recon = scene(&[flat, unmeasured, at_infinity, flat_with_hole, curved_patch]);
    let out = render(&recon, &options(true));
    assert_eq!(out.surface_points, [3, 4]);
    assert!(out.points.iter().all(|&p| p == 3 || p == 4));
    assert!(out.points.contains(&3) && out.points.contains(&4));

    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.take().unwrap();
    let n = bitmaps.shape()[0];
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::zeros((n, R / 2, R / 2, 4))));
    let out = render(&recon, &options(false));
    assert!(out.surface_points.is_empty() && out.pixels.is_empty());
}

/// A patch whose frame faces away from the camera shows nothing by default,
/// since its rays meet it from below, and its surface from behind with
/// `both_sides`.
#[test]
fn both_sides_shows_a_surface_from_below() {
    // At z = 4, with its normal +z away from a camera at the origin turned
    // half a turn about y to look along +z.
    let patch = Patch::measured([0.0, 0.0, 4.0], |s, _| 0.2 * s);
    let mut recon = scene(&[patch]);
    recon.image_set.images[0].quaternion_wxyz =
        UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI);
    let out = render(&recon, &options(false));
    assert_eq!(out.surface_points, [0]);
    assert!(
        out.pixels.is_empty(),
        "{} pixels hit from below",
        out.pixels.len()
    );
    let both = PatchSurfaceRenderOptions {
        both_sides: true,
        ..options(false)
    };
    let out = render(&recon, &both);
    assert!(out.pixels.len() > 600, "{} pixels", out.pixels.len());
    // The normal is the surface's own, on the frame's side, away from the
    // camera.
    assert!(out.normals.iter().all(|n| n[2] > 0.9));
}

/// The pixel scale and the patch scale act as `render-patches`'
/// `--upscale` and `--scale`: twice the pixels per photograph pixel covers
/// four times the pixels, and half the patch a quarter of them.
#[test]
fn the_pixel_and_patch_scales_resize_the_render() {
    let recon = scene(&[Patch::measured([0.0, 0.0, -4.0], |s, t| 0.1 * s * t)]);
    let base = render(&recon, &options(false)).pixels.len() as f64;
    let up = render(
        &recon,
        &PatchSurfaceRenderOptions {
            width: 2 * SIDE,
            height: 2 * SIDE,
            pixel_scale: 2.0,
            ..options(false)
        },
    )
    .pixels
    .len() as f64;
    let half = render(
        &recon,
        &PatchSurfaceRenderOptions {
            patch_scale: 0.5,
            ..options(false)
        },
    )
    .pixels
    .len() as f64;
    assert!((up / base - 4.0).abs() < 0.1, "{up} against {base}");
    assert!((half / base - 0.25).abs() < 0.03, "{half} against {base}");
}

/// Bad input is an error, not a panic.
#[test]
fn bad_input_is_an_error() {
    let recon = scene(&[Patch::measured([0.0, 0.0, -4.0], |s, _| 0.1 * s)]);
    let none = Progress::none();
    let images = recon.image_set.images.len();
    assert_eq!(
        render_patch_surfaces(&recon, images, &options(false), &none),
        Err(PatchSurfaceRenderError::ImageIndex {
            index: images,
            images
        })
    );
    for bad in [
        PatchSurfaceRenderOptions {
            width: 0,
            ..options(false)
        },
        PatchSurfaceRenderOptions {
            pixel_scale: f64::NAN,
            ..options(false)
        },
        PatchSurfaceRenderOptions {
            patch_scale: 0.0,
            ..options(false)
        },
        PatchSurfaceRenderOptions {
            width: usize::MAX,
            height: 2,
            ..options(false)
        },
    ] {
        assert!(matches!(
            render_patch_surfaces(&recon, 0, &bad, &none),
            Err(PatchSurfaceRenderError::Options(_))
        ));
    }
    let mut no_bitmaps = recon.clone();
    no_bitmaps.point_set.patch_bitmaps_y_x_rgba = None;
    assert_eq!(
        render_patch_surfaces(&no_bitmaps, 0, &options(true), &none),
        Err(PatchSurfaceRenderError::NoBitmaps)
    );
    assert!(render_patch_surfaces(&no_bitmaps, 0, &options(false), &none).is_ok());

    let cancel = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&cancel);
    assert_eq!(
        render_patch_surfaces(&recon, 0, &options(false), &cancelled),
        Err(PatchSurfaceRenderError::Cancelled)
    );
}

/// A patch whose box reaches behind the camera, so some of its box does not
/// project, is still drawn where its surface is in front: every pixel is
/// marched for it.
#[test]
fn a_patch_reaching_behind_the_camera_is_drawn_in_front_of_it() {
    let mut recon = scene(&[Patch::measured([0.0, -0.2, -0.3], |s, t| 0.1 * s * t)]);
    // v tilted toward the camera: the square's corners at t = 1 are at
    // z = -0.3 + 0.4 = 0.1, behind the camera.
    recon.point_set.patch_v_halfvec_xyz =
        Some(Array2::from_shape_fn((1, 3), |(_, c)| [0.0, 0.3, 0.4][c]));
    let out = render(&recon, &options(false));
    assert_eq!(out.surface_points, [0]);
    assert!(out.pixels.len() > 500, "{} pixels", out.pixels.len());
    // Every hit is on the part of the square in front of the camera.
    for j in 0..out.pixels.len() {
        let p = pixel_ray(out.pixels[j]) * f64::from(out.distances[j]);
        assert!(p.z < 0.0, "a hit behind the camera at {p:?}");
    }
}

/// A pixel past the edge of a fisheye's domain, where the unprojection has
/// no inverse, draws nothing, though the ray it returns meets the surface.
/// The lens is `θ_d = θ (1 − 0.1 θ²)`, at 20 px per unit, whose image ends
/// at 24.3 px from the centre; a pixel 25 px out unprojects to a ray 72°
/// off the axis, well inside a square 5 m across at 1 m.
#[test]
fn a_pixel_outside_the_lens_domain_draws_nothing() {
    let mut recon = scene(&[Patch::measured([0.0, 0.0, -1.0], |s, t| 0.01 * s * t)]);
    recon.image_set.cameras[0] = CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: 20.0,
            principal_point_x: SIDE as f64 / 2.0,
            principal_point_y: SIDE as f64 / 2.0,
            radial_distortion_k1: -0.1,
        },
        width: SIDE as u32,
        height: SIDE as u32,
        rolling_shutter: None,
    };
    let big =
        |c: usize| Array2::from_shape_fn((1, 3), move |(_, k)| if k == c { 5.0 } else { 0.0 });
    recon.point_set.patch_u_halfvec_xyz = Some(big(0));
    recon.point_set.patch_v_halfvec_xyz = Some(big(1));
    let out = render(&recon, &options(false));
    let radius = |k: usize| {
        let (x, y) = ((k % SIDE) as f64 + 0.5, (k / SIDE) as f64 + 0.5);
        (x - 32.0).hypot(y - 32.0)
    };
    let inside = out.pixels.iter().filter(|&&k| radius(k) < 22.0).count();
    let outside: Vec<usize> = out
        .pixels
        .iter()
        .copied()
        .filter(|&k| radius(k) > 24.5)
        .collect();
    assert!(inside > 1000, "{inside} pixels inside the image circle hit");
    assert!(
        outside.is_empty(),
        "pixels past the lens's domain hit: {outside:?}"
    );
}

/// The render of one curved patch into a panorama `2 height` px wide whose
/// camera is turned by `turn`.
fn panorama_render(turn: UnitQuaternion<f64>, height: usize) -> PatchSurfaceRender {
    let mut recon = scene(&[Patch::measured([0.05, 0.03, -1.5], |s, t| 0.3 * s * t)]);
    recon.image_set.cameras[0] = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2 * height as u32,
        height: height as u32,
        rolling_shutter: None,
    };
    recon.image_set.images[0].quaternion_wxyz = turn;
    let options = PatchSurfaceRenderOptions {
        width: 2 * height,
        height,
        ..options(true)
    };
    render(&recon, &options)
}

/// A surface straight behind a panorama is drawn on both sides of the seam: the
/// render ahead, half a width along.
#[test]
fn a_surface_across_a_panorama_s_seam_is_the_render_ahead() {
    // Fine enough that the samples of the box's edges are some pixels apart.
    let ahead = panorama_render(UnitQuaternion::identity(), 256);
    let turned = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI);
    let behind = panorama_render(turned, 256);
    assert!(ahead.pixels.len() > 100, "{}", ahead.pixels.len());
    let mut moved: Vec<(usize, f32)> = ahead
        .pixels
        .iter()
        .zip(&ahead.distances)
        .map(|(&p, &d)| (p / 512 * 512 + (p % 512 + 256) % 512, d))
        .collect();
    moved.sort_by_key(|m| m.0);
    let mut found: Vec<(usize, f32)> = behind.pixels.into_iter().zip(behind.distances).collect();
    found.sort_by_key(|m| m.0);
    assert_eq!(moved.len(), found.len());
    for (a, b) in moved.iter().zip(&found) {
        assert!(a.0 == b.0 && (a.1 - b.1).abs() < 1e-5, "{a:?} {b:?}");
    }
}

/// A surface round a panorama's pole covers every longitude up to the pole,
/// which none of its box's edges reaches.
#[test]
fn a_surface_over_a_panorama_s_pole_is_drawn_up_to_the_pole() {
    for (sign, row) in [(1.0, 0), (-1.0, 63)] {
        let angle = sign * std::f64::consts::FRAC_PI_2;
        let turn = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), angle);
        let out = panorama_render(turn, 64);
        let at_the_pole = out.pixels.iter().filter(|&&p| p / 128 == row).count();
        assert_eq!(at_the_pole, 128, "row {row}");
    }
}
