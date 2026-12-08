// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The map through a patch surface ([`WarpMap::from_patch_surface`]) and the
//! Jacobian at its centre ([`patch_surface_grid_jacobian`]).

use nalgebra::{Point3, Vector3};
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

use super::*;
use crate::camera::CameraModel;

fn pinhole(width: u32, height: u32, focal: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: focal,
            focal_length_y: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

fn simple_radial(width: u32, height: u32, focal: f64, k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
            radial_distortion_k1: k1,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

fn fisheye(width: u32, height: u32, focal: f64, k1: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimpleRadialFisheye {
            focal_length: focal,
            principal_point_x: width as f64 / 2.0,
            principal_point_y: height as f64 / 2.0,
            radial_distortion_k1: k1,
        },
        width,
        height,
        rolling_shutter: None,
    }
}

/// A camera at `centre` looking down world `+z` (a half turn about `x` puts
/// the canonical `−z` axis along `+z`).
fn looking_down_z(centre: [f64; 3]) -> RigidTransform {
    let rotation = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0; 3]);
    let t = rotation.to_rotation_matrix() * Vector3::from(centre);
    RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [-t.x, -t.y, -t.z])
}

/// The pose of a camera at `centre` looking at `target` (`-z` forward, `+y`
/// as close to world `-y` as the line of sight allows).
fn looking_at(centre: [f64; 3], target: [f64; 3]) -> RigidTransform {
    let (centre, target) = (Vector3::from(centre), Vector3::from(target));
    let forward = (target - centre).normalize();
    let hint = -Vector3::y();
    let up = (hint - forward * hint.dot(&forward)).normalize();
    let back = -forward;
    let right = up.cross(&back);
    let r = Matrix3::from_rows(&[right.transpose(), up.transpose(), back.transpose()]);
    RigidTransform {
        rotation: RotQuaternion::from_rotation_matrix(r),
        translation: -(r * centre),
    }
}

/// A square patch at `(x, y, z)` of half-extent `e`, its normal `−z`, facing a
/// camera at the origin.
fn facing(x: f64, y: f64, z: f64, e: f64) -> OrientedPatch {
    OrientedPatch::new(Point3::new(x, y, z), Vector3::x(), -Vector3::y(), [e, e])
}

/// The `r × r` codes of the heights `h(s, t)`, `None` excluded.
fn codes(r: usize, h: impl Fn(f64, f64) -> Option<f64>) -> Vec<i8> {
    (0..r * r)
        .map(|i| {
            let (y, x) = (i / r, i % r);
            let s = (2 * x + 1) as f64 / r as f64 - 1.0;
            let t = 1.0 - (2 * y + 1) as f64 / r as f64;
            h(s, t).map_or(PATCH_HEIGHT_EXCLUDED, |h| encode_patch_height(h).unwrap())
        })
        .collect()
}

fn surface(r: usize, h: impl Fn(f64, f64) -> Option<f64>) -> PatchSurfaceHeights {
    PatchSurfaceHeights::from_codes(&codes(r, h), r).unwrap()
}

/// The bits of every entry of `map`, `NaN`s included.
fn bits(map: &WarpMap) -> Vec<u32> {
    map.data.iter().map(|v| v.to_bits()).collect()
}

/// The pixel the world point `x` projects to, or `None` off the photograph.
fn project(camera: &CameraIntrinsics, pose: &RigidTransform, x: Vector3<f64>) -> Option<[f64; 2]> {
    let c = pose.transform_point(&Point3::from(x));
    let (px, py) = camera.ray_to_pixel([c.x, c.y, c.z])?;
    (px >= 0.0 && py >= 0.0 && px < camera.width as f64 && py < camera.height as f64)
        .then_some([px, py])
}

/// The place on the surface over `(s, t)`: `C + s·u + t·v + h·e·n`.
fn place(patch: &OrientedPatch, s: f64, t: f64, h: f64) -> Vector3<f64> {
    let e = (patch.half_extent[0] * patch.half_extent[1]).sqrt();
    patch.to_world(s, t).coords + patch.normal() * (h * e)
}

#[test]
fn no_surface_or_a_flat_one_builds_the_flat_map_bit_for_bit() {
    let patch = facing(0.1, -0.05, 4.0, 0.3);
    let pose = looking_down_z([0.0; 3]);
    let flat = surface(24, |_, _| Some(0.0));
    assert!(flat.is_flat());
    for camera in [pinhole(320, 240, 300.0), fisheye(320, 240, 150.0, 0.05)] {
        let want = bits(&WarpMap::from_patch(&patch, &camera, &pose, 24));
        for given in [None, Some(&flat)] {
            let map = WarpMap::from_patch_surface(&patch, given, &camera, &pose, 24);
            assert_eq!(bits(&map), want);
            assert!(map.off_surface.is_none());
        }
    }
}

#[test]
fn at_height_zero_the_surface_path_gives_the_flat_map() {
    // One excluded corner puts the map on the surface path; every other texel
    // is at height 0, so it samples the flat square's point.
    let patch = facing(0.1, -0.05, 4.0, 0.3);
    let pose = looking_down_z([0.0; 3]);
    let r = 24;
    let one_out = surface(r, |s, t| (s > -0.9 || t < 0.9).then_some(0.0));
    assert!(!one_out.is_flat());
    // A perspective model, with or without distortion, takes the exact path
    // in both, so the pixels agree to the last bit.
    for camera in [
        pinhole(320, 240, 300.0),
        simple_radial(320, 240, 300.0, -0.2),
    ] {
        let flat = WarpMap::from_patch(&patch, &camera, &pose, r as u32);
        let map = WarpMap::from_patch_surface(&patch, Some(&one_out), &camera, &pose, r as u32);
        assert!(!map.is_valid(0, 0));
        for k in 1..r * r {
            let (c, w) = ((k % r) as u32, (k / r) as u32);
            let (a, b) = (map.get(c, w).unwrap(), flat.get(c, w).unwrap());
            assert_eq!(
                (a.0.to_bits(), a.1.to_bits()),
                (b.0.to_bits(), b.1.to_bits())
            );
        }
    }
    // A fisheye grid this size is interpolated on a coarse grid by the flat
    // map, within 0.02 px of the exact projection the surface path takes.
    let camera = fisheye(320, 240, 150.0, 0.05);
    let flat = WarpMap::from_patch(&patch, &camera, &pose, r as u32);
    let map = WarpMap::from_patch_surface(&patch, Some(&one_out), &camera, &pose, r as u32);
    let mut largest = 0.0f32;
    for k in 1..r * r {
        let (c, w) = ((k % r) as u32, (k / r) as u32);
        let (a, b) = (map.get(c, w).unwrap(), flat.get(c, w).unwrap());
        largest = largest.max((a.0 - b.0).abs()).max((a.1 - b.1).abs());
    }
    assert!(largest <= 0.02, "{largest}");
}

#[test]
fn each_texel_samples_where_its_place_on_the_surface_projects() {
    // A plane tilted against the frame, h = 0.6·s, seen from the side.
    let patch = facing(0.0, 0.0, 4.0, 0.4);
    let camera = pinhole(400, 400, 400.0);
    let pose = looking_at([1.5, 0.3, 0.0], [0.0, 0.0, 4.0]);
    let r = 16;
    let tilted = surface(r, |s, _| Some(0.6 * s));
    let map = WarpMap::from_patch_surface(&patch, Some(&tilted), &camera, &pose, r as u32);
    let flat = WarpMap::from_patch(&patch, &camera, &pose, r as u32);
    let mut moved = 0.0f64;
    for k in 0..r * r {
        let (x, y) = (k % r, k / r);
        let s = (2 * x + 1) as f64 / r as f64 - 1.0;
        let t = 1.0 - (2 * y + 1) as f64 / r as f64;
        let h = tilted.texel_height(k).unwrap();
        let want = project(&camera, &pose, place(&patch, s, t, h)).unwrap();
        let got = map.get(x as u32, y as u32).unwrap();
        assert!(
            (f64::from(got.0) - want[0]).abs() < 1e-3 && (f64::from(got.1) - want[1]).abs() < 1e-3,
            "texel {k}: {got:?} against {want:?}"
        );
        let f = flat.get(x as u32, y as u32).unwrap();
        moved = moved.max((f64::from(f.0) - want[0]).abs());
    }
    // The flat map is far off at the patch's edge.
    assert!(moved > 5.0, "{moved}");
}

#[test]
fn between_texel_centres_the_map_reads_the_surface_by_the_format_rule() {
    // At twice the field's resolution each sample takes the bilinear height
    // at its (s, t), and a sample whose nearest texel is excluded is off.
    let patch = facing(0.0, 0.0, 4.0, 0.4);
    let camera = pinhole(400, 400, 400.0);
    let pose = looking_at([0.8, 0.0, 0.0], [0.0, 0.0, 4.0]);
    let field = surface(8, |s, t| {
        (!(s > 0.5 && t > 0.5)).then_some(0.3 * s * s - 0.2 * t)
    });
    let r = 16;
    let map = WarpMap::from_patch_surface(&patch, Some(&field), &camera, &pose, r);
    let mut off = 0;
    for row in 0..r {
        for col in 0..r {
            let s = (col as f64 + 0.5) * 2.0 / r as f64 - 1.0;
            let t = 1.0 - (row as f64 + 0.5) * 2.0 / r as f64;
            match field.height_at(s, t) {
                None => {
                    off += 1;
                    assert!(!map.is_valid(col, row));
                }
                Some((h, _)) => {
                    let want = project(&camera, &pose, place(&patch, s, t, h)).unwrap();
                    let got = map.get(col, row).unwrap();
                    assert!((f64::from(got.0) - want[0]).abs() < 1e-3, "{col} {row}");
                    assert!((f64::from(got.1) - want[1]).abs() < 1e-3, "{col} {row}");
                }
            }
        }
    }
    assert_eq!(
        off, 16,
        "the excluded corner's 2 x 2 texels at twice the resolution"
    );
}

#[test]
fn a_neighbour_of_an_excluded_texel_differences_across_the_surface_beside_it() {
    let patch = facing(0.0, 0.0, 4.0, 0.4);
    let camera = pinhole(400, 400, 400.0);
    let pose = looking_at([1.5, 0.3, 0.0], [0.0, 0.0, 4.0]);
    let r = 16;
    let tilt = |s: f64, _t: f64| 0.6 * s;
    let whole = surface(r, |s, t| Some(tilt(s, t)));
    // Texel (row 5, col 5) excluded, and every texel of column 9 above row 4
    // excluded but for row 2, which is then included with no neighbour above
    // or below.
    let holed = surface(r, |s, t| {
        let (x, y) = (((s + 1.0) * 8.0) as usize, ((1.0 - t) * 8.0) as usize);
        let out = (x, y) == (5, 5) || (x == 9 && y < 4 && y != 2) || (x == 9 && y == 3);
        (!out).then(|| tilt(s, t))
    });
    let mut a = WarpMap::from_patch_surface(&patch, Some(&whole), &camera, &pose, r as u32);
    let mut b = WarpMap::from_patch_surface(&patch, Some(&holed), &camera, &pose, r as u32);
    a.compute_jacobians();
    b.compute_jacobians();
    // The four neighbours of (5, 5) read the tilted plane's Jacobian, within
    // what a one-sided difference of a smooth perspective map costs.
    for (col, row) in [(4u32, 5u32), (6, 5), (5, 4), (5, 6)] {
        let (ja, jb) = (
            a.get_jacobian(col, row).unwrap(),
            b.get_jacobian(col, row).unwrap(),
        );
        for i in 0..2 {
            for j in 0..2 {
                let scale = ja[0][0].abs().max(ja[1][1].abs());
                assert!(
                    (ja[i][j] - jb[i][j]).abs() < 0.02 * scale,
                    "({col}, {row}): {ja:?} against {jb:?}"
                );
            }
        }
        assert!(jb[0][0].abs() > 2.0, "not the identity: {jb:?}");
    }
    // Row 2 of column 9 has no included neighbour above or below, so its
    // Jacobian is the identity, as beside the photograph's edge.
    assert!(b.is_valid(9, 2));
    assert_eq!(b.get_jacobian(9, 2).unwrap(), [[1.0, 0.0], [0.0, 1.0]]);
}

#[test]
fn the_footprint_under_a_strong_tilt_matches_a_finely_sampled_reference() {
    // The surface turned 27° from the frame (h = 0.5·s), away from a camera
    // 40° off the frame's normal, so it is seen 67° off its own normal and
    // compressed along s about twice as much as the flat square. The
    // per-pixel singular values the sampler reads match the Jacobian of the
    // displaced mapping read with a step of a hundredth of a grid px.
    let patch = facing(0.0, 0.0, 4.0, 0.4);
    let camera = pinhole(640, 480, 500.0);
    let pose = looking_at([4.0 * 40f64.to_radians().tan(), 0.0, 0.0], [0.0, 0.0, 4.0]);
    let r = 24;
    let field = surface(r, |s, _| Some(0.5 * s));
    let mut map = WarpMap::from_patch_surface(&patch, Some(&field), &camera, &pose, r as u32);
    let mut flat = WarpMap::from_patch(&patch, &camera, &pose, r as u32);
    map.compute_svd();
    flat.compute_svd();
    let step = 2.0 / r as f64;
    let at = |s: f64, t: f64| {
        let (h, _) = field.height_at(s, t).unwrap();
        project(&camera, &pose, place(&patch, s, t, h)).unwrap()
    };
    let mut flat_off = 0.0f64;
    for (col, row) in [(6u32, 6u32), (12, 12), (17, 8), (8, 17)] {
        let s = (col as f64 + 0.5) * step - 1.0;
        let t = 1.0 - (row as f64 + 0.5) * step;
        let d = 0.01;
        let (sp, sm) = (at(s + d * step, t), at(s - d * step, t));
        let (tp, tm) = (at(s, t - d * step), at(s, t + d * step));
        let fine = [
            [(sp[0] - sm[0]) / (2.0 * d), (tp[0] - tm[0]) / (2.0 * d)],
            [(sp[1] - sm[1]) / (2.0 * d), (tp[1] - tm[1]) / (2.0 * d)],
        ];
        let [major, minor] = singular_values_2x2(fine);
        let (got_major, got_minor, _, _) = map.get_svd(col, row).unwrap();
        assert!(
            (f64::from(got_major) - major).abs() < 0.02 * major
                && (f64::from(got_minor) - minor).abs() < 0.02 * minor,
            "({col}, {row}): {got_major} {got_minor} against {major} {minor}"
        );
        // The compression is along the minor axis, which the flat square
        // reads about twice as long.
        let (_, flat_minor, _, _) = flat.get_svd(col, row).unwrap();
        flat_off = flat_off.max((f64::from(flat_minor) - minor).abs() / minor);
    }
    assert!(
        flat_off > 0.3,
        "the flat footprint is not far off: {flat_off}"
    );
}

#[test]
fn the_centre_jacobian_is_that_of_the_displaced_map() {
    let patch = facing(0.0, 0.0, 4.0, 0.4);
    let camera = pinhole(640, 480, 500.0);
    let pose = looking_at([-3.0, 0.5, 0.0], [0.0, 0.0, 4.0]);
    let r = 24usize;
    let field = surface(r, |s, t| Some(0.6 * s - 0.3 * t));
    let got = patch_surface_grid_jacobian(&patch, Some(&field), &camera, &pose, r).unwrap();
    let flat = patch_grid_jacobian(&patch, &camera, &pose, r).unwrap();
    assert_eq!(
        patch_surface_grid_jacobian(&patch, None, &camera, &pose, r),
        Some(flat)
    );
    // The four middle texels of the displaced map, differenced as the centre
    // Jacobian differences them.
    let map = WarpMap::from_patch_surface(&patch, Some(&field), &camera, &pose, r as u32);
    let p = |c: u32, w: u32| {
        let (x, y) = map.get(c, w).unwrap();
        [f64::from(x), f64::from(y)]
    };
    let (m, n) = (r as u32 / 2 - 1, r as u32 / 2);
    let (p00, p10, p01, p11) = (p(m, m), p(n, m), p(m, n), p(n, n));
    for k in 0..2 {
        let by_col = (p10[k] - p00[k] + p11[k] - p01[k]) / 2.0;
        let by_row = (p01[k] - p00[k] + p11[k] - p10[k]) / 2.0;
        assert!((got[k][0] - by_col).abs() < 1e-2, "{got:?}");
        assert!((got[k][1] - by_row).abs() < 1e-2, "{got:?}");
    }
    assert!((got[0][0] - flat[0][0]).abs() > 1.0, "{got:?} {flat:?}");
}

#[test]
fn a_point_at_infinity_moves_no_texel_and_drops_its_excluded_ones() {
    let mut patch = facing(0.1, 0.0, 1.0, 0.05);
    patch.center = Point3::from(patch.center.coords.normalize());
    patch.w = 0.0;
    let camera = pinhole(320, 240, 300.0);
    let pose = looking_down_z([5.0, -2.0, 1.0]);
    let r = 8;
    // Heights on a point at infinity have no meaning; the excluded texels do.
    let field = surface(r, |s, t| (s < 0.5 || t > 0.0).then_some(0.4));
    let flat = WarpMap::from_patch(&patch, &camera, &pose, r as u32);
    let map = WarpMap::from_patch_surface(&patch, Some(&field), &camera, &pose, r as u32);
    let mut off = 0;
    for k in 0..r * r {
        let (c, w) = ((k % r) as u32, (k / r) as u32);
        if field.texel_height(k).is_none() {
            off += 1;
            assert!(!map.is_valid(c, w));
        } else {
            assert!(flat.is_valid(c, w));
            assert_eq!(map.get(c, w), flat.get(c, w));
        }
    }
    assert_eq!(off, 8);
}

#[test]
fn a_texel_behind_the_camera_or_off_the_photograph_is_off_the_map() {
    // A patch half a half-extent in front of the camera: the texels raised
    // toward it by a whole half-extent lie behind it.
    let patch = facing(0.0, 0.0, 0.2, 0.4);
    let camera = pinhole(400, 400, 100.0);
    let pose = looking_down_z([0.0; 3]);
    let r = 8;
    let field = surface(r, |s, _| Some(if s < 0.0 { 1.0 } else { 0.0 }));
    let mut map = WarpMap::from_patch_surface(&patch, Some(&field), &camera, &pose, r as u32);
    for row in 0..r as u32 {
        for col in 0..r as u32 {
            assert_eq!(map.is_valid(col, row), col >= r as u32 / 2, "{col} {row}");
        }
    }
    map.compute_svd();
    // A patch over the photograph's right edge: its right texels are off it.
    let edge = facing(7.9, 0.0, 4.0, 0.4);
    let field = surface(r, |s, _| Some(0.5 * s));
    let mut map = WarpMap::from_patch_surface(&edge, Some(&field), &camera, &pose, r as u32);
    assert!(map.is_valid(0, 4));
    assert!(!map.is_valid(r as u32 - 1, 4));
    map.compute_svd();
}
