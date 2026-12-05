// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use nalgebra::{Point3, Vector3};
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

use super::*;

/// A tilted square of half-size 0.2 at `(0.1, -0.2, 3)`, its normal mostly
/// along `+z`.
fn patch() -> OrientedPatch {
    let a = 0.3f64;
    OrientedPatch::new(
        Point3::new(0.1, -0.2, 3.0),
        Vector3::new(a.cos(), 0.0, -a.sin()),
        Vector3::y(),
        [0.2, 0.2],
    )
}

/// A 6 × 6 field rising along `s` and falling along `t`, its top-left texel
/// excluded.
fn heights() -> PatchSurfaceHeights {
    let r = 6;
    let mut codes: Vec<i8> = (0..r * r)
        .map(|i| {
            let (x, y) = ((i % r) as f64, (i / r) as f64);
            encode_patch_height(0.12 * x - 0.08 * y - 0.1).unwrap()
        })
        .collect();
    codes[0] = PATCH_HEIGHT_EXCLUDED;
    PatchSurfaceHeights::from_codes(&codes, r).unwrap()
}

/// Rays from a camera above the patch meet the surface at the place whose
/// height the field reads there, on the ray, and not where they meet the
/// flat square.
#[test]
fn a_ray_meets_the_surface_where_the_field_reads_its_height() {
    let patch = patch();
    let heights = heights();
    let eye = Point3::new(1.0, 0.5, 9.0);
    let mut met_any = 0;
    for (s, t) in [(0.15, -0.1), (0.5, -0.4), (-0.6, 0.3), (0.85, 0.85)] {
        let (h, _) = heights.height_at(s, t).unwrap();
        let place = patch.surface_point(s, t, h).unwrap();
        let dir = (place - eye).normalize();
        let met = patch
            .meet_surface(&heights, &eye, &dir, SurfaceSide::Above)
            .expect("the surface faces the eye");
        let at = eye + dir * met.distance;
        let [ms, mt] = met.patch_coords;
        assert!(
            (ms - s).abs() < 1e-5 && (mt - t).abs() < 1e-5,
            "{s},{t}: {met:?}"
        );
        assert!((met.height - h).abs() < 1e-5);
        assert!((at - place).norm() < 1e-5);
        // The flat square holds the same ray at another texel.
        let n = patch.normal();
        let lambda = (patch.center - eye).dot(&n) / dir.dot(&n);
        let flat = eye + dir * lambda - patch.center;
        let flat_s = flat.dot(&patch.u_axis) / patch.half_extent[0];
        assert!((flat_s - s).abs() > 1e-3, "{s},{t}: flat {flat_s}");
        met_any += 1;
    }
    assert_eq!(met_any, 4);
}

/// A ray through the excluded texel meets nothing; one from below meets
/// only the underside; a point at infinity has no surface.
#[test]
fn holes_undersides_and_infinity_are_not_met() {
    let patch = patch();
    let heights = heights();
    let eye = Point3::new(1.0, 0.5, 9.0);
    // Texel 0 is the top-left corner: s = -1, t = 1 side. With the field
    // inside the corner's own half texel, the ray passes through the hole.
    let hole = patch.to_world(-0.95, 0.95);
    let dir = (hole - eye).normalize();
    assert_eq!(
        patch.meet_surface(&heights, &eye, &dir, SurfaceSide::Above),
        None
    );
    let below = Point3::new(0.0, -0.2, -5.0);
    let target = patch.surface_point(0.2, 0.1, heights.height_at(0.2, 0.1).unwrap().0);
    let up = (target.unwrap() - below).normalize();
    assert_eq!(
        patch.meet_surface(&heights, &below, &up, SurfaceSide::Above),
        None
    );
    let met = patch
        .meet_surface(&heights, &below, &up, SurfaceSide::Below)
        .expect("the underside");
    assert!((met.patch_coords[0] - 0.2).abs() < 1e-5 && (met.patch_coords[1] - 0.1).abs() < 1e-5);
    let mut far = patch.clone();
    far.w = 0.0;
    assert_eq!(far.surface_point(0.0, 0.0, 0.0), None);
    assert_eq!(
        far.meet_surface(&heights, &eye, &dir, SurfaceSide::Above),
        None
    );
}

/// The same ray met from 10 and from 10⁵ half-extents away meets the surface
/// at the same place, well within a texel: the march starts at the box, so
/// its precision does not depend on how far the camera is.
#[test]
fn a_ray_meets_the_surface_at_the_same_place_from_near_and_far() {
    let patch = patch();
    let heights = heights();
    let e = (patch.half_extent[0] * patch.half_extent[1]).sqrt();
    let mut compared = 0;
    for (i, elevation) in [80.0f64, 30.0, 10.0, 3.0].into_iter().enumerate() {
        for k in 0..12 {
            let azimuth = (k as f64 * 0.53 + i as f64).sin() * 3.1;
            let (s, t) = (0.8 * (k as f64 * 1.3).sin(), 0.8 * (k as f64 * 0.7).cos());
            let Some((h, _)) = heights.height_at(s, t) else {
                continue;
            };
            let target = patch.surface_point(s, t, h).unwrap();
            let a = elevation.to_radians();
            let back = (patch.u_axis * (a.cos() * azimuth.cos())
                + patch.v_axis * (a.cos() * azimuth.sin())
                + patch.normal() * a.sin())
            .normalize();
            let met = |distance: f64| {
                let eye = target + back * (distance * e);
                patch
                    .meet_surface(&heights, &eye, &-back, SurfaceSide::Above)
                    .map(|m| [m.patch_coords[0], m.patch_coords[1], m.height])
            };
            let (near, far) = (met(10.0), met(1e5));
            assert_eq!(near.is_some(), far.is_some(), "{elevation} {k}");
            if let (Some(near), Some(far)) = (near, far) {
                for c in 0..3 {
                    assert!(
                        (near[c] - far[c]).abs() < 1e-4,
                        "{elevation}° ray {k}: {near:?} from near, {far:?} from far"
                    );
                }
                compared += 1;
            }
        }
    }
    assert!(compared >= 30, "{compared}");
}
