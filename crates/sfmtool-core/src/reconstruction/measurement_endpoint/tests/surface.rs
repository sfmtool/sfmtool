// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Endpoints on measured patch surfaces: the fixture of the parent module
//! with a patch surface whose heights are set by hand.

use std::sync::Arc;

use ndarray::{Array1, Array2, Array3};
use sfmtool_sfmr_format::{
    encode_patch_height, pack_visibility_bits, PatchSurfaceColumns, PatchSurfaceStatus,
    PATCH_HEIGHT_EXCLUDED,
};

use super::*;
use crate::progress::Progress;

/// The surface's resolution.
const SR: usize = 6;

/// The texel of the top-left corner, which [`ramp`] excludes.
const CORNER: usize = 0;

/// A height field that rises along `s` and falls along `t`, by up to about
/// `0.4` half-extents, with [`CORNER`] excluded.
fn ramp() -> Vec<i8> {
    (0..SR * SR)
        .map(|i| {
            if i == CORNER {
                return PATCH_HEIGHT_EXCLUDED;
            }
            let (x, y) = ((i % SR) as f64, (i / SR) as f64);
            encode_patch_height(0.14 * (x - 2.5) + 0.1 * (y - 2.5)).unwrap()
        })
        .collect()
}

/// `recon` holding a patch surface at [`SR`]: each point whose entry of
/// `rows` is `Some` measured with those codes, the rest unmeasured with the
/// default rows; every observation sees every included texel except those
/// `unseen` lists as `(observation row, texel)`.
fn with_surface(
    mut recon: SfmrReconstruction,
    rows: &[Option<Vec<i8>>],
    unseen: &[(usize, usize)],
) -> SfmrReconstruction {
    let set = &mut recon.point_set;
    let n = set.points.len();
    assert_eq!(rows.len(), n);
    let mut codes = Array3::<i8>::zeros((n, SR, SR));
    let mut status = Array1::<u8>::from_elem(n, PatchSurfaceStatus::Unmeasured.code());
    for (p, row) in rows.iter().enumerate() {
        if let Some(row) = row {
            status[p] = PatchSurfaceStatus::Measured.code();
            for (i, &c) in row.iter().enumerate() {
                codes[[p, i / SR, i % SR]] = c;
            }
        }
    }
    let row_bytes = sfmtool_sfmr_format::visibility_row_bytes(SR).unwrap();
    let mut bits = Array2::<u8>::zeros((set.tracks.len(), row_bytes));
    for (j, obs) in set.tracks.iter().enumerate() {
        let p = obs.point_index as usize;
        let seen: Vec<bool> = (0..SR * SR)
            .map(|i| {
                codes[[p, i / SR, i % SR]] != PATCH_HEIGHT_EXCLUDED && !unseen.contains(&(j, i))
            })
            .collect();
        for (b, byte) in pack_visibility_bits(&seen).into_iter().enumerate() {
            bits[[j, b]] = byte;
        }
    }
    set.patch_surface = Some(Arc::new(PatchSurfaceColumns {
        resolution: SR,
        height_codes_y_x: codes,
        visibility_y_x_bits: bits,
        status,
    }));
    set.validate_patch_surface().expect("a valid surface");
    recon
}

/// The place of texel `(s, t)` on point `p`'s own patch at height `h`.
fn surface_place(recon: &SfmrReconstruction, p: u32, s: f64, t: f64, h: f64) -> Point3<f64> {
    let value = edited(recon.clone());
    let patch = value.point(p).unwrap().patch_frame().unwrap();
    patch.surface_point(s, t, h).unwrap()
}

/// The pixel of image `i` that shows texel `(s, t)` of point `p`'s measured
/// surface, on the square slid onto the observation's keypoint.
fn pixel_of_surface_texel(
    recon: &SfmrReconstruction,
    p: u32,
    i: usize,
    s: f64,
    t: f64,
) -> [f64; 2] {
    let value = edited(recon.clone());
    let view = value.point(p).unwrap();
    let k = view
        .observations()
        .iter()
        .position(|o| o.image_index as usize == i)
        .unwrap();
    let xy = view.keypoint_xy(k).unwrap();
    let image = &recon.image_set.images[i];
    let pose = RigidTransform::new(
        RotQuaternion::from_nalgebra(image.quaternion_wxyz),
        image.translation_xyz,
    );
    let patch = view.patch_frame().unwrap();
    let square = patch.seen_at_keypoint(
        &recon.image_set.cameras[0],
        &pose,
        Some([f64::from(xy[0]), f64::from(xy[1])]),
    );
    let heights = crate::reconstruction::PatchSurfaceHeights::from_codes(&ramp(), SR).unwrap();
    let (h, _) = heights.height_at(s, t).unwrap();
    project(recon, i, square.surface_point(s, t, h).unwrap().coords, 1.0)
}

/// A pixel on a measured point resolves to the place where its ray meets the
/// surface: its texel and height are the surface's there, its position is
/// `X_p + s·u + t·v + h·e·n` on the point's own patch, and the flat square
/// would have put it elsewhere.
#[test]
fn a_pixel_on_a_measured_point_resolves_onto_its_surface() {
    let recon = scene(&[pt(0.1, -0.2, 0.0, 0.5)]);
    let measured = with_surface(recon.clone(), &[Some(ramp())], &[]);
    let heights = crate::reconstruction::PatchSurfaceHeights::from_codes(&ramp(), SR).unwrap();
    for (s, t) in [(0.15, -0.1), (0.55, -0.4), (-0.3, 0.7), (0.9, 0.9)] {
        let pixel = pixel_of_surface_texel(&measured, 0, 0, s, t);
        let on = resolve(&edited(measured.clone()), 0, pixel).expect("the surface shows it");
        let chosen = on.chosen();
        assert_eq!(chosen.standing, CandidateStanding::Alone);
        let [ms, mt] = chosen.patch_coords;
        assert_close(ms, s, 1e-5, "s");
        assert_close(mt, t, 1e-5, "t");
        let (h, _) = heights.height_at(s, t).unwrap();
        let expected = surface_place(&measured, 0, s, t, h);
        let at = Vector3::from(chosen.position.finite().unwrap());
        assert!(
            (at - expected.coords).norm() < 1e-5,
            "{s},{t}: {at:?} against {expected:?}"
        );

        let flat = resolve(&edited(recon.clone()), 0, pixel).expect("the flat square holds it");
        let flat_at = Vector3::from(flat.chosen().position.finite().unwrap());
        assert!(
            (flat_at - at).norm() > 0.01,
            "{s},{t}: the flat square gives the same place"
        );
    }
}

/// A ray through an excluded texel, or through a texel its observation does
/// not see, meets no part of the patch there: the endpoint is refused as one
/// no square holds, where the flat square holds it.
#[test]
fn a_ray_through_a_hole_or_an_unseen_texel_misses() {
    let recon = scene(&[pt(0.1, -0.2, 0.0, 0.5)]);
    let measured = with_surface(recon.clone(), &[Some(ramp())], &[]);
    // Inside the corner texel's square, s and t near -1 and 1.
    let corner = pixel_of_texel(&recon, 0, 0, -0.93, 0.93);
    assert!(resolve(&edited(recon.clone()), 0, corner).is_ok());
    assert_eq!(
        resolve(&edited(measured), 0, corner),
        Err(EndpointRefusal::NoCoveringSquare {
            image: 0,
            pixel: corner
        })
    );

    // Texel (row 1, column 4) is not seen by observation 0 (image 0).
    let (s, t) = (0.5, 0.5);
    let texel = SR + 4;
    let hidden = with_surface(recon.clone(), &[Some(ramp())], &[(0, texel)]);
    let pixel = pixel_of_surface_texel(&hidden, 0, 0, s, t);
    assert!(matches!(
        resolve(&edited(hidden.clone()), 0, pixel),
        Err(EndpointRefusal::NoCoveringSquare { .. })
    ));
    let seen = with_surface(recon, &[Some(ramp())], &[]);
    assert!(resolve(&edited(seen), 0, pixel).is_ok());
}

/// The views of an endpoint on a measured point land where the other
/// observations show the same place on the surface, and the resolver there
/// finds the same texel; a view that does not see the texel is not offered,
/// and `texel_pixel` answers `None` for it.
#[test]
fn views_of_a_surface_endpoint_land_on_the_surface_point() {
    let mut p = pt(0.1, -0.2, 0.0, 0.5);
    p.images = vec![0, 1, 2];
    let mut recon = scene(&[p]);
    // Image 1's keypoint off the projection, so its square slides.
    let keypoints_xy = recon.point_set.keypoints_xy.as_mut().unwrap();
    keypoints_xy[[1, 0]] += 3.0;
    keypoints_xy[[1, 1]] -= 2.0;
    let (s, t) = (0.55, -0.4);
    let measured = with_surface(recon.clone(), &[Some(ramp())], &[]);
    let value = edited(measured.clone());
    let pixel = pixel_of_surface_texel(&measured, 0, 0, s, t);
    let offered = views(&value, 0, pixel).unwrap();
    assert_eq!(offered.iter().map(|v| v.image).collect::<Vec<_>>(), [1, 2]);
    for view in &offered {
        let expected = pixel_of_surface_texel(&measured, 0, view.image as usize, s, t);
        assert_close(view.pixel[0], expected[0], 1e-3, "x");
        assert_close(view.pixel[1], expected[1], 1e-3, "y");
        let flat = pixel_of_texel(&measured, 0, view.image as usize, s, t);
        assert!((flat[0] - expected[0]).hypot(flat[1] - expected[1]) > 0.5);
        assert_eq!(view.resolves_to, Some(0));
        let moved = resolve(&value, view.image, view.pixel).unwrap();
        let [ms, mt] = moved.chosen().patch_coords;
        assert_close(ms, s, 1e-4, "s after the switch");
        assert_close(mt, t, 1e-4, "t after the switch");
        let texel = texel_pixel(&value, 0, view.observation, view.patch_coords).unwrap();
        assert_eq!(texel, view.pixel);
    }

    // Observation 1 (track row 1) does not see the texel: it is not offered.
    let texel = 4 * SR + 4;
    let hidden = with_surface(recon, &[Some(ramp())], &[(1, texel)]);
    let value = edited(hidden);
    let offered = views(&value, 0, pixel).unwrap();
    assert_eq!(offered.iter().map(|v| v.image).collect::<Vec<_>>(), [2]);
    assert_eq!(texel_pixel(&value, 0, 1, [s, t]), None);
    // An excluded texel is on no observation's surface.
    assert_eq!(texel_pixel(&value, 0, 2, [-0.93, 0.93]), None);
}

/// A reconstruction whose points are all unmeasured resolves every pixel, and
/// offers every view, exactly as the same reconstruction without a surface.
#[test]
fn unmeasured_points_resolve_as_without_a_surface() {
    let mut far = pt(0.0, 0.4, -1.0, 0.6);
    far.images = vec![0, 1, 2];
    let recon = scene(&[pt(0.1, -0.2, 0.0, 0.3), pt(0.3, 0.1, 0.2, 0.25), far]);
    let unmeasured = recon.to_patch_surfaces(&Progress::none()).unwrap();
    assert!(unmeasured.point_set.patch_surface().is_some());
    let plain = edited(recon);
    let converted = edited(unmeasured);
    let mut resolved = 0;
    for image in 0..3u32 {
        for y in (150..330).step_by(9) {
            for x in (220..420).step_by(9) {
                let pixel = [f64::from(x) + 0.25, f64::from(y) + 0.5];
                let a = resolve(&plain, image, pixel);
                assert_eq!(a, resolve(&converted, image, pixel), "{image} {pixel:?}");
                assert_eq!(views(&plain, image, pixel), views(&converted, image, pixel));
                resolved += usize::from(a.is_ok());
            }
        }
    }
    assert!(resolved > 100, "{resolved}");
}
