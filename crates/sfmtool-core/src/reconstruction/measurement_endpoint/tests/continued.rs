// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Endpoints at pixels whose ray does not meet a measured surface: the
//! surface continued past its included texels, outside the square and over
//! its holes.

use super::surface::{pixel_on_field, ramp, surface_place, with_surface, SR};
use super::*;
use crate::reconstruction::PatchSurfaceHeights;
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

/// The pixel of image `i` that shows the place `(s, t)` at height `h` over
/// point `p`'s patch, on the square slid onto the observation's keypoint.
fn pixel_at_height(
    recon: &SfmrReconstruction,
    p: u32,
    i: usize,
    [s, t]: [f64; 2],
    h: f64,
) -> [f64; 2] {
    let value = edited(recon.clone());
    let view = value.point(p).unwrap();
    let at = |o: &TrackObservation| o.image_index as usize == i;
    let k = view.observations().iter().position(at).unwrap();
    let xy = view.keypoint_xy(k).unwrap();
    let image = &recon.image_set.images[i];
    let pose = RigidTransform::new(
        RotQuaternion::from_nalgebra(image.quaternion_wxyz),
        image.translation_xyz,
    );
    let square = view.patch_frame().unwrap().seen_at_keypoint(
        &recon.image_set.cameras[0],
        &pose,
        Some([f64::from(xy[0]), f64::from(xy[1])]),
    );
    project(recon, i, square.surface_point(s, t, h).unwrap().coords, 1.0)
}

fn texel_height(codes: &[i8], texel: usize) -> f64 {
    let heights = PatchSurfaceHeights::from_codes(codes, SR).unwrap();
    heights.texel_height(texel).unwrap()
}

fn from_texel(texel: usize) -> Option<ExtrapolatedFrom> {
    Some(ExtrapolatedFrom::MeasuredSurface { texel })
}

/// `p` with a patch of half sides `sides`, tilted about `y` by `tilt` degrees
/// and turned in its own plane by `turn` degrees, so that its axes are
/// foreshortened and, turned, not at a right angle in the photograph.
fn oblique(mut p: Pt, sides: [f64; 2], tilt: f64, turn: f64) -> Pt {
    let (tilt, turn) = (tilt.to_radians(), turn.to_radians());
    let along = Vector3::new(tilt.cos(), 0.0, -tilt.sin());
    let up = Vector3::y();
    p.u = ((along * turn.cos() + up * turn.sin()) * sides[0]).into();
    p.v = ((up * turn.cos() - along * turn.sin()) * sides[1]).into();
    p
}

/// A flat field with every texel included gives the flat square's place, depth
/// and distance past every side and corner, and the same nearest distance where
/// it is refused, whatever the patch's tilt, turn and sides. On most of the
/// oblique ones the texel nearest in the photograph is often not the one nearest
/// on the patch.
#[test]
fn a_flat_surface_continues_as_the_flat_square_extends() {
    // Rounding alone separates the two; the distances tested are over 1e-3 from
    // the limit, so it decides no answer.
    const TOL: f64 = 1e-9;
    let mut beside = 0;
    for (sides, tilt, turn) in [
        ([0.3, 0.3], 0.0, 0.0),
        ([0.3, 0.3], 65.0, 45.0),
        ([0.3, 0.3], 65.0, 25.0),
        ([0.3, 0.3], 75.0, 30.0),
        ([0.3, 0.12], 65.0, 45.0),
        ([0.12, 0.3], -50.0, 60.0),
    ] {
        let what = format!("{sides:?} tilted {tilt} turned {turn}");
        let flat = scene(&[oblique(pt(0.1, -0.2, 0.0, 0.3), sides, tilt, turn)]);
        let measured = with_surface(flat.clone(), &[Some(vec![0; SR * SR])], &[]);
        let (plain, surface) = (edited(flat.clone()), edited(measured));
        let (mut answered, mut refused) = (0, 0);
        for i in 0..29 {
            for j in 0..29 {
                let (s, t) = (
                    -1.4 + 0.1 * f64::from(i) + 0.003,
                    -1.4 + 0.1 * f64::from(j) - 0.004,
                );
                let past = (s.abs().max(t.abs()) - 1.0) / 2.0;
                if past < 0.02 {
                    continue;
                }
                assert!((past - 0.125).abs() > 1e-3);
                let what = format!("{what}: {s}, {t}");
                let pixel = pixel_of_texel(&flat, 0, 0, s, t);
                match (resolve(&plain, 0, pixel), resolve(&surface, 0, pixel)) {
                    (Ok(a), Ok(b)) => {
                        answered += 1;
                        let (a, b) = (a.chosen(), b.chosen());
                        assert_eq!(a.extrapolated_from, Some(ExtrapolatedFrom::PatchPlane));
                        let texel = b.extrapolated_from.unwrap().texel().unwrap();
                        assert_eq!(b.standing, CandidateStanding::Nearest);
                        for k in 0..2 {
                            assert_close(a.patch_coords[k], b.patch_coords[k], TOL, &what);
                        }
                        let (at, bt) = (a.position.finite(), b.position.finite());
                        for k in 0..3 {
                            assert_close(at.unwrap()[k], bt.unwrap()[k], TOL, &what);
                        }
                        assert_close(a.depth, b.depth, TOL, &what);
                        assert_close(
                            a.past_border_patch_widths,
                            b.past_border_patch_widths,
                            TOL,
                            &what,
                        );
                        // Whether the place is further from the height's texel
                        // than from the surface.
                        let centre = |k: usize| (2 * k + 1) as f64 / SR as f64 - 1.0;
                        let off = (s - centre(texel % SR))
                            .abs()
                            .max((t + centre(texel / SR)).abs());
                        beside += usize::from((off - 1.0 / SR as f64) / 2.0 > past + 1e-3);
                    }
                    (Err(a), Err(b)) => {
                        refused += 1;
                        let nearest = |e| match e {
                            EndpointRefusal::NoSquareInReach { nearest, .. } => nearest.unwrap(),
                            other => panic!("{what}: {other:?}"),
                        };
                        assert_close(
                            nearest(a).past_border_patch_widths,
                            nearest(b).past_border_patch_widths,
                            TOL,
                            &what,
                        );
                    }
                    other => panic!("{what}: {other:?}"),
                }
            }
        }
        assert!(
            answered > 150 && refused > 100,
            "{what}: {answered} answered, {refused} refused"
        );
    }
    assert!(beside > 20, "{beside}");
}

/// Outside the square and over a hole inside it alike, the place is on the
/// plane at the nearest texel's height, on the point's own patch, and its
/// distance is from the edge of the nearest texel on the patch, here the same
/// one.
#[test]
fn a_surface_is_continued_at_the_nearest_texels_height() {
    let codes = ramp();
    let recon = with_surface(
        scene(&[pt(0.1, -0.2, 0.0, 0.5)]),
        &[Some(codes.clone())],
        &[],
    );
    let value = edited(recon.clone());
    // Texel 11 (row 1, column 5) ends at s = 1; the hole at texel 0 ends at
    // s = -2/3, where texel 1 begins.
    for (texel, place, past) in [
        (11, [1.1, 0.5], 0.05),
        (1, [-0.7, 0.9], (0.7 - 2.0 / 3.0) / 2.0),
    ] {
        let h = texel_height(&codes, texel);
        assert!(h.abs() > 0.05, "the height tells the planes apart: {h}");
        let pixel = pixel_at_height(&recon, 0, 0, place, h);
        let found = resolve(&value, 0, pixel).unwrap();
        assert_eq!(found.candidates.len(), 1);
        let c = found.chosen();
        assert_eq!(c.standing, CandidateStanding::Nearest);
        assert_eq!(c.extrapolated_from, from_texel(texel));
        assert!(c.is_extrapolated());
        assert_close(c.patch_coords[0], place[0], 1e-6, "s");
        assert_close(c.patch_coords[1], place[1], 1e-6, "t");
        assert_close(c.past_border_patch_widths, past, 1e-6, "past the texel");
        let expected = surface_place(&recon, 0, place[0], place[1], h);
        let at = Vector3::from(c.position.finite().unwrap());
        assert!((at - expected.coords).norm() < 1e-6, "{at:?} {expected:?}");

        // The limit itself is in reach, the next smaller number is not, and 0
        // is the rule without any extension.
        let exact = c.past_border_patch_widths;
        assert_eq!(resolve_within(&value, 0, pixel, exact), Ok(found));
        for limit in [exact.next_down(), 0.0] {
            assert_eq!(
                resolve_within(&value, 0, pixel, limit),
                Err(EndpointRefusal::NoSquareInReach {
                    image: 0,
                    pixel,
                    nearest: Some(NearestSquare {
                        point: 0,
                        observation: 0,
                        past_border_patch_widths: exact,
                    }),
                })
            );
        }
    }
}

/// The texel continued from is one the observation sees: with the nearest one
/// unseen the next answers, further off, in that image alone.
#[test]
fn an_unseen_texel_is_not_continued_from() {
    let codes = ramp();
    let seen = scene(&[pt(0.1, -0.2, 0.0, 0.5)]);
    let hidden = with_surface(seen.clone(), &[Some(codes.clone())], &[(0, 1)]);
    let place = [-0.7, 0.9];
    let pixel = |i| pixel_at_height(&hidden, 0, i, place, texel_height(&codes, 1));
    let value = edited(hidden.clone());
    let found = resolve_within(&value, 0, pixel(0), 0.2).unwrap();
    assert_eq!(found.chosen().extrapolated_from, from_texel(6));
    assert!(found.chosen().past_border_patch_widths > 0.1);
    let found = resolve_within(&value, 1, pixel(1), 0.2).unwrap();
    assert_eq!(found.chosen().extrapolated_from, from_texel(1));
}

/// A ray that meets the surface at a texel the observation does not see is a
/// miss whatever the limit, and names no nearest patch.
#[test]
fn a_ray_that_meets_an_unseen_texel_is_not_continued() {
    let codes = ramp();
    let recon = scene(&[pt(0.1, -0.2, 0.0, 0.5)]);
    let hidden = with_surface(recon, &[Some(codes.clone())], &[(0, SR + 4)]);
    let pixel = pixel_on_field(&hidden, 0, 0, 0.5, 0.5, &codes);
    assert!(matches!(
        resolve_within(&edited(hidden), 0, pixel, 10.0),
        Err(EndpointRefusal::NoSquareInReach { nearest: None, .. })
    ));
}

/// A flat square and a measured surface compete by one distance: whichever
/// ends nearer in its own widths answers, and the other is reported.
#[test]
fn a_flat_square_and_a_surface_compete_by_one_distance() {
    // The flat one's border is 0.03 left of the measured one's.
    let recon = scene(&[pt(0.0, 0.0, 0.0, 0.2), pt(-0.43, 0.1, 0.0, 0.2)]);
    let value = edited(with_surface(
        recon.clone(),
        &[Some(vec![0; SR * SR]), None],
        &[],
    ));
    for (x, nearest) in [(-0.213, 0), (-0.217, 1)] {
        let pixel = project(&recon, 0, Vector3::new(x, 0.0, 0.0), 1.0);
        let found = resolve(&value, 0, pixel).unwrap();
        let standings: Vec<_> = found.candidates.iter().map(|c| c.standing).collect();
        let mut expected = [CandidateStanding::Excluded(EndpointExclusion::NotNearest); 2];
        expected[nearest] = CandidateStanding::Nearest;
        assert_eq!(standings, expected, "{x}");
        assert_eq!(found.chosen, nearest);
        assert_eq!(
            found.candidates[0].extrapolated_from.unwrap().name(),
            "measured_surface"
        );
        assert_eq!(
            found.candidates[1].extrapolated_from.unwrap().name(),
            "patch_plane"
        );
    }
}

/// A place a surface is continued to has a view in another image where that
/// observation's surface continues to the same place, and none where it does
/// not see the texel the place was continued from.
#[test]
fn the_views_of_a_continued_place_hold_the_same_place() {
    let codes = ramp();
    let mut p = pt(0.1, -0.2, 0.0, 0.5);
    p.images = vec![0, 1, 2];
    let mut recon = scene(&[p]);
    // Image 1's keypoint off the projection, so its square slides.
    recon.point_set.keypoints_xy.as_mut().unwrap()[[1, 0]] += 3.0;
    for (texel, place) in [(11, [1.1, 0.5]), (1, [-0.7, 0.9])] {
        let measured = with_surface(recon.clone(), &[Some(codes.clone())], &[]);
        let h = texel_height(&codes, texel);
        let pixel = pixel_at_height(&measured, 0, 0, place, h);
        let value = edited(measured.clone());
        let offered = views(&value, 0, pixel).unwrap();
        assert_eq!(offered.iter().map(|v| v.image).collect::<Vec<_>>(), [1, 2]);
        for view in &offered {
            let expected = pixel_at_height(&measured, 0, view.image as usize, place, h);
            assert_close(view.pixel[0], expected[0], 1e-3, "x");
            assert_close(view.pixel[1], expected[1], 1e-3, "y");
            assert_eq!(view.resolves_to, Some(0));
            let moved = resolve(&value, view.image, view.pixel).unwrap();
            assert_eq!(moved.chosen().extrapolated_from, from_texel(texel));
            assert_close(moved.chosen().patch_coords[0], place[0], 1e-4, "s");
            assert_close(moved.chosen().patch_coords[1], place[1], 1e-4, "t");
        }
        let hidden = with_surface(recon.clone(), &[Some(codes.clone())], &[(1, texel)]);
        let offered = views(&edited(hidden), 0, pixel).unwrap();
        assert_eq!(offered.iter().map(|v| v.image).collect::<Vec<_>>(), [2]);
        // `texel_pixel` still answers only for texels of the surface.
        assert_eq!(texel_pixel(&value, 0, 1, place), None);
    }
}

/// A surface continued while seen from behind is excluded, as a flat square
/// extended there is.
#[test]
fn a_continued_surface_seen_from_behind_is_excluded() {
    let mut p = pt(0.1, -0.2, 0.0, 0.5);
    p.v = [0.0, -0.5, 0.0];
    let codes = vec![0; SR * SR];
    let recon = with_surface(scene(&[p]), &[Some(codes)], &[]);
    let pixel = pixel_of_texel(&recon, 0, 0, 1.1, 0.5);
    match resolve(&edited(recon), 0, pixel).unwrap_err() {
        EndpointRefusal::AllExcluded { candidates } => {
            assert_eq!(candidates.len(), 1);
            assert_eq!(
                candidates[0].standing,
                CandidateStanding::Excluded(EndpointExclusion::BackFacing)
            );
            assert!(candidates[0].is_extrapolated());
        }
        other => panic!("{other:?}"),
    }
}

/// Over a grid of pixels on patches with relief, holes and unseen texels, some
/// flat, facing the cameras and oblique: a pixel something holds resolves as
/// with a limit of 0; the answer is the nearest place any limit finds, so
/// leaving out observations by their least distance leaves out none that
/// counts; and a place at no distance, over a texel, is still said to be
/// extrapolated, and is refused at 0.
#[test]
fn leaving_out_far_observations_changes_no_answer() {
    let rough: Vec<i8> = (0..SR * SR)
        .map(|i| match i {
            0 | 14 | 15 | 21 => PATCH_HEIGHT_EXCLUDED,
            _ => encode_patch_height(0.35 * f64::from((i * 7 % 11) as u8) / 5.0 - 0.35).unwrap(),
        })
        .collect();
    let recon = scene(&[
        pt(-0.5, 0.0, 0.0, 0.25),
        oblique(pt(0.1, 0.1, 0.0, 0.25), [0.25; 2], 60.0, 45.0),
        pt(0.65, -0.1, 0.0, 0.2),
        oblique(pt(0.3, -0.7, 0.1, 0.2), [0.2; 2], -50.0, 45.0),
    ]);
    let rows = [Some(rough.clone()), Some(rough), None, Some(ramp())];
    let value = edited(with_surface(recon, &rows, &[(0, 7), (2, 20), (2, 26)]));
    let (mut held, mut continued, mut refused, mut over_a_texel) = (0, 0, 0, 0);
    for x in (250..=390).step_by(2) {
        for y in (190..=310).step_by(2) {
            let pixel = [f64::from(x) + 0.3, f64::from(y) + 0.1];
            let found = resolve(&value, 0, pixel);
            let any = resolve_within(&value, 0, pixel, 1000.0);
            match resolve_within(&value, 0, pixel, 0.0) {
                Ok(without) => {
                    held += 1;
                    assert!(without.candidates.iter().all(|c| !c.is_extrapolated()));
                    assert_eq!(found, Ok(without));
                    continue;
                }
                Err(EndpointRefusal::NoSquareInReach { .. }) => {}
                Err(other) => panic!("{other:?}"),
            }
            let any = any.unwrap();
            let any = any.chosen();
            match found {
                Ok(found) => {
                    let c = found.chosen();
                    assert!(c.is_extrapolated() && c.past_border_patch_widths <= 0.125);
                    assert_eq!((c.point, c.position), (any.point, any.position));
                    if c.extrapolated_from.unwrap().texel().is_some() {
                        continued += 1;
                        over_a_texel += usize::from(c.past_border_patch_widths == 0.0);
                    }
                }
                Err(EndpointRefusal::NoSquareInReach { nearest, .. }) => {
                    refused += 1;
                    let nearest = nearest.unwrap();
                    assert_eq!(
                        (nearest.point, nearest.past_border_patch_widths),
                        (any.point, any.past_border_patch_widths)
                    );
                }
                Err(other) => panic!("{other:?}"),
            }
        }
    }
    assert!(
        held > 500 && continued > 200 && refused > 500 && over_a_texel > 0,
        "{held} held, {continued} continued, {refused} refused, {over_a_texel} over a texel"
    );
}
