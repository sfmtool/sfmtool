// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Endpoints at pixels no square holds: the fixture of the parent module,
//! read a little past the borders of its patches.

use super::*;
use crate::progress::Progress;

/// The patch-width distance the resolver reads at `pixel`, whatever the limit.
fn past(value: &EditedReconstruction, image: u32, pixel: [f64; 2]) -> f64 {
    let found = resolve_within(value, image, pixel, 100.0).expect("a flat patch is in the image");
    found.chosen().past_border_patch_widths
}

fn standings(resolution: &EndpointResolution) -> Vec<(u32, CandidateStanding)> {
    resolution
        .candidates
        .iter()
        .map(|c| (c.point, c.standing))
        .collect()
}

/// `spec` seen from behind: its half-vectors exchanged, so the normal turns.
fn turned(mut spec: Pt) -> Pt {
    std::mem::swap(&mut spec.u, &mut spec.v);
    spec
}

/// A pixel past the border resolves on the patch's plane up to `1/8` of the
/// whole square's width, `0.25` in `(s, t)`, whatever the patch's size, and
/// past that is refused with the nearest observation and its distance.
#[test]
fn the_default_limit_is_an_eighth_of_the_whole_width() {
    for h in [0.05, 0.4] {
        let recon = scene(&[pt(0.1, -0.2, 0.0, h)]);
        let value = edited(recon.clone());
        for (s, t) in [(1.249, 0.3), (-0.2, 1.249), (-1.249, -1.1)] {
            let found = resolve(&value, 0, pixel_of_texel(&recon, 0, 0, s, t)).unwrap();
            assert_eq!(standings(&found), [(0, CandidateStanding::Nearest)]);
            let c = found.chosen();
            assert!(c.is_extrapolated());
            assert_close(c.past_border_patch_widths, 0.1245, 1e-6, "past the border");
            assert_close(c.patch_coords[0], s, 1e-6, "s");
            assert_close(c.patch_coords[1], t, 1e-6, "t");
            let on_plane = [0.1 + s * h, -0.2 + t * h, 0.0];
            let position = found.position().finite().unwrap();
            for axis in 0..3 {
                assert_close(position[axis], on_plane[axis], 1e-6, "the plane's place");
            }
        }
        let pixel = pixel_of_texel(&recon, 0, 0, 0.3, -1.251);
        match resolve(&value, 0, pixel).unwrap_err() {
            EndpointRefusal::NoSquareInReach {
                image: 0,
                pixel: at,
                nearest: Some(nearest),
            } => {
                assert_eq!(at, pixel);
                assert_eq!((nearest.point, nearest.observation), (0, 0));
                assert_close(nearest.past_border_patch_widths, 0.1255, 1e-6, "nearest");
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The limit itself is in reach and the next smaller number is not; `0`
/// refuses every pixel no square holds, and answers one a square holds.
#[test]
fn the_limit_is_in_reach_and_zero_extends_nothing() {
    let recon = scene(&[pt(0.1, -0.2, 0.0, 0.2)]);
    let value = edited(recon.clone());
    let pixel = pixel_of_texel(&recon, 0, 0, 1.1, 0.4);
    let at = past(&value, 0, pixel);
    assert_close(at, 0.05, 1e-6, "past the border");
    assert_eq!(
        resolve_within(&value, 0, pixel, at),
        resolve(&value, 0, pixel)
    );
    assert!(resolve_within(&value, 0, pixel, at.next_up()).is_ok());
    for limit in [at.next_down(), 0.0] {
        let refused = resolve_within(&value, 0, pixel, limit).unwrap_err();
        assert_eq!(
            refused,
            EndpointRefusal::NoSquareInReach {
                image: 0,
                pixel,
                nearest: Some(NearestSquare {
                    point: 0,
                    observation: 0,
                    past_border_patch_widths: at,
                }),
            }
        );
        let said = refused.to_string();
        assert_eq!(
            said,
            "no patch reaches the pixel (the nearest ends 0.050 patch widths from it); use \
             Create Track Here at the pixel to build a track observed there"
        );
    }
    let inside = pixel_of_texel(&recon, 0, 0, 0.99, 0.4);
    let found = resolve_within(&value, 0, inside, 0.0).unwrap();
    assert_eq!(found.chosen().standing, CandidateStanding::Alone);
    assert_eq!(found.chosen().past_border_patch_widths, 0.0);
}

/// A limit that is no limit is refused by every entry point, before anything
/// about the endpoint is.
#[test]
fn a_negative_or_unbounded_limit_is_refused() {
    let recon = scene(&[pt(0.0, 0.0, 0.0, 0.2)]);
    let centre = project(&recon, 0, Vector3::zeros(), 1.0);
    let value = edited(recon);
    for limit in [-0.01, f64::INFINITY, f64::NAN] {
        let options = MeasurementEndpointOptions {
            max_past_border_patch_widths: limit,
            ..Default::default()
        };
        let refused = [
            resolve_measurement_endpoint(&value, 0, centre, &options).unwrap_err(),
            resolve_measurement_endpoint(&value, 9, centre, &options).unwrap_err(),
            endpoint_views(&value, 0, centre, &options).unwrap_err(),
        ];
        for e in refused {
            assert!(
                matches!(e, EndpointRefusal::InvalidPastBorderLimit { .. }),
                "{limit}: {e:?}"
            );
            assert!(e
                .to_string()
                .contains("give a finite number that is not negative"));
        }
    }
}

/// Of two squares in reach the one that ends nearer in its own widths answers,
/// though the other ends nearer in the image and in space.
#[test]
fn the_nearest_is_the_one_nearest_in_its_own_widths() {
    // The pixel shows (0.24, 0, 0): 0.04 past the small patch, a tenth of its
    // width of 0.4, and 0.06 short of the large one, a twentieth of its 1.2.
    let small = pt(0.0, 0.0, 0.0, 0.2);
    let large = pt(0.9, 0.0, 0.0, 0.6);
    let recon = scene(&[small, large]);
    let value = edited(recon.clone());
    let pixel = project(&recon, 0, Vector3::new(0.24, 0.0, 0.0), 1.0);
    let found = resolve(&value, 0, pixel).unwrap();
    assert_eq!(
        standings(&found),
        [
            (
                0,
                CandidateStanding::Excluded(EndpointExclusion::NotNearest)
            ),
            (1, CandidateStanding::Nearest),
        ]
    );
    assert_close(
        found.candidates[0].past_border_patch_widths,
        0.1,
        1e-6,
        "small",
    );
    assert_close(
        found.candidates[1].past_border_patch_widths,
        0.05,
        1e-6,
        "large",
    );
    // A pixel the small one does hold is not offered to the large one.
    let held = project(&recon, 0, Vector3::new(0.19, 0.0, 0.0), 1.0);
    let found = resolve(&value, 0, held).unwrap();
    assert_eq!(standings(&found), [(0, CandidateStanding::Alone)]);
}

/// Squares equally near are picked among by the cost, and with equal costs by
/// the lower point.
#[test]
fn a_tie_goes_to_the_lower_cost_and_then_the_lower_point() {
    let same = || pt(0.1, 0.0, 0.0, 0.2);
    let recon = scene(&[same(), same(), pt(0.83, 0.0, 0.0, 0.4)]);
    let pixel = pixel_of_texel(&recon, 0, 0, 1.2, 0.1);
    let farther = CandidateStanding::Excluded(EndpointExclusion::NotNearest);

    let found = resolve(&edited(recon.clone()), 0, pixel).unwrap();
    assert_eq!(found.chosen().point, 0);
    let costs: Vec<f64> = found.candidates[..2]
        .iter()
        .map(|c| ranked(c).cost)
        .collect();
    assert_eq!(costs[0], costs[1]);
    assert_eq!(found.candidates[2].standing, farther);

    // The second point's observation in image 0 has the sharper reading.
    let mut rows = vec![reading(1.2, 0.9); 6];
    rows[2] = reading(0.5, 0.9);
    let found = resolve(&edited(with_readings(recon, rows)), 0, pixel).unwrap();
    assert_eq!(found.chosen().point, 1);
    assert!(ranked(&found.candidates[1]).cost < ranked(&found.candidates[0]).cost);
}

/// A square seen from behind is extended to no pixel: alone it is refused as
/// one that holds the pixel is, and beside a farther front one it loses.
#[test]
fn an_extended_square_seen_from_behind_is_excluded() {
    let behind = scene(&[turned(pt(0.0, 0.0, 0.0, 0.2))]);
    let pixel = project(&behind, 0, Vector3::new(0.21, 0.0, 0.0), 1.0);
    let excluded = CandidateStanding::Excluded(EndpointExclusion::BackFacing);
    let refused = resolve(&edited(behind.clone()), 0, pixel).unwrap_err();
    match &refused {
        EndpointRefusal::AllExcluded { candidates } => {
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].standing, excluded);
            assert!(candidates[0].is_extrapolated());
        }
        other => panic!("{other:?}"),
    }
    assert!(refused
        .to_string()
        .contains("every patch that reaches the pixel is seen from behind"));
    // Past the limit it is not named as the nearest either.
    assert!(matches!(
        resolve_within(&edited(behind), 0, pixel, 0.0),
        Err(EndpointRefusal::NoSquareInReach { nearest: None, .. })
    ));

    let both = scene(&[turned(pt(0.0, 0.0, 0.0, 0.2)), pt(0.45, 0.0, 0.0, 0.2)]);
    let found = resolve(&edited(both), 0, pixel).unwrap();
    assert_eq!(
        standings(&found),
        [(0, excluded), (1, CandidateStanding::Nearest)]
    );
}

/// On a patch seen nearly edge-on one pixel past the border is many patch
/// widths along the plane, so it is refused; what is answered lies within
/// `1.25·(|u| + |v|)` of the centre; and past the plane's horizon the ray meets
/// it only behind the camera, so there is no nearest square to report.
#[test]
fn a_grazing_plane_is_not_followed_into_the_distance() {
    // Image 0 sees the origin along `view`. The patch's `u` is 1 degree off it.
    let view = Vector3::new(f64::sin(0.1), 0.0, -f64::cos(0.1));
    let side = Vector3::new(f64::cos(0.1), 0.0, f64::sin(0.1));
    let tilt = 1.0_f64.to_radians();
    let u = (view * tilt.cos() + side * tilt.sin()) * 0.2;
    let grazing = Pt {
        pos: [0.0; 3],
        w: 1.0,
        u: [u.x, u.y, u.z],
        v: [0.0, 0.2, 0.0],
        images: vec![0],
    };
    let recon = scene(&[grazing]);
    let value = edited(recon.clone());
    assert!(
        value
            .point(0)
            .unwrap()
            .patch_frame()
            .unwrap()
            .normal()
            .dot(&view)
            < 0.0,
        "the patch faces the camera"
    );
    let centre = project(&recon, 0, Vector3::zeros(), 1.0);
    let edge = pixel_of_texel(&recon, 0, 0, 1.0, 0.0);
    let step = (edge[0] - centre[0]).signum();
    assert!((edge[0] - centre[0]).abs() < 0.25, "{edge:?} {centre:?}");

    // One pixel past the border, where a patch facing the camera answers.
    let near = [edge[0] + step, edge[1]];
    match resolve(&value, 0, near).unwrap_err() {
        EndpointRefusal::NoSquareInReach {
            nearest: Some(nearest),
            ..
        } => assert!(nearest.past_border_patch_widths > 1.0, "{nearest:?}"),
        other => panic!("{other:?}"),
    }
    let facing = scene(&[pt(0.0, 0.0, 0.0, 0.2)]);
    let edge_facing = pixel_of_texel(&facing, 0, 0, 1.0, 0.0);
    assert!(resolve(&edited(facing), 0, [edge_facing[0] + 1.0, edge_facing[1]]).is_ok());

    let mut answered = 0;
    for i in 0..400 {
        let pixel = [centre[0] + step * f64::from(i) * 0.001, centre[1]];
        if let Ok(found) = resolve(&value, 0, pixel) {
            if found.chosen().is_extrapolated() {
                answered += 1;
                let position = Vector3::from(found.position().finite().unwrap());
                assert!(position.norm() <= 1.25 * 0.4);
                assert!((found.chosen().depth - 8.0).abs() <= 1.25 * 0.4);
            }
        }
    }
    assert!(answered > 5, "{answered}");

    // The plane's horizon is 1 degree from the centre, 8.7 px.
    let beyond = [centre[0] + step * 12.0, centre[1]];
    assert!(matches!(
        resolve_within(&value, 0, beyond, 100.0),
        Err(EndpointRefusal::NoSquareInReach { nearest: None, .. })
    ));
}

/// A square at infinity is extended across its directions and stays one.
#[test]
fn a_square_at_infinity_extends_to_a_direction() {
    let sky = Pt {
        pos: [0.0, 0.0, -1.0],
        w: 0.0,
        u: [0.02, 0.0, 0.0],
        v: [0.0, -0.02, 0.0],
        images: vec![0, 1],
    };
    let recon = scene(&[sky]);
    let value = edited(recon.clone());
    let pixel = pixel_of_texel(&recon, 0, 0, 1.2, -0.3);
    let found = resolve(&value, 0, pixel).unwrap();
    let c = found.chosen();
    assert_eq!(c.standing, CandidateStanding::Nearest);
    assert_close(c.past_border_patch_widths, 0.1, 1e-6, "past the border");
    assert_eq!(c.depth, f64::INFINITY);
    let EndpointPosition::AtInfinity { direction } = found.position() else {
        panic!("{:?}", found.position());
    };
    let expected = Vector3::new(1.2 * 0.02, 0.3 * 0.02, -1.0).normalize();
    assert!((Vector3::from(direction) - expected).norm() < 1e-6);
    let beyond = pixel_of_texel(&recon, 0, 0, 1.3, 0.0);
    assert!(matches!(
        resolve(&value, 0, beyond),
        Err(EndpointRefusal::NoSquareInReach {
            nearest: Some(_),
            ..
        })
    ));
}

/// An extrapolated endpoint has a view in each other image of the point, at
/// the same place past the border, where the resolver finds the same texel;
/// and one where another square holds the pixel is marked with that one.
#[test]
fn the_views_of_an_extrapolated_endpoint_hold_the_same_place() {
    let mut own = pt(0.0, 0.0, 0.0, 0.2);
    own.images = vec![0, 1, 2];
    // Seen only in image 2, over the place.
    let mut over = pt(0.25, 0.0, 0.0, 0.1);
    over.images = vec![2];
    let recon = scene(&[own, over]);
    let value = edited(recon.clone());
    let pixel = pixel_of_texel(&recon, 0, 0, 1.15, 0.2);
    let texel = resolve(&value, 0, pixel).unwrap().chosen().patch_coords;

    let offered = views(&value, 0, pixel).unwrap();
    let found: Vec<_> = offered
        .iter()
        .map(|v| (v.image, v.point, v.resolves_to))
        .collect();
    assert_eq!(found, [(1, 0, Some(0)), (2, 0, Some(1))]);
    for view in &offered {
        assert_eq!(view.patch_coords, texel);
        let expected = pixel_of_texel(&recon, 0, view.image as usize, 1.15, 0.2);
        assert_close(view.pixel[0], expected[0], 1e-3, "x");
        assert_close(view.pixel[1], expected[1], 1e-3, "y");
    }
    // `texel_pixel` still answers only for texels of the square.
    assert_eq!(
        texel_pixel(&value, 0, 1, texel),
        None,
        "a place past the border is no texel"
    );
}

/// Over every image of a real reconstruction, a pixel a square holds resolves
/// the same with the limit as without it, and one no square holds is refused
/// or answered within the limit.
#[test]
fn what_a_square_holds_is_unchanged_over_a_reconstruction() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let recon = SfmrReconstruction::load(
        &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    let value = edited(recon);
    let (mut held, mut extended, mut refused) = (0, 0, 0);
    for image in 0..17 {
        for i in 0..11 {
            for j in 0..20 {
                let pixel = [12.3 + 24.0 * f64::from(i), 11.7 + 24.0 * f64::from(j)];
                let with = resolve(&value, image, pixel);
                match resolve_within(&value, image, pixel, 0.0) {
                    Ok(without) => {
                        held += 1;
                        assert!(without.candidates.iter().all(|c| !c.is_extrapolated()));
                        assert_eq!(with, Ok(without));
                    }
                    Err(EndpointRefusal::NoSquareInReach { nearest, .. }) => match with {
                        Ok(found) => {
                            extended += 1;
                            let c = found.chosen();
                            assert!(c.is_extrapolated() && c.past_border_patch_widths <= 0.125);
                            assert_eq!(
                                Some(c.past_border_patch_widths),
                                nearest.map(|n| n.past_border_patch_widths)
                            );
                        }
                        Err(_) => refused += 1,
                    },
                    Err(other) => assert_eq!(with, Err(other)),
                }
            }
        }
    }
    assert!(
        held > 500 && extended > 100 && refused > 500,
        "{held} held, {extended} extended, {refused} refused"
    );
}
