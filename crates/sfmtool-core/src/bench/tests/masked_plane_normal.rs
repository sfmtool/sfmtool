// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane normal against synthetic surfaces seen by pinholes that
//! look at the point from around it: a textured plane from a start inside
//! the masked fit's reach and from one far outside it (where Grown Plane
//! brings it in), a plane with a step to another surface beside the patch,
//! two views, the per-cell state a second call starts from, views whose
//! poses are wrong read at their keypoints, the refusals and cancellation,
//! and the cells' positions in the photographs against where the
//! photographs show the surface.

use std::sync::atomic::{AtomicBool, Ordering};

use super::scene::{Scene, WORLD};
use super::textured_scene::{
    basis, camera, centres, degrees, edited_of, edited_with_half_extent, four_views, grain, meet,
    plane, texture, tilted, track_facing, truth, DISTANCE,
};
use super::*;
use crate::bench::{
    masked_plane_normal, MaskedPlaneFit, MaskedPlaneNormalOptions, MaskedPlaneOutcome,
    MaskedPlaneSkipReason, MaskedPlaneStart, MaskedPlaneState, MaskedPlaneWarmStart,
};
use crate::camera::CameraModel;

pub(super) fn run(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
    options: &MaskedPlaneNormalOptions,
) -> (EditableTrack, NormalReport) {
    masked_plane_normal(
        track,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .expect("the step runs on a finite track")
}

pub(super) fn fit_of(report: &NormalReport) -> &MaskedPlaneFit {
    match &report.estimate {
        NormalEstimate::MaskedPlane(fit) => fit,
        other => panic!("a masked plane estimate, not {other:?}"),
    }
}

fn given() -> MaskedPlaneNormalOptions {
    MaskedPlaneNormalOptions {
        start: MaskedPlaneStart::Given,
        ..Default::default()
    }
}

/// Four views of a textured plane, the masked fit alone from 6 degrees off:
/// it settles within half a degree of the plane, every cell it reads of the
/// patch's square on it.
#[test]
fn a_textured_plane_from_a_near_start_is_fitted_by_the_masked_fit_alone() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 6.0, 30.0));
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    assert!(fit.grown_plane.is_none());
    assert!(fit.outcome.converged(), "{fit}");
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    assert!(after < 0.5, "{after}° off\n{fit}");
    let patch = fit.patch.expect("the reference sees the patch");
    assert!(patch.mask > 0.9, "{fit}");
    assert!(patch.off < 0.05, "{fit}");
    assert!(fit.sigma_weak_deg.is_some_and(|s| s < 1.0), "{fit}");
    assert!(fit.renders > 0 && fit.samples > 0);
    assert_eq!(fit.views.len(), 3);
}

/// From 40 degrees off, outside the masked fit's reach, Grown Plane Normal
/// brings the start in and the masked fit finishes on the plane.
#[test]
fn a_far_start_is_brought_in_by_the_grown_plane_stage() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 40.0, 120.0));
    let (turned, report) = run(
        &scene,
        &edited,
        &track,
        &MaskedPlaneNormalOptions::default(),
    );
    let fit = fit_of(&report);
    let grown = fit.grown_plane.as_ref().expect("Grown Plane ran first");
    assert!(grown.turned(), "{fit}");
    // The masked fit started where Grown Plane left the patch, inside its
    // reach.
    assert!(
        degrees(Vector3::from(fit.start_normal), truth()) < 10.0,
        "{fit}"
    );
    assert!(fit.outcome.converged(), "{fit}");
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    assert!(after < 0.5, "{after}° off\n{fit}");
    assert!(
        (report.tilt.degrees - 40.0).abs() < 1.0,
        "turned once, from the given normal"
    );
}

/// The plane beside the patch steps back to another surface turned 40
/// degrees: the cells over it fit another height or none and are left out of
/// the mask, and the fit stays on the patch's plane.
#[test]
fn another_surface_beside_the_patch_is_left_out_of_the_mask() {
    let n = truth();
    let (a, _) = basis(n);
    // Past 1.5 half-extents along `a` the surface is a second plane 0.3
    // behind the first, turned 40 degrees.
    let edge = 1.5 * 0.25;
    let back = tilted(n, 40.0, 90.0);
    let behind = WORLD.coords - n * 0.3;
    let surface = move |c: [f64; 3], d: [f64; 3]| {
        let (cv, dv) = (Vector3::from(c), Vector3::from(d));
        let front = meet(cv, dv, n).map(|t| cv + dv * t - WORLD.coords);
        let value = match front {
            Some(p) if p.dot(&a) < edge => {
                let (e1, e2) = basis(n);
                128.0 + texture(p.dot(&e1), p.dot(&e2), 30.0, 1.0)
            }
            _ => {
                let along = back.dot(&dv);
                let t = back.dot(&(behind - cv)) / along;
                let p = cv + dv * t - behind;
                let (e1, e2) = basis(back);
                128.0 + texture(p.dot(&e1), p.dot(&e2), 30.0, 1.0)
            }
        };
        value + grain(c, d, 2.0)
    };
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), surface);
    let edited = edited_of(&scene, n);
    let track = track_facing(&edited, tilted(n, 4.0, 0.0));
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    assert!(fit.outcome.converged(), "{fit}");
    let after = degrees(patch_frame_of(&turned).normal(), n);
    assert!(after < 1.0, "{after}° off\n{fit}");
    // A sixth or more of the read square is the other surface.
    let read = fit.read.expect("the reference sees the read square");
    let elsewhere = read.off + read.no_height;
    assert!(elsewhere > 0.1, "{fit}: {read:?}");
    assert!(read.mask < 0.9, "{read:?}");
    assert!(
        fit.patch.expect("the reference sees the patch").mask > 0.9,
        "the patch's own square is on its plane: {:?}",
        fit.patch
    );
}

/// Two views 30 degrees apart: one pair, read as any other, gives an answer.
#[test]
fn a_track_of_two_views_is_fitted() {
    let views = centres(truth(), 15.0, &[0.0, 180.0], DISTANCE);
    let scene = Scene::looking_at(&views, WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 5.0, 45.0));
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    assert_eq!(fit.views.len(), 1);
    assert!(fit.outcome.converged(), "{fit}");
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    assert!(after < 1.0, "{after}° off\n{fit}");
}

/// The state one call leaves is taken by the next on the same patch, which
/// starts from where the first ended and stays there; a state laid for
/// another half-extent is not used.
#[test]
fn a_second_call_starts_from_the_state_the_first_left() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 5.0, 200.0));
    let (turned, report) = run(&scene, &edited, &track, &given());
    let first = fit_of(&report);
    let state = first.state.clone().expect("a state");
    assert_eq!(
        state.classes.len(),
        (state.cells_per_side * state.cells_per_side) as usize
    );
    let warm = MaskedPlaneNormalOptions {
        warm_start: Some(state.clone()),
        ..given()
    };
    let (again, report) = run(&scene, &edited, &turned, &warm);
    let second = fit_of(&report);
    assert_eq!(second.warm_start, MaskedPlaneWarmStart::Used);
    assert_eq!(second.side, first.side);
    let moved = degrees(
        patch_frame_of(&again).normal(),
        patch_frame_of(&turned).normal(),
    );
    assert!(moved < 0.2, "{moved}°\n{second}");
    let other = MaskedPlaneNormalOptions {
        warm_start: Some(MaskedPlaneState {
            half_extent: state.half_extent * 2.0,
            ..state.clone()
        }),
        ..given()
    };
    let (_, report) = run(&scene, &edited, &turned, &other);
    assert_eq!(
        fit_of(&report).warm_start,
        MaskedPlaneWarmStart::Ignored("it was laid for another half-extent")
    );
    // Nor is one whose cells were read with another setting, each of them,
    // while `start`, which reads no cell, leaves it to be used.
    let with = |change: &dyn Fn(&mut MaskedPlaneNormalOptions)| {
        let mut options = MaskedPlaneNormalOptions {
            warm_start: Some(state.clone()),
            ..given()
        };
        change(&mut options);
        fit_of(&run(&scene, &edited, &turned, &options).1)
            .warm_start
            .clone()
    };
    let changes: [&dyn Fn(&mut MaskedPlaneNormalOptions); 4] = [
        &|o| o.read_half_extents = 2.0,
        &|o| o.cell_side = 12,
        &|o| o.colour_reading = !o.colour_reading,
        &|o| o.resolution = 32,
    ];
    for change in changes {
        assert_eq!(
            with(change),
            MaskedPlaneWarmStart::Ignored("its cells were read with other settings")
        );
    }
    assert_eq!(
        with(&|o| o.start = MaskedPlaneStart::GrownPlaneFirst),
        MaskedPlaneWarmStart::Used
    );
    // A grid wider than the 144 samples the step lays at most is not taken
    // either.
    let wide = MaskedPlaneNormalOptions {
        warm_start: Some(MaskedPlaneState { side: 146, ..state }),
        ..given()
    };
    let (_, report) = run(&scene, &edited, &turned, &wide);
    assert_eq!(
        fit_of(&report).warm_start,
        MaskedPlaneWarmStart::Ignored("its grid is not one this step lays")
    );
}

#[test]
fn the_step_refuses_a_bearing_and_bad_options_and_stops_when_cancelled() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, truth());
    let call = |track: &EditableTrack, options: &MaskedPlaneNormalOptions| {
        masked_plane_normal(
            track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            options,
            &Progress::none(),
        )
        .err()
    };
    let bearing = as_bearing(&track, &edited);
    assert_eq!(call(&bearing, &given()), Some(NormalError::AtInfinity));
    for (options, name) in [
        (
            MaskedPlaneNormalOptions {
                resolution: 1,
                ..given()
            },
            "resolution",
        ),
        (
            MaskedPlaneNormalOptions {
                cell_side: 7,
                ..given()
            },
            "cell_side",
        ),
        (
            MaskedPlaneNormalOptions {
                read_half_extents: 0.5,
                ..given()
            },
            "read_half_extents",
        ),
        (
            MaskedPlaneNormalOptions {
                read_half_extents: f64::NAN,
                ..given()
            },
            "read_half_extents",
        ),
    ] {
        assert_eq!(
            call(&track, &options),
            Some(NormalError::BadMaskedPlaneOption(name.to_owned()))
        );
    }
    let cancel = AtomicBool::new(false);
    let rounds = std::sync::atomic::AtomicUsize::new(0);
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { unit: "round", .. } = event {
            rounds.fetch_add(1, Ordering::SeqCst);
            cancel.store(true, Ordering::SeqCst);
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&cancel);
    let result = masked_plane_normal(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &given(),
        &progress,
    );
    assert_eq!(result.err(), Some(NormalError::Cancelled));
    assert_eq!(rounds.load(Ordering::SeqCst), 1);
}

/// From starts 6 degrees off the plane on three sides, the masked fit alone
/// returns to one normal: the answers lie within a few tenths of a degree of
/// each other and of the plane.
#[test]
fn the_masked_fit_returns_to_one_normal_from_tilted_starts() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let answers: Vec<Vector3<f64>> = [0.0, 120.0, 240.0]
        .iter()
        .map(|&azimuth| {
            let track = track_facing(&edited, tilted(truth(), 6.0, azimuth));
            let (turned, report) = run(&scene, &edited, &track, &given());
            assert!(fit_of(&report).outcome.converged(), "{}", fit_of(&report));
            patch_frame_of(&turned).normal()
        })
        .collect();
    for (k, a) in answers.iter().enumerate() {
        assert!(
            degrees(*a, truth()) < 0.5,
            "start {k}: {}°",
            degrees(*a, truth())
        );
        for b in &answers[k + 1..] {
            assert!(degrees(*a, *b) < 0.3, "{}° apart", degrees(*a, *b));
        }
    }
}

/// A view more than 85 degrees from the plane is not read: from a start that
/// every camera sees at more than that, the reference does not see the plane,
/// and the masked fit keeps its start and says why.
#[test]
fn a_plane_the_reference_does_not_see_keeps_the_start() {
    // The cameras are within 3 degrees of the plane's normal, so at 89 degrees
    // off it the nearest one is 86 degrees away.
    let views = centres(truth(), 3.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE);
    let scene = Scene::looking_at(&views, WORLD, camera(), plane(truth(), 30.0, 2.0));
    let start = tilted(truth(), 89.0, 0.0);
    let edited = edited_of(&scene, start);
    let track = track_facing(&edited, start);
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    assert_eq!(fit.outcome, MaskedPlaneOutcome::NoReference, "{fit}");
    assert!(fit.state.is_none() && fit.rounds == 0);
    assert!(degrees(patch_frame_of(&turned).normal(), start) < 1e-6);
    assert!(fit
        .to_string()
        .contains("the reference does not see the plane"));
}

/// Given a state it can use, the step skips its Grown Plane stage and runs
/// the masked fit from the given placement, which the state belongs to; a
/// state it cannot use leaves the Grown Plane stage to run.
#[test]
fn a_state_the_step_can_use_skips_the_grown_plane_stage() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 5.0, 200.0));
    let defaults = MaskedPlaneNormalOptions::default();
    let (turned, report) = run(&scene, &edited, &track, &defaults);
    let first = fit_of(&report);
    assert!(first.grown_plane.is_some() && first.grown_plane_skipped.is_none());
    let state = first.state.clone().expect("a state");
    let warm = MaskedPlaneNormalOptions {
        warm_start: Some(state.clone()),
        ..MaskedPlaneNormalOptions::default()
    };
    let (again, report) = run(&scene, &edited, &turned, &warm);
    let second = fit_of(&report);
    assert!(
        second.grown_plane_skipped == Some(MaskedPlaneSkipReason::PerCellState)
            && second.grown_plane.is_none(),
        "{second}"
    );
    assert_eq!(second.warm_start, MaskedPlaneWarmStart::Used);
    assert!(
        second
            .to_string()
            .starts_with("Grown Plane skipped for the per-cell state given"),
        "{second}"
    );
    let moved = degrees(
        patch_frame_of(&again).normal(),
        patch_frame_of(&turned).normal(),
    );
    assert!(moved < 0.2, "{moved}°\n{second}");
    let other = MaskedPlaneNormalOptions {
        warm_start: Some(MaskedPlaneState {
            half_extent: state.half_extent * 2.0,
            ..state
        }),
        ..MaskedPlaneNormalOptions::default()
    };
    let (_, report) = run(&scene, &edited, &turned, &other);
    let ignored = fit_of(&report);
    assert!(ignored.grown_plane.is_some() && ignored.grown_plane_skipped.is_none());
}

/// The focal length of [`long_lens_scene`]'s cameras, px: eight times the
/// textured scene's, so that a photograph's content several patch widths
/// from where a pose projects it is a few degrees from it, as it is in a
/// real photograph, and not a quarter of the field of view.
pub(super) const LONG_FOCAL: f64 = 1600.0;
/// The patch's width in a photograph of that camera facing it, px.
const PATCH_WIDTH_PX: f64 = 25.0;

/// `track` with each observation's keypoint at its image's entry of `seen`,
/// or with no keypoint on any observation.
fn with_keypoints(track: &EditableTrack, seen: Option<&[[f64; 2]]>) -> EditableTrack {
    let mut track = track.clone();
    for observation in &mut track.observations {
        observation.track = seen.map(|seen| {
            let p = seen[observation.image as usize];
            TrackMeasurement {
                keypoint: Some([p[0] as f32, p[1] as f32]),
                ..TrackMeasurement::default()
            }
        });
    }
    track
}

pub(super) fn distance_px(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// A texture that repeats nowhere, at `[a, b]` in px of a long-lens
/// photograph facing it: smooth noise on lattices 3 and 7 px apart, about
/// one unit of standard deviation. Two places of it more than 7 px apart
/// share nothing, which the sum of plane waves [`texture`] is made of does
/// not give: there a place far away still holds the same waves, and
/// correlates with this one in those whose phases happen to agree.
fn speckle(a: f64, b: f64) -> f64 {
    let lattice = |x: f64, y: f64, seed: f64| {
        let (x0, y0) = (x.floor(), y.floor());
        let ease = |t: f64| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (ease(x - x0), ease(y - y0));
        let at = |i: f64, j: f64| grain([i, j, seed], [0.0; 3], 1.0);
        let top = at(x0, y0) * (1.0 - sx) + at(x0 + 1.0, y0) * sx;
        let bottom = at(x0, y0 + 1.0) * (1.0 - sx) + at(x0 + 1.0, y0 + 1.0) * sx;
        top * (1.0 - sy) + bottom * sy
    };
    lattice(a / 3.0, b / 3.0, 1.0) + lattice(a / 7.0, b / 7.0, 2.0)
}

/// The plane of [`truth`] under [`speckle`], with noise of 2 grey levels,
/// photographed by the four cameras 25 degrees off its normal at a focal
/// length of [`LONG_FOCAL`]; and where each photograph shows the point.
pub(super) fn long_lens_scene() -> (Scene, Vec<[f64; 2]>) {
    let mut long = camera();
    long.model = CameraModel::Pinhole {
        focal_length_x: LONG_FOCAL,
        focal_length_y: LONG_FOCAL,
        principal_point_x: f64::from(long.width) / 2.0,
        principal_point_y: f64::from(long.height) / 2.0,
    };
    let n = truth();
    let (e1, e2) = basis(n);
    let px = DISTANCE / LONG_FOCAL;
    let surface = move |c: [f64; 3], d: [f64; 3]| {
        let (cv, dv) = (Vector3::from(c), Vector3::from(d));
        let value = meet(cv, dv, n).map_or(128.0, |t| {
            let p = cv + dv * t - WORLD.coords;
            128.0 + 30.0 * speckle(p.dot(&e1) / px, p.dot(&e2) / px)
        });
        value + grain(c, d, 2.0)
    };
    let scene = Scene::looking_at(&four_views(), WORLD, long, surface);
    let seen = (0..scene.len()).map(|i| scene.project(i, WORLD)).collect();
    (scene, seen)
}

/// The value over `scene`'s poses with a patch [`PATCH_WIDTH_PX`] wide 6
/// degrees off the plane, and its track with every keypoint at its image's
/// entry of `seen`.
pub(super) fn long_lens_track(
    scene: &Scene,
    seen: &[[f64; 2]],
) -> (EditedReconstruction, EditableTrack) {
    let half = PATCH_WIDTH_PX / 2.0 * DISTANCE / LONG_FOCAL;
    let edited = edited_with_half_extent(scene, truth(), half);
    let track = track_facing(&edited, tilted(truth(), 6.0, 30.0));
    let track = with_keypoints(&track, Some(seen));
    (edited, track)
}

/// Every view's pose holds its camera moved across its line of sight from
/// where the photograph was taken, in four directions, so that the point
/// projects 55, 60, 65 and 70 px from where the photograph shows it: more
/// than two patch widths, and more than eight times the offset search's
/// reach. Every keypoint is where its photograph shows the point. Read at
/// the keypoints, the masked fit reads every view and settles on the plane,
/// and moves no keypoint. Read at the projections, which is how the same
/// track is read with its keypoints removed, no view shows the reference's
/// content within the search's reach, and the fit does not settle on the
/// plane.
#[test]
fn views_whose_poses_are_wrong_are_read_at_their_keypoints() {
    let (mut scene, seen) = long_lens_scene();
    for (i, centre) in four_views().iter().enumerate() {
        let sight = (WORLD.coords - Vector3::from(*centre)).normalize();
        let (a, b) = basis(sight);
        let turn = (40.0 + 90.0 * i as f64).to_radians();
        let px = 55.0 + 5.0 * i as f64;
        let by = (a * turn.cos() + b * turn.sin()) * (px * DISTANCE / LONG_FOCAL);
        scene.displace_camera(i, by);
    }
    let (edited, track) = long_lens_track(&scene, &seen);
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    // The offset search's reach, in px of a photograph facing the plane.
    let spacing = fit.spacing.expect("a view saw the plane");
    let reach_px = f64::from((fit.side / 12).max(3)) * spacing * LONG_FOCAL / DISTANCE;
    for (i, &at) in seen.iter().enumerate() {
        let off = distance_px(at, scene.project(i, WORLD));
        assert!(off > 2.0 * PATCH_WIDTH_PX, "view {i} is {off} px off");
        assert!(off > 8.0 * reach_px, "view {i}: {off} px, reach {reach_px}");
    }
    assert!(fit.outcome.converged(), "{fit}");
    assert_eq!(fit.views.len(), 3);
    assert_eq!(fit.fit_views, 3, "{fit}");
    let patch = fit.patch.expect("the reference sees the patch");
    assert!(patch.mask > 0.9, "{fit}");
    // Half a degree is the bar of the same plane read through right poses.
    // A slid patch stands at the centre's distance from its camera along
    // the line of sight, which is `tan² α` further along the keypoint's ray
    // than the photographed point, `α` the angle between the two: at most
    // (70 / 1600)², 0.2%, here, a change of scale that moves the edge of
    // the read square by under a tenth of a sample.
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    assert!(after < 0.5, "{after}° off\n{fit}");
    for (before, after) in track.observations.iter().zip(&turned.observations) {
        let keypoint = |o: &Observation| o.track.as_ref().and_then(|m| m.keypoint);
        assert_eq!(keypoint(before), keypoint(after));
    }

    let bare = with_keypoints(&track, None);
    let (turned, report) = run(&scene, &edited, &bare, &given());
    let fit = fit_of(&report);
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    // Three times the bar above. It ends 13 degrees off where this was
    // written, further than it started: cells matched by chance, at a ZNCC
    // over the floor, turn it.
    assert!(after > 1.5, "{after}° off\n{fit}");
}

/// Where every keypoint is at its pose's projection of the point, reading
/// the views at their keypoints is reading them at the projections. A view
/// with no keypoint is read at the projection, so the fit of the track is
/// the fit of the same track with one keypoint removed and with all of them
/// removed, to within a millionth of a degree and with the same views,
/// rounds and classes. The fit's own σ is some tenths of a degree, and the
/// slide onto an exact keypoint is the rounding of one ray. Were the view
/// with no keypoint left out, the fit would be that of two views against
/// the reference, not three.
#[test]
fn keypoints_at_the_projections_read_as_the_projections_do() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 6.0, 30.0));
    for observation in &track.observations {
        let keypoint = observation.track.as_ref().and_then(|m| m.keypoint);
        let [x, y] = keypoint.expect("a point's observation has a keypoint");
        let at = scene.project(observation.image as usize, WORLD);
        assert!(distance_px([f64::from(x), f64::from(y)], at) < 1e-4);
    }
    let (_, report) = run(&scene, &edited, &track, &given());
    let anchored = fit_of(&report);
    assert!(anchored.outcome.converged(), "{anchored}");
    assert_eq!(anchored.fit_views, 3, "{anchored}");
    let mut one_bare = track.clone();
    one_bare.observations[anchored.views[0]].track = None;
    for bare in [one_bare, with_keypoints(&track, None)] {
        let (_, report) = run(&scene, &edited, &bare, &given());
        let projected = fit_of(&report);
        let apart = degrees(
            Vector3::from(anchored.normal),
            Vector3::from(projected.normal),
        );
        assert!(apart < 1e-6, "{apart}° apart\n{anchored}\n{projected}");
        assert_eq!(anchored.reference, projected.reference);
        assert_eq!(anchored.views, projected.views);
        assert_eq!(anchored.fit_views, projected.fit_views);
        assert_eq!(anchored.outcome, projected.outcome);
        assert_eq!(anchored.steps_deg.len(), projected.steps_deg.len());
        assert_eq!(anchored.member_cells, projected.member_cells);
        let classes = |fit: &MaskedPlaneFit| fit.state.as_ref().map(|s| s.classes.clone());
        assert_eq!(classes(anchored), classes(projected));
    }
}

/// Through right poses, a keypoint that is not where its photograph shows
/// the point has its view read in the wrong place, and the fit follows the
/// keypoint as it would under a pose that projects the point wrongly. Every
/// keypoint is 1 px from its projection, each in another direction, at a
/// focal length of 200 px. The slid squares then stand off the plane and
/// change each render's scale by at most `tan α · tan θ`, `α` the angle of
/// 1 px and `θ` the 25 degrees between a view and the normal: 0.2%. The fit
/// reads every view and ends within 0.3 degrees of the plane: 0.11 where
/// this was written, and 0.03 with the keypoints at the projections.
#[test]
fn keypoints_a_pixel_off_their_projections_turn_the_fit_little() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 6.0, 30.0));
    let off: Vec<[f64; 2]> = (0..scene.len())
        .map(|i| {
            let [x, y] = scene.project(i, WORLD);
            let turn = (40.0 + 90.0 * i as f64).to_radians();
            [x + turn.cos(), y + turn.sin()]
        })
        .collect();
    let track = with_keypoints(&track, Some(&off));
    let (turned, report) = run(&scene, &edited, &track, &given());
    let fit = fit_of(&report);
    assert!(fit.outcome.converged(), "{fit}");
    assert_eq!(fit.fit_views, 3, "{fit}");
    let after = degrees(patch_frame_of(&turned).normal(), truth());
    assert!(after < 0.3, "{after}° off\n{fit}");
}

/// [`given`] with the cells' positions reported.
pub(super) fn given_with_positions() -> MaskedPlaneNormalOptions {
    MaskedPlaneNormalOptions {
        report_cell_positions: true,
        ..given()
    }
}

/// One cell's reported position in one view other than the reference,
/// against the photographs.
struct Sighting {
    /// How far the reported position is from where the view's photograph
    /// shows the place of the surface that the reference's photograph shows
    /// at the cell's reported position there, px.
    error_px: f64,
    /// How far that place's position in the view is from that of the place
    /// of the plane of [`truth`] on the same ray of the reference, px: what
    /// the surface's height above that plane moves the cell by in the view.
    off_plane_px: f64,
}

/// Every matched cell's [`Sighting`] in every view of `fit` but the
/// reference, read against `taken`, the scene as its photographs were taken,
/// whose surface a ray from `centre` along `direction` meets at
/// `surface(centre, direction)`. The reference's row gives every cell.
fn sightings(
    fit: &MaskedPlaneFit,
    track: &EditableTrack,
    taken: &Scene,
    surface: impl Fn(Vector3<f64>, Vector3<f64>) -> Vector3<f64>,
) -> Vec<Sighting> {
    let rows = fit.cell_positions.as_ref().expect("the positions");
    let state = fit.state.as_ref().expect("a round was fitted");
    let cells = (state.cells_per_side * state.cells_per_side) as usize;
    assert_eq!(rows.len(), 1 + fit.views.len());
    assert!(rows.iter().all(|row| row.len() == cells));
    let image = |observation: usize| track.observations[observation].image as usize;
    let reference = image(fit.reference.expect("a reference"));
    let px = |p: [f32; 2]| [f64::from(p[0]), f64::from(p[1])];
    let mut out = Vec::new();
    for (row, &observation) in rows[1..].iter().zip(&fit.views) {
        let view = image(observation);
        for (cell, &at) in row.iter().enumerate() {
            let shown = rows[0][cell];
            assert!(
                shown[0].is_finite() && shown[1].is_finite(),
                "the reference gives every cell"
            );
            if at[0].is_nan() {
                assert!(at[1].is_nan(), "no match is marked in both coordinates");
                continue;
            }
            let (centre, direction) = taken.ray(reference, px(shown));
            let place = surface(centre, direction);
            let on_plane = centre + direction * meet(centre, direction, truth()).expect("ahead");
            let expected = taken.project(view, Point3::from(place));
            out.push(Sighting {
                error_px: distance_px(px(at), expected),
                off_plane_px: distance_px(expected, taken.project(view, Point3::from(on_plane))),
            });
        }
    }
    out
}

/// Where a ray meets the plane of [`truth`].
pub(super) fn on_the_plane(centre: Vector3<f64>, direction: Vector3<f64>) -> Vector3<f64> {
    centre + direction * meet(centre, direction, truth()).expect("the plane is ahead")
}

/// The largest and the median error of `sightings`, px.
fn errors_px(sightings: &[Sighting]) -> (f64, f64) {
    let mut errors: Vec<f64> = sightings.iter().map(|s| s.error_px).collect();
    let worst = errors.iter().copied().fold(0.0, f64::max);
    (worst, crate::numeric::median_in_place(&mut errors))
}

/// With the positions asked for, the report gives one row per view of the
/// fit and one position per cell, and each cell a view matched is where that
/// view's photograph shows the place the reference's shows at its own
/// position of the cell. On the textured plane through right poses with
/// every keypoint where its photograph shows the point, every matched cell
/// is within half a pixel of that place, half of them within 0.15 px, and
/// more than three quarters of the cells are matched (the worst is 0.26 px
/// and the median 0.06 where this was written, with every cell matched). The same
/// holds with every keypoint 1.5 px from there, each in another direction,
/// where each view's offset against the reference is over a pixel: a
/// position that left the offset out would be that far off. Asking for the
/// positions changes nothing else: the track and the rest of the report are
/// those of the step without them, which reports none.
#[test]
fn a_planes_cells_are_reported_where_each_photograph_shows_them() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let track = track_facing(&edited, tilted(truth(), 6.0, 30.0));
    let off: Vec<[f64; 2]> = (0..scene.len())
        .map(|i| {
            let [x, y] = scene.project(i, WORLD);
            let turn = (40.0 + 90.0 * i as f64).to_radians();
            [x + 1.5 * turn.cos(), y + 1.5 * turn.sin()]
        })
        .collect();
    for track in [track.clone(), with_keypoints(&track, Some(&off))] {
        let (turned, report) = run(&scene, &edited, &track, &given_with_positions());
        let fit = fit_of(&report);
        assert!(fit.outcome.converged(), "{fit}");
        let seen = sightings(fit, &track, &scene, on_the_plane);
        let cells = (fit.cells_per_side * fit.cells_per_side) as usize;
        let (worst, median) = errors_px(&seen);
        assert!(seen.len() > 3 * cells * 3 / 4, "{} matched", seen.len());
        assert!(worst < 0.5, "{worst} px");
        assert!(median < 0.15, "{median} px");

        let (plain_turned, plain) = run(&scene, &edited, &track, &given());
        assert!(fit_of(&plain).cell_positions.is_none());
        assert!(fit_of(&plain).cell_position_images.is_none());
        let images = fit.cell_position_images.as_ref().expect("the rows' images");
        let observations =
            std::iter::once(fit.reference.expect("a reference")).chain(fit.views.iter().copied());
        let of_rows: Vec<u32> = observations.map(|o| track.observations[o].image).collect();
        assert_eq!(*images, of_rows);
        assert_eq!(format!("{turned:?}"), format!("{plain_turned:?}"));
        let mut without = report.clone();
        if let NormalEstimate::MaskedPlane(fit) = &mut without.estimate {
            fit.cell_positions = None;
            fit.cell_position_images = None;
        }
        assert_eq!(format!("{without:?}"), format!("{plain:?}"));
    }
}

/// Through the poses of [`views_whose_poses_are_wrong_are_read_at_their_keypoints`],
/// which project the point 55 to 70 px from where each photograph shows it,
/// with every keypoint where its photograph shows the point, each matched
/// cell's position is where the photograph shows the cell, within half a
/// pixel and half of them within 0.15 px (0.30 and 0.09 where this was
/// written, with every cell matched): the photographs are those of the
/// cameras before they were moved, and the positions are read against those
/// cameras. Through the moved poses the same places project 55 px or more
/// away.
#[test]
fn cells_are_reported_where_the_photographs_show_them_through_wrong_poses() {
    let (taken, seen) = long_lens_scene();
    let (mut scene, _) = long_lens_scene();
    for (i, centre) in four_views().iter().enumerate() {
        let sight = (WORLD.coords - Vector3::from(*centre)).normalize();
        let (a, b) = basis(sight);
        let turn = (40.0 + 90.0 * i as f64).to_radians();
        let px = 55.0 + 5.0 * i as f64;
        let by = (a * turn.cos() + b * turn.sin()) * (px * DISTANCE / LONG_FOCAL);
        scene.displace_camera(i, by);
    }
    let (edited, track) = long_lens_track(&scene, &seen);
    let (_, report) = run(&scene, &edited, &track, &given_with_positions());
    let fit = fit_of(&report);
    assert!(fit.outcome.converged(), "{fit}");
    let seen = sightings(fit, &track, &taken, on_the_plane);
    let cells = (fit.cells_per_side * fit.cells_per_side) as usize;
    let (worst, median) = errors_px(&seen);
    assert!(seen.len() > 3 * cells * 3 / 4, "{} matched", seen.len());
    assert!(worst < 0.5, "{worst} px");
    assert!(median < 0.15, "{median} px");
}

/// Past 1.1 half-extents along a direction 30 degrees from the first axis of
/// `basis`, which is along neither axis of the read square, the plane folds
/// 8 degrees away from the cameras about the line there, and a view shows
/// the read square's cells past the fold up to 3.9 px from where it would
/// show the plane on the reference's ray. The positions of the cells a view
/// matched there follow the surface: every matched cell is within 0.6 px of
/// where the photograph shows the folded surface (0.38 where this was
/// written, the median 0.06), and more than a hundred of them (119) are
/// cells that place is more than 1.2 px, twice that, from where the view
/// would show the plane, so each of those is nearer the surface than the
/// plane.
///
/// Two more assertions are about which cell each position belongs to. The
/// height the state gives each cell is within 0.1 half-extents of the
/// surface's height where the reference's photograph shows it at that
/// cell's position (0.05 where this was written), over every cell with a
/// height, more than thirty of them (45) over 0.12 half-extents behind the
/// plane. And each position in the reference's row is within half a pixel
/// (0.06 where this was written) of where the reference's camera shows the
/// centre of the cell of that index, laid out from the state's `side`,
/// `spacing`, `cells_per_side` and `reading.cell_side` on the answer's
/// plane. Where this was
/// written, positions with the cells transposed, with the rows or the
/// columns reversed, or moved along the row-major order by one cell or by
/// one grid row with wrapping, failed both (heights 0.35 to 0.41 off,
/// places 61 to 91 px), and positions one cell along the rows or the
/// columns from their own, in either direction, failed the second by 4.2
/// to 4.3 px and passed the first (heights under 0.1 off).
#[test]
fn cells_off_the_plane_are_reported_on_the_surface() {
    let n = truth();
    let meets = |c, d| fold().meets(c, d);
    let scene = fold_scene();
    let edited = edited_of(&scene, n);
    let track = track_facing(&edited, tilted(n, 4.0, 0.0));
    let (_, report) = run(&scene, &edited, &track, &given_with_positions());
    let fit = fit_of(&report);
    assert!(fit.outcome.converged(), "{fit}");
    let seen = sightings(fit, &track, &scene, |c, d| meets(c, d).0);
    let (worst, median) = errors_px(&seen);
    let off: Vec<&Sighting> = seen.iter().filter(|s| s.off_plane_px > 1.2).collect();
    let far = off.iter().map(|s| s.off_plane_px).fold(0.0, f64::max);
    assert!(off.len() > 100, "{} cells off the plane", off.len());
    assert!(far > 2.0, "{far} px");
    assert!(worst < 0.6, "{worst} px");
    assert!(median < 0.15, "{median} px");

    // A row's cells are the state's: each cell's measured height is that of
    // the surface where the reference's photograph shows it at the cell's
    // reported position.
    let state = fit.state.as_ref().expect("a round was fitted");
    let rows = fit.cell_positions.as_ref().expect("the positions");
    let reference = track.observations[fit.reference.expect("a reference")].image as usize;
    let (mut past_the_fold, mut worst_height) = (0, 0f64);
    for (&at, &height) in rows[0].iter().zip(&state.heights) {
        let (c, d) = scene.ray(reference, at.map(f64::from));
        let facing = if n.dot(&d) < 0.0 { n } else { -n };
        let surface = (meets(c, d).0 - WORLD.coords).dot(&facing) / 0.25;
        if height.is_finite() {
            past_the_fold += usize::from(surface < -0.12);
            worst_height = worst_height.max((height - surface).abs());
        }
    }
    assert!(past_the_fold > 30, "{past_the_fold} cells past the fold");
    assert!(worst_height < 0.1, "{worst_height} half-extents");

    // The reference's row is the cells' centres on the read square, in the
    // state's order: cell `k` is in column `k % cells_per_side` of row
    // `k / cells_per_side`, the columns along the square's first axis and
    // the rows down the reference camera's up direction on the plane. Every
    // keypoint here is at its projection, so the square is centred on the
    // point, and it is laid on the answer's plane, which the last fitted
    // round's is within a step of.
    let view = &scene.views()[reference];
    let up = view.cam_from_world.to_rotation_matrix().transpose() * -Vector3::y();
    let to_camera = view.cam_from_world.inverse_translation_origin() - WORLD;
    let normal = Vector3::from(fit.normal);
    let normal = if normal.dot(&to_camera) < 0.0 {
        -normal
    } else {
        normal
    };
    let down = -(up - normal * normal.dot(&up)).normalize();
    let along = normal.cross(&down);
    let (side, cell) = (f64::from(state.side), f64::from(state.reading.cell_side));
    let per_side = state.cells_per_side as usize;
    let centre = |i: usize| (i as f64 + 1.0) * cell / 2.0 - side / 2.0;
    let mut worst_place = 0f64;
    for (k, &at) in rows[0].iter().enumerate() {
        let on_square = along * centre(k % per_side) + down * centre(k / per_side);
        let place = Point3::from(WORLD.coords + on_square * state.spacing);
        let expected = scene.project(reference, place);
        worst_place = worst_place.max(distance_px(at.map(f64::from), expected));
    }
    assert!(worst_place < 0.5, "{worst_place} px");
}

/// The surface of [`fold_scene`]: the plane of [`truth`], which past 1.1
/// half-extents along a direction in it folds 8 degrees away from the
/// cameras about the line there.
#[derive(Clone, Copy)]
pub(super) struct Fold {
    /// The direction in the plane that the fold lies across, 30 degrees
    /// from the first axis of `basis`.
    pub(super) across: Vector3<f64>,
    /// The direction along the fold's line.
    along: Vector3<f64>,
}

pub(super) fn fold() -> Fold {
    let (a, b) = basis(truth());
    let turn = 30f64.to_radians();
    Fold {
        across: a * turn.cos() + b * turn.sin(),
        along: b * turn.cos() - a * turn.sin(),
    }
}

impl Fold {
    /// Where a ray from `c` along the unit direction `d` meets the surface,
    /// and the texture's coordinates there.
    pub(super) fn meets(self, c: Vector3<f64>, d: Vector3<f64>) -> (Vector3<f64>, [f64; 2]) {
        let (n, a, b) = (truth(), self.across, self.along);
        let edge = 1.1 * 0.25;
        let fold = 8f64.to_radians();
        // The folded part's normal, and its in-plane direction across the fold.
        let folded = n * fold.cos() + a * fold.sin();
        let across = a * fold.cos() - n * fold.sin();
        let hinge = WORLD.coords + a * edge;
        let flat = c + d * meet(c, d, n).expect("the plane is ahead");
        let p = flat - WORLD.coords;
        if p.dot(&a) < edge {
            return (flat, [p.dot(&a), p.dot(&b)]);
        }
        let place = c + d * (folded.dot(&(hinge - c)) / folded.dot(&d));
        let q = place - hinge;
        (place, [edge + q.dot(&across), q.dot(&b)])
    }
}

/// The fold of [`fold`] under the texture of [`plane`] with noise of 2 grey
/// levels, photographed by [`four_views`].
pub(super) fn fold_scene() -> Scene {
    let fold = fold();
    let surface = move |c: [f64; 3], d: [f64; 3]| {
        let (_, [s, t]) = fold.meets(Vector3::from(c), Vector3::from(d));
        128.0 + texture(s, t, 30.0, 1.0) + grain(c, d, 2.0)
    };
    Scene::looking_at(&four_views(), WORLD, camera(), surface)
}
