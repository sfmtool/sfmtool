// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane normal against synthetic surfaces seen by pinholes that
//! look at the point from around it: a textured plane from a start inside
//! the masked fit's reach and from one far outside it (where Grown Plane
//! brings it in), a plane with a step to another surface beside the patch,
//! two views, the per-cell state a second call starts from, and the
//! refusals and cancellation.

use std::sync::atomic::{AtomicBool, Ordering};

use super::pairwise_flow_normal::{
    basis, camera, centres, degrees, edited_of, four_views, grain, meet, plane, texture, tilted,
    track_facing, truth, DISTANCE,
};
use super::scene::{Scene, WORLD};
use super::*;
use crate::bench::{
    masked_plane_normal, MaskedPlaneFit, MaskedPlaneNormalOptions, MaskedPlaneOutcome,
    MaskedPlaneSkipReason, MaskedPlaneStart, MaskedPlaneState, MaskedPlaneWarmStart,
};

fn run(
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

fn fit_of(report: &NormalReport) -> &MaskedPlaneFit {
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
    // while one that only steps the fit continues it.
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
    assert_eq!(
        with(&|o| o.read_half_extents = 2.0),
        MaskedPlaneWarmStart::Ignored("its cells were read with other settings")
    );
    assert_eq!(with(&|o| o.max_rounds = 30), MaskedPlaneWarmStart::Used);
    // A grid wider than the step lays is not taken either.
    let wide = MaskedPlaneNormalOptions {
        warm_start: Some(MaskedPlaneState {
            side: given().max_read_samples + 2,
            ..state
        }),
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
                max_views: 1,
                ..given()
            },
            "max_views",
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
                damping: 0.0,
                ..given()
            },
            "damping",
        ),
        (
            MaskedPlaneNormalOptions {
                max_chi2: f64::NAN,
                ..given()
            },
            "max_chi2",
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

/// A view more than the view-angle bar from the plane is not read: with the
/// bar under every camera's angle, the reference does not see the plane, and
/// the masked fit keeps its start and says why.
#[test]
fn a_plane_the_reference_does_not_see_keeps_the_start() {
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), plane(truth(), 30.0, 2.0));
    let edited = edited_of(&scene, truth());
    let start = tilted(truth(), 6.0, 30.0);
    let track = track_facing(&edited, start);
    let options = MaskedPlaneNormalOptions {
        max_view_angle_deg: 5.0,
        ..given()
    };
    let (turned, report) = run(&scene, &edited, &track, &options);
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
    // Asked for by name, the stage runs in spite of the state.
    let asked = MaskedPlaneNormalOptions {
        always_grown_plane: true,
        ..warm
    };
    let (_, report) = run(&scene, &edited, &turned, &asked);
    let third = fit_of(&report);
    assert!(third.grown_plane.is_some() && third.grown_plane_skipped.is_none());
    assert_eq!(
        third.warm_start,
        MaskedPlaneWarmStart::Ignored("the Grown Plane stage was asked for")
    );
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
