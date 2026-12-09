// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pilot vote: a sequence with no camera walked with the camera a focal
//! vote on its first chosen frames finds, a camera given in its place, no
//! pilot at a maximum gain of 1, and each reason the vote's camera is not
//! used; and what the walk says of each pilot through its `Progress`.

use std::sync::Mutex;
use std::time::Duration;

use super::capture::FOCAL;
use super::density::{
    assert_splits_are_those_of_a_second_match, camera, choices, panning, panning_at_size,
    run_camera,
};
use super::*;
use crate::analysis::pick_images::pilot::{
    verdict_camera, vote_message, MAX_POOL_SPREAD, PILOT_FRAMES,
};
use crate::camera::CameraIntrinsics;
use crate::geometry::focal_vote::CameraModel as VoteModel;
use crate::progress::{Event, Level};

/// The default options, whose pilot vote is on, with the match floor of
/// [`options`].
fn pilot_options() -> PickImagesOptions {
    PickImagesOptions {
        min_step_matches: FLOOR,
        ..PickImagesOptions::default()
    }
}

/// What a sequence's walk chose and how: its choices, steps, swaps and
/// local density term, without the pairs and frames the run read.
fn walked(walk: &SequenceReport) -> serde_json::Value {
    serde_json::json!({
        "chosen": walk.chosen,
        "steps": walk.steps,
        "swaps": walk.swaps,
        "density_term": walk.density_term,
    })
}

/// With the default options, which do not name the pilot vote, a sequence
/// with no camera runs it.
#[test]
fn a_sequence_with_no_camera_is_walked_with_the_pilot_vote_s_camera() {
    let (synth, off) = panning();
    let run = run_camera(synth, None, &pilot_options());
    assert_read_is_asked(&run);
    let walk = run.walk(0);
    let vote = walk.pilot_vote.as_ref().expect("a pilot ran");
    // The vote is on the first frames the walk without the term chooses.
    let chosen = &off.walk(0).chosen;
    assert_eq!(vote.frames, chosen[..chosen.len().min(PILOT_FRAMES)]);
    assert!(vote.frames_read >= vote.frames.len());
    assert_eq!(vote.outcome, PilotOutcome::Used);
    assert_eq!(vote.camera_model, Some("Pinhole"));
    let focal = vote.focal_px.expect("a consensus");
    assert!((focal / FOCAL - 1.0).abs() < 0.02, "{focal}");
    assert!(vote.pool_spread.expect("a consensus") <= MAX_POOL_SPREAD);
    assert!(vote.features > 0 && vote.clusters > 0 && vote.n_pool >= 2);
    // The walk starts again from the first frame with the vote's camera, and
    // chooses what the walk given that camera chooses.
    assert_eq!(walk.density_term, DensityTerm::On { focal_px: focal });
    let camera = verdict_camera(
        Some(VoteModel::Pinhole),
        focal,
        capture::WIDTH,
        capture::HEIGHT,
    );
    let given = run_camera(synth, Some(camera.clone()), &options());
    assert_eq!(walked(walk), walked(given.walk(0)));
    // The steps the walk takes again from the pilot's pairs are measured
    // from the positions the pilot kept.
    assert_splits_are_those_of_a_second_match(&run, &pilot_options(), &camera);
    assert!(walk.steps.iter().any(|s| s.density.gain > 1.0));
    // The run did every kind of work its times count, and they add up.
    assert_times_add_up(&run);
    let times = &run.report().times;
    for (name, seconds) in walk_thread_times(times) {
        assert!(
            name == "other" || name == "stopping_source" || seconds > 0.0,
            "{name}: {seconds}"
        );
    }
    assert!(vote.seconds > 0.0 && times.source.seconds > 0.0);
}

/// A source that takes `DELAY` per frame on one worker makes the pilot walk
/// wait at least `DELAY` for each frame it reads. The walk's thread's times
/// are disjoint stretches that add up to the call's wall time, so a vote
/// timer that also counted the pilot walk's waits, reads or matching would
/// count them twice, and the parts would add up to more than the call by at
/// least the waits. The frames match nothing, so the pilot walk reads every
/// frame. With no prefetch the worker starts a frame only when the walk
/// waits for it, so each wait lasts at least `DELAY`.
#[test]
fn the_pilot_vote_s_time_leaves_out_the_extraction_of_its_frames() {
    const DELAY: Duration = Duration::from_millis(5);
    let mut synth = Synth::steady(43, 8, ONE_PERCENT);
    for shot in &mut synth.shots {
        shot.content = Content::Junk;
    }
    let dir = tempfile::tempdir().expect("a temporary folder");
    let sequence = synth.sequence(&dir.path().join("seq0"));
    let mut source = SynthSource::slowed(&[&synth], 1, Fault::None, DELAY);
    let report = pick_images(
        std::slice::from_ref(&sequence),
        &mut source,
        &PickImagesOptions {
            prefetch: false,
            ..pilot_options()
        },
        &Progress::none(),
    )
    .expect("the walk runs");
    let vote = report.sequences[0]
        .pilot_vote
        .as_ref()
        .expect("a pilot ran");
    assert!(vote.features > 0, "a vote ran");
    // The pilot walk waited at least this long, so a vote timer that spanned
    // it would make the parts exceed the call by far more than the rounding
    // `assert_parts_add_up` allows.
    let pilot_extraction = vote.frames_read as f64 * DELAY.as_secs_f64();
    assert!(
        report.times.waiting_for_frames_seconds >= pilot_extraction,
        "{:?}",
        report.times
    );
    assert_parts_add_up(&report);
}

#[test]
fn a_camera_given_wins_and_a_gain_of_1_runs_no_pilot() {
    let (synth, off) = panning();
    let given = run_camera(synth, Some(camera(1.0)), &pilot_options());
    let without = panning_at_size();
    assert!(given.walk(0).pilot_vote.is_none());
    assert_eq!(decisions(&given), decisions(without));
    let one = PickImagesOptions {
        max_density_gain: 1.0,
        ..pilot_options()
    };
    let run = run_camera(synth, None, &one);
    assert!(run.walk(0).pilot_vote.is_none());
    assert_eq!(run.waits, off.waits);
    assert_eq!(choices(&run), choices(off));
}

/// Run `synth` with a pilot and without, and check that the term is off,
/// the walk chooses what it chooses without a pilot, and return the vote.
fn unused_vote(synth: &Synth) -> PilotVote {
    let off = run(&[synth]);
    let piloted = run_with(&[synth], &pilot_options(), Fault::None, None);
    assert_read_is_asked(&piloted);
    let walk = piloted.walk(0);
    assert_eq!(
        walk.density_term,
        DensityTerm::Off(DensityTermOff::NoCamera)
    );
    assert_eq!(walked(walk), walked(off.walk(0)));
    let vote = walk.pilot_vote.clone().expect("a pilot ran");
    let chosen = &off.walk(0).chosen;
    assert_eq!(vote.frames, chosen[..chosen.len().min(PILOT_FRAMES)]);
    vote
}

#[test]
fn a_vote_whose_pool_spreads_wide_is_not_used() {
    // A camera moving sideways with no turn: the epipolar votes of pure
    // sideways motion do not observe the focal, and scatter. At 5% a frame
    // the walk steps about two frames at a time and chooses more than the
    // pilot's frames, so the pilot walk stops short of the last frame.
    let synth = Synth::steady(42, 80, 5.0 * ONE_PERCENT);
    let vote = unused_vote(&synth);
    assert_eq!(vote.frames.len(), 30);
    assert!(vote.frames[29] < 70, "{:?}", vote.frames);
    assert_eq!(
        vote.outcome,
        PilotOutcome::WideSpread {
            max_pool_spread: MAX_POOL_SPREAD
        }
    );
    assert!(vote.pool_spread.expect("a consensus") > MAX_POOL_SPREAD);
    assert!(vote.focal_px.is_some());
}

#[test]
fn a_vote_with_no_consensus_is_not_used() {
    // Frames that match nothing: walked one at a time, and clustered into
    // no tracks a vote reads a focal from.
    let mut synth = Synth::steady(43, 8, ONE_PERCENT);
    for shot in &mut synth.shots {
        shot.content = Content::Junk;
    }
    let vote = unused_vote(&synth);
    assert_eq!(vote.outcome, PilotOutcome::NoConsensus);
    assert_eq!(vote.frames, (0..8).collect::<Vec<_>>());
    assert_eq!((vote.focal_px, vote.pool_spread), (None, None));
    assert!(vote.n_pool < 2);
}

#[test]
fn a_pilot_of_too_few_frames_runs_no_vote() {
    let vote = unused_vote(&Synth::steady(44, 2, ONE_PERCENT));
    assert_eq!(vote.outcome, PilotOutcome::TooFewFrames { min_frames: 3 });
    assert_eq!(vote.frames, vec![0, 1]);
    assert_eq!((vote.features, vote.n_pool, vote.focal_px), (0, 0, None));
    assert_eq!(vote.seconds, 0.0);
}

/// What a run said through its `Progress` of its pilot votes: each
/// `pilot vote` phase opened and closed, with its depth, and every message,
/// with its level and depth.
#[derive(Debug, PartialEq)]
enum Said {
    Enter(u8),
    Leave(u8),
    Message(Level, u8, String),
}

/// Walk `synths`, one sequence each with the first pattern and the camera of
/// its entry of `named`, recording what the walk says of its pilot votes.
fn said_of_pilots(
    synths: &[&Synth],
    named: &[(&str, Option<CameraIntrinsics>)],
    options: &PickImagesOptions,
) -> (PickImagesReport, Vec<Said>) {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let sequences: Vec<CaptureSequence> = synths
        .iter()
        .zip(named)
        .enumerate()
        .map(|(i, (synth, (pattern, camera)))| {
            let mut sequence = synth.sequence(&dir.path().join(format!("seq{i}")));
            sequence.patterns = vec![pattern.to_string()];
            sequence.camera = camera.clone();
            sequence
        })
        .collect();
    let said = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        let said_now = match event {
            Event::Enter {
                phase: "pilot vote",
                depth,
            } => Said::Enter(depth),
            Event::Leave {
                phase: "pilot vote",
                depth,
                ..
            } => Said::Leave(depth),
            Event::Message { level, depth, text } => Said::Message(level, depth, text.to_string()),
            _ => return,
        };
        said.lock().expect("not poisoned").push(said_now);
    };
    let mut source = SynthSource::new(synths, THREADS, Fault::None);
    let report =
        pick_images(&sequences, &mut source, options, &Progress::to(&sink)).expect("the walk runs");
    (report, said.into_inner().expect("not poisoned"))
}

/// Each pilot vote runs in a `pilot vote` phase inside the walk's, and ends
/// with a message naming its sequence and saying what it found; a sequence
/// given a camera runs none and says nothing, and at a maximum gain of 1 no
/// sequence does. The sequences are the cheapest that run a pilot: eight
/// frames that match nothing, whose vote reaches no consensus, and two
/// frames, too few for a vote.
#[test]
fn each_pilot_runs_in_its_phase_and_ends_with_a_message_naming_its_sequence() {
    let mut junk = Synth::steady(43, 8, ONE_PERCENT);
    for shot in &mut junk.shots {
        shot.content = Content::Junk;
    }
    let two = Synth::steady(44, 2, ONE_PERCENT);
    let given = Synth::steady(45, 3, ONE_PERCENT);
    let synths = [&junk, &given, &two];
    let named = [
        ("junk_%04d.jpg", None),
        ("given_%04d.jpg", Some(camera(1.0))),
        ("two_%04d.jpg", None),
    ];
    let (report, said) = said_of_pilots(&synths, &named, &pilot_options());
    let vote = |s: usize| {
        report.sequences[s]
            .pilot_vote
            .as_ref()
            .expect("a pilot ran")
    };
    assert_eq!(vote(0).outcome, PilotOutcome::NoConsensus);
    assert!(report.sequences[1].pilot_vote.is_none());
    assert_eq!(
        vote(2).outcome,
        PilotOutcome::TooFewFrames { min_frames: 3 }
    );
    // The walk's phase is at depth 0, each pilot's inside it at depth 1,
    // and the message inside the pilot's at depth 2.
    let info = |text: String| Said::Message(Level::Info, 2, text);
    assert_eq!(
        said,
        vec![
            Said::Enter(1),
            info(vote_message(vote(0), "junk_%04d.jpg")),
            Said::Leave(1),
            Said::Enter(1),
            info(vote_message(vote(2), "two_%04d.jpg")),
            Said::Leave(1),
        ]
    );
    assert!(vote_message(vote(0), "junk_%04d.jpg").contains("no consensus from 8 frames"));

    let one = PickImagesOptions {
        max_density_gain: 1.0,
        ..pilot_options()
    };
    let (report, said) = said_of_pilots(&[&two], &named[2..], &one);
    assert!(report.sequences[0].pilot_vote.is_none());
    assert_eq!(said, vec![]);
}
