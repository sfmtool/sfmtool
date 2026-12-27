// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What every member does once a track-stage track stands: keep it on the
//! pixel, tilt it toward the neighbours' surface, grow it into the views it was
//! not found in, turn out the views that disagree with its geometry, and gate
//! it.
//!
//! **Anchoring.** A track-stage fit aligns every sighting other than the
//! reference observation to the reference's render, the queried one included
//! where it is not the reference, and triangulates the patch again from where
//! they land. Where the reference's render is centred off the pixel, as beside
//! a stronger feature, the whole patch moves off it in every photograph at
//! once. [`anchor`] slides
//! it back across its own plane until its centre in the queried photograph is
//! the pixel again and reads the track there, so every sighting moves by the
//! same in-plane displacement and the reading scores them where they now sit.

use nalgebra::Vector3;

use crate::bench::evaluate::{evaluate_rendering_bitmap, EvaluateError, EvaluateOptions};
use crate::bench::fit::{fit, FitError, FitOptions};
use crate::bench::geometry_search::{search_geometry, GeometrySearchError, GeometrySearchOptions};
use crate::bench::read_failure::ReadFailure;
use crate::bench::stage::{set_stage, StageError};
use crate::bench::steps::{
    add_observation, apply_thresholds, create_cluster, resize_patch, set_verdict, tilt_patch,
    translate_patch_to_pixel, ClusterSeed, ObservationSeed, Viewpoint,
};
use crate::bench::track::{
    EditableTrack, Provenance, StageKind, Thresholds, TrackMeasurement, Verdict,
};
use crate::bench::Bench;
use crate::camera::sampler::RegionPool;
use crate::numeric::median_in_place;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::edited::EditedReconstruction;

use super::{Ctx, FinishOptions, Refusal, RefusalStage, StageRecord, TiltRecord, ViewCamera};

/// One reading of each `in` observation that carries it, leaving out the row
/// the stored bitmap is the render of ([`TrackPayload::reference`]), which
/// scores `1` against its own render and says nothing about agreement.
///
/// [`TrackPayload::reference`]: crate::bench::track::TrackPayload::reference
fn in_readings(track: &EditableTrack, key: fn(&TrackMeasurement) -> Option<f64>) -> Vec<f64> {
    let reference = track.track().and_then(|p| p.reference);
    track
        .observations
        .iter()
        .enumerate()
        .filter(|&(i, o)| o.verdict == Verdict::In && Some(i) != reference)
        .filter_map(|(_, o)| key(o.track.as_ref()?))
        .collect()
}

/// The median blur-matched score against the stored bitmap
/// ([`TrackMeasurement::blur_matched_zncc`], the score the bench's bars judge)
/// over the `in` observations that carry one, the reference observation left
/// out, or negative infinity when none does. The reading
/// [`FinishOptions::min_zncc_median`] gates on, and the one a member's track
/// and a fit are ranked by.
pub(super) fn median_zncc(track: &EditableTrack) -> f64 {
    let mut z = in_readings(track, |m| m.blur_matched_zncc);
    if z.is_empty() {
        f64::NEG_INFINITY
    } else {
        median_in_place(&mut z)
    }
}

/// The median blur-matched middle score against the stored bitmap
/// ([`TrackMeasurement::blur_matched_zncc_middle`]) over the same observations
/// as [`median_zncc`], or `NaN` when none carries one: the figure to set
/// beside it.
pub(super) fn median_zncc_middle(track: &EditableTrack) -> f64 {
    let mut z = in_readings(track, |m| m.blur_matched_zncc_middle);
    if z.is_empty() {
        f64::NAN
    } else {
        median_in_place(&mut z)
    }
}

/// How many observations are `in`.
pub(super) fn in_count(track: &EditableTrack) -> usize {
    track.verdict_counts().0
}

/// A member's own reading of a track: `in` views weighted by the median ZNCC,
/// floored at zero.
pub(super) fn score_track(track: &EditableTrack) -> f64 {
    let z = median_zncc(track);
    if !z.is_finite() {
        return 0.0;
    }
    in_count(track) as f64 * z.max(0.0)
}

/// Whether the track is a bearing.
pub(super) fn at_infinity(track: &EditableTrack) -> bool {
    track.track().is_some_and(|p| p.at_infinity)
}

/// The track's position, when it is a finite point that has one.
pub(super) fn position(track: &EditableTrack) -> Option<Vector3<f64>> {
    if at_infinity(track) {
        return None;
    }
    Some(track.track()?.position?.coords)
}

/// A track-stage reading of observation `o`, `NaN` when it carries none.
fn reading(track: &EditableTrack, o: usize, key: fn(&TrackMeasurement) -> Option<f64>) -> f64 {
    track.observations[o]
        .track
        .as_ref()
        .and_then(key)
        .unwrap_or(f64::NAN)
}

/// How far observation `q`'s keypoint is from `pixel` in its image, seen by
/// one of `cameras`, when it has one.
pub(super) fn query_offset(
    cameras: &[ViewCamera<'_>],
    track: &EditableTrack,
    q: usize,
    pixel: [f64; 2],
) -> Option<f64> {
    let observation = &track.observations[q];
    let kp = observation.track.as_ref()?.keypoint?;
    let camera = &cameras[observation.image as usize];
    let [dx, dy] = camera.pixel_offset(pixel, kp.map(f64::from));
    Some((dx * dx + dy * dy).sqrt())
}

/// The largest projection offset over the `in` views, or infinity when none
/// carries one.
fn max_projection_offset(track: &EditableTrack) -> f64 {
    track
        .observations
        .iter()
        .enumerate()
        .filter(|(_, o)| o.verdict == Verdict::In)
        .map(|(i, _)| reading(track, i, |m| m.projection_offset_px))
        .filter(|v| v.is_finite())
        .reduce(f64::max)
        .unwrap_or(f64::INFINITY)
}

/// Whether an `in` observation has no keypoint, which is the state of a view
/// the moved patch no longer projects into.
fn unplaced(track: &EditableTrack) -> bool {
    track
        .observations
        .iter()
        .any(|o| o.verdict == Verdict::In && o.track.as_ref().and_then(|m| m.keypoint).is_none())
}

/// Read `track` as it stands, with the default reading, rendering its bitmap
/// where the patch stands when it has none
/// ([`evaluate_rendering_bitmap`]): a move of the patch drops the bitmap, and
/// without one no row is scored against it, so the bars, which judge that
/// score, would judge nothing.
pub(super) fn read(
    ctx: &Ctx<'_>,
    track: &EditableTrack,
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    evaluate_rendering_bitmap(
        track,
        ctx.edited,
        ctx.views,
        ctx.pool,
        &EvaluateOptions::default(),
        &FitOptions::default(),
        &progress.silenced(),
    )
    .map(|(t, _)| t)
    .map_err(|e| {
        if let EvaluateError::Photograph(read) = &e {
            ctx.failure.keep(read.clone());
        }
        e.to_string()
    })
}

/// Fit `track` with the default fit.
pub(super) fn fit_track(
    ctx: &Ctx<'_>,
    track: &EditableTrack,
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    fit(
        track,
        ctx.edited,
        ctx.views,
        ctx.pool,
        &FitOptions::default(),
        &progress.silenced(),
    )
    .map(|(t, _)| t)
    .map_err(|e| {
        if let FitError::Photograph(read) = &e {
            ctx.failure.keep(read.clone());
        }
        e.to_string()
    })
}

/// The thresholds' verdicts painted onto the unpinned observations.
pub(super) fn thresholds(track: &EditableTrack) -> EditableTrack {
    apply_thresholds(track).0
}

/// Slide the patch so its centre in observation `q` is `pixel`, then read it.
fn anchor(
    ctx: &Ctx<'_>,
    track: &EditableTrack,
    q: usize,
    pixel: [f64; 2],
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    let (moved, _) =
        translate_patch_to_pixel(track, ctx.edited, Viewpoint::Observation(q), pixel, None)
            .map_err(|e| e.to_string())?;
    read(ctx, &moved, progress)
}

/// `refits` rounds of fit-then-anchor after an anchor, keeping the best
/// reading.
///
/// A round's fit is taken whatever the reading says when the track has an `in`
/// view with no keypoint, because the fit gives it one, and in the first round
/// when `unfitted` says the track holds `in` views no fit has localized yet: a
/// geometry search's candidates, whose keypoints that search found one view at
/// a time against the track as it stood before them. Otherwise a round's fit
/// is taken only when the median ZNCC does not fall. The first anchor's refusal
/// is the call's; a later round's refusal ends the rounds.
pub(super) fn anchored_fit(
    ctx: &Ctx<'_>,
    track: &EditableTrack,
    q: usize,
    pixel: [f64; 2],
    refits: usize,
    unfitted: bool,
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    let mut best = anchor(ctx, track, q, pixel, progress)?;
    for round in 0..refits {
        let Ok(fitted) =
            fit_track(ctx, &best, progress).and_then(|f| anchor(ctx, &f, q, pixel, progress))
        else {
            break;
        };
        let forced = unplaced(&best) || (unfitted && round == 0);
        if !forced && median_zncc(&fitted) < median_zncc(&best) {
            break;
        }
        best = fitted;
    }
    Ok(best)
}

/// A track-stage track from the queried pixel plus `(image, pixel)` sightings.
///
/// Every sighting is set `in`, by hand, and the cluster is upgraded without a
/// cluster reading: the upgrade triangulates the sightings as given and runs
/// the track-stage fit over the patch frame it builds. Observation 0 is the query.
pub(super) fn track_from_sightings(
    ctx: &Ctx<'_>,
    image: u32,
    pixel: [f64; 2],
    radius_px: f64,
    sightings: &[(u32, [f64; 2])],
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    let track = seed_cluster(ctx, image, pixel, radius_px)?;
    upgrade_sightings(
        ctx.edited,
        ctx.views,
        ctx.pool,
        &ctx.failure,
        track,
        sightings,
        progress,
    )
}

/// `track` with each `(image, pixel)` sighting added and set `in` by hand, then
/// upgraded to the track stage without a cluster reading: what
/// [`track_from_sightings`] does after seeding its cluster, for a caller that
/// seeds its own.
pub(crate) fn upgrade_sightings(
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    failure: &ReadFailure,
    mut track: EditableTrack,
    sightings: &[(u32, [f64; 2])],
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    for &(other, px) in sightings {
        let seed = ObservationSeed {
            image: other,
            pixel: px,
            shape: None,
            provenance: Provenance::Sweep,
        };
        let (next, added) = add_observation(&track, &seed).map_err(|e| e.to_string())?;
        track = set_verdict(&next, added.observation, Verdict::In)
            .map_err(|e| e.to_string())?
            .0;
    }
    set_stage(
        &track,
        edited,
        views,
        pool,
        StageKind::Track,
        &FitOptions::default(),
        &progress.silenced(),
    )
    .map(|(t, _)| t)
    .map_err(|e| {
        if let StageError::Fit(FitError::Photograph(read)) = &e {
            failure.keep(read.clone());
        }
        e.to_string()
    })
}

/// A one-sighting cluster at `pixel` in `image`, `radius_px` from the pixel to
/// its edge, with that sighting set `in` by hand.
pub(super) fn seed_cluster(
    ctx: &Ctx<'_>,
    image: u32,
    pixel: [f64; 2],
    radius_px: f64,
) -> Result<EditableTrack, String> {
    let seed = ClusterSeed::from_pixel(image, ctx.image_stem(image), pixel, radius_px);
    seed_cluster_with(&seed, &ctx.thresholds)
}

/// A one-sighting cluster from `seed`, carrying `thresholds`, with that
/// sighting set `in` by hand.
pub(crate) fn seed_cluster_with(
    seed: &ClusterSeed,
    thresholds: &Thresholds,
) -> Result<EditableTrack, String> {
    let (bench, report) = create_cluster(&Bench::new(), seed).map_err(|e| e.to_string())?;
    let mut track = (**bench
        .track(&report.label)
        .expect("the cluster was just put on the bench"))
    .clone();
    track.thresholds = thresholds.clone();
    set_verdict(&track, 0, Verdict::In)
        .map(|(t, _)| t)
        .map_err(|e| e.to_string())
}

/// The patch tilted toward `normal` (flipped to face observation `q`'s camera)
/// and resized to `half`, each only where the step accepts it. A bearing is
/// returned as it is.
pub(super) fn shape_track(
    ctx: &Ctx<'_>,
    track: &EditableTrack,
    q: usize,
    normal: Option<Vector3<f64>>,
    half: Option<f64>,
) -> EditableTrack {
    if at_infinity(track) {
        return track.clone();
    }
    let mut track = track.clone();
    if let (Some(mut normal), Some(p)) = (normal, position(&track)) {
        let to_cam = ctx.cameras[track.observations[q].image as usize].center - p;
        if normal.dot(&to_cam) < 0.0 {
            normal = -normal;
        }
        if let Ok((tilted, _)) = tilt_patch(&track, ctx.edited, normal) {
            track = tilted;
        }
    }
    if let Some(half) = half.filter(|&h| h > 0.0) {
        if let Ok((sized, _)) = resize_patch(&track, ctx.edited, half, None) {
            track = sized;
        }
    }
    track
}

/// The distance-weighted mean normal of the observations near the pixel whose
/// depth is within 15% of `depth`, or `None` when there are none or they
/// cancel.
fn neighbour_normal(
    ctx: &Ctx<'_>,
    image: u32,
    pixel: [f64; 2],
    depth: f64,
    opts: &FinishOptions,
) -> Option<Vector3<f64>> {
    let near: Vec<_> = ctx
        .observations_near(image, pixel, opts.normal_prior_radius_px)
        .into_iter()
        .filter(|o| {
            o.stated_depth()
                .is_some_and(|d| (d / depth - 1.0).abs() < 0.15)
        })
        .take(opts.normal_prior_k)
        .collect();
    if near.is_empty() {
        return None;
    }
    let n: Vector3<f64> = near.iter().map(|o| o.normal / (1.0 + o.distance_px)).sum();
    let norm = n.norm();
    (norm > 1e-9).then(|| n / norm)
}

/// Turn out the views that disagree with the track's own geometry and refit,
/// for up to `clean_rounds` rounds.
fn clean(
    ctx: &Ctx<'_>,
    mut track: EditableTrack,
    q: usize,
    pixel: [f64; 2],
    opts: &FinishOptions,
    stages: &mut Vec<StageRecord>,
    progress: &Progress<'_>,
) -> EditableTrack {
    let mut removed = Vec::new();
    for _ in 0..opts.clean_rounds {
        let worst: Vec<usize> = (0..track.observations.len())
            .filter(|&i| i != q && track.observations[i].verdict == Verdict::In)
            .filter(|&i| {
                reading(&track, i, |m| m.seed_shift_px) > opts.clean_max_shift_px
                    || reading(&track, i, |m| m.projection_offset_px) > opts.clean_max_projection_px
            })
            .collect();
        if worst.is_empty() {
            break;
        }
        for &i in &worst {
            if let Ok((next, _)) = set_verdict(&track, i, Verdict::Out) {
                track = next;
            }
            removed.push(track.observations[i].image);
        }
        if in_count(&track) < 2 {
            break;
        }
        match anchored_fit(ctx, &track, q, pixel, opts.anchor_refits, false, progress) {
            Ok(next) => track = next,
            Err(_) => break,
        }
    }
    stages.push(StageRecord::Clean {
        removed_images: removed,
    });
    track
}

/// Anchor, tilt toward the neighbours' normal, grow by the geometry search,
/// clean and gate a track-stage `track` whose observation `q` is the query.
pub(super) fn finish(
    ctx: &Ctx<'_>,
    track: EditableTrack,
    q: usize,
    pixel: [f64; 2],
    opts: &FinishOptions,
    stages: &mut Vec<StageRecord>,
    progress: &Progress<'_>,
) -> Result<EditableTrack, Refusal> {
    let mut track = anchored_fit(ctx, &track, q, pixel, opts.anchor_refits, false, progress)
        .map_err(|e| Refusal::new(RefusalStage::Anchor, e))?;
    track = thresholds(&track);
    stages.push(StageRecord::Anchor {
        in_views: in_count(&track),
        zncc_median: median_zncc(&track),
    });

    if opts.normal_prior && !at_infinity(&track) {
        let image = track.observations[q].image;
        let depth = position(&track).map(|p| ctx.cameras[image as usize].depth(&p));
        let normal = depth
            .filter(|&d| d > 0.0)
            .and_then(|d| neighbour_normal(ctx, image, pixel, d, opts));
        if let Some(normal) = normal {
            let before = median_zncc(&track);
            let tilted = shape_track(ctx, &track, q, Some(normal), None);
            let record = anchored_fit(ctx, &tilted, q, pixel, opts.anchor_refits, false, progress)
                .map(|t| {
                    let t = thresholds(&t);
                    let after = median_zncc(&t);
                    let kept = after >= before - opts.normal_prior_tolerance;
                    if kept {
                        track = t;
                    }
                    TiltRecord {
                        degrees: None,
                        stopped: false,
                        zncc_before: before,
                        zncc_after: after,
                        kept,
                    }
                });
            stages.push(StageRecord::NormalPrior(record));
        }
    }

    if opts.geometry_search && in_count(&track) >= 2 {
        let grown = search_geometry(
            &track,
            q,
            ctx.edited,
            ctx.views,
            ctx.pool,
            &GeometrySearchOptions::default(),
            &progress.silenced(),
        )
        .map_err(|e| {
            if let GeometrySearchError::Photograph(read) = &e {
                ctx.failure.keep(read.clone());
            }
            e.to_string()
        })
        .and_then(|(grown, report)| {
            let found = (report.added(), report.self_agreement);
            if report.added() == 0 {
                return Ok((None, found));
            }
            let grown = thresholds(&read(ctx, &grown, progress)?);
            let grown = anchored_fit(ctx, &grown, q, pixel, opts.anchor_refits, true, progress)?;
            Ok((Some(grown), found))
        });
        match grown {
            Ok((grown, found)) => {
                stages.push(StageRecord::GeometrySearch(Ok(found)));
                if let Some(grown) = grown {
                    track = grown;
                }
            }
            Err(e) => stages.push(StageRecord::GeometrySearch(Err(e))),
        }
    }

    track = thresholds(&track);
    if opts.clean {
        track = clean(ctx, track, q, pixel, opts, stages, progress);
    }
    gate(ctx, track, q, pixel, opts, stages)
}

/// The final gates: the queried sighting `in` and on the pixel, enough views,
/// a good median ZNCC, and every view near the point's projection.
fn gate(
    ctx: &Ctx<'_>,
    track: EditableTrack,
    q: usize,
    pixel: [f64; 2],
    opts: &FinishOptions,
    stages: &mut Vec<StageRecord>,
) -> Result<EditableTrack, Refusal> {
    let offset = query_offset(&ctx.cameras, &track, q, pixel);
    let n_in = in_count(&track);
    let zncc = median_zncc(&track);
    let zncc_middle = median_zncc_middle(&track);
    let mut record = |worst: Option<f64>| {
        stages.push(StageRecord::Final {
            in_views: n_in,
            zncc_median: zncc,
            zncc_middle_median: zncc_middle,
            query_offset_px: offset,
            max_projection_offset_px: worst,
        })
    };
    let refuse = |reason: String| Err(Refusal::new(RefusalStage::Gate, reason));
    if track.observations[q].verdict != Verdict::In {
        record(None);
        return refuse("the queried sighting did not survive the final thresholds".into());
    }
    match offset {
        Some(d) if d <= opts.max_query_offset_px => {}
        _ => {
            record(None);
            return refuse(format!(
                "the fitted sighting sits {:.1} px from the pixel asked about (bar {:.1} px)",
                offset.unwrap_or(f64::NAN),
                opts.max_query_offset_px
            ));
        }
    }
    if n_in < opts.min_in_views {
        record(None);
        return refuse(format!(
            "only {n_in} views kept (bar {})",
            opts.min_in_views
        ));
    }
    if zncc < opts.min_zncc_median {
        record(None);
        return refuse(format!(
            "median ZNCC {zncc:.3} is under {}",
            opts.min_zncc_median
        ));
    }
    let worst = max_projection_offset(&track);
    record(Some(worst));
    if worst > opts.max_projection_offset_px {
        return refuse(format!(
            "a kept view sits {worst:.1} px from the point's projection (bar {:.1} px)",
            opts.max_projection_offset_px
        ));
    }
    Ok(track)
}
