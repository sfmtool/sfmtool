// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where a descriptor search's candidate is placed: a warp a few texels off
//! ends on the patch, the search starts from the projection where the warp's
//! place is within reach of it and from the warp's place where it is not or
//! where the first search finds nothing, a candidate found from neither keeps
//! the warp's place, a track that gives nothing to align to and one at the
//! cluster stage are left as they were, and the same holds of a bearing.
//!
//! The scene is that of the geometry search's placement tests, where a texel
//! is about a source pixel. Each search's report is written out here with the
//! place the warp gives chosen by the test, since the index query that would
//! make it is tested with `search` itself and reads no photograph.

use super::geometry_search_placement::{
    distance, four_cameras, normal, observed, track_on, CANDIDATE, FOCAL, HALF,
};
use super::textured_scene::{camera, centres, plane, texture, DISTANCE};
use super::*;
use crate::camera::CameraModel;

/// `track` grown by one candidate per entry of `warped`, an image and the
/// place its warp gives, and the report of the search from observation 0 that
/// added them.
fn searched(track: &EditableTrack, warped: &[(usize, [f64; 2])]) -> (EditableTrack, SearchReport) {
    let from = &track.observations[0];
    let shape = from.shape().unwrap_or([[1.0, 0.0], [0.0, 1.0]]);
    let mut grown = track.clone();
    let mut matches = Vec::new();
    for &(image, pixel) in warped {
        let (next, _) = add_observation(
            &grown,
            &ObservationSeed {
                image: image as u32,
                pixel,
                shape: Some(shape),
                provenance: Provenance::Search { inliers: 20 },
            },
        )
        .expect("a candidate");
        grown = next;
        matches.push(SearchMatch {
            image: image as u32,
            inliers: 20,
            correspondences: 20,
            affine: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            pixel,
            found: Found::Added {
                observation: grown.observations.len() - 1,
            },
            placement: None,
        });
    }
    let report = SearchReport {
        observation: 0,
        observation_count: track.observations.len(),
        image: from.image,
        center: from.site().expect("a place"),
        constellation: 20,
        matches,
    };
    (grown, report)
}

/// Place the candidate whose warp gives `warp` in [`CANDIDATE`], and check what
/// holds of every placement: the other observations are as they were, and the
/// candidate keeps its shape, its verdict and its provenance and has no
/// reading.
fn place(
    scene: &Scene,
    edited: &EditedReconstruction,
    track: &EditableTrack,
    warp: [f64; 2],
) -> (EditableTrack, SearchReport) {
    let (grown, report) = searched(track, &[(CANDIDATE, warp)]);
    let (placed, report) = place_search_candidates(
        &grown,
        &report,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &Progress::none(),
    )
    .expect("the candidates are placed");
    let held = track.observations.len();
    assert_eq!(placed.observations[..held], track.observations[..]);
    let (before, after) = (&grown.observations[held], &placed.observations[held]);
    assert_eq!(after.shape(), before.shape());
    assert_eq!(
        (after.image, after.provenance, after.verdict, after.pinned),
        (
            before.image,
            before.provenance,
            before.verdict,
            before.pinned
        )
    );
    assert!(after.track.as_ref().unwrap().plain_zncc.is_none());
    assert_eq!(report.matches[0].pixel, warp, "the warp's place is kept");
    (placed, report)
}

/// The start, place and move of the report's one candidate, which was found
/// and stands there.
fn found(placed: &EditableTrack, report: &SearchReport) -> (SearchStart, [f64; 2], f64) {
    let Some(SearchPlacement::Found {
        start,
        pixel,
        moved_px,
    }) = report.matches[0].placement
    else {
        panic!("not found: {:?}", report.matches[0].placement);
    };
    let row = placed.observations.last().unwrap();
    assert!(distance(row.site().unwrap(), pixel) < 1e-4);
    assert_eq!(row.cluster.as_ref().unwrap().best_position(), pixel);
    (start, pixel, moved_px)
}

/// `at` moved by `dx` and `dy` px.
fn off(at: [f64; 2], dx: f64, dy: f64) -> [f64; 2] {
    [at[0] + dx, at[1] + dy]
}

#[test]
fn a_warp_a_few_texels_off_is_placed_from_the_projection_or_from_the_warp() {
    // The camera's pose is right and the warp is 4 px off: the two places are
    // within the 6 texels searched, so the search starts from the projection.
    let mut scene = four_cameras(2.0);
    let shown_at = scene.project(CANDIDATE, WORLD);
    let (edited, track) = observed(&scene);
    let warp = off(shown_at, 3.0, -2.5);
    let (placed, report) = place(&scene, &edited, &track, warp);
    let (start, pixel, moved_px) = found(&placed, &report);
    assert_eq!(start, SearchStart::Projection);
    let error = distance(pixel, shown_at);
    assert!(error < 0.5, "{error} px from where the image shows it");
    assert!((3.0..5.0).contains(&moved_px), "moved {moved_px} texels");
    assert_eq!((report.moved(), report.not_found()), (1, 0));
    assert_eq!(report.largest_move_px(), moved_px);
    let sentence = report.to_string();
    let expected = format!("1 candidate added, 1 moved {moved_px:.1} texels");
    assert!(sentence.ends_with(&expected), "{sentence}");

    // Turned by 16 px, the camera's projection is out of the warp's reach, and
    // the search starts from the warp's place. The photograph is the same, so
    // the place found is.
    scene.misplace_camera(CANDIDATE, 16.0 / FOCAL, 0.0);
    let (edited, track) = observed(&scene);
    let (placed, report) = place(&scene, &edited, &track, warp);
    let (start, pixel, _) = found(&placed, &report);
    assert_eq!(start, SearchStart::Warp);
    let error = distance(pixel, shown_at);
    assert!(error < 0.5, "{error} px from where the image shows it");
}

#[test]
fn a_search_from_the_projection_that_finds_nothing_is_asked_again_from_the_warp() {
    // The camera is turned by 8 px and the warp is 3 px off toward the
    // projection: 5 px from it, so the first search starts there, and the
    // patch is 8 px away, outside the 6 texels it looks.
    let mut scene = four_cameras(2.0);
    let shown_at = scene.project(CANDIDATE, WORLD);
    scene.misplace_camera(CANDIDATE, 8.0 / FOCAL, 0.0);
    let projected = scene.project(CANDIDATE, WORLD);
    let away = distance(projected, shown_at);
    assert!((7.0..9.0).contains(&away), "test setup: {away} px");
    let step = 3.0 / away;
    let warp = off(
        shown_at,
        (projected[0] - shown_at[0]) * step,
        (projected[1] - shown_at[1]) * step,
    );
    assert!(distance(warp, projected) < 5.5, "test setup");
    let (edited, track) = observed(&scene);
    let (placed, report) = place(&scene, &edited, &track, warp);
    let (start, pixel, _) = found(&placed, &report);
    assert_eq!(start, SearchStart::Warp);
    let error = distance(pixel, shown_at);
    assert!(error < 0.5, "{error} px from where the image shows it");
}

#[test]
fn a_candidate_found_from_neither_start_keeps_the_warp_s_place() {
    // Camera and warp are off by 6.8 px in the same direction, so both
    // searches have their best match on the edge nearest the patch.
    let mut scene = four_cameras(2.0);
    scene.misplace_camera(CANDIDATE, 6.8 / FOCAL, 0.0);
    let warp = scene.project(CANDIDATE, WORLD);
    let (edited, mut track) = observed(&scene);
    let (placed, report) = place(&scene, &edited, &track, warp);
    assert_eq!(report.matches[0].placement, Some(SearchPlacement::NotFound));
    assert_eq!(
        placed.observations[3].track.as_ref().unwrap().keypoint,
        Some(warp.map(|x| x as f32))
    );
    assert_eq!(
        (report.added(), report.moved(), report.not_found()),
        (1, 0, 1)
    );
    assert_eq!(report.largest_move_px(), 0.0);
    let sentence = report.to_string();
    assert!(
        sentence.ends_with("1 candidate added, 1 not found near the matched place"),
        "{sentence}"
    );

    // The reach is the track's own shift bar: at 9 texels it is found.
    track.thresholds.max_shift_px = 9.0;
    let (placed, report) = place(&scene, &edited, &track, warp);
    assert!(found(&placed, &report).2 > 6.0);
}

#[test]
fn a_camera_the_patch_faces_away_from_is_not_searched() {
    // The fourth camera is straight behind the plane, and a rendering of the
    // patch from there is its mirror image.
    let mut centers = centres(normal(), 25.0, &[0.0, 90.0, 180.0], DISTANCE);
    let behind = WORLD.coords - normal() * DISTANCE;
    centers.push([behind.x, behind.y, behind.z]);
    let scene = Scene::looking_at(&centers, WORLD, camera(), plane(normal(), 30.0, 2.0));
    let (edited, track) = observed(&scene);
    // Near the projection, and out of its reach.
    for dx in [2.0, 20.0] {
        let warp = off(scene.project(CANDIDATE, WORLD), dx, 0.0);
        let (_, report) = place(&scene, &edited, &track, warp);
        assert_eq!(report.matches[0].placement, Some(SearchPlacement::NotFound));
    }
}

#[test]
fn a_centre_that_projects_outside_the_photograph_is_searched_from_the_warp() {
    // Turned by 0.45 rad, the camera projects the patch's centre left of the
    // photograph, which shows the patch where it did.
    let mut scene = four_cameras(2.0);
    let shown_at = scene.project(CANDIDATE, WORLD);
    scene.misplace_camera(CANDIDATE, 0.45, 0.0);
    let projected = scene.project(CANDIDATE, WORLD);
    assert!(projected[0] < -5.0, "test setup: {projected:?}");
    let (edited, track) = observed(&scene);
    let (placed, report) = place(&scene, &edited, &track, off(shown_at, 3.0, -2.5));
    let (start, pixel, _) = found(&placed, &report);
    assert_eq!(start, SearchStart::Warp);
    let error = distance(pixel, shown_at);
    assert!(error < 0.5, "{error} px from where the image shows it");
}

#[test]
fn a_camera_with_the_centre_behind_it_is_not_searched() {
    // Turned by 95 degrees either way, the camera has the patch's centre
    // behind it, and a warp's place on the side it turned from is under 90
    // degrees from the centre's direction.
    for (degrees, warp) in [(95.0_f64, [5.0, 130.0]), (-95.0, [155.0, 100.0])] {
        let mut scene = four_cameras(2.0);
        scene.misplace_camera(CANDIDATE, degrees.to_radians(), 0.0);
        let (edited, track) = observed(&scene);
        let (placed, report) = place(&scene, &edited, &track, warp);
        assert_eq!(report.matches[0].placement, Some(SearchPlacement::NotFound));
        assert_eq!(placed.observations[3].site(), Some(warp));
    }
}

#[test]
fn nothing_is_placed_at_the_cluster_stage_or_with_nothing_to_align_to() {
    // Every camera's principal point is 7 px from the right edge, so each
    // photograph cuts the patch off.
    let mut cut = camera();
    let CameraModel::Pinhole {
        principal_point_x, ..
    } = &mut cut.model
    else {
        panic!("a pinhole");
    };
    *principal_point_x = f64::from(cut.width) - 7.0;
    let centers = centres(normal(), 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE);
    let scene = Scene::looking_at(&centers, WORLD, cut, plane(normal(), 30.0, 2.0));
    let (edited, track) = observed(&scene);
    let warp = off(scene.project(CANDIDATE, WORLD), 2.0, 0.0);
    let (grown, before) = searched(&track, &[(CANDIDATE, warp)]);
    assert_eq!(search_placement_images(&grown, &before), [0, 1, 2, 3]);
    let (placed, report) = place(&scene, &edited, &track, warp);
    assert_eq!((&placed, &report), (&grown, &before));

    // The same track with its patch dropped to the cluster stage: no
    // photograph is asked for, and none is read.
    let mut cluster = grown.clone();
    cluster.stage = Stage::Cluster(ClusterPayload::default());
    assert!(search_placement_images(&cluster, &before).is_empty());
    let (placed, report) = place_search_candidates(
        &cluster,
        &before,
        &edited,
        &[],
        &RegionPool::for_kernel_call(),
        &Progress::none(),
    )
    .expect("nothing to place");
    assert_eq!((&placed, &report), (&cluster, &before));
}

#[test]
fn a_bearing_s_candidate_is_placed_from_either_start() {
    // Four cameras 0.05 apart look at a textured plane 400 away along the
    // bearing the point is.
    let far = 400.0;
    let centers: Vec<[f64; 3]> = (0..4).map(|k| [f64::from(k) * 0.05, 0.0, 0.0]).collect();
    let mut scene = Scene::looking_at(
        &centers,
        Point3::new(0.0, 0.0, far),
        camera(),
        |c: [f64; 3], d: [f64; 3]| {
            let t = (far - c[2]) / d[2];
            128.0 + texture(c[0] + d[0] * t, c[1] + d[1] * t, 30.0, far / DISTANCE)
        },
    );
    let direction = Point3::new(0.0, 0.0, 1.0);
    let shown_at = scene.project_homogeneous(CANDIDATE, direction, 0.0);
    let warp = off(shown_at, 3.0, -2.5);
    let patch = OrientedPatch::from_infinity_direction(
        direction,
        Vector3::new(0.0, 1.0, 0.0),
        [HALF / DISTANCE, HALF / DISTANCE],
    );
    for expected in [SearchStart::Projection, SearchStart::Warp] {
        let (edited, track) = track_on(&scene, direction, 0.0, &patch);
        assert_eq!(track.track().unwrap().patch_frame.as_ref().unwrap().w, 0.0);
        let (placed, report) = place(&scene, &edited, &track, warp);
        let (start, pixel, moved_px) = found(&placed, &report);
        assert_eq!(start, expected);
        let error = distance(pixel, shown_at);
        assert!(error < 0.5, "{error} px from where the image shows it");
        assert!((3.0..5.0).contains(&moved_px), "moved {moved_px} texels");
        scene.misplace_camera(CANDIDATE, 16.0 / FOCAL, 0.0);
    }
}

#[test]
fn a_report_or_views_that_do_not_fit_the_track_are_refused_and_a_cancel_stops_it() {
    let scene = four_cameras(2.0);
    let (edited, track) = observed(&scene);
    let warp = scene.project(CANDIDATE, WORLD);
    let (grown, report) = searched(&track, &[(CANDIDATE, warp)]);
    let views = scene.views();
    let run = |track: &EditableTrack, count: usize, progress: &Progress<'_>| {
        place_search_candidates(
            track,
            &report,
            &edited,
            &views[..count],
            &RegionPool::for_kernel_call(),
            progress,
        )
        .map(|_| ())
    };
    // The track before the search does not hold the candidate.
    assert_eq!(
        run(&track, 4, &Progress::none()),
        Err(SearchError::NoSuchObservation {
            observation: 3,
            observation_count: 3
        })
    );
    assert_eq!(
        run(&grown, 3, &Progress::none()),
        Err(SearchError::NoSuchImage {
            image: 3,
            view_count: 3
        })
    );
    let stop = std::sync::atomic::AtomicBool::new(true);
    assert_eq!(
        run(&grown, 4, &Progress::none().cancelled_by(&stop)),
        Err(SearchError::Cancelled)
    );
}
