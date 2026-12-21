// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use crate::camera::{PhotographCache, PhotographCacheOptions};
use crate::progress::Progress;
use crate::SfmrReconstruction;

use super::{render_display_patch_bitmaps, render_patch_bitmap_column};

/// The Seoul bull ground truth: patch frames and inline keypoints, no bitmap
/// column, and its 17 photographs checked in beside it.
fn seoul_bull() -> SfmrReconstruction {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
    );
    SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads")
}

/// A render reads every photograph through the cache it is given, and a second
/// render through the same cache decodes nothing and draws the same column. A
/// cache that keeps nothing draws it too.
#[test]
fn a_second_render_reads_its_photographs_from_the_cache() {
    let recon = seoul_bull();
    assert!(recon.point_set.patch_bitmaps_y_x_rgba.is_none());
    let n = recon.image_count();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });

    let first = render_display_patch_bitmaps(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable");
    assert_eq!(first.shape()[0], recon.point_count());
    let decoded = cache.stats();
    assert!(
        recon
            .image_set
            .images
            .iter()
            .all(|image| cache.peek(&recon.workspace_dir.join(&image.name)).is_some()),
        "every photograph stays decoded"
    );
    assert_eq!(decoded.misses as usize, n);

    let second = render_display_patch_bitmaps(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable");
    assert_eq!(
        cache.stats().misses,
        decoded.misses,
        "the second render decoded nothing"
    );
    assert_eq!(first, second, "the same pixels, the same column");

    let uncached = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 0,
        ..Default::default()
    });
    let third = render_display_patch_bitmaps(
        &recon,
        &uncached,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable");
    assert_eq!(
        first, third,
        "a cache that keeps nothing draws the same column"
    );
    assert_eq!(uncached.stats().tiles, 0);
}

/// With no photograph readable there is nothing to draw, and a photograph that
/// is not the size its camera says counts as unreadable.
#[test]
fn a_render_with_no_usable_photograph_draws_nothing() {
    let mut recon = seoul_bull();
    recon.workspace_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("no-such-workspace");
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let rendered = render_display_patch_bitmaps(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled");
    assert!(rendered.is_none(), "no photograph was readable");

    let mut resized = seoul_bull();
    for camera in &mut resized.image_set.cameras {
        camera.width += 1;
    }
    let rendered = render_display_patch_bitmaps(
        &resized,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled");
    assert!(
        rendered.is_none(),
        "photographs of the wrong size were sampled"
    );
}

/// The column form draws the same bitmaps and names, for each row that is a
/// reference view's render, the observation in that point's track whose
/// image it was rendered from; the ground truth's well-seen points have one.
#[test]
fn the_column_names_each_rows_reference_observation() {
    let recon = seoul_bull();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let column = render_patch_bitmap_column(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable");
    let display = render_display_patch_bitmaps(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable");
    assert_eq!(column.bitmaps, display);
    assert_eq!(column.reference_observations.len(), recon.point_count());
    let counts = &recon.point_set.observation_counts;
    let mut picked = 0;
    for (point, &k) in column.reference_observations.iter().enumerate() {
        if k >= 0 {
            assert!((k as u32) < counts[point], "point {point}: {k}");
            picked += 1;
        }
    }
    assert!(
        picked * 2 > recon.point_count(),
        "most points pick a reference view, {picked} of {}",
        recon.point_count()
    );
}

/// With some images' views missing, each point's reference still names the
/// observation within its own track, not its place among the views that were
/// to hand: the observation a render over just those views picks.
#[test]
fn a_missing_view_leaves_each_reference_naming_its_own_observation() {
    use crate::geometry::RigidTransform;
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::normal_refine::ProjectedImage;
    use crate::patch::stored_bitmap::{
        render_patch_bitmap, render_patch_cloud_bitmaps, UnreferencedPoints,
    };
    use crate::patch::PatchCloud;

    let recon = seoul_bull();
    let images = &recon.image_set.images;
    let paths: Vec<PathBuf> = images
        .iter()
        .map(|i| recon.workspace_dir.join(&i.name))
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let (found, _) = cache
        .get_many(&refs, &Progress::none())
        .expect("not cancelled");
    let sources: Vec<_> = found
        .into_iter()
        .map(|p| p.expect("every photograph is checked in"))
        .collect();
    let poses: Vec<RigidTransform> = images
        .iter()
        .map(|image| {
            let q = image.quaternion_wxyz;
            let t = image.translation_xyz;
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect();
    let dropped = [0usize, 3, 7];
    let views: Vec<Option<ProjectedImage<'_>>> = (0..images.len())
        .map(|i| {
            (!dropped.contains(&i)).then(|| ProjectedImage {
                camera: &recon.image_set.cameras[images[i].camera_index as usize],
                cam_from_world: &poses[i],
                source: &sources[i],
            })
        })
        .collect();
    let present: Vec<ProjectedImage<'_>> = views.iter().flatten().copied().collect();
    let mut slot = vec![None; views.len()];
    let mut next = 0u32;
    for (i, view) in views.iter().enumerate() {
        if view.is_some() {
            slot[i] = Some(next);
            next += 1;
        }
    }

    let cloud = PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .expect("the file has patch frames");
    let params = KeypointSubpixelParams::default();
    let column = render_patch_cloud_bitmaps(
        &cloud,
        &recon,
        &views,
        crate::camera::sampler::test_pool(),
        &params,
        UnreferencedPoints::Pick,
        &Progress::none(),
    )
    .expect("not cancelled");

    let offsets = &recon.point_set.observation_offsets;
    let tracks = &recon.point_set.tracks;
    let keypoints_xy = recon.keypoints_xy().expect("inline keypoints");
    let mut checked = 0;
    for (patch, &pid) in cloud.patches.iter().zip(&cloud.point_indexes) {
        let p = pid as usize;
        let range = offsets[p]..offsets[p + 1];
        // Only a track with a missing view before some kept one tells the
        // two indexings apart.
        if !range
            .clone()
            .any(|j| dropped.contains(&(tracks[j].image_index as usize)))
        {
            continue;
        }
        let kept: Vec<usize> = range
            .filter(|&j| slot[tracks[j].image_index as usize].is_some())
            .collect();
        let patch_views: Vec<u32> = kept
            .iter()
            .map(|&j| slot[tracks[j].image_index as usize].unwrap())
            .collect();
        let keypoints: Vec<[f64; 2]> = kept
            .iter()
            .map(|&j| {
                [
                    f64::from(keypoints_xy[[j, 0]]),
                    f64::from(keypoints_xy[[j, 1]]),
                ]
            })
            .collect();
        let rendered = render_patch_bitmap(
            patch,
            &present,
            crate::camera::sampler::test_pool(),
            &patch_views,
            &keypoints,
            |_| None,
            &params,
            &Progress::none(),
        )
        .unwrap();
        let want = rendered.map_or(-1, |b| (kept[b.reference] - offsets[p]) as i32);
        assert_eq!(column.reference_observations[p], want, "point {p}");
        if want >= 0 && kept[0] > offsets[p] {
            checked += 1;
        }
        if checked >= 20 {
            break;
        }
    }
    assert!(checked > 0, "no track had a missing view before its pick");
}

/// The render reads the reconstruction's references: a point with a stored
/// reference is rendered from that observation and keeps it, so storing the
/// rule's picks and rendering again draws the same column, and storing other
/// observations draws their tiles under those references. Only a point at
/// `-1` gets the rule's pick.
#[test]
fn a_stored_reference_is_rendered_from_and_kept() {
    let mut recon = seoul_bull();
    let count = recon.point_count();
    recon.point_set.reference_observations =
        Some(vec![sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION; count]);
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let render = |recon: &SfmrReconstruction| {
        render_patch_bitmap_column(
            recon,
            &cache,
            crate::camera::sampler::test_pool(),
            &Progress::none(),
        )
        .expect("not cancelled")
        .expect("the photographs are readable")
    };
    let picked = render(&recon);

    // The rule's picks, stored and rendered again: the same column.
    recon.point_set.reference_observations = Some(picked.reference_observations.clone());
    let again = render(&recon);
    assert_eq!(again.reference_observations, picked.reference_observations);
    assert_eq!(again.bitmaps, picked.bitmaps);

    // Another observation for every point that picked one, and -1 for half
    // of the rest of the points with a pick: the stored ones come back as
    // they are, the -1 ones come back with the rule's pick.
    let counts = recon.point_set.observation_counts.clone();
    let mut stored = picked.reference_observations.clone();
    let mut moved = 0;
    for (p, r) in stored.iter_mut().enumerate() {
        if *r < 0 {
            continue;
        }
        if p % 2 == 0 {
            *r = NO_REFERENCE;
        } else {
            *r = (*r + 1) % counts[p] as i32;
            moved += 1;
        }
    }
    assert!(moved > 0);
    recon.point_set.reference_observations = Some(stored.clone());
    let shifted = render(&recon);
    let row_len = shifted.bitmaps.len() / count;
    let flat_shifted = shifted.bitmaps.as_slice().unwrap();
    let flat_picked = picked.bitmaps.as_slice().unwrap();
    let mut differs = 0;
    for (p, &want) in stored.iter().enumerate() {
        let rows = p * row_len..(p + 1) * row_len;
        if want >= 0 {
            assert_eq!(shifted.reference_observations[p], want, "point {p}");
            differs += usize::from(flat_shifted[rows.clone()] != flat_picked[rows]);
        } else {
            assert_eq!(
                shifted.reference_observations[p], picked.reference_observations[p],
                "point {p}"
            );
            assert_eq!(flat_shifted[rows.clone()], flat_picked[rows], "point {p}");
        }
    }
    assert!(
        differs * 2 > moved,
        "most moved references draw another tile: {differs} of {moved}"
    );
}

/// A point at `-1` whose every view sees its patch from behind has no eligible
/// view, so the whole-cloud render gives it a zero row and keeps `-1`, while
/// every other point renders as before.
#[test]
fn a_point_with_no_eligible_view_gets_a_zero_row_and_no_reference() {
    let mut recon = seoul_bull();
    let count = recon.point_count();
    recon.point_set.reference_observations = Some(vec![NO_REFERENCE; count]);
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let render = |recon: &SfmrReconstruction| {
        render_patch_bitmap_column(
            recon,
            &cache,
            crate::camera::sampler::test_pool(),
            &Progress::none(),
        )
        .expect("not cancelled")
        .expect("the photographs are readable")
    };
    let before = render(&recon);
    let p = before
        .reference_observations
        .iter()
        .position(|&r| r >= 0)
        .expect("some point has a pick");

    // Turn point `p`'s patch to face away from every camera that sees it:
    // negating `v` negates the normal `u × v`.
    let v = recon
        .point_set
        .patch_v_halfvec_xyz
        .as_mut()
        .expect("the ground truth has patch frames");
    for k in 0..3 {
        v[[p, k]] = -v[[p, k]];
    }
    let after = render(&recon);
    assert_eq!(after.reference_observations[p], NO_REFERENCE);
    let row_len = after.bitmaps.len() / count;
    let flat_after = after.bitmaps.as_slice().unwrap();
    let flat_before = before.bitmaps.as_slice().unwrap();
    let row = p * row_len..(p + 1) * row_len;
    assert!(flat_before[row.clone()].iter().any(|&b| b != 0));
    assert!(flat_after[row].iter().all(|&b| b == 0), "a zero row");
    for q in (0..count).filter(|&q| q != p) {
        assert_eq!(
            after.reference_observations[q], before.reference_observations[q],
            "point {q}"
        );
    }
}

const NO_REFERENCE: i32 = sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION;

/// The column form of [`render_patch_cloud_bitmaps`] with references stored,
/// and with photographs missing. A point whose stored reference is in a
/// missing image gets a zero row and keeps that reference rather than a render
/// of another observation; with [`UnreferencedPoints::Skip`] a point at `-1`
/// gets a zero row and stays `-1`; a point with a zero patch frame has no
/// patch in the cloud, gets a zero row, and keeps its reference.
///
/// [`render_patch_cloud_bitmaps`]: crate::patch::stored_bitmap::render_patch_cloud_bitmaps
/// [`UnreferencedPoints::Skip`]: crate::patch::stored_bitmap::UnreferencedPoints::Skip
#[test]
fn stored_references_survive_missing_views_skipped_points_and_zero_frames() {
    use crate::geometry::RigidTransform;
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::normal_refine::ProjectedImage;
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};
    use crate::patch::PatchCloud;
    use sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION;

    let mut recon = seoul_bull();
    let count = recon.point_count();
    let images = &recon.image_set.images;
    let paths: Vec<PathBuf> = images
        .iter()
        .map(|i| recon.workspace_dir.join(&i.name))
        .collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let (found, _) = cache
        .get_many(&refs, &Progress::none())
        .expect("not cancelled");
    let sources: Vec<_> = found
        .into_iter()
        .map(|p| p.expect("every photograph is checked in"))
        .collect();
    let poses: Vec<RigidTransform> = images
        .iter()
        .map(|image| {
            let q = image.quaternion_wxyz;
            let t = image.translation_xyz;
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect();

    // Every even point names its first observation; every odd point is -1.
    let stored: Vec<i32> = (0..count)
        .map(|p| {
            if p % 2 == 0 {
                0
            } else {
                NO_REFERENCE_OBSERVATION
            }
        })
        .collect();
    recon.point_set.reference_observations = Some(stored.clone());
    // Point 0 loses its patch frame.
    for half in [
        recon.point_set.patch_u_halfvec_xyz.as_mut(),
        recon.point_set.patch_v_halfvec_xyz.as_mut(),
    ] {
        half.expect("the file has patch frames")
            .row_mut(0)
            .fill(0.0);
    }
    let cloud = PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .expect("the file has patch frames");
    assert!(
        !cloud.point_indexes.contains(&0),
        "a zero frame is no patch"
    );

    let dropped = [0usize, 3, 7];
    let images = &recon.image_set.images;
    let views: Vec<Option<ProjectedImage<'_>>> = (0..images.len())
        .map(|i| {
            (!dropped.contains(&i)).then(|| ProjectedImage {
                camera: &recon.image_set.cameras[images[i].camera_index as usize],
                cam_from_world: &poses[i],
                source: &sources[i],
            })
        })
        .collect();
    let column = render_patch_cloud_bitmaps(
        &cloud,
        &recon,
        &views,
        crate::camera::sampler::test_pool(),
        &KeypointSubpixelParams::default(),
        UnreferencedPoints::Skip,
        &Progress::none(),
    )
    .expect("not cancelled");

    assert_eq!(
        column.reference_observations, stored,
        "every reference kept"
    );
    let tracks = &recon.point_set.tracks;
    let offsets = &recon.point_set.observation_offsets;
    let blank = |p: usize| {
        column
            .bitmaps
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .all(|&v| v == 0)
    };
    assert!(blank(0), "a point with no patch has no bitmap");
    let (mut missing, mut rendered) = (0, 0);
    for &pid in &cloud.point_indexes {
        let p = pid as usize;
        if p % 2 == 1 {
            assert!(blank(p), "a skipped point {p} has no bitmap");
        } else if dropped.contains(&(tracks[offsets[p]].image_index as usize)) {
            assert!(blank(p), "point {p}'s reference photograph is missing");
            missing += 1;
        } else if !blank(p) {
            rendered += 1;
        }
    }
    assert!(
        missing > 0 && rendered > 0,
        "{missing} missing, {rendered} rendered"
    );
}

/// A photograph whose file is removed after the render's read phase decoded
/// it, and whose tiles the cache has evicted since, fails the render with
/// `NotFound`, naming the file, rather than be left out of it.
#[test]
fn a_photograph_removed_after_its_tiles_were_evicted_fails_the_render() {
    use crate::camera::PhotographReadError;
    use crate::progress::Event;

    let mut recon = seoul_bull();
    let dir = tempfile::tempdir().unwrap();
    let paths: Vec<PathBuf> = recon
        .image_set
        .images
        .iter()
        .map(|image| {
            let to = dir.path().join(&image.name);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(recon.workspace_dir.join(&image.name), &to).unwrap();
            to
        })
        .collect();
    recon.workspace_dir = dir.path().to_path_buf();
    // Each decode keeps only its own tiles, so the read phase leaves at most
    // the last photographs it decoded.
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1,
        ..Default::default()
    });
    // The photographs go once the read phase is over, as the render starts.
    let remove = |event: Event<'_>| {
        if let Event::Enter {
            phase: "render", ..
        } = event
        {
            for path in &paths {
                let _ = std::fs::remove_file(path);
            }
        }
    };
    let Err(error) = render_patch_bitmap_column(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::to(&remove),
    ) else {
        panic!("a render of photographs that are gone did not fail");
    };
    let PhotographReadError::NotFound { path } = &error else {
        panic!("{error}");
    };
    assert!(paths.contains(path), "{error}");
    assert!(
        error.to_string().contains(&*path.to_string_lossy()),
        "{error}"
    );
}

// ---- The patch surface -------------------------------------------------------

/// `recon` with a patch surface at `r` whose every point is unmeasured with
/// the default rows, as a file holding one states it.
fn with_unmeasured_surface(recon: &mut SfmrReconstruction, r: usize) {
    use std::sync::Arc;
    let set = &mut recon.point_set;
    let (u, v) = (
        set.patch_u_halfvec_xyz.as_ref().unwrap(),
        set.patch_v_halfvec_xyz.as_ref().unwrap(),
    );
    let has: Vec<bool> = (0..set.points.len())
        .map(|p| {
            sfmtool_sfmr_format::point_has_patch_surface(
                [u[[p, 0]], u[[p, 1]], u[[p, 2]]],
                [v[[p, 0]], v[[p, 1]], v[[p, 2]]],
            )
        })
        .collect();
    let points: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    set.patch_surface = Some(Arc::new(
        sfmtool_sfmr_format::PatchSurfaceColumns::default_rows(r, &has, &points).unwrap(),
    ));
    set.validate_patch_surface().unwrap();
}

fn render_column(recon: &SfmrReconstruction) -> crate::patch::stored_bitmap::PatchBitmapColumn {
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    render_patch_bitmap_column(
        recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the photographs are readable")
}

/// An unmeasured patch renders the bitmap of a reconstruction with no patch
/// surface byte for byte. So does a measured one whose every texel is
/// included at height 0 and seen, from the same reference: its tiles are the
/// flat square's. The reference-view rule reads a measured point's pair
/// ZNCCs with every sample weighted equally rather than by the round window,
/// so where the rule picks the reference it may pick another view.
#[test]
fn unmeasured_and_flat_measured_patches_render_the_bitmaps_of_no_surface() {
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let plain = seoul_bull();
    let want = render_column(&plain);
    let mut unmeasured = seoul_bull();
    with_unmeasured_surface(&mut unmeasured, 24);
    let got = render_column(&unmeasured);
    assert_eq!(got.bitmaps, want.bitmaps);
    assert_eq!(got.reference_observations, want.reference_observations);
    // Every patch measured, with the default rows: the flat square, wholly
    // seen.
    let mut measured = unmeasured.clone();
    let set = &mut measured.point_set;
    let mut columns = (**set.patch_surface.as_ref().unwrap()).clone();
    let mut count = 0;
    for p in 0..set.points.len() {
        if set
            .stored_patch_frame(p)
            .is_some_and(|f| f.has_patch_surface())
        {
            columns.status[p] = PatchSurfaceStatus::Measured.code();
            count += 1;
        }
    }
    assert!(count > 100, "{count}");
    set.patch_surface = Some(std::sync::Arc::new(columns));
    set.validate_patch_surface().unwrap();
    let got = render_column(&measured);
    let (mut same, mut picked_other) = (0, 0);
    for p in 0..want.reference_observations.len() {
        if got.reference_observations[p] == want.reference_observations[p] {
            same += 1;
            assert_eq!(
                got.bitmaps.index_axis(ndarray::Axis(0), p),
                want.bitmaps.index_axis(ndarray::Axis(0), p),
                "point {p}"
            );
        } else {
            picked_other += 1;
        }
    }
    assert!(
        same > 9 * picked_other,
        "{same} picks kept, {picked_other} changed"
    );
}

/// A measured patch's bitmap follows its surface: only its row changes, with
/// alpha 0 at its excluded texel and at a texel no view sees. That holds for
/// a point rendered from its stored reference and for one that names none,
/// which gets the rule's pick among its views' tiles through the surface and
/// that pick's tile: the same bitmap as a render from that pick stored as
/// its reference.
#[test]
fn a_measured_patchs_bitmap_follows_its_surface_and_no_other_row_changes() {
    use sfmtool_sfmr_format::{encode_patch_height, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};
    let r = 24;
    let mut flat = seoul_bull();
    let base = render_column(&flat);
    // The first two points whose flat bitmap is wholly on the photograph.
    // The file names no reference for any point; the first is given the
    // rule's pick as its stored reference, and the second still names none.
    let picks: Vec<usize> = (0..flat.point_count())
        .filter(|&p| {
            base.reference_observations[p] >= 0
                && base
                    .bitmaps
                    .slice(ndarray::s![p, .., .., 3])
                    .iter()
                    .all(|&a| a == 255)
        })
        .take(2)
        .collect();
    let (p, q) = (picks[0], picks[1]);
    let stored = flat.point_set.reference_observations.as_mut().unwrap();
    assert_eq!((stored[p], stored[q]), (-1, -1));
    stored[p] = base.reference_observations[p];
    let want = render_column(&flat);
    let mut recon = flat.clone();
    with_unmeasured_surface(&mut recon, r);
    let set = &mut recon.point_set;
    let mut columns = (**set.patch_surface.as_ref().unwrap()).clone();
    let (excluded, unseen) = ((2, 3), (5, 7));
    for point in [p, q] {
        columns.status[point] = PatchSurfaceStatus::Measured.code();
        for y in 0..r {
            for x in 0..r {
                let s = (2 * x + 1) as f64 / r as f64 - 1.0;
                columns.height_codes_y_x[[point, y, x]] = if (y, x) == excluded {
                    PATCH_HEIGHT_EXCLUDED
                } else {
                    encode_patch_height(0.5 * s).unwrap()
                };
            }
        }
        let offset = set.observation_offsets[point];
        for j in offset..set.observation_offsets[point + 1] {
            let i = excluded.0 * r + excluded.1;
            columns.visibility_y_x_bits[[j, i / 8]] &= !(1 << (i % 8));
        }
        // No view sees `unseen`, so the bitmap has no colour there
        // whichever view the rule picks.
        for j in offset..set.observation_offsets[point + 1] {
            let i = unseen.0 * r + unseen.1;
            columns.visibility_y_x_bits[[j, i / 8]] &= !(1 << (i % 8));
        }
    }
    set.patch_surface = Some(std::sync::Arc::new(columns));
    set.validate_patch_surface().unwrap();
    let got = render_column(&recon);
    for point in (0..recon.point_count()).filter(|&point| point != q) {
        assert_eq!(
            got.reference_observations[point], want.reference_observations[point],
            "point {point}"
        );
    }
    // q's pick, stored as its reference, renders the bitmap the rule stored.
    let picked = got.reference_observations[q];
    assert!(picked >= 0);
    let mut named = recon.clone();
    named.point_set.reference_observations.as_mut().unwrap()[q] = picked;
    assert_eq!(
        render_column(&named)
            .bitmaps
            .slice(ndarray::s![q, .., .., ..]),
        got.bitmaps.slice(ndarray::s![q, .., .., ..])
    );
    for point in 0..recon.point_count() {
        let (a, b) = (
            got.bitmaps.slice(ndarray::s![point, .., .., ..]),
            want.bitmaps.slice(ndarray::s![point, .., .., ..]),
        );
        if point != p && point != q {
            assert_eq!(a, b, "point {point}");
            continue;
        }
        for (y, x) in [excluded, unseen] {
            assert_eq!(a.slice(ndarray::s![y, x, ..]).to_vec(), [0, 0, 0, 0]);
        }
        let opaque = a
            .slice(ndarray::s![.., .., 3])
            .iter()
            .filter(|&&v| v == 255)
            .count();
        assert_eq!(opaque, r * r - 2, "point {point}");
        let differ = (0..r * r)
            .filter(|&k| a[[k / r, k % r, 0]] != b[[k / r, k % r, 0]])
            .count();
        assert!(differ > r * r / 2, "point {point}: {differ} texels moved");
    }
}

/// A photograph a caller put in the cache with another channel count than
/// the first photograph kept is left out of every patch's views, as an
/// unreadable one is, since the reference-view rule compares a point's views
/// with each other: the render draws the rest and names no observation of
/// that image as a reference.
#[test]
fn a_photograph_of_another_channel_count_is_left_out() {
    use crate::camera::image::ImageU8;

    let mut recon = seoul_bull();
    // Every point at `-1`, so the rule runs on each.
    recon.point_set.reference_observations = None;
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    // Image 1 is grey: its photograph's first channel.
    let grey_image = 1;
    let path = recon
        .workspace_dir
        .join(&recon.image_set.images[grey_image].name);
    let rgb = ImageU8::read_rgb(&path).expect("the photograph reads");
    let grey: Vec<u8> = rgb.data().iter().step_by(3).copied().collect();
    cache.insert(
        &path,
        ImageU8::new(rgb.width(), rgb.height(), 1, grey).unwrap(),
    );
    let column = render_patch_bitmap_column(
        &recon,
        &cache,
        crate::camera::sampler::test_pool(),
        &Progress::none(),
    )
    .expect("not cancelled")
    .expect("the colour photographs are readable");
    let set = &recon.point_set;
    let offsets = &set.observation_offsets;
    let mut picked = 0;
    for (point, &k) in column.reference_observations.iter().enumerate() {
        if k >= 0 {
            let image = set.tracks[offsets[point] + k as usize].image_index;
            assert_ne!(image as usize, grey_image, "point {point}");
            picked += 1;
        }
    }
    assert!(
        picked * 2 > recon.point_count(),
        "most points pick a reference view, {picked} of {}",
        recon.point_count()
    );
}
