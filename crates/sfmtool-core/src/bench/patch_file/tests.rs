// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Saving a point's patch and loading it back: into the reconstruction it
//! came from, into one whose world coordinates differ, into one missing an
//! image, into ones that hold less of a patch, and the refusals.

use std::sync::{Arc, Mutex};

use ndarray::Array4;
use sfmtool_sfmr_format::PatchSurfaceStatus;

use super::*;
use crate::bench::{commit, track_of_point};
use crate::progress::{Event, Level};
use crate::reconstruction::data::test_support::with_test_patch_surface;
use crate::reconstruction::ObservationSource;
use crate::{Se3Transform, SfmrReconstruction};

const R: usize = 4;

/// The demo reconstruction as an `embedded_patches` one, with patch frames,
/// a test patch surface at `R = 4` (point 2 has no patch, the last point is
/// unmeasured, the others measured with excluded and unseen texels), stored
/// bitmaps and reference observations. Point 5 is at infinity.
fn fixture() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(12);
    let images = recon.image_count();
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[7u8; 16]; images],
    };
    // A direction both of its cameras look along, and its keypoints where
    // they see it.
    let rows = recon.point_set.observation_offsets[5]..recon.point_set.observation_offsets[6];
    let centers: Vec<_> = rows
        .clone()
        .map(|j| {
            let i = recon.point_set.tracks[j].image_index as usize;
            recon.image_set.images[i].camera_center().coords
        })
        .collect();
    let direction = -(centers[0] + centers[1]).normalize();
    for j in rows {
        let image = &recon.image_set.images[recon.point_set.tracks[j].image_index as usize];
        let p = image.quaternion_wxyz * direction;
        let (u, v) = recon.image_set.cameras[0]
            .ray_to_pixel([p.x, p.y, p.z])
            .unwrap();
        let keypoints = recon.point_set.keypoints_xy.as_mut().unwrap();
        keypoints[[j, 0]] = u as f32;
        keypoints[[j, 1]] = v as f32;
    }
    recon.point_set.points[5].position = nalgebra::Point3::from(direction);
    recon.point_set.points[5].w = 0.0;
    recon.point_set.points[5].normal = nalgebra::Vector3::zeros();
    with_test_patch_surface(&mut recon, R);
    let p = recon.point_count();
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::from_shape_fn(
        (p, R, R, 4),
        |(i, y, x, c)| {
            if i == 2 {
                0
            } else {
                (1 + i * 31 + y * 7 + x * 3 + c * 11) as u8
            }
        },
    )));
    recon.point_set.reference_observations = Some(
        (0..p)
            .map(|i| if i == 2 { -1 } else { (i % 2) as i32 })
            .collect(),
    );
    recon.point_set.normal_confidence = Some(
        (0..p)
            .map(|i| if i == 5 { 0 } else { 100 + i as u8 })
            .collect(),
    );
    recon.rebuild_derived_fields();
    recon
}

/// A progress that keeps every warning it is told.
fn warnings_to(store: &Mutex<Vec<String>>) -> impl Fn(Event<'_>) + Sync + '_ {
    move |event| {
        if let Event::Message {
            level: Level::Warn,
            text,
            ..
        } = event
        {
            store.lock().unwrap().push(text.to_owned());
        }
    }
}

/// A version over `recon`.
fn edited(recon: &SfmrReconstruction) -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(recon.clone()))
}

/// The patch data `patch_file_data` builds for point `p` of `recon`.
fn data_of(recon: &SfmrReconstruction, p: u32) -> SfmrPatchData {
    let edited = edited(recon);
    let track = track_of_point(&edited, p, None).unwrap();
    patch_file_data(&edited, &track).unwrap()
}

/// Save point `p` of `recon` through the bench path.
fn save_point(recon: &SfmrReconstruction, p: u32, path: &std::path::Path) {
    save_point_patch(&edited(recon), p, path).unwrap();
}

/// Load `data` into `target` by composing the bench load with the existing
/// commit, with the warnings `progress` was told.
fn load(
    target: &SfmrReconstruction,
    data: &SfmrPatchData,
) -> (SfmrReconstruction, LoadPatchReport, Vec<String>) {
    let store = Mutex::new(Vec::new());
    let sink = warnings_to(&store);
    let edited = edited(target);
    let (track, report) = track_from_patch(
        &edited,
        data,
        &LoadPatchOptions::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    let (edited, _) = commit(&edited, &track).unwrap();
    let (value, _) = edited.materialize();
    drop(sink);
    (value, report, store.into_inner().unwrap())
}

/// Load the file at `path` into `target`, as [`load`] does.
fn load_file(
    target: &SfmrReconstruction,
    path: &std::path::Path,
) -> (SfmrReconstruction, LoadPatchReport, Vec<String>) {
    let store = Mutex::new(Vec::new());
    let sink = warnings_to(&store);
    let edited = edited(target);
    let (track, report) = load_patch(
        &edited,
        path,
        &LoadPatchOptions::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    let (edited, _) = commit(&edited, &track).unwrap();
    let (value, _) = edited.materialize();
    drop(sink);
    (value, report, store.into_inner().unwrap())
}

/// Whether the first `n` points of `a` and `b`, their tracks and every
/// per-point and per-observation column over them, are the same.
fn first_points_agree(a: &SfmrReconstruction, b: &SfmrReconstruction, n: usize) -> bool {
    let ea = EditedReconstruction::new(Arc::new(a.clone()));
    let eb = EditedReconstruction::new(Arc::new(b.clone()));
    (0..n as u32).all(|i| {
        ea.point(i)
            .unwrap()
            .to_record()
            .agrees_with(&eb.point(i).unwrap().to_record())
            && ea.point(i).unwrap().to_record().patch_height_codes_y_x
                == eb.point(i).unwrap().to_record().patch_height_codes_y_x
    })
}

#[test]
fn a_saved_patch_loads_back_as_the_point_it_was() {
    let recon = fixture();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p3.sfmr-patch.json");
    let p = 3;
    save_point(&recon, p, &path);
    let (loaded, report, warnings) = load_file(&recon, &path);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(report.warnings.is_empty());

    let n = recon.point_count();
    assert_eq!(loaded.point_count(), n + 1);
    assert_eq!(report.point_index, None);
    assert!(first_points_agree(&recon, &loaded, n));
    let before = EditedReconstruction::new(Arc::new(recon.clone()));
    let after = EditedReconstruction::new(Arc::new(loaded));
    let old = before.point(p).unwrap().to_record();
    let new = after.point(n as u32).unwrap().to_record();
    assert_eq!(new.point.position, old.point.position);
    assert_eq!(new.point.color, old.point.color);
    assert_eq!(new.patch_u_halfvec, old.patch_u_halfvec);
    assert_eq!(new.patch_v_halfvec, old.patch_v_halfvec);
    assert_eq!(new.patch_bitmap, old.patch_bitmap);
    assert_eq!(new.reference_observation, old.reference_observation);
    assert_eq!(new.normal_confidence, Some(103));
    assert_eq!(new.normal_confidence, old.normal_confidence);
    assert_eq!(new.patch_surface_status, Some(PatchSurfaceStatus::Measured));
    assert_eq!(new.patch_height_codes_y_x, old.patch_height_codes_y_x);
    assert_eq!(new.observations.len(), old.observations.len());
    for (a, b) in new.observations.iter().zip(&old.observations) {
        assert_eq!(a.image_index, b.image_index);
        assert_eq!(a.keypoint_xy, b.keypoint_xy);
        assert_eq!(a.patch_visibility_y_x_bits, b.patch_visibility_y_x_bits);
    }
    // The fixture's bits leave some included texel unseen, so the bits that
    // came back are the point's own, not the default row.
    let row = &new.observations[0]
        .patch_visibility_y_x_bits
        .clone()
        .unwrap();
    assert_ne!(
        row,
        &sfmtool_sfmr_format::default_visibility_row(
            old.patch_height_codes_y_x
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap()
        )
    );
    assert_eq!(report.patch_surface, LoadedSurface::Kept);
    assert_eq!(report.patch_bitmap, LoadedBitmap::Kept);
    assert!(report.missing_image_names.is_empty());
    assert_eq!(report.max_camera_center_distance, Some(0.0));
    assert!(report.max_reprojection_error_px.unwrap() < 1e-3);
}

#[test]
fn texel_pixels_follow_the_surface_and_land_on_the_keypoint() {
    // Every keypoint of point 3 five pixels from where its centre projects,
    // so a map of the patch not slid onto the keypoint lands elsewhere.
    let mut recon = fixture();
    let rows = recon.point_set.observation_offsets[3]..recon.point_set.observation_offsets[4];
    let keypoints = recon.point_set.keypoints_xy.as_mut().unwrap();
    for j in rows {
        keypoints[[j, 0]] += 4.0;
        keypoints[[j, 1]] -= 3.0;
    }
    let data = data_of(&recon, 3);
    let flat = {
        let mut r = recon.clone();
        r.point_set.patch_surface = None;
        data_of(&r, 3)
    };
    for (obs, flat_obs) in data.observations.iter().zip(&flat.observations) {
        let heights = &data.patch_surface.as_ref().unwrap().height_codes_y_x;
        for y in 0..R {
            for x in 0..R {
                let pixel = obs.texel_pixels_y_x_xy[[y, x, 0]];
                let flat_pixel = flat_obs.texel_pixels_y_x_xy[[y, x, 0]];
                if heights[[y, x]] == sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED {
                    assert!(pixel.is_nan());
                } else if heights[[y, x]] != 0 {
                    let dy = obs.texel_pixels_y_x_xy[[y, x, 1]]
                        - flat_obs.texel_pixels_y_x_xy[[y, x, 1]];
                    assert!((pixel - flat_pixel).hypot(dy) > 1e-3, "texel ({y}, {x})");
                }
            }
        }
        // The flat square's four centre texels straddle the keypoint, which
        // the patch is slid onto, five pixels from the centre's projection.
        let c = R / 2;
        for axis in 0..2 {
            let mean = [(c - 1, c - 1), (c - 1, c), (c, c - 1), (c, c)]
                .iter()
                .map(|&(y, x)| flat_obs.texel_pixels_y_x_xy[[y, x, axis]])
                .sum::<f32>()
                / 4.0;
            assert!(
                (mean - flat_obs.keypoint_xy[axis]).abs() < 0.05,
                "axis {axis}: {mean} against the keypoint {:?}",
                flat_obs.keypoint_xy
            );
        }
    }
}

#[test]
fn a_transformed_target_warns_and_loads() {
    let recon = fixture();
    let data = data_of(&recon, 3);
    let moved = recon.apply_se3_transform(&Se3Transform::new(
        crate::RotQuaternion::from_axis_angle(nalgebra::Vector3::z(), 0.3).unwrap(),
        nalgebra::Vector3::new(1.0, -2.0, 0.5),
        2.0,
    ));
    let (loaded, report, warnings) = load(&moved, &data);
    assert_eq!(loaded.point_count(), recon.point_count() + 1);
    assert!(report.max_camera_center_distance.unwrap() > report.camera_center_tolerance.unwrap());
    assert!(report.median_reprojection_error_px.unwrap() > report.median_reprojection_tolerance_px);
    assert_eq!(warnings, report.warnings);
    assert!(
        warnings.iter().any(|w| w.contains("camera centres")),
        "{warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("projects")),
        "{warnings:?}"
    );
    // The file's own coordinates, not the target's.
    let n = recon.point_count();
    assert_eq!(
        loaded.point_set.points[n].position,
        recon.point_set.points[3].position
    );
}

#[test]
fn a_target_with_a_camera_moved_a_little_stays_within_tolerance() {
    let recon = fixture();
    let data = data_of(&recon, 3);
    let mut nudged = recon.clone();
    for image in &mut nudged.image_set.images {
        image.translation_xyz.x += 1e-6;
    }
    let (_, report, warnings) = load(&nudged, &data);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(report.max_camera_center_distance.unwrap() > 0.0);
}

#[test]
fn images_the_target_lacks_are_left_off_and_reported() {
    let recon = fixture();
    let mut data = data_of(&recon, 3);
    let mut extra = data.observations[0].clone();
    extra.image_name = "elsewhere/missing.jpg".to_string();
    data.observations.insert(0, extra);
    data.reference_observation = data.reference_observation.map(|k| k + 1);
    let (loaded, report, warnings) = load(&recon, &data);
    assert_eq!(report.missing_image_names, ["elsewhere/missing.jpg"]);
    assert_eq!(report.observations.len(), 2);
    assert!(warnings[0].contains("elsewhere/missing.jpg"));
    let n = recon.point_count();
    assert_eq!(loaded.observations_for_point(n).unwrap().len(), 2);
    // The reference follows its observation past the one left off.
    assert_eq!(
        loaded.point_set.reference_observations.as_ref().unwrap()[n],
        recon.point_set.reference_observations.as_ref().unwrap()[3]
    );

    // Left with fewer than a point needs, the load is refused.
    data.observations[1].image_name = "elsewhere/also_missing.jpg".to_string();
    match track_from_patch(
        &edited(&recon),
        &data,
        &LoadPatchOptions::default(),
        &Progress::none(),
    ) {
        Err(PatchFileError::TooFewObservations { matched, missing }) => {
            assert_eq!(matched, 1);
            assert_eq!(missing.len(), 2);
        }
        Err(other) => panic!("expected TooFewObservations, got {other}"),
        Ok(_) => panic!("expected TooFewObservations, the load succeeded"),
    }
}

#[test]
fn a_target_without_patch_surfaces_loads_the_flat_square() {
    let recon = fixture();
    let data = data_of(&recon, 3);
    let mut flat = recon.clone();
    flat.point_set.patch_surface = None;
    let (loaded, report, warnings) = load(&flat, &data);
    assert_eq!(report.patch_surface, LoadedSurface::NotHeld);
    assert!(loaded.point_set.patch_surface.is_none());
    assert!(
        warnings.iter().any(|w| w.contains("flat square")),
        "{warnings:?}"
    );
    assert!(first_points_agree(&flat, &loaded, flat.point_count()));

    // At another resolution the point is unmeasured there.
    let mut other = recon.clone();
    other.point_set.patch_surface = None;
    other.point_set.patch_bitmaps_y_x_rgba = None;
    with_test_patch_surface(&mut other, 6);
    let (loaded, report, warnings) = load(&other, &data);
    assert_eq!(report.patch_surface, LoadedSurface::Unmeasured);
    assert_eq!(report.patch_bitmap, LoadedBitmap::NotHeld);
    let n = other.point_count();
    assert_eq!(
        loaded.point_set.patch_surface().unwrap().status_of(n),
        Some(PatchSurfaceStatus::Unmeasured)
    );
    assert!(
        warnings.iter().any(|w| w.contains("resolution 6")),
        "{warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("bitmap")),
        "{warnings:?}"
    );

    // Without patch frames, the point is loaded without its patch.
    let mut bare = SfmrReconstruction::demo(12);
    bare.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[7u8; 16]; bare.image_count()],
    };
    bare.rebuild_derived_fields();
    let (loaded, report, warnings) = load(&bare, &data);
    assert!(!report.patch_frame_kept);
    assert_eq!(loaded.point_count(), 13);
    assert!(
        warnings.iter().any(|w| w.contains("no patch frames")),
        "{warnings:?}"
    );
}

#[test]
fn a_point_at_infinity_saves_and_loads() {
    let recon = fixture();
    let data = data_of(&recon, 5);
    assert_eq!(data.position_xyzw[3], 0.0);
    let (loaded, report, warnings) = load(&recon, &data);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(report.camera_center_tolerance, None);
    assert!(report.median_reprojection_error_px.is_some());
    let n = recon.point_count();
    let point = &loaded.point_set.points[n];
    assert!(point.is_at_infinity());
    assert_eq!(point.position, recon.point_set.points[5].position);
    assert_eq!(point.normal, nalgebra::Vector3::zeros());
}

#[test]
fn what_cannot_be_saved_or_loaded_is_refused() {
    let recon = fixture();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("x.sfmr-patch.json");
    assert!(matches!(
        save_point_patch(&edited(&recon), 99, &out),
        Err(PatchFileError::NoSuchPoint { point: 99, .. })
    ));
    // Point 2 has a zero u.
    assert!(matches!(
        save_point_patch(&edited(&recon), 2, &out),
        Err(PatchFileError::NoPatch(2))
    ));
    let mut unposed = recon.clone();
    let image = unposed.point_set.tracks[unposed.point_set.observation_offsets[3]].image_index;
    unposed.image_set.images[image as usize].translation_xyz.x = f64::NAN;
    assert!(matches!(
        save_point_patch(&edited(&unposed), 3, &out),
        Err(PatchFileError::UnposedImage { .. })
    ));

    let data = data_of(&recon, 3);
    let sift = SfmrReconstruction::demo(12);
    assert!(matches!(
        track_from_patch(
            &edited(&sift),
            &data,
            &LoadPatchOptions::default(),
            &Progress::none()
        ),
        Err(PatchFileError::SiftFilesTarget)
    ));
    let mut broken = data.clone();
    broken.reference_observation = Some(9);
    assert!(matches!(
        track_from_patch(
            &edited(&recon),
            &broken,
            &LoadPatchOptions::default(),
            &Progress::none()
        ),
        Err(PatchFileError::Format(SfmrPatchError::InvalidFormat(_)))
    ));
    // An error of reading the file names it, and a refusal of what a file
    // holds does not.
    let dir = tempfile::tempdir().unwrap();
    let load = |edited: &EditedReconstruction, path: &Path| {
        load_patch(
            edited,
            path,
            &LoadPatchOptions::default(),
            &Progress::none(),
        )
        .unwrap_err()
    };
    let missing = load(&edited(&recon), &dir.path().join("missing.sfmr-patch.json"));
    assert!(matches!(
        missing,
        PatchFileError::Format(SfmrPatchError::IoPath { .. })
    ));
    let path = dir.path().join("damaged.sfmr-patch.json");
    std::fs::write(&path, "{bad").unwrap();
    let damaged = load(&edited(&recon), &path);
    assert!(matches!(
        damaged,
        PatchFileError::Format(SfmrPatchError::InFile { .. })
    ));
    save_point_patch(&edited(&recon), 3, &path).unwrap();
    let refused = load(&edited(&sift), &path);
    assert!(matches!(refused, PatchFileError::SiftFilesTarget));
    for (error, names) in [(missing, true), (damaged, true), (refused, false)] {
        assert_eq!(error.names_file(), names, "{error}");
        assert_eq!(
            error
                .to_string()
                .contains(&dir.path().display().to_string()),
            names,
            "{error}"
        );
    }
}

#[test]
fn the_normal_confidence_is_the_file_s_or_zero() {
    let recon = fixture();
    let mut data = data_of(&recon, 4);
    assert_eq!(data.normal_confidence, Some(104));
    let n = recon.point_count();
    let (loaded, _, _) = load(&recon, &data);
    assert_eq!(loaded.point_set.normal_confidence.as_ref().unwrap()[n], 104);
    // A file that states none gives the point none.
    data.normal_confidence = None;
    let (loaded, _, _) = load(&recon, &data);
    assert_eq!(loaded.point_set.normal_confidence.as_ref().unwrap()[n], 0);
    // A target without the column gives none, whatever the file says.
    let mut bare = recon.clone();
    bare.point_set.normal_confidence = None;
    assert_eq!(data_of(&bare, 4).normal_confidence, None);
    let (loaded, _, _) = load(&bare, &data_of(&recon, 4));
    assert!(loaded.point_set.normal_confidence.is_none());
}

/// A load returns the track, and the file's source is provenance rather than
/// an origin: the track carries no origin, so a commit appends, and saving
/// the track before any commit writes the same source. The bench-level load
/// puts that track on the bench under a label.
#[test]
fn a_loaded_track_keeps_the_file_source_and_no_origin() {
    let recon = fixture();
    let mut data = data_of(&recon, 3);
    data.source.content_xxh128 = Some("0123456789abcdef0123456789abcdef".to_string());
    let edited = edited(&recon);
    let (track, report) = track_from_patch(
        &edited,
        &data,
        &LoadPatchOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(report.point_index, None);
    assert_eq!(track.origin, None);
    let source = track.source.clone().expect("a loaded track has a source");
    assert_eq!(source.point_index, Some(3));
    assert_eq!(source.content_xxh128, data.source.content_xxh128);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("uncommitted.sfmr-patch.json");
    save_patch(&edited, &track, &path).unwrap();
    let saved = read_sfmr_patch(&path).unwrap();
    assert_eq!(saved.source, data.source);

    let (bench, benched, _) = load_patch_on_bench(
        &Bench::new(),
        &edited,
        &path,
        &LoadPatchOptions {
            label: Some("loaded".to_string()),
            origin_version: None,
        },
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bench.labels().collect::<Vec<_>>(), ["loaded"]);
    assert_eq!(benched.origin, None);

    // Committing the default load appends rather than replacing point 3.
    let (next, committed) = commit(&edited, &track).unwrap();
    assert_eq!(committed.point, recon.point_count() as u32);
    assert_eq!(next.point_count(), recon.point_count() + 1);

    // A caller that knows the version can opt into an origin.
    let options = LoadPatchOptions {
        label: None,
        origin_version: Some(7),
    };
    let (versioned, _) = track_from_patch(&edited, &data, &options, &Progress::none()).unwrap();
    assert_eq!(
        versioned.origin,
        Some(Origin {
            version: 7,
            point: 3
        })
    );
}

/// A reference only the display render picked is not the reconstruction's
/// own: both the bench-track save and the point save write it as no
/// reference, as a save of the reconstruction does.
#[test]
fn a_display_only_reference_is_saved_as_none_by_both_paths() {
    let mut recon = fixture();
    let p = 3u32;
    recon.point_set.display_only_references = Some(vec![true; recon.point_count()]);
    let edited = edited(&recon);
    let track = track_of_point(&edited, p, None).unwrap();
    assert_eq!(
        track.track().unwrap().display_only_reference,
        track.track().unwrap().reference
    );
    let data = patch_file_data(&edited, &track).unwrap();
    assert_eq!(data.reference_observation, None);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("display-only.sfmr-patch.json");
    save_point_patch(&edited, p, &path).unwrap();
    assert_eq!(read_sfmr_patch(&path).unwrap().reference_observation, None);
}

/// A point with two observations of one image can carry a different
/// visibility row per observation, and a patch file keeps both. The bench's
/// surface is per image, so this is the patch-file rows'
/// round trip, not the bench's ordinary first-row-per-image behavior.
#[test]
fn repeat_image_observations_keep_their_own_visibility_rows_on_save() {
    let mut recon = fixture();
    let p = 3u32;
    assert_eq!(recon.point_set.observation_counts[p as usize], 2);
    let start = recon.point_set.observation_offsets[p as usize];
    let image = recon.point_set.tracks[start].image_index;
    recon.point_set.tracks[start + 1].image_index = image;

    let surface = recon.point_set.patch_surface.as_ref().unwrap();
    assert_eq!(
        surface.status_of(p as usize),
        Some(PatchSurfaceStatus::Measured)
    );
    let included: Vec<usize> = surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), p as usize)
        .into_iter()
        .enumerate()
        .filter(|&(_, &code)| code != sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED)
        .map(|(i, _)| i)
        .collect();
    assert!(included.len() >= 2);
    let mut first = vec![false; R * R];
    first[included[0]] = true;
    let mut second = vec![false; R * R];
    second[included[1]] = true;
    assert_ne!(first, second);
    {
        let surface = Arc::make_mut(recon.point_set.patch_surface.as_mut().unwrap());
        for (k, bits) in [&first, &second].into_iter().enumerate() {
            let packed = sfmtool_sfmr_format::pack_visibility_bits(bits);
            let mut row = surface.visibility_y_x_bits.row_mut(start + k);
            for (dst, src) in row.iter_mut().zip(packed) {
                *dst = src;
            }
        }
    }

    let edited = edited(&recon);
    let dir = tempfile::tempdir().unwrap();
    let point_path = dir.path().join("point.sfmr-patch.json");
    save_point_patch(&edited, p, &point_path).unwrap();
    let data = read_sfmr_patch(&point_path).unwrap();
    let rows: Vec<Vec<bool>> = data
        .observations
        .iter()
        .map(|observation| {
            observation
                .patch_visibility_y_x
                .as_ref()
                .expect("a surface carries visibility")
                .iter()
                .copied()
                .collect()
        })
        .collect();
    assert_eq!(rows[0], first);
    assert_eq!(rows[1], second);

    // The same point saved as a bench track, without committing it, keeps
    // the same rows.
    let track = track_of_point(&edited, p, None).unwrap();
    let track_path = dir.path().join("track.sfmr-patch.json");
    save_patch(&edited, &track, &track_path).unwrap();
    assert_eq!(
        std::fs::read_to_string(&track_path).unwrap(),
        std::fs::read_to_string(&point_path).unwrap()
    );
}

/// Loading that file and committing it writes both rows back, rather than
/// the first observation's row for both, which is the bench's per-image
/// behavior for a track of its own.
#[test]
fn repeat_image_observations_keep_their_own_visibility_rows_on_load_and_commit() {
    let mut recon = fixture();
    let p = 3u32;
    let start = recon.point_set.observation_offsets[p as usize];
    let image = recon.point_set.tracks[start].image_index;
    recon.point_set.tracks[start + 1].image_index = image;
    let surface = recon.point_set.patch_surface.as_ref().unwrap();
    let included: Vec<usize> = surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), p as usize)
        .into_iter()
        .enumerate()
        .filter(|&(_, &code)| code != sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED)
        .map(|(i, _)| i)
        .collect();
    let mut first = vec![false; R * R];
    first[included[0]] = true;
    let mut second = vec![false; R * R];
    second[included[1]] = true;
    {
        let surface = Arc::make_mut(recon.point_set.patch_surface.as_mut().unwrap());
        for (k, bits) in [&first, &second].into_iter().enumerate() {
            let packed = sfmtool_sfmr_format::pack_visibility_bits(bits);
            let mut row = surface.visibility_y_x_bits.row_mut(start + k);
            for (dst, src) in row.iter_mut().zip(packed) {
                *dst = src;
            }
        }
    }
    let edited = edited(&recon);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repeat.sfmr-patch.json");
    save_point_patch(&edited, p, &path).unwrap();
    let data = read_sfmr_patch(&path).unwrap();

    let (track, _) = track_from_patch(
        &edited,
        &data,
        &LoadPatchOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let (next, committed) = commit(&edited, &track).unwrap();
    let view = next.point(committed.point).unwrap();
    let rows: Vec<Vec<bool>> = (0..2)
        .map(|k| {
            sfmtool_sfmr_format::unpack_visibility_bits(
                view.patch_visibility_y_x_bits(k)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                R * R,
            )
        })
        .collect();
    assert_eq!(rows[0], first);
    assert_eq!(rows[1], second);
}

/// A target with patch frames but no normals column gets zero normals from a
/// load and commit, as the old load-to-point path wrote.
#[test]
fn a_load_into_a_target_without_normals_commits_zero_normals() {
    let mut recon = fixture();
    recon.point_set.has_normals = false;
    let edited = edited(&recon);
    let data = data_of(&recon, 3);
    let (track, _) = track_from_patch(
        &edited,
        &data,
        &LoadPatchOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let (next, committed) = commit(&edited, &track).unwrap();
    assert_eq!(
        next.point(committed.point).unwrap().point().normal,
        nalgebra::Vector3::zeros()
    );
}
