// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use sfmtool_sfmr_format::{
    RigFrameData, SfmrError, FEATURE_SOURCE_EMBEDDED_PATCHES, FEATURE_SOURCE_SIFT_FILES,
};

use crate::progress::{Event, Progress};

use super::*;

mod index_columns;
mod per_image_adjustments;
mod readings;
mod sift_content;

/// One phase a load closed: its name, its depth, and what it said it did.
type ClosedPhase = (String, u8, Option<String>);

/// Load `path` with a live sink, and hand back the value along with every
/// phase the load closed.
///
/// The `Leave` events rather than the `Enter`s, because a stage that did not
/// run cancels its guard and so closes nothing: a row is built from the close,
/// and the enter such a stage already sent is what a collector drops.
fn load_recording(path: &std::path::Path) -> (SfmrReconstruction, Vec<ClosedPhase>) {
    let left = std::sync::Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Leave {
            phase, depth, note, ..
        } = event
        {
            left.lock()
                .unwrap()
                .push((phase.to_string(), depth, note.map(str::to_string)));
        }
    };
    let recon = SfmrReconstruction::load(path, &Progress::to(&sink)).expect("the file loads");
    let phases = left.lock().unwrap().clone();
    (recon, phases)
}

/// The names of `phases`, in the order they closed.
fn phase_names(phases: &[ClosedPhase]) -> Vec<&str> {
    phases.iter().map(|(name, _, _)| name.as_str()).collect()
}

/// What the phase called `name` said it did, if it closed at all.
fn phase_note(phases: &[ClosedPhase], name: &str) -> Option<String> {
    phases
        .iter()
        .find(|(phase, _, _)| *phase == name)
        .and_then(|(_, _, note)| note.clone())
}

#[test]
fn test_observations_for_point() {
    let recon = SfmrReconstruction::demo(1000);
    // Demo creates 1000 points, each observed by 2 cameras
    assert_eq!(
        recon.point_set.observation_offsets.len(),
        recon.point_set.points.len() + 1
    );
    assert_eq!(
        *recon.point_set.observation_offsets.last().unwrap(),
        recon.point_set.tracks.len()
    );

    for i in 0..recon.point_set.points.len() {
        let obs = recon.observations_for_point(i).unwrap();
        assert_eq!(obs.len(), 2, "point {i} should have 2 observations");
        for o in obs {
            assert_eq!(o.point_index, i as u32);
        }
    }
}

#[test]
fn test_track_image_indices() {
    let recon = SfmrReconstruction::demo(1000);
    // Point 0 is observed by cameras 0 and 1 in the demo
    let images = recon.track_image_indices(0).unwrap();
    assert_eq!(images.len(), 2);
}

#[test]
fn point_lookups_past_the_point_set_answer_none() {
    let recon = SfmrReconstruction::demo(10);
    let n = recon.point_count();
    let last = n - 1;
    // The last point answers, so a `None` below is the index, not the value.
    assert!(recon.observations_for_point(last).is_some());
    assert!(recon.track_image_indices(last).is_some());
    let first = recon.observations_for_point(last).unwrap()[0];
    let feature = recon.feature_indexes().unwrap()[recon.point_set.observation_offsets[last]];
    assert!(recon
        .observation_row(first.image_index as usize, last as u32, feature)
        .is_some());

    for past in [n, n + 1, usize::MAX] {
        assert_eq!(recon.observations_for_point(past), None, "index {past}");
        assert_eq!(recon.track_image_indices(past), None, "index {past}");
    }
    for past in [n as u32, u32::MAX] {
        assert_eq!(
            recon.observation_row(first.image_index as usize, past, feature),
            None,
            "index {past}"
        );
    }

    // A shorter point list that keeps its longer observation counts (as a
    // value `clone_with_changes` gives may) still answers by the points.
    let mut shorter = recon.clone();
    shorter.point_set.points.truncate(last);
    assert_eq!(shorter.observations_for_point(last), None);
    assert_eq!(shorter.track_image_indices(last), None);
}

#[test]
fn test_observation_affine_shape_frontoparallel() {
    use nalgebra::{Point3, UnitQuaternion, Vector3};
    use ndarray::Array2;

    let mut recon = SfmrReconstruction::demo(16);

    // Pinhole with principal point at the origin, for easy arithmetic.
    recon.image_set.cameras[0] = crate::CameraIntrinsics {
        model: crate::camera::CameraModel::Pinhole {
            focal_length_x: 100.0,
            focal_length_y: 100.0,
            principal_point_x: 0.0,
            principal_point_y: 0.0,
        },
        width: 4096,
        height: 4096,
        rolling_shutter: None,
    };
    // Image 0 at the origin looking down −Z (identity world->camera, the
    // canonical convention).
    recon.image_set.images[0].camera_index = 0;
    recon.image_set.images[0].quaternion_wxyz = UnitQuaternion::identity();
    recon.image_set.images[0].translation_xyz = Vector3::zeros();
    // Point 0 at (0, 0, −2) — in front — with a fronto-parallel patch:
    // half-extent 0.05 along world X (u) and Y (v), normal u × v = +Z
    // (toward the camera).
    recon.point_set.points[0].position = Point3::new(0.0, 0.0, -2.0);
    recon.point_set.points[0].w = 1.0;
    let n = recon.point_set.points.len();
    let mut u = Array2::<f32>::zeros((n, 3));
    let mut v = Array2::<f32>::zeros((n, 3));
    u[[0, 0]] = 0.05;
    v[[0, 1]] = 0.05;
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);

    // Keypoint = projection of the point centre = (0, 0). Expected shape is
    // axis-aligned with scale f * half_extent / depth = 100 * 0.05 / 2 = 2.5.
    // The v half-vector (world +Y = camera +Y) points *up* on screen, so its
    // pixel column is (0, −2.5) — pixel v grows down.
    let shape = recon
        .observation_affine_shape(0, 0, [0.0, 0.0])
        .expect("a finite patch projects to a shape");
    assert!((shape[0][0] - 2.5).abs() < 1e-3, "a11 = {}", shape[0][0]);
    assert!((shape[1][1] + 2.5).abs() < 1e-3, "a22 = {}", shape[1][1]);
    assert!(shape[0][1].abs() < 1e-3, "a12 = {}", shape[0][1]);
    assert!(shape[1][0].abs() < 1e-3, "a21 = {}", shape[1][0]);

    // A point at infinity still has a shape: its patch is tangent to the
    // direction sphere, and here the tangent frame projects to the same
    // axis-aligned (roughly circular) footprint.
    recon.point_set.points[0].w = 0.0;
    let inf_shape = recon
        .observation_affine_shape(0, 0, [0.0, 0.0])
        .expect("an infinity patch projects to a shape");
    assert!(
        (inf_shape[0][0] - 2.5).abs() < 1e-3,
        "inf a11 = {}",
        inf_shape[0][0]
    );
    assert!(
        (inf_shape[1][1] + 2.5).abs() < 1e-3,
        "inf a22 = {}",
        inf_shape[1][1]
    );

    // No patch arrays at all -> None.
    recon.point_set.points[0].w = 1.0;
    recon.point_set.patch_u_halfvec_xyz = None;
    assert!(recon.observation_affine_shape(0, 0, [0.0, 0.0]).is_none());
}

#[test]
fn test_observation_affine_shape_rotated_camera() {
    use nalgebra::{Point3, Rotation3, UnitQuaternion, Vector3};
    use ndarray::Array2;

    let mut recon = SfmrReconstruction::demo(16);
    recon.image_set.cameras[0] = crate::CameraIntrinsics {
        model: crate::camera::CameraModel::Pinhole {
            focal_length_x: 100.0,
            focal_length_y: 100.0,
            principal_point_x: 0.0,
            principal_point_y: 0.0,
        },
        width: 4096,
        height: 4096,
        rolling_shutter: None,
    };
    // World->camera rotation = +90° about Z; camera at the origin. The
    // rotated canonical camera still sees a point at world −Z in front.
    let rot = Rotation3::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2);
    recon.image_set.images[0].camera_index = 0;
    recon.image_set.images[0].quaternion_wxyz = UnitQuaternion::from_rotation_matrix(&rot);
    recon.image_set.images[0].translation_xyz = Vector3::zeros();
    recon.point_set.points[0].position = Point3::new(0.0, 0.0, -2.0);
    recon.point_set.points[0].w = 1.0;
    let n = recon.point_set.points.len();
    let mut u = Array2::<f32>::zeros((n, 3));
    let mut v = Array2::<f32>::zeros((n, 3));
    u[[0, 0]] = 0.05; // world +X
    v[[0, 1]] = 0.05; // world +Y
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);

    // The point still projects to (0, 0). The world->camera rotation R sends
    // world +X -> camera +Y (image up, pixel v *decreasing*) and world +Y ->
    // camera −X, so the columns rotate 90°: u -> (0, −2.5), v -> (−2.5, 0).
    // Projecting with R^T (a transpose bug) would rotate the other way, so
    // this pins the rotation direction.
    let s = recon
        .observation_affine_shape(0, 0, [0.0, 0.0])
        .expect("shape");
    assert!(s[0][0].abs() < 1e-3, "a11 = {}", s[0][0]);
    assert!((s[1][0] + 2.5).abs() < 1e-3, "a21 = {}", s[1][0]);
    assert!((s[0][1] + 2.5).abs() < 1e-3, "a12 = {}", s[0][1]);
    assert!(s[1][1].abs() < 1e-3, "a22 = {}", s[1][1]);

    // A point whose frame row is all-zero (no patch) -> None.
    assert!(recon.observation_affine_shape(1, 0, [0.0, 0.0]).is_none());
}

/// The raw builder refuses a value whose image names repeat one or do not
/// match the image count, as the `.sfmr` reader refuses such a file, and
/// `ImageSet::check_unique_image_names` names the first repeat.
#[test]
fn from_sfmr_data_refuses_repeated_or_miscounted_image_names() {
    let base = SfmrReconstruction::demo(8);
    assert_eq!(base.image_set.check_unique_image_names(), Ok(()));

    let mut data = base.to_sfmr_data();
    data.image_names[2] = data.image_names[0].clone();
    let error = SfmrReconstruction::from_sfmr_data(data)
        .err()
        .unwrap()
        .to_string();
    let repeat = format!(
        "image name 2 {:?} repeats image name 0",
        base.image_set.images[0].name
    );
    assert!(error.contains(&repeat), "{error}");

    let mut data = base.to_sfmr_data();
    data.image_names.pop();
    let error = SfmrReconstruction::from_sfmr_data(data)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("image names count"), "{error}");

    let mut repeated = base.clone();
    repeated.image_set.images[3].name = repeated.image_set.images[1].name.clone();
    let error = repeated.image_set.check_unique_image_names().unwrap_err();
    assert!(error.starts_with("image name 3 "), "{error}");
    assert!(error.contains("repeats image name 1"), "{error}");
}

#[test]
fn test_subset_keep_all_images_is_identity() {
    let recon = SfmrReconstruction::demo(1000);
    let indices: Vec<u32> = (0..recon.image_set.images.len() as u32).collect();
    let subset = recon.subset_by_image_indices(&indices, false).unwrap();
    assert_eq!(subset.image_set.images.len(), recon.image_set.images.len());
    assert_eq!(subset.point_set.points.len(), recon.point_set.points.len());
    assert_eq!(subset.point_set.tracks.len(), recon.point_set.tracks.len());
    assert_eq!(
        subset.point_set.observation_counts,
        recon.point_set.observation_counts
    );
}

#[test]
fn test_subset_keeps_all_points_by_default() {
    let recon = SfmrReconstruction::demo(1000);
    // Keep only image 0. In the demo, point i is observed by images
    // (i % 8) and ((i + 1) % 8), so ~2 points out of every 8 touch image 0.
    let subset = recon.subset_by_image_indices(&[0], false).unwrap();

    assert_eq!(subset.image_set.images.len(), 1);
    // Default: all points kept even if their track dropped to zero.
    assert_eq!(subset.point_set.points.len(), recon.point_set.points.len());
    assert_eq!(
        subset.point_set.observation_counts.len(),
        recon.point_set.points.len()
    );

    // Observations that survived are the ones referencing image 0.
    let expected_surviving: usize = recon
        .point_set
        .tracks
        .iter()
        .filter(|t| t.image_index == 0)
        .count();
    assert_eq!(subset.point_set.tracks.len(), expected_surviving);
    // Every surviving track now references the new image index 0.
    for obs in &subset.point_set.tracks {
        assert_eq!(obs.image_index, 0);
    }
    // Per-point observation_counts sum to the surviving track count.
    assert_eq!(
        subset.point_set.observation_counts.iter().sum::<u32>() as usize,
        expected_surviving
    );
    // And some points have zero observations.
    assert!(subset.point_set.observation_counts.contains(&0));
}

#[test]
fn test_subset_drops_orphaned_points_when_requested() {
    let recon = SfmrReconstruction::demo(1000);
    let subset = recon.subset_by_image_indices(&[0], true).unwrap();

    assert_eq!(subset.image_set.images.len(), 1);
    // All surviving points have at least one observation.
    assert!(subset.point_set.observation_counts.iter().all(|&c| c > 0));
    assert_eq!(
        subset.point_set.points.len(),
        subset
            .point_set
            .observation_counts
            .iter()
            .filter(|&&c| c > 0)
            .count()
    );
    // Point IDs in tracks are contiguous.
    let max_pt = subset
        .point_set
        .tracks
        .iter()
        .map(|t| t.point_index)
        .max()
        .unwrap_or(0);
    assert!((max_pt as usize) < subset.point_set.points.len());
    // Observation offsets round-trip.
    assert_eq!(
        *subset.point_set.observation_offsets.last().unwrap(),
        subset.point_set.tracks.len()
    );
}

#[test]
fn test_subset_rejects_out_of_bounds_and_duplicates() {
    let recon = SfmrReconstruction::demo(1000);
    let n = recon.image_set.images.len() as u32;
    assert!(recon.subset_by_image_indices(&[n], false).is_err());
    assert!(recon.subset_by_image_indices(&[0, 0], false).is_err());
}

#[test]
fn test_subset_filters_rig_frame_data() {
    use ndarray::{Array1, Array2};
    use sfmtool_sfmr_format::{FramesMetadata, RigDefinition, RigsMetadata};

    // Start from the demo (8 images) and attach a trivial rig/frame
    // structure: one single-sensor rig, one frame per image.
    let mut recon = SfmrReconstruction::demo(1000);
    let n_images = recon.image_set.images.len();
    let rig_def = RigDefinition {
        name: "rig0".to_string(),
        sensor_count: 1,
        sensor_offset: 0,
        ref_sensor_name: "sensor0".to_string(),
        sensor_names: vec!["sensor0".to_string()],
    };
    recon.image_set.rig_frame_data = Some(RigFrameData {
        rigs_metadata: RigsMetadata {
            rig_count: 1,
            sensor_count: 1,
            rigs: vec![rig_def],
        },
        sensor_camera_indexes: Array1::from_vec(vec![0u32]),
        sensor_quaternions_wxyz: Array2::from_shape_vec((1, 4), vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
        sensor_translations_xyz: Array2::from_shape_vec((1, 3), vec![0.0, 0.0, 0.0]).unwrap(),
        frames_metadata: FramesMetadata {
            frame_count: n_images as u32,
        },
        rig_indexes: Array1::from_vec(vec![0u32; n_images]),
        image_sensor_indexes: Array1::from_vec(vec![0u32; n_images]),
        image_frame_indexes: Array1::from_vec((0..n_images as u32).collect()),
    });

    // Keep images 0, 3, 5 — three frames survive and must be remapped to 0,1,2.
    let subset = recon.subset_by_image_indices(&[0, 3, 5], false).unwrap();
    let rf = subset.image_set.rig_frame_data.as_ref().unwrap();
    assert_eq!(rf.frames_metadata.frame_count, 3);
    assert_eq!(rf.rig_indexes.len(), 3);
    assert_eq!(rf.image_frame_indexes.to_vec(), vec![0, 1, 2]);
    // Sensor definitions are unchanged.
    assert_eq!(rf.rigs_metadata.rig_count, 1);
    assert_eq!(rf.sensor_camera_indexes.to_vec(), vec![0]);

    // Rig columns that do not fit the images or the frames are refused.
    type RigEdit = fn(&mut RigFrameData);
    let edits: [(&str, RigEdit); 4] = [
        (
            "image_frame_indexes row 5: frame index 8 out of range for 8 rig frames",
            |rf| rf.image_frame_indexes[5] = 8,
        ),
        (
            "image_frame_indexes has 2 rows and none for image 3",
            |rf| rf.image_frame_indexes = Array1::zeros(2),
        ),
        (
            "image_sensor_indexes has 2 rows and none for image 3",
            |rf| rf.image_sensor_indexes = Array1::zeros(2),
        ),
        ("rig_indexes has 4 rows and none for rig frame 5", |rf| {
            rf.rig_indexes = Array1::zeros(4)
        }),
    ];
    for (message, edit) in edits {
        let mut edited = recon.clone();
        edit(edited.image_set.rig_frame_data.as_mut().unwrap());
        assert_eq!(
            edited.subset_by_image_indices(&[0, 3, 5], false).err(),
            Some(message.to_string())
        );
    }

    // A missing row that no kept frame needs is not read.
    let mut shorter = recon.clone();
    shorter
        .image_set
        .rig_frame_data
        .as_mut()
        .unwrap()
        .rig_indexes = Array1::zeros(6);
    shorter.subset_by_image_indices(&[0, 3, 5], false).unwrap();
}

/// Build an `embedded_patches` reconstruction from the sift_files `demo`, by
/// dropping the `.sift`-link arrays and substituting inline keypoints + a
/// per-image hash. Keypoint row `i` holds `[2i, 2i+1]` so a test can assert
/// exactly which observation rows survive an edit. Every image hash is `[7; 16]`.
fn demo_embedded(num_points: usize) -> SfmrReconstruction {
    let mut data = SfmrReconstruction::demo(num_points).to_sfmr_data();
    let m = data.metadata.observation_count as usize;
    let n = data.metadata.image_count as usize;
    data.metadata.feature_source = FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    data.feature_indexes = None;
    data.feature_tool_hashes = None;
    data.sift_content_hashes = None;
    data.image_file_hashes = Some(vec![[7u8; 16]; n]);
    data.keypoints_xy = Some(ndarray::Array2::from_shape_fn((m, 2), |(i, c)| {
        (i * 2 + c) as f32
    }));
    SfmrReconstruction::from_sfmr_data(data).expect("embedded should load")
}

#[test]
fn test_embedded_patches_round_trips_through_reconstruction() {
    // Build an embedded_patches SfmrData by hand (drop the .sift-link arrays, add
    // inline keypoints + image hash), load it, and round-trip it back.
    let recon = demo_embedded(10);
    let n = recon.image_set.images.len();
    let kp_expected = recon.keypoints_xy().unwrap().clone();

    assert_eq!(recon.feature_source(), FEATURE_SOURCE_EMBEDDED_PATCHES);
    assert_eq!(recon.keypoints_xy().unwrap(), &kp_expected);
    assert_eq!(recon.image_file_hashes().unwrap().len(), n);
    // Feature-index machinery is empty for embedded (placeholders only).
    assert!(recon
        .point_set
        .image_feature_to_point
        .iter()
        .all(|m| m.is_empty()));

    // Round-trips back to embedded columns, .sift-link arrays absent.
    let out = recon.to_sfmr_data();
    assert_eq!(out.metadata.feature_source, FEATURE_SOURCE_EMBEDDED_PATCHES);
    assert_eq!(out.keypoints_xy.unwrap(), kp_expected);
    assert!(out.image_file_hashes.is_some());
    assert!(out.feature_indexes.is_none());
    assert!(out.feature_tool_hashes.is_none());
    assert!(out.sift_content_hashes.is_none());
}

#[test]
fn test_recompute_point_errors_embedded_uses_inline_keypoints() {
    // An embedded_patches recon has no `.sift` files; recomputing errors must
    // use the inline keypoints instead of trying (and failing) to read `.sift`.
    // The sift_files path on the same synthetic recon would error on the missing
    // `.sift`, so a successful Ok here proves the embedded branch is taken.
    let mut recon = demo_embedded(10);
    recon
        .recompute_point_errors()
        .expect("embedded recompute must not read .sift");
    assert!(recon
        .point_set
        .points
        .iter()
        .all(|p| p.rms_reprojection_error.is_finite()));
}

#[test]
fn test_recompute_infinity_point_errors_embedded() {
    // Flag one point as at-infinity; the infinity-only recompute must run
    // against the inline keypoints (no `.sift`) and leave a finite error.
    let mut recon = demo_embedded(10);
    recon.point_set.points[0].position = nalgebra::Point3::new(0.0, 0.0, -1.0);
    recon.point_set.points[0].w = 0.0;
    recon
        .recompute_infinity_point_errors()
        .expect("embedded infinity recompute must not read .sift");
    assert!(recon.point_set.points[0].rms_reprojection_error.is_finite());
}

#[test]
fn test_rescore_marked_points_matches_full_recompute() {
    // Scoring a few marked points gives each the value the full recompute
    // gives it, a point at infinity and one behind every camera included, and
    // leaves the unmarked points' stored errors alone.
    let mut recon = demo_embedded(10);
    recon.point_set.points[0].position = nalgebra::Point3::new(0.0, 0.0, -1.0);
    recon.point_set.points[0].w = 0.0;
    recon.point_set.points[3].position = nalgebra::Point3::new(0.0, 0.0, -1.0e6);
    for p in &mut recon.point_set.points {
        p.rms_reprojection_error = -1.0;
    }
    let mut full = recon.clone();
    full.recompute_point_errors().unwrap();

    let marked: Vec<bool> = (0..10).map(|p| p % 3 == 0).collect();
    assert!(recon.rescore_points_from_inline_keypoints(&marked));
    for (p, &mark) in marked.iter().enumerate() {
        let got = recon.point_set.points[p].rms_reprojection_error;
        if mark {
            assert_eq!(got, full.point_set.points[p].rms_reprojection_error);
        } else {
            assert_eq!(got, -1.0, "point {p} is not marked");
        }
    }
}

#[test]
fn test_to_sfmr_data_is_sift_files() {
    // A reconstruction round-trips as a sift_files v4 file.
    let data = SfmrReconstruction::demo(10).to_sfmr_data();
    assert_eq!(data.metadata.feature_source, FEATURE_SOURCE_SIFT_FILES);
    assert!(data.feature_indexes.is_some());
    assert_eq!(
        data.keypoints_xy.as_ref().map(|k| k.nrows()),
        Some(data.image_indexes.len())
    );
    assert!(data.image_file_hashes.is_none());
}

#[test]
fn test_filter_points_keeps_embedded_keypoints_parallel() {
    // demo observes each point by 2 cameras, so observations are grouped by
    // point: point i owns keypoint rows 2i and 2i+1 (values [2k] / [2k+1]).
    let recon = demo_embedded(4);
    let mask = vec![true, false, true, false];
    let out = recon.filter_points_by_mask(&mask);

    assert_eq!(out.feature_source(), FEATURE_SOURCE_EMBEDDED_PATCHES);
    assert_eq!(out.point_count(), 2);

    // Surviving observations are the rows for points 0 and 2 — source rows
    // [0, 1, 4, 5] — kept in order and still parallel to the new tracks.
    let kp = out.keypoints_xy().unwrap();
    assert_eq!(kp.nrows(), out.point_set.tracks.len());
    assert_eq!(kp.nrows(), 4);
    assert_eq!([kp[[0, 0]], kp[[0, 1]]], [0.0, 1.0]); // source row 0
    assert_eq!([kp[[1, 0]], kp[[1, 1]]], [2.0, 3.0]); // source row 1
    assert_eq!([kp[[2, 0]], kp[[2, 1]]], [8.0, 9.0]); // source row 4
    assert_eq!([kp[[3, 0]], kp[[3, 1]]], [10.0, 11.0]); // source row 5

    // Images are untouched, so the per-image hashes pass through unchanged.
    assert_eq!(
        out.image_file_hashes().unwrap(),
        recon.image_file_hashes().unwrap()
    );
    out.validate_observation_columns().unwrap();
}

#[test]
fn test_se3_transform_preserves_embedded_columns() {
    use crate::geometry::RotQuaternion;
    use crate::Se3Transform;
    use nalgebra::{UnitQuaternion, Vector3};

    let recon = demo_embedded(4);
    let kp0 = recon.keypoints_xy().unwrap().clone();

    // 2D features are pose-invariant: a similarity transform must not touch the
    // keypoints or the per-image hashes.
    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(
        &Vector3::z_axis(),
        std::f64::consts::FRAC_PI_3,
    ));
    let t = Se3Transform::new(rot, Vector3::new(1.0, -2.0, 0.5), 1.5);
    let out = recon.apply_se3_transform(&t);

    assert_eq!(out.feature_source(), FEATURE_SOURCE_EMBEDDED_PATCHES);
    assert_eq!(out.keypoints_xy().unwrap(), &kp0);
    assert_eq!(
        out.image_file_hashes().unwrap(),
        recon.image_file_hashes().unwrap()
    );
    out.validate_observation_columns().unwrap();
}

#[test]
fn test_subset_by_image_indices_keeps_embedded() {
    let recon = demo_embedded(4);
    let n_obs_before = recon.point_set.tracks.len();
    // Keep a subset of images; embedded_patches is now supported.
    let sub = recon
        .subset_by_image_indices(&[0, 2], true)
        .expect("subset must support embedded_patches");
    assert_eq!(sub.image_set.images.len(), 2);
    assert_eq!(sub.feature_source(), FEATURE_SOURCE_EMBEDDED_PATCHES);
    // The inline keypoints stay parallel to the filtered tracks, and every
    // observation references a kept (remapped) image.
    let kp = sub
        .keypoints_xy()
        .expect("embedded_patches keeps keypoints");
    assert_eq!(kp.shape()[0], sub.point_set.tracks.len());
    for obs in &sub.point_set.tracks {
        assert!((obs.image_index as usize) < sub.image_set.images.len());
    }
    // Observations on the two removed images are gone.
    assert!(sub.point_set.tracks.len() < n_obs_before);
    // The SIFT-only feature→point maps stay empty for embedded_patches.
    assert!(sub
        .point_set
        .image_feature_to_point
        .iter()
        .all(|m| m.is_empty()));
}

#[test]
fn test_find_points_at_infinity_rejects_embedded() {
    let recon = demo_embedded(4);
    let Err(err) = recon.find_points_at_infinity(
        1.0,
        0.7,
        0.8,
        2,
        None,
        None,
        &crate::progress::Progress::none(),
    ) else {
        panic!("find_points_at_infinity must reject embedded_patches");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("embedded_patches"),
        "unexpected message: {msg}"
    );
}

#[test]
fn test_validate_observation_columns_detects_desync() {
    // Healthy reconstructions in both modes pass.
    SfmrReconstruction::demo(4)
        .validate_observation_columns()
        .unwrap();
    demo_embedded(4).validate_observation_columns().unwrap();

    // Truncating keypoints below the observation count is caught.
    let mut recon = demo_embedded(4);
    if let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() {
        *keypoints_xy = keypoints_xy.select(ndarray::Axis(0), &[0, 1]);
    }
    let err = recon
        .validate_observation_columns()
        .expect_err("desynced keypoints must be rejected");
    assert!(err.contains("keypoints_xy"), "unexpected message: {err}");

    // An embedded_patches value states each observation only by its pixel, so
    // one without the column is refused; a sift_files one is not.
    let mut recon = demo_embedded(4);
    recon.point_set.keypoints_xy = None;
    let err = recon
        .validate_observation_columns()
        .expect_err("embedded_patches without keypoints must be rejected");
    assert!(
        err.contains("embedded_patches") && err.contains("keypoints_xy"),
        "unexpected message: {err}"
    );
    SfmrReconstruction::demo_without_keypoints(4)
        .validate_observation_columns()
        .unwrap();
}

#[test]
fn test_validate_observation_columns_refuses_a_track_row_past_the_image_set() {
    for mut recon in [SfmrReconstruction::demo(4), demo_embedded(4)] {
        let n_img = recon.image_count();
        recon.point_set.validate_track_image_indexes(n_img).unwrap();
        // The last image is a valid index; one past it is not.
        recon.point_set.tracks[3].image_index = (n_img - 1) as u32;
        recon.validate_observation_columns().unwrap();
        recon.point_set.tracks[3].image_index = n_img as u32;
        let err = recon
            .validate_observation_columns()
            .expect_err("a row past the image set must be rejected");
        assert_eq!(
            err,
            format!("track row 3: image index {n_img} out of range for {n_img} images")
        );
        assert_eq!(
            recon.point_set.validate_track_image_indexes(n_img),
            Err(err)
        );
    }
}

#[test]
fn test_from_sfmr_data_refuses_a_track_row_past_the_image_set() {
    // A `sift_files` value without an inline keypoint column: the format
    // reader checks a row's image only where it reads that column, and the
    // per-image feature maps are built from the rows, so this used to panic.
    for recon in [SfmrReconstruction::demo(4), demo_embedded(4)] {
        let n_img = recon.image_count();
        let mut data = recon.to_sfmr_data();
        data.image_indexes[1] = n_img as u32 + 5;
        let Err(SfmrError::InvalidFormat(msg)) = SfmrReconstruction::from_sfmr_data(data) else {
            panic!("a row past the image set must be refused");
        };
        assert_eq!(
            msg,
            format!(
                "track row 1: image index {} out of range for {n_img} images",
                n_img + 5
            )
        );
    }
}

#[test]
fn test_from_sfmr_data_builds_the_feature_maps_of_a_valid_value() {
    let recon = SfmrReconstruction::demo(4);
    let back = SfmrReconstruction::from_sfmr_data(recon.to_sfmr_data()).unwrap();
    assert_eq!(
        back.point_set.image_feature_to_point,
        recon.point_set.image_feature_to_point
    );
    assert_eq!(
        back.point_set.max_track_feature_index,
        recon.point_set.max_track_feature_index
    );
    assert_eq!(
        back.point_set.image_feature_to_point.len(),
        back.image_count()
    );
}

/// The `sift_files` `demo`, given its own inline keypoint column. Row `i`
/// holds `[2i, 2i+1]` -- the same values `demo_embedded` writes -- so the two
/// fixtures state the same observation coordinates in the two different modes.
fn demo_sift_files_inline(num_points: usize) -> SfmrReconstruction {
    let mut data = SfmrReconstruction::demo(num_points).to_sfmr_data();
    let m = data.metadata.observation_count as usize;
    data.keypoints_xy = Some(ndarray::Array2::from_shape_fn((m, 2), |(i, c)| {
        (i * 2 + c) as f32
    }));
    SfmrReconstruction::from_sfmr_data(data).expect("sift_files + keypoints should load")
}

#[test]
fn test_sift_files_inline_keypoints_round_trip_through_reconstruction() {
    let recon = demo_sift_files_inline(10);
    let kp_expected = recon.keypoints_xy().expect("inline column").clone();

    // The mode is unchanged: the .sift link is still there, the inline column
    // rides alongside it.
    assert_eq!(recon.feature_source(), FEATURE_SOURCE_SIFT_FILES);
    assert_eq!(
        recon.feature_indexes().unwrap().len(),
        recon.point_set.tracks.len()
    );
    assert_eq!(kp_expected.nrows(), recon.point_set.tracks.len());
    recon.validate_observation_columns().unwrap();

    // And it survives the trip back out to SfmrData, alongside the .sift-link
    // arrays and with no embedded_patches column invented.
    let out = recon.to_sfmr_data();
    assert_eq!(out.metadata.feature_source, FEATURE_SOURCE_SIFT_FILES);
    assert_eq!(out.keypoints_xy.unwrap(), kp_expected);
    assert!(out.feature_indexes.is_some());
    assert!(out.feature_tool_hashes.is_some());
    assert!(out.sift_content_hashes.is_some());
    assert!(out.image_file_hashes.is_none());

    // A sift_files reconstruction without the column still reports none.
    assert!(SfmrReconstruction::demo_without_keypoints(10)
        .keypoints_xy()
        .is_none());
}

#[test]
fn test_filter_points_keeps_sift_files_inline_keypoints_parallel() {
    // demo observes each point by 2 cameras, so observations are grouped by
    // point: point i owns keypoint rows 2i and 2i+1 (values [2k] / [2k+1]).
    let recon = demo_sift_files_inline(4);
    let mask = vec![true, false, true, false];
    let out = recon.filter_points_by_mask(&mask);

    assert_eq!(out.feature_source(), FEATURE_SOURCE_SIFT_FILES);
    assert_eq!(out.point_count(), 2);

    // Surviving observations are the rows for points 0 and 2 -- source rows
    // [0, 1, 4, 5] -- and the inline column selects exactly the same rows the
    // feature indexes do.
    let kp = out.keypoints_xy().expect("inline column survives");
    assert_eq!(kp.nrows(), out.point_set.tracks.len());
    assert_eq!(kp.nrows(), 4);
    assert_eq!([kp[[0, 0]], kp[[0, 1]]], [0.0, 1.0]); // source row 0
    assert_eq!([kp[[1, 0]], kp[[1, 1]]], [2.0, 3.0]); // source row 1
    assert_eq!([kp[[2, 0]], kp[[2, 1]]], [8.0, 9.0]); // source row 4
    assert_eq!([kp[[3, 0]], kp[[3, 1]]], [10.0, 11.0]); // source row 5
    out.validate_observation_columns().unwrap();
}

#[test]
fn test_subset_by_image_indices_keeps_sift_files_inline_in_lockstep() {
    let recon = demo_sift_files_inline(4);
    let sub = recon
        .subset_by_image_indices(&[0, 2], true)
        .expect("subset must keep the inline column");

    assert_eq!(sub.feature_source(), FEATURE_SOURCE_SIFT_FILES);
    let kp = sub.keypoints_xy().expect("inline column survives");
    assert_eq!(kp.nrows(), sub.point_set.tracks.len());
    sub.validate_observation_columns().unwrap();

    // The two modes carry the same coordinates, so subsetting the same images
    // must select the same rows in both -- that is what lockstep means here.
    let embedded = demo_embedded(4)
        .subset_by_image_indices(&[0, 2], true)
        .expect("embedded subset");
    assert_eq!(kp, embedded.keypoints_xy().expect("embedded keypoints"));
}

#[test]
fn test_validate_observation_columns_detects_a_sift_files_inline_desync() {
    demo_sift_files_inline(4)
        .validate_observation_columns()
        .unwrap();

    let mut recon = demo_sift_files_inline(4);
    if let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() {
        *keypoints_xy = keypoints_xy.select(ndarray::Axis(0), &[0, 1]);
    }
    let err = recon
        .validate_observation_columns()
        .expect_err("a desynced inline column must be rejected");
    assert!(err.contains("keypoints_xy"), "unexpected message: {err}");
}

#[test]
fn test_recompute_point_errors_sift_files_prefers_inline_keypoints() {
    // This synthetic workspace has no `.sift` files, so the plain sift_files
    // recon cannot recompute at all -- and the one carrying the inline column
    // can, producing exactly what the embedded twin over the same coordinates
    // produces.
    SfmrReconstruction::demo_without_keypoints(10)
        .recompute_point_errors()
        .expect_err("no .sift on disk");

    let mut inline = demo_sift_files_inline(10);
    inline
        .recompute_point_errors()
        .expect("the inline column answers without any .sift");

    let mut embedded = demo_embedded(10);
    embedded.recompute_point_errors().unwrap();

    for (i, (a, b)) in inline
        .point_set
        .points
        .iter()
        .zip(&embedded.point_set.points)
        .enumerate()
    {
        assert!(
            a.rms_reprojection_error.is_finite(),
            "point {i} error must be finite"
        );
        assert_eq!(
            a.rms_reprojection_error, b.rms_reprojection_error,
            "point {i} error differs from embedded"
        );
    }
}

#[test]
fn test_compute_observation_reprojection_errors_sift_files_prefers_inline() {
    let recon = demo_sift_files_inline(6);
    // Reading `.sift` is what the same call does without the column.
    SfmrReconstruction::demo_without_keypoints(6)
        .compute_observation_reprojection_errors(0)
        .expect_err("no .sift on disk");

    let results = recon
        .compute_observation_reprojection_errors(0)
        .expect("the inline column answers without any .sift");
    assert_eq!(
        results.len(),
        recon.point_set.image_feature_to_point[0].len()
    );
    assert!(!results.is_empty());

    // Each pair measures the reprojection against that observation's own inline
    // row, found by crossing the feature-keyed map with the observation rows.
    let keypoints_xy = recon.keypoints_xy().unwrap();
    let image = &recon.image_set.images[0];
    let camera = &recon.image_set.cameras[image.camera_index as usize];
    for (feature_index, error) in &results {
        let point_index = recon.point_set.image_feature_to_point[0][feature_index];
        let row = recon
            .observation_row(0, point_index, *feature_index)
            .expect("every tracked feature has an observation row");
        let point = &recon.point_set.points[point_index as usize];
        let expected = super::recompute::observation_reprojection_error(
            &image.quaternion_wxyz,
            &image.translation_xyz,
            camera,
            &point.position,
            point.is_at_infinity(),
            [keypoints_xy[[row, 0]] as f64, keypoints_xy[[row, 1]] as f64],
        )
        .expect("the demo points image") as f32;
        assert_eq!(*error, expected);
    }
}

#[test]
fn test_compute_observation_reprojection_errors_embedded() {
    // An embedded_patches reconstruction has no feature indexes, so its
    // `image_feature_to_point` maps are empty. The errors must still come back
    // one per observation of the image, each keyed by its row in `tracks`.
    let recon = demo_embedded_projected(10);
    assert!(recon.point_set.image_feature_to_point[0].is_empty());

    for image_index in 0..recon.image_set.images.len() {
        let rows: Vec<u32> = recon
            .point_set
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, obs)| obs.image_index as usize == image_index)
            .map(|(row, _)| row as u32)
            .collect();
        assert!(!rows.is_empty(), "image {image_index} observes points");

        let results = recon
            .compute_observation_reprojection_errors(image_index)
            .expect("the inline column answers without any .sift");
        let ids: Vec<u32> = results.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, rows, "image {image_index}");
        // The fixture's keypoints are the exact projections of their points.
        for (row, error) in &results {
            assert!(
                error.is_finite() && *error < 1e-3,
                "image {image_index} row {row}: error {error}"
            );
        }
    }

    // Moving one keypoint moves that observation's error by the same distance.
    let mut moved = recon.clone();
    let row = 0usize;
    let image_index = moved.point_set.tracks[row].image_index as usize;
    if let Some(keypoints_xy) = moved.point_set.keypoints_xy.as_mut() {
        keypoints_xy[[row, 0]] += 3.0;
        keypoints_xy[[row, 1]] += 4.0;
    }
    let results = moved
        .compute_observation_reprojection_errors(image_index)
        .unwrap();
    let (_, error) = results
        .iter()
        .find(|&&(id, _)| id as usize == row)
        .expect("row 0 is an observation of its image");
    assert!((error - 5.0).abs() < 1e-3, "error {error}");
}

// ── Loading a current file ──────────────────────────────────────────────

fn assert_rotations_close(a: &UnitQuaternion<f64>, b: &UnitQuaternion<f64>, ctx: &str) {
    let ra = a.to_rotation_matrix();
    let rb = b.to_rotation_matrix();
    for r in 0..3 {
        for c in 0..3 {
            assert!(
                (ra[(r, c)] - rb[(r, c)]).abs() < 1e-9,
                "{ctx}: rotation mismatch at ({r}, {c}): {} vs {}",
                ra[(r, c)],
                rb[(r, c)]
            );
        }
    }
}

/// An `embedded_patches` reconstruction whose inline keypoints are the *exact*
/// projections of its own points, and whose stored errors describe that
/// geometry.
///
/// The point is self-consistency: every observation lies in front of its camera
/// and reprojects onto its keypoint, so any convention conversion applied to
/// the loaded content — which flips the camera frame — pushes every point
/// behind its camera and collapses the recomputed errors.
fn demo_embedded_projected(num_points: usize) -> SfmrReconstruction {
    let mut recon = demo_embedded(num_points);
    let mut keypoints = recon.keypoints_xy().unwrap().clone();
    for (obs_index, obs) in recon.point_set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let point = &recon.point_set.points[obs.point_index as usize];
        let p_cam = image.quaternion_wxyz * point.position.coords + image.translation_xyz;
        assert!(
            p_cam.z < 0.0,
            "demo geometry must be in front of its cameras"
        );
        let (u, v) = camera.project(p_cam.x / -p_cam.z, p_cam.y / -p_cam.z);
        keypoints[[obs_index, 0]] = u as f32;
        keypoints[[obs_index, 1]] = v as f32;
    }
    if let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() {
        *keypoints_xy = keypoints;
    }
    // The writer requires the patch frame in this mode, and the frame is
    // world-space, so it also witnesses a world rotation applied by mistake.
    let p = recon.point_set.points.len();
    recon.point_set.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((p, 3), |(_, c)| {
        [0.0625f32, 0.0, 0.0][c]
    }));
    recon.point_set.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((p, 3), |(_, c)| {
        [0.0, 0.03125f32, 0.0][c]
    }));
    recon.recompute_point_errors().unwrap();
    recon
}

/// Every observation of `recon` reprojects onto its inline keypoint, within
/// `tol` pixels and in front of its camera.
fn assert_projects_onto_keypoints(recon: &SfmrReconstruction, tol: f64, ctx: &str) {
    let keypoints = recon.keypoints_xy().expect("embedded_patches fixture");
    for (obs_index, obs) in recon.point_set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let point = &recon.point_set.points[obs.point_index as usize];
        let p_cam = image.quaternion_wxyz * point.position.coords + image.translation_xyz;
        assert!(
            p_cam.z < 0.0,
            "{ctx}: observation {obs_index} is behind its camera (z = {})",
            p_cam.z
        );
        let (u, v) = camera.project(p_cam.x / -p_cam.z, p_cam.y / -p_cam.z);
        assert!(
            u.is_finite() && v.is_finite(),
            "{ctx}: observation {obs_index} projects to a non-finite pixel"
        );
        let du = u - keypoints[[obs_index, 0]] as f64;
        let dv = v - keypoints[[obs_index, 1]] as f64;
        assert!(
            (du * du + dv * dv).sqrt() < tol,
            "{ctx}: observation {obs_index} reprojects {du}, {dv} px off its keypoint"
        );
    }
}

/// A file loads exactly as written, with no convention conversion: a load
/// that flipped the camera frame would leave the point cloud looking right
/// while every camera faced backwards, so the assertion is against the file's
/// own content and its reprojection onto its keypoints.
#[test]
fn test_current_file_loads_without_convention_conversion() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();

    let recon = demo_embedded_projected(24);
    assert_projects_onto_keypoints(&recon, 1e-3, "fixture");

    let mut data = recon.to_sfmr_data();
    let options = sfmtool_sfmr_format::WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let current = dir.join("current.sfmr");
    sfmtool_sfmr_format::write_sfmr_with_options(&current, &mut data, &options).unwrap();

    {
        let mut loaded = SfmrReconstruction::load(&current, &Progress::none()).unwrap();
        let ctx = "current";

        // Poses and points come back exactly as stored — no conversion touched
        // them.
        for (li, ri) in loaded.image_set.images.iter().zip(&recon.image_set.images) {
            let (lq, rq) = (
                li.quaternion_wxyz.quaternion(),
                ri.quaternion_wxyz.quaternion(),
            );
            assert_eq!(
                [lq.w, lq.i, lq.j, lq.k],
                [rq.w, rq.i, rq.j, rq.k],
                "{ctx}: {} rotation changed on load",
                li.name
            );
            assert_eq!(
                li.translation_xyz, ri.translation_xyz,
                "{ctx}: {} translation changed on load",
                li.name
            );
        }
        for (i, (lp, rp)) in loaded
            .point_set
            .points
            .iter()
            .zip(&recon.point_set.points)
            .enumerate()
        {
            assert_eq!(lp.position, rp.position, "{ctx}: point {i} moved on load");
            assert_eq!(lp.w, rp.w, "{ctx}: point {i} changed its w on load");
            // The normals as the write stored them: a finite patched point's
            // is its frame's, which the write set in `data`.
            let written = data.normals_xyz.as_ref().unwrap().row(i);
            assert_eq!(
                [lp.normal.x, lp.normal.y, lp.normal.z],
                [written[0], written[1], written[2]],
                "{ctx}: point {i} normal rotated"
            );
        }
        assert_eq!(
            loaded.point_set.patch_u_halfvec_xyz, recon.point_set.patch_u_halfvec_xyz,
            "{ctx}: patch u half-vectors rotated on load"
        );
        assert_eq!(
            loaded.point_set.patch_v_halfvec_xyz, recon.point_set.patch_v_halfvec_xyz,
            "{ctx}: patch v half-vectors rotated on load"
        );

        // The loaded geometry is self-consistent: every observation is in front
        // of its camera and lands on its keypoint...
        assert_projects_onto_keypoints(&loaded, 1e-3, ctx);

        // ...so recomputing the errors reproduces the stored ones rather than
        // collapsing to the "no observation in front of the camera" zero.
        let stored: Vec<f32> = loaded
            .point_set
            .points
            .iter()
            .map(|p| p.rms_reprojection_error)
            .collect();
        assert!(
            stored.iter().all(|e| e.is_finite()),
            "{ctx}: stored errors must be finite"
        );
        loaded.recompute_point_errors().unwrap();
        let recomputed: Vec<f32> = loaded
            .point_set
            .points
            .iter()
            .map(|p| p.rms_reprojection_error)
            .collect();
        assert_eq!(stored, recomputed, "{ctx}: recomputed errors differ");
    }
}

/// A file that stores a patch surface loads into a reconstruction that holds
/// it, and a save of that reconstruction writes the same content, its content
/// hash included.
#[test]
fn a_file_with_a_patch_surface_loads_and_saves_it_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();

    let mut recon = demo_embedded_projected(24);
    super::patch_surface::test_support::with_test_patch_surface(&mut recon, 4);
    let mut data = recon.to_sfmr_data();
    let path = dir.join("surface.sfmr");
    sfmtool_sfmr_format::write_sfmr(&path, &mut data).unwrap();
    let written = sfmtool_sfmr_format::read_sfmr(&path)
        .unwrap()
        .patch_surface
        .expect("the file holds the pair");
    assert_eq!(Some(&written), recon.point_set.patch_surface());

    let loaded = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    assert_eq!(loaded.point_set.patch_surface(), Some(&written));
    let resaved = dir.join("resaved.sfmr");
    loaded.save(&resaved, &Progress::none()).unwrap();
    assert_eq!(
        sfmtool_sfmr_format::read_sfmr(&resaved)
            .unwrap()
            .patch_surface,
        Some(written)
    );
    let hashes = |path: &std::path::Path| {
        let h = sfmtool_sfmr_format::read_sfmr_content_hash(path).unwrap();
        (h.points3d_xxh128, h.tracks_xxh128, h.content_xxh128)
    };
    assert_eq!(
        hashes(&resaved),
        hashes(&path),
        "a load and a save change no content"
    );
}

/// A file that is loaded and saved again round-trips to the same geometry,
/// and the saved file loads the same way — no conversion is applied on the
/// way in or on the way out.
#[test]
fn test_current_file_round_trips_through_load_and_save() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();

    let recon = demo_embedded_projected(24);
    let mut data = recon.to_sfmr_data();
    let options = sfmtool_sfmr_format::WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let staged = dir.join("staged.sfmr");
    sfmtool_sfmr_format::write_sfmr_with_options(&staged, &mut data, &options).unwrap();

    let loaded = SfmrReconstruction::load(&staged, &Progress::none()).unwrap();
    assert_eq!(
        loaded.metadata.version,
        sfmtool_sfmr_format::SFMR_FORMAT_VERSION
    );
    let resaved = dir.join("resaved.sfmr");
    loaded.save(&resaved, &Progress::none()).unwrap();
    assert_eq!(
        sfmtool_sfmr_format::read_sfmr_metadata(&resaved)
            .unwrap()
            .version,
        sfmtool_sfmr_format::SFMR_FORMAT_VERSION
    );

    let mut reloaded = SfmrReconstruction::load(&resaved, &Progress::none()).unwrap();
    for (li, ri) in reloaded
        .image_set
        .images
        .iter()
        .zip(&recon.image_set.images)
    {
        assert_rotations_close(&li.quaternion_wxyz, &ri.quaternion_wxyz, &li.name);
        assert_eq!(li.translation_xyz, ri.translation_xyz);
    }
    for (lp, rp) in reloaded
        .point_set
        .points
        .iter()
        .zip(&recon.point_set.points)
    {
        assert_eq!(lp.position, rp.position);
        assert_eq!(lp.w, rp.w);
    }
    assert_projects_onto_keypoints(&reloaded, 1e-3, "resaved");
    let stored: Vec<f32> = reloaded
        .point_set
        .points
        .iter()
        .map(|p| p.rms_reprojection_error)
        .collect();
    reloaded.recompute_point_errors().unwrap();
    let recomputed: Vec<f32> = reloaded
        .point_set
        .points
        .iter()
        .map(|p| p.rms_reprojection_error)
        .collect();
    assert_eq!(stored, recomputed, "resaved: recomputed errors differ");
}

/// A current-version `.sfmr` file of `points` demo points, in a temporary
/// directory of its own, with the workspace marker a load resolves against.
/// The directory is returned with the path, and is removed when it drops.
///
/// The marker is what makes the file loadable at all: a load resolves the
/// workspace directory by searching upward for one, and a lone `.sfmr` in a
/// temp directory is refused rather than guessed at.
fn saved_demo(points: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".sfm-workspace.json"), "{}").unwrap();
    let path = dir.path().join("demo.sfmr");
    SfmrReconstruction::demo(points)
        .save(&path, &Progress::none())
        .unwrap();
    (dir, path)
}

/// A save writes the camera count of the camera list, so a value whose camera
/// list an edit grew or shrank saves and reads back without a
/// [`SfmrReconstruction::stamp_save`] first, as one whose image or point count
/// changed does.
#[test]
fn a_save_writes_the_camera_count_of_an_edited_camera_list() {
    let (dir, path) = saved_demo(16);

    let mut grown = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    assert_eq!(grown.metadata.camera_count, 1);
    let second = grown.image_set.cameras[0].clone();
    grown.image_set.cameras.push(second);
    let last = grown.image_set.images.len() - 1;
    grown.image_set.images[last].camera_index = 1;
    let grown_path = dir.path().join("grown.sfmr");
    grown.save(&grown_path, &Progress::none()).unwrap();
    let read = SfmrReconstruction::load(&grown_path, &Progress::none()).unwrap();
    assert_eq!(read.metadata.camera_count, 2);
    assert_eq!(read.camera_count(), 2);
    assert_eq!(read.image_set.images[last].camera_index, 1);

    let mut shrunk = read;
    shrunk.image_set.images[last].camera_index = 0;
    shrunk.image_set.cameras.pop();
    let shrunk_path = dir.path().join("shrunk.sfmr");
    shrunk.save(&shrunk_path, &Progress::none()).unwrap();
    let read = SfmrReconstruction::load(&shrunk_path, &Progress::none()).unwrap();
    assert_eq!(read.metadata.camera_count, 1);
    assert_eq!(read.camera_count(), 1);
}

/// Every number a load writes into the value, as bit patterns: the poses, the
/// points, their patch frames and the observation columns. Bits rather than a
/// tolerance, because the question is whether reporting moved anything at all.
fn load_bits(recon: &SfmrReconstruction) -> Vec<u64> {
    let mut bits = Vec::new();
    for image in &recon.image_set.images {
        bits.push(u64::from(image.camera_index));
        bits.extend(image.quaternion_wxyz.coords.iter().map(|c| c.to_bits()));
        bits.extend(image.translation_xyz.iter().map(|c| c.to_bits()));
        bits.extend(image.name.bytes().map(u64::from));
    }
    for point in &recon.point_set.points {
        bits.extend(point.position.coords.iter().map(|c| c.to_bits()));
        bits.push(point.w.to_bits());
        bits.push(u64::from(point.rms_reprojection_error.to_bits()));
        bits.extend(point.normal.iter().map(|c| u64::from(c.to_bits())));
        bits.extend(point.color.iter().map(|c| u64::from(*c)));
    }
    for observation in &recon.point_set.tracks {
        bits.push(u64::from(observation.image_index));
        bits.push(u64::from(observation.point_index));
    }
    bits.extend(
        recon
            .point_set
            .observation_counts
            .iter()
            .map(|c| u64::from(*c)),
    );
    bits.extend(
        recon
            .point_set
            .observation_offsets
            .iter()
            .map(|o| *o as u64),
    );
    if let Some(keypoints) = recon.point_set.keypoints_xy() {
        bits.extend(keypoints.iter().map(|k| u64::from(k.to_bits())));
    }
    for column in [
        &recon.point_set.patch_u_halfvec_xyz,
        &recon.point_set.patch_v_halfvec_xyz,
    ] {
        if let Some(array) = column.as_ref() {
            bits.extend(array.iter().map(|v| u64::from(v.to_bits())));
        }
    }
    bits
}

/// What a load names, and what it says each stage did.
#[test]
fn a_recorded_load_names_the_read_and_the_derive() {
    let (_dir, path) = saved_demo(32);
    // A version 16 file written without the inline keypoints, and no `.sift`
    // files behind it, so `keypoints` runs and says why it left the column out.
    super::demo::rewrite_as_version_16_without_keypoints(&path);
    let (recon, phases) = load_recording(&path);

    assert_eq!(
        phase_names(&phases),
        ["read", "derive", "keypoints"],
        "{phases:?}"
    );
    let keypoints = phase_note(&phases, "keypoints").expect("a keypoints note");
    assert!(
        keypoints.starts_with("not filled: ") && keypoints.ends_with("no such file"),
        "{keypoints}"
    );
    assert!(recon.keypoints_xy().is_none());
    assert!(
        phases.iter().all(|(_, depth, _)| *depth == 0),
        "a load's stages sit at the top of whatever it was called inside: {phases:?}"
    );

    let read = format!(
        "{} points, {} images",
        recon.point_count(),
        recon.image_count()
    );
    assert_eq!(
        phase_note(&phases, "read"),
        Some(read),
        "the read did not say how much it read"
    );
    let derive = format!("{} observations", recon.point_set.tracks.len());
    assert_eq!(
        phase_note(&phases, "derive"),
        Some(derive),
        "the derive did not say how much came out"
    );
}

/// Reporting is a side channel, so a load that reports has to hand back the
/// value a silent one does, to the bit.
#[test]
fn reporting_moves_not_one_bit_of_what_a_load_returns() {
    let (_dir, path) = saved_demo(48);
    let quiet = SfmrReconstruction::load(&path, &Progress::none()).expect("the file loads");
    let (loud, phases) = load_recording(&path);

    assert!(
        !phases.is_empty(),
        "the recorded load reported nothing, so it proves nothing"
    );
    assert_eq!(
        load_bits(&quiet),
        load_bits(&loud),
        "the two loads disagree about a number"
    );
    // The columns above are the numbers; this is every byte, the thumbnails,
    // the cameras and the depth statistics included, since the hash is taken
    // over exactly what a save of the value would write.
    assert_eq!(
        quiet.content_xxh128().unwrap().content_xxh128,
        loud.content_xxh128().unwrap().content_xxh128,
        "the two loads do not serialise to the same bytes"
    );
    assert_eq!(quiet.workspace_dir, loud.workspace_dir);
}

#[test]
fn test_unit_quaternion_preserving_keeps_unit_bits() {
    // A solved-pose quaternion whose renormalization is a 1-ULP shift in every
    // component (the value behind an intermittent CI round-trip failure); the
    // helper must return the input bits verbatim for this and for any
    // already-normalized quaternion.
    let cases = [
        (
            -0.3632312664362175_f64,
            0.3009881287506981,
            0.3787455030095455,
            0.7962543798211353,
        ),
        (1.0, 0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5, 0.5),
        (
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            -std::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ),
    ];
    for (w, x, y, z) in cases {
        let q = unit_quaternion_preserving(w, x, y, z);
        assert_eq!(q.w.to_bits(), w.to_bits(), "w changed for {w} {x} {y} {z}");
        assert_eq!(q.i.to_bits(), x.to_bits(), "x changed for {w} {x} {y} {z}");
        assert_eq!(q.j.to_bits(), y.to_bits(), "y changed for {w} {x} {y} {z}");
        assert_eq!(q.k.to_bits(), z.to_bits(), "z changed for {w} {x} {y} {z}");
    }
}

#[test]
fn test_unit_quaternion_preserving_normalizes_non_unit() {
    // Anything not already unit takes the normalize path bit-for-bit.
    let (w, x, y, z) = (1.0_f64, -0.4, 0.6, 0.2);
    let got = unit_quaternion_preserving(w, x, y, z);
    let expect = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, x, y, z));
    assert_eq!(got.w.to_bits(), expect.w.to_bits());
    assert_eq!(got.i.to_bits(), expect.i.to_bits());
    assert_eq!(got.j.to_bits(), expect.j.to_bits());
    assert_eq!(got.k.to_bits(), expect.k.to_bits());
    assert!((got.norm() - 1.0).abs() < 1e-15);
}

// ---------------------------------------------------------------------------
// The optional per-observation confidence column.
// ---------------------------------------------------------------------------

/// `demo_embedded` with the per-observation confidence set to each row's index
/// plus one, so a row-selection bug shows up as the wrong value rather than the
/// wrong length. (Plus one because `0` is the reserved "no support" code.)
fn demo_with_observation_confidence(num_points: usize) -> SfmrReconstruction {
    let mut recon = demo_embedded(num_points);
    let m = recon.point_set.tracks.len();
    recon.point_set.observation_confidence = Some((0..m).map(|i| (i + 1) as u8).collect());
    recon.validate_observation_columns().unwrap();
    recon
}

#[test]
fn test_observation_confidence_round_trips_through_sfmr_data() {
    let recon = demo_with_observation_confidence(4);
    let expected = recon.point_set.observation_confidence.clone().unwrap();
    let data = recon.to_sfmr_data();
    let arr = data
        .observation_confidence
        .as_ref()
        .expect("to_sfmr_data must carry the column");
    assert_eq!(arr.len(), data.metadata.observation_count as usize);
    assert_eq!(arr.to_vec(), expected);
    let back = SfmrReconstruction::from_sfmr_data(data).unwrap();
    assert_eq!(back.point_set.observation_confidence.unwrap(), expected);
}

#[test]
fn test_filter_points_selects_observation_confidence_by_observation_row() {
    // demo observes each point by 2 cameras, so point i owns observation rows
    // 2i and 2i+1 — and the confidence follows THOSE rows, not the point rows.
    let recon = demo_with_observation_confidence(4);
    let out = recon.filter_points_by_mask(&[true, false, true, false]);
    let confidence = out
        .point_set
        .observation_confidence
        .clone()
        .expect("column must survive");
    assert_eq!(confidence.len(), out.point_set.tracks.len());
    // Source observation rows [0, 1, 4, 5] -> values [1, 2, 5, 6].
    assert_eq!(confidence, vec![1, 2, 5, 6]);
    out.validate_observation_columns().unwrap();
}

#[test]
fn test_subset_by_image_indices_selects_observation_confidence_in_lockstep() {
    // Dropping an image drops the observations made in it, and the confidence
    // must lose exactly those rows — the same selection `keypoints_xy` takes.
    let recon = demo_with_observation_confidence(4);
    let keep_image = recon.point_set.tracks[0].image_index;
    let kept_rows: Vec<u8> = recon
        .point_set
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, o)| o.image_index == keep_image)
        .map(|(i, _)| (i + 1) as u8)
        .collect();
    let out = recon
        .subset_by_image_indices(&[keep_image], true)
        .expect("subset should succeed");
    let confidence = out
        .point_set
        .observation_confidence
        .clone()
        .expect("column must survive");
    assert_eq!(confidence.len(), out.point_set.tracks.len());
    assert_eq!(confidence, kept_rows);
    let kp = out.keypoints_xy().unwrap();
    assert_eq!(
        kp.nrows(),
        confidence.len(),
        "still parallel to the keypoints"
    );
    out.validate_observation_columns().unwrap();
}

#[test]
fn test_se3_transform_carries_observation_confidence_verbatim() {
    // A rigid transform moves geometry and touches no observation, so the column
    // passes through untouched rather than being recomputed or dropped.
    use crate::geometry::RotQuaternion;
    use crate::Se3Transform;
    use nalgebra::{UnitQuaternion, Vector3};

    let recon = demo_with_observation_confidence(4);
    let expected = recon.point_set.observation_confidence.clone().unwrap();
    let t = Se3Transform::new(
        RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(
            &Vector3::z_axis(),
            std::f64::consts::FRAC_PI_3,
        )),
        Vector3::new(1.0, -2.0, 0.5),
        1.5,
    );
    let out = recon.apply_se3_transform(&t);
    assert_eq!(out.point_set.observation_confidence.unwrap(), expected);
}

#[test]
fn test_validate_observation_columns_detects_a_confidence_desync() {
    let mut recon = demo_with_observation_confidence(4);
    recon.point_set.observation_confidence = Some(vec![255; recon.point_set.tracks.len() - 1]);
    let err = recon.validate_observation_columns().unwrap_err();
    assert!(
        err.contains("observation_confidence"),
        "the message must name the column: {err}"
    );

    // Absent is always valid: it means "no information", not a desync.
    recon.point_set.observation_confidence = None;
    recon.validate_observation_columns().unwrap();
}

#[test]
fn test_observation_confidence_is_valid_in_sift_files_mode_too() {
    // It rates an observation, so it does not care which column backs one.
    let mut recon = SfmrReconstruction::demo(3);
    assert_eq!(recon.feature_source(), FEATURE_SOURCE_SIFT_FILES);
    let m = recon.point_set.tracks.len();
    recon.point_set.observation_confidence = Some((0..m).map(|i| (i + 1) as u8).collect());
    recon.validate_observation_columns().unwrap();
    let back = SfmrReconstruction::from_sfmr_data(recon.to_sfmr_data()).unwrap();
    assert_eq!(back.point_set.observation_confidence.unwrap().len(), m);
}

#[test]
fn test_recompute_point_errors_fisheye_keeps_past_ninety_observations() {
    // Regression: `observation_reprojection_error` applied the perspective
    // cheirality test (`z >= 0` is behind) and the gnomonic `(x/-z, y/-z)`
    // projection to EVERY model, so on an equidistant capture every
    // observation past 90 deg off axis returned `None` and dropped out of the
    // point's mean — 18-37% of the observations of a >180 deg capture, and the
    // stored error is what the points-at-infinity classifier calibrates its
    // angular noise from. A point observed ONLY past 90 deg used to come back
    // with the "no valid observation" error of 0.0.
    use crate::camera::{CameraIntrinsics, CameraModel};
    use nalgebra::{Point3, UnitQuaternion, Vector3};

    let mut recon = demo_embedded(6);
    let cam = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    recon.image_set.cameras = vec![cam.clone()];
    for im in recon.image_set.images.iter_mut() {
        im.camera_index = 0;
        im.quaternion_wxyz = UnitQuaternion::identity();
        im.translation_xyz = Vector3::zeros();
    }
    // Point 0 sits at theta = 100 deg off the optical axis: past the 90 deg
    // horizon, inside the sensor's own 99.6 deg inscribed image circle only at
    // the diagonal, and squarely inside the model's domain.
    let theta: f64 = 100f64.to_radians();
    let dir = Vector3::new(theta.sin(), 0.0, -theta.cos());
    for (p_idx, pt) in recon.point_set.points.iter_mut().enumerate() {
        pt.position = Point3::from(dir * (3.0 + p_idx as f64));
        pt.w = 1.0;
    }
    assert!(
        (recon.image_set.images[0].quaternion_wxyz * recon.point_set.points[0].position.coords).z
            > 0.0,
        "fixture must be past 90 deg (canonical z > 0)"
    );

    // Plant each observation's keypoint 2 px along +u from the exact
    // projection, so the recomputed RMS error must be exactly 2 px.
    let projected: Vec<[f32; 2]> = (0..recon.point_set.tracks.len())
        .map(|k| {
            let obs = &recon.point_set.tracks[k];
            let p_idx = recon
                .point_set
                .observation_offsets
                .windows(2)
                .position(|w| (w[0]..w[1]).contains(&k))
                .expect("observation belongs to a point");
            let image = &recon.image_set.images[obs.image_index as usize];
            let p_cam = image.quaternion_wxyz * recon.point_set.points[p_idx].position.coords
                + image.translation_xyz;
            let (u, v) = cam.ray_to_pixel([p_cam.x, p_cam.y, p_cam.z]).unwrap();
            [(u + 2.0) as f32, v as f32]
        })
        .collect();
    match recon.point_set.keypoints_xy.as_mut() {
        Some(keypoints_xy) => {
            for (k, uv) in projected.iter().enumerate() {
                keypoints_xy[[k, 0]] = uv[0];
                keypoints_xy[[k, 1]] = uv[1];
            }
        }
        None => panic!("demo_embedded must be an embedded_patches recon"),
    }

    recon.recompute_point_errors().unwrap();
    for (i, p) in recon.point_set.points.iter().enumerate() {
        assert!(
            (p.rms_reprojection_error - 2.0).abs() < 1e-2,
            "point {i} error {} — a past-90-degree observation was dropped",
            p.rms_reprojection_error
        );
    }
}

#[test]
fn test_observation_reprojection_error_is_bit_identical_to_the_gnomonic_expression() {
    // `observation_reprojection_error` routes every model through
    // `ray_to_pixel`. On the perspective family's valid domain that call is
    // documented equivalent to the explicit cheirality + gnomonic + `project`
    // expression it replaced; this pins the equivalence bitwise — the
    // pinhole-fleet byte-inertness argument in miniature.
    use super::recompute::observation_reprojection_error;
    use crate::camera::{CameraIntrinsics, CameraModel};
    use nalgebra::{Point3, UnitQuaternion, Vector3};

    let cameras = [
        CameraIntrinsics {
            model: CameraModel::SimplePinhole {
                focal_length: 1409.9,
                principal_point_x: 1020.0,
                principal_point_y: 768.0,
            },
            width: 2040,
            height: 1536,
            rolling_shutter: None,
        },
        CameraIntrinsics {
            model: CameraModel::SimpleRadial {
                focal_length: 1409.9,
                principal_point_x: 1020.0,
                principal_point_y: 768.0,
                radial_distortion_k1: -0.05,
            },
            width: 2040,
            height: 1536,
            rolling_shutter: None,
        },
    ];
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.3);
    let translation = Vector3::new(0.2, -0.1, 0.4);
    let observed = [900.0, 700.0];
    for cam in &cameras {
        for i in 0..40 {
            for j in 0..40 {
                // z = −3 keeps every ray well inside the −0.05 polynomial's
                // principal branch (normalized radius ≲ 0.5 vs the 2.58 bound),
                // where the two expressions must agree exactly; the rotation
                // pushes a few grid corners behind the camera to cover the
                // `None` side too.
                let point = Point3::new((i as f64 - 19.5) * 0.05, (j as f64 - 19.5) * 0.05, -3.0);
                let p_cam = rotation * point.coords + translation;
                let expected = if p_cam.z >= 0.0 {
                    None
                } else {
                    let (u, v) = cam.project(p_cam.x / -p_cam.z, p_cam.y / -p_cam.z);
                    let (du, dv) = (u - observed[0], v - observed[1]);
                    Some((du * du + dv * dv).sqrt())
                };
                let got = observation_reprojection_error(
                    &rotation,
                    &translation,
                    cam,
                    &point,
                    false,
                    observed,
                );
                assert_eq!(got, expected, "camera {:?} point {:?}", cam.model, point);
            }
        }
    }
}

#[test]
fn test_observation_reprojection_error_rejects_ghost_projections() {
    // A strongly-distorted SimpleRadial ray beyond the distortion
    // polynomial's principal monotonic branch has no true projection — the
    // forward map has folded, and the polynomial puts its ghost INSIDE the
    // image rectangle. The explicit gnomonic expression scored a residual
    // against that ghost pixel; `ray_to_pixel`'s domain rejects the ray.
    use super::recompute::observation_reprojection_error;
    use crate::camera::{CameraIntrinsics, CameraModel};
    use nalgebra::{Point3, UnitQuaternion, Vector3};

    let cam = CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: 100.0,
            principal_point_x: 120.0,
            principal_point_y: 120.0,
            radial_distortion_k1: -0.3,
        },
        width: 240,
        height: 240,
        rolling_shutter: None,
    };
    // In front (z < 0) at normalized radius 2 — far beyond the branch bound
    // r² = 1/(3·0.3): the radial scalar g = 1 − 0.3·4 = −0.2 has folded sign,
    // so the ghost lands at u = 120 + 100·2·(−0.2) = 80, squarely in-frame.
    let point = Point3::new(2.0, 0.0, -1.0);
    let (u_ghost, v_ghost) = cam.project(2.0, 0.0);
    assert!(
        (0.0..cam.width as f64).contains(&u_ghost) && (0.0..cam.height as f64).contains(&v_ghost),
        "fixture must ghost inside the frame: ({u_ghost}, {v_ghost})"
    );
    let got = observation_reprojection_error(
        &UnitQuaternion::identity(),
        &Vector3::zeros(),
        &cam,
        &point,
        false,
        [u_ghost, v_ghost],
    );
    assert_eq!(got, None, "a folded-branch ray must have no reprojection");
}

/// A copy taken to be changed does not carry the file's hashes onto content
/// that file does not hold.
///
/// `base_content_hash` believes a stored hash rather than spending a
/// serialisation of the whole value to re-derive it, so this is the invariant
/// that makes believing it safe. A plain `clone` keeps the hashes, which is
/// right for a copy that stays equal to the original.
#[test]
fn a_copy_taken_for_an_edit_leaves_the_files_hashes_behind() {
    let mut recon = SfmrReconstruction::demo(12);
    recon.content_hash.content_xxh128 = "a".repeat(32);
    recon.content_hash.points3d_xxh128 = "b".repeat(32);

    assert_eq!(
        recon.clone().content_hash.content_xxh128,
        "a".repeat(32),
        "a plain clone is still the same value",
    );

    let edited = recon.clone_for_edit();
    assert!(edited.content_hash.content_xxh128.is_empty());
    assert!(edited.content_hash.points3d_xxh128.is_empty());
    // Everything else came along.
    assert_eq!(edited.point_count(), recon.point_count());
    assert_eq!(edited.image_count(), recon.image_count());
}

/// The display-only marks are a per-point column like the references they
/// qualify: present only beside them, and as long as the points.
#[test]
fn display_only_marks_are_checked_against_the_points_and_the_references() {
    let mut recon = SfmrReconstruction::demo(5);
    let n = recon.point_count();
    recon.point_set.reference_observations = None;
    recon.point_set.display_only_references = Some(vec![false; n]);
    let error = recon.validate_point_columns().unwrap_err();
    assert!(error.contains("requires reference_observations"), "{error}");

    recon.point_set.patch_u_halfvec_xyz = Some(ndarray::Array2::zeros((n, 3)));
    recon.point_set.patch_v_halfvec_xyz = Some(ndarray::Array2::zeros((n, 3)));
    recon.point_set.reference_observations = Some(vec![-1; n]);
    recon.validate_point_columns().unwrap();

    recon.point_set.display_only_references = Some(vec![false; n - 1]);
    let error = recon.validate_point_columns().unwrap_err();
    assert!(error.contains("display_only_references length"), "{error}");
}

#[test]
fn a_placement_distance_from_a_centroid_taken_once_is_the_per_call_one() {
    let recon = SfmrReconstruction::demo(4);
    let image_set = &recon.image_set;
    assert!(image_set.images.len() > 1, "the fixture has a camera cloud");
    let centroid = image_set.camera_centroid();
    for point in &recon.point_set.points {
        assert_eq!(
            ImageSet::placement_scale_from(&centroid, &point.position),
            image_set.placement_scale(&point.position),
        );
    }
    // The centroid is the mean of every camera centre.
    let mean = image_set
        .images
        .iter()
        .map(|image| image.camera_center().coords)
        .sum::<nalgebra::Vector3<f64>>()
        / image_set.images.len() as f64;
    assert!((centroid.coords - mean).norm() < 1e-12);

    // An image set with no image measures from the origin.
    let mut empty = image_set.clone();
    empty.images.clear();
    assert_eq!(empty.camera_centroid(), nalgebra::Point3::origin());
}

#[test]
fn the_camera_centroid_leaves_out_unposed_images() {
    let recon = SfmrReconstruction::demo(4);
    let image_set = &recon.image_set;
    assert!(image_set.images.len() > 2, "the fixture has a camera cloud");
    let posed_mean = image_set.images[1..]
        .iter()
        .map(|image| image.camera_center().coords)
        .sum::<nalgebra::Vector3<f64>>()
        / (image_set.images.len() - 1) as f64;

    // An unposed image's row is a placeholder: a non-finite translation, or a
    // non-finite rotation.
    let mut no_translation = image_set.clone();
    no_translation.images[0].translation_xyz = nalgebra::Vector3::new(f64::NAN, 0.0, 0.0);
    let mut no_rotation = image_set.clone();
    no_rotation.images[0].quaternion_wxyz =
        nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(f64::NAN, 0.0, 0.0, 0.0));
    for unposed in [&no_translation, &no_rotation] {
        let centroid = unposed.camera_centroid();
        assert!((centroid.coords - posed_mean).norm() < 1e-12, "{centroid}");
        let point = &recon.point_set.points[0].position;
        assert!(unposed.placement_scale(point).is_finite());
    }

    // An image set none of whose images is posed measures from the origin.
    let mut none_posed = image_set.clone();
    for image in &mut none_posed.images {
        image.translation_xyz = nalgebra::Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    }
    assert_eq!(none_posed.camera_centroid(), nalgebra::Point3::origin());
}

/// The keypoint row by row that lands `offset(row)` px along +u from the
/// observation's exact projection. Panics on an observation that does not
/// project.
fn keypoints_off_projection(
    recon: &SfmrReconstruction,
    offset: impl Fn(usize) -> f64,
) -> Array2<f32> {
    let tracks = &recon.point_set.tracks;
    Array2::from_shape_fn((tracks.len(), 2), |(row, c)| {
        let obs = &tracks[row];
        let image = &recon.image_set.images[obs.image_index as usize];
        let point = &recon.point_set.points[obs.point_index as usize];
        // The residual against the origin is the projection itself.
        let [u, v] = observation_reprojection_residual(
            &image.quaternion_wxyz,
            &image.translation_xyz,
            &recon.image_set.cameras[image.camera_index as usize],
            &point.position,
            point.is_at_infinity(),
            [0.0, 0.0],
        )
        .expect("every fixture observation projects");
        if c == 0 {
            (u + offset(row)) as f32
        } else {
            v as f32
        }
    })
}

/// Replace the inline keypoint column of a `sift_files` reconstruction.
fn set_sift_files_keypoints(recon: &mut SfmrReconstruction, keypoints: Option<Array2<f32>>) {
    let ObservationSource::SiftFiles { .. } = &recon.point_set.observations else {
        panic!("a sift_files fixture");
    };
    recon.point_set.keypoints_xy = keypoints;
}

/// The demo's points each have two observations, rows `2p` and `2p + 1`; the
/// first is planted 1 px from its projection and the second 3 px.
fn one_and_three_px(row: usize) -> f64 {
    if row.is_multiple_of(2) {
        1.0
    } else {
        3.0
    }
}

/// The stored error is the root mean square of the observation errors, not
/// their mean: observations 1 px and 3 px off store sqrt(5) px, not 2 px.
#[test]
fn test_recompute_point_errors_is_the_rms_of_the_observation_errors() {
    let mut recon = demo_sift_files_inline(10);
    assert!(recon
        .point_set
        .points
        .iter()
        .all(|p| p.rms_reprojection_error != 0.0));
    let keypoints = keypoints_off_projection(&recon, one_and_three_px);
    set_sift_files_keypoints(&mut recon, Some(keypoints));
    recon.recompute_point_errors().unwrap();
    for (p, point) in recon.point_set.points.iter().enumerate() {
        assert_eq!(recon.observations_for_point(p).unwrap().len(), 2);
        assert!(
            (point.rms_reprojection_error - 5f32.sqrt()).abs() < 1e-3,
            "point {p} stored {}",
            point.rms_reprojection_error
        );
    }
}

/// The same statistic when the pixels come from the `.sift` files rather than
/// an inline column.
#[test]
fn test_recompute_point_errors_from_sift_files_is_the_rms() {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SfmrReconstruction::demo_without_keypoints(10);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.metadata.workspace.contents.feature_prefix_dir = "features".into();
    let keypoints = keypoints_off_projection(&recon, one_and_three_px);
    let features = recon.point_set.feature_indexes().unwrap().to_vec();
    for image in 0..recon.image_set.images.len() {
        let count = recon.point_set.max_track_feature_index[image] as usize + 1;
        let mut positions = Array2::<f32>::zeros((count, 2));
        for (row, obs) in recon.point_set.tracks.iter().enumerate() {
            if obs.image_index as usize == image {
                let f = features[row] as usize;
                positions[[f, 0]] = keypoints[[row, 0]];
                positions[[f, 1]] = keypoints[[row, 1]];
            }
        }
        let data = sfmtool_sift_format::SiftData {
            feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
            },
            metadata: sfmtool_sift_format::SiftMetadata {
                version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
                image_name: recon.image_set.images[image].name.clone(),
                image_file_xxh128: "0".repeat(32),
                image_file_size: 1,
                image_width: recon.image_set.cameras[0].width,
                image_height: recon.image_set.cameras[0].height,
                feature_count: count as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: sfmtool_sift_format::SiftContentHash::default(),
            positions_xy: positions,
            affine_shapes: ndarray::Array3::<f32>::zeros((count, 2, 2)),
            descriptors: Array2::<u8>::zeros((count, 128)),
            thumbnail_y_x_rgb: ndarray::Array3::<u8>::zeros((128, 128, 3)),
        };
        let path = recon.sift_path_for_image(image).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        sfmtool_sift_format::write_sift(&path, &data, 3, &crate::progress::Progress::none())
            .unwrap();
    }
    recon.record_sift_content_hashes();
    assert!(recon.keypoints_xy().is_none());
    recon.recompute_point_errors().unwrap();
    for (p, point) in recon.point_set.points.iter().enumerate() {
        assert!(
            (point.rms_reprojection_error - 5f32.sqrt()).abs() < 1e-3,
            "point {p} stored {}",
            point.rms_reprojection_error
        );
    }
}

/// A point at infinity is scored through its bearing with the same statistic,
/// and the infinity-only recompute leaves the finite points' errors alone.
#[test]
fn test_recompute_infinity_point_errors_is_the_rms() {
    let mut recon = demo_sift_files_inline(10);
    // Point 0 becomes a bearing along the direction its first camera sees it.
    let first = recon.observations_for_point(0).unwrap()[0].image_index as usize;
    let center = recon.image_set.images[first].camera_center();
    let dir = (recon.point_set.points[0].position - center).normalize();
    recon.point_set.points[0].position = nalgebra::Point3::from(dir);
    recon.point_set.points[0].w = 0.0;
    let keypoints = keypoints_off_projection(&recon, one_and_three_px);
    set_sift_files_keypoints(&mut recon, Some(keypoints));
    let finite_before = recon.point_set.points[1].rms_reprojection_error;

    let mut whole = recon.clone();
    whole.recompute_point_errors().unwrap();
    recon.recompute_infinity_point_errors().unwrap();

    for r in [&recon, &whole] {
        let error = r.point_set.points[0].rms_reprojection_error;
        assert!((error - 5f32.sqrt()).abs() < 1e-3, "stored {error}");
    }
    assert_eq!(
        recon.point_set.points[1].rms_reprojection_error,
        finite_before
    );
}

/// A point none of whose observations projects keeps the 0.0 it always got.
#[test]
fn test_recompute_point_errors_with_nothing_projecting_is_zero() {
    let mut recon = demo_sift_files_inline(10);
    let keypoints = keypoints_off_projection(&recon, one_and_three_px);
    set_sift_files_keypoints(&mut recon, Some(keypoints));
    // Point 0 moves behind both of its cameras.
    let obs = recon.observations_for_point(0).unwrap().to_vec();
    let behind = obs
        .iter()
        .map(|o| {
            recon.image_set.images[o.image_index as usize]
                .camera_center()
                .coords
        })
        .sum::<nalgebra::Vector3<f64>>()
        * 2.0;
    recon.point_set.points[0].position = nalgebra::Point3::from(behind);
    for o in &obs {
        let image = &recon.image_set.images[o.image_index as usize];
        let p_cam = image.quaternion_wxyz * behind + image.translation_xyz;
        assert!(
            p_cam.z > 0.0,
            "the fixture puts the point behind the camera"
        );
    }
    recon.recompute_point_errors().unwrap();
    assert_eq!(recon.point_set.points[0].rms_reprojection_error, 0.0);
    assert!((recon.point_set.points[1].rms_reprojection_error - 5f32.sqrt()).abs() < 1e-3);
}

/// `recompute_depth_statistics` keeps every set normal and fills only the
/// missing (zero) ones with mean viewing normals, as a write does; a point at
/// infinity has none, so its missing normal stays zero, and a reconstruction
/// without normals gets none.
#[test]
fn recompute_depth_statistics_fills_only_missing_normals() {
    let mut mean_viewing = SfmrReconstruction::demo(16);
    for point in mean_viewing.point_set.points.iter_mut() {
        point.normal = Vector3::zeros();
    }
    mean_viewing
        .recompute_depth_statistics(&Progress::none())
        .unwrap();
    let odd = Vector3::new(0.48f32, -0.6, 0.64);
    assert!(mean_viewing
        .point_set
        .points
        .iter()
        .all(|p| (p.normal.norm() - 1.0).abs() < 1e-5 && p.normal != odd));

    let mut recon = SfmrReconstruction::demo(16);
    for point in recon.point_set.points.iter_mut() {
        point.normal = odd;
    }
    recon.point_set.points[1].normal = Vector3::zeros();
    recon.point_set.points[2].normal = Vector3::zeros();
    recon.point_set.points[2].w = 0.0;
    recon.recompute_depth_statistics(&Progress::none()).unwrap();
    for (i, point) in recon.point_set.points.iter().enumerate() {
        match i {
            1 => assert_eq!(point.normal, mean_viewing.point_set.points[1].normal),
            2 => assert_eq!(point.normal, Vector3::zeros()),
            _ => assert_eq!(point.normal, odd, "point {i}"),
        }
    }

    let mut without = SfmrReconstruction::demo(16);
    without.point_set.has_normals = false;
    for point in without.point_set.points.iter_mut() {
        point.normal = Vector3::zeros();
    }
    without
        .recompute_depth_statistics(&Progress::none())
        .unwrap();
    assert!(without
        .point_set
        .points
        .iter()
        .all(|p| p.normal == Vector3::zeros()));
}

/// The derivation counts the images, and a cancel at any report before the last
/// is returned as the cancellation, with the statistics, the histograms and the
/// normals as they were.
#[test]
fn a_cancelled_depth_statistics_pass_changes_nothing() {
    use crate::analysis::reprojection_noise::tests::{cancel_at_each_entry, reported};
    let mut recon = SfmrReconstruction::demo(16);
    for point in recon.point_set.points.iter_mut() {
        point.normal = Vector3::zeros();
    }
    let state = |r: &SfmrReconstruction| {
        let normals: Vec<_> = r.point_set.points.iter().map(|p| p.normal).collect();
        let images = &r.image_set;
        format!(
            "{:?} {:?} {normals:?}",
            images.depth_statistics, images.depth_histogram_counts
        )
    };
    let before = state(&recon);
    let pass = |p: &Progress<'_>| {
        let mut recon = recon.clone();
        (recon.recompute_depth_statistics(p), state(&recon))
    };

    let n = recon.image_count();
    let ((result, after), seen) = reported(None, pass);
    result.unwrap();
    assert_ne!(after, before);
    let last = format!("{n}/{n} images");
    assert_eq!(seen.entries, [format!("0/{n} images"), last.clone()]);
    seen.check_fraction();

    cancel_at_each_entry(&last, pass, |(result, after), at| {
        assert!(
            matches!(result, Err(ReconstructionError::Cancelled)),
            "cancelled at {at}"
        );
        assert_eq!(after, before, "cancelled at {at}");
    });
}

#[test]
fn a_missing_normal_of_a_finite_patched_point_is_filled_from_its_frame() {
    // Point 0 has a patch and a missing normal; point 1's frame is
    // degenerate (v along u), so its missing normal is the mean-viewing one;
    // point 2 keeps its normal.
    let mut recon = demo_embedded_projected(24);
    assert!(recon.point_set.patch_u_halfvec_xyz.is_some());
    {
        let u = recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap();
        let v = recon.point_set.patch_v_halfvec_xyz.as_mut().unwrap();
        for k in 0..3 {
            v[[1, k]] = 2.0 * u[[1, k]];
        }
    }
    let kept = recon.point_set.points[2].normal;
    recon.point_set.points[0].normal = Vector3::zeros();
    recon.point_set.points[1].normal = Vector3::zeros();
    let mut without_frames = recon.clone();
    without_frames.point_set.patch_u_halfvec_xyz = None;
    without_frames.point_set.patch_v_halfvec_xyz = None;
    without_frames
        .recompute_depth_statistics(&Progress::none())
        .unwrap();
    recon.recompute_depth_statistics(&Progress::none()).unwrap();

    let row = |a: &ndarray::Array2<f32>, i: usize| [a[[i, 0]], a[[i, 1]], a[[i, 2]]];
    let u = recon.point_set.patch_u_halfvec_xyz.clone().unwrap();
    let v = recon.point_set.patch_v_halfvec_xyz.clone().unwrap();
    let [x, y, z] = sfmtool_sfmr_format::patch_normal(row(&u, 0), row(&v, 0)).unwrap();
    let normal = |r: &SfmrReconstruction, i: usize| r.point_set.points[i].normal;
    assert_eq!(normal(&recon, 0), Vector3::new(x, y, z));
    assert_ne!(normal(&recon, 0), normal(&without_frames, 0));
    assert_eq!(normal(&recon, 1), normal(&without_frames, 1));
    assert!((normal(&recon, 1).norm() - 1.0).abs() < 1e-5);
    assert_eq!(normal(&recon, 2), kept);

    // The file stores what memory holds, and reads it back the same.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    std::fs::write(dir.join(".sfm-workspace.json"), "{}").unwrap();
    let path = dir.join("filled.sfmr");
    let mut data = recon.to_sfmr_data();
    let options = sfmtool_sfmr_format::WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    sfmtool_sfmr_format::write_sfmr_with_options(&path, &mut data, &options).unwrap();
    let loaded =
        SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(&path).unwrap()).unwrap();
    for i in 0..2 {
        assert_eq!(normal(&loaded, i), normal(&recon, i), "point {i}");
    }
    // Point 2's normal was set, so memory keeps it, but the file holds its
    // frame's, as for any finite patched point.
    let [x, y, z] = sfmtool_sfmr_format::patch_normal(row(&u, 2), row(&v, 2)).unwrap();
    assert_eq!(normal(&loaded, 2), Vector3::new(x, y, z));
}

/// An image is posed when every component of its rotation and translation is
/// finite; a NaN or an infinity in either one is the placeholder of an
/// unposed image.
#[test]
fn an_image_is_posed_only_when_its_whole_pose_is_finite() {
    let image = |w: f64, x: f64| SfmrImage {
        name: "a.jpg".to_string(),
        camera_index: 0,
        quaternion_wxyz: UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(w, 0.0, 0.0, 0.0)),
        translation_xyz: Vector3::new(x, 0.0, 0.0),
        intrinsic_adjustment: IntrinsicAdjustment::default(),
        readings: None,
    };
    assert!(image(1.0, 2.0).is_posed());
    assert!(!image(f64::NAN, 2.0).is_posed());
    assert!(!image(1.0, f64::NAN).is_posed());
    assert!(!image(f64::INFINITY, 2.0).is_posed());
    assert!(!image(1.0, f64::NEG_INFINITY).is_posed());
}

mod annotations;
mod distance_annotations;

/// A bitmap row stores a patch where some texel carries colour: with an alpha
/// channel, where some alpha is above `0`, whatever the colour bytes of the
/// texels at alpha `0` hold, so a row whose every alpha is `0` is no patch,
/// as the all-zero row is; without one, where some byte is nonzero.
#[test]
fn a_bitmap_row_stores_a_patch_where_a_texel_carries_colour() {
    let mut rgba = ndarray::Array3::<u8>::zeros((4, 4, 4));
    assert!(!patch_bitmap_is_stored(rgba.view()));
    rgba.slice_mut(ndarray::s![.., .., 0..3]).fill(200);
    assert!(!patch_bitmap_is_stored(rgba.view()));
    rgba[[2, 1, 3]] = 1;
    assert!(patch_bitmap_is_stored(rgba.view()));
    let mut grey_alpha = ndarray::Array3::<u8>::zeros((4, 4, 2));
    grey_alpha.slice_mut(ndarray::s![.., .., 0]).fill(200);
    assert!(!patch_bitmap_is_stored(grey_alpha.view()));
    let mut rgb = ndarray::Array3::<u8>::zeros((4, 4, 3));
    assert!(!patch_bitmap_is_stored(rgb.view()));
    rgb[[3, 3, 2]] = 1;
    assert!(patch_bitmap_is_stored(rgb.view()));
}

/// A row list naming a row past the point set is refused with an error naming
/// the argument, the entry and the row, whether or not the set carries the
/// column, and a valid list still selects.
#[test]
fn selecting_reference_columns_refuses_a_row_past_the_point_set() {
    let mut recon = SfmrReconstruction::demo(4);
    let n = recon.point_count();
    let m = recon.observation_count();
    let all_points: Vec<usize> = (0..n).collect();
    let all_rows: Vec<usize> = (0..m).collect();
    recon.point_set.reference_observations = None;
    recon.point_set.display_only_references = None;
    for with_columns in [false, true] {
        if with_columns {
            recon.point_set.reference_observations = Some(vec![0; n]);
            recon.point_set.display_only_references = Some(vec![true; n]);
        }
        let set = &recon.point_set;

        let error = set
            .select_reference_observations(&[0, n], &all_rows)
            .unwrap_err();
        assert_eq!(
            error,
            PointSetRowError::PointRow {
                position: 1,
                row: n,
                point_count: n,
            }
        );
        assert_eq!(
            error.to_string(),
            format!("point_rows[1] is {n}, past the point set's {n} points")
        );
        let error = set
            .select_reference_observations(&all_points, &[1, 0, m + 2])
            .unwrap_err();
        assert_eq!(
            error,
            PointSetRowError::ObservationRow {
                position: 2,
                row: m + 2,
                observation_count: m,
            }
        );
        assert!(
            error
                .to_string()
                .starts_with(&format!("observation_rows[2] is {}", m + 2)),
            "{error}"
        );
        assert_eq!(
            set.select_display_only_references(&[n + 1]).unwrap_err(),
            PointSetRowError::PointRow {
                position: 0,
                row: n + 1,
                point_count: n,
            }
        );

        let references = set
            .select_reference_observations(&all_points, &all_rows)
            .unwrap();
        let marks = set.select_display_only_references(&[n - 1]).unwrap();
        if with_columns {
            assert_eq!(references, Some(vec![0; n]));
            assert_eq!(marks, Some(vec![true]));
        } else {
            assert_eq!(references, None);
            assert_eq!(marks, None);
        }
    }
}

#[test]
fn track_blocks_cover_every_track_in_runs_that_fit() {
    use super::recompute::track_blocks;
    let blocks = |offsets: &[usize], block| track_blocks(offsets, block).collect::<Vec<_>>();
    // Tracks of 2, 3, 0, 9, 1 and 4 rows, at most 5 rows a block: the track
    // of 9 is a block of its own.
    assert_eq!(blocks(&[0, 2, 5, 5, 14, 15, 19], 5), [0..3, 3..4, 4..6]);
    assert_eq!(blocks(&[0, 2, 5, 6], 5), [0..2, 2..3]);
    assert!(blocks(&[0], 5).is_empty());
    assert!(blocks(&[], 5).is_empty());
}

/// Scoring marked points again from `.sift` files counts the files and then
/// the points, gives the errors the inline column gives, and a cancel at any
/// count before the last block leaves every error as it was.
#[test]
fn rescoring_points_reports_and_a_cancel_changes_none() {
    use crate::analysis::reprojection_noise::tests::{
        as_sift_only, cancel_at_each_entry, noisy_demo, reported,
    };
    let mut inline = noisy_demo(20, [0.5, 0.5], 31);
    for p in &mut inline.point_set.points {
        p.rms_reprojection_error = -1.0;
    }
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&inline, &dir);
    let marked: Vec<bool> = (0..20).map(|p| p % 2 == 0).collect();
    let errors = |recon: &SfmrReconstruction| -> Vec<f32> {
        let points = &recon.point_set.points;
        points.iter().map(|p| p.rms_reprojection_error).collect()
    };

    let mut expected = inline.clone();
    assert!(expected.rescore_points_from_inline_keypoints(&marked));
    let mut scored = sift_only.clone();
    let (result, seen) = reported(None, |p| scored.rescore_points(&marked, p));
    result.unwrap();
    assert_eq!(errors(&scored), errors(&expected));
    let images = seen.entries.len() - 3;
    assert!(images > 2);
    let mut entries: Vec<String> = (0..=images)
        .map(|k| format!("{k}/{images} images"))
        .collect();
    entries.extend(["0/10 points", "10/10 points"].map(String::from));
    assert_eq!(seen.entries, entries);
    seen.check_fraction();

    // From the inline column there is no file to count.
    let mut scored = inline.clone();
    let (result, seen) = reported(None, |p| scored.rescore_points(&marked, p));
    result.unwrap();
    assert_eq!(errors(&scored), errors(&expected));
    assert_eq!(seen.entries, ["0/10 points", "10/10 points"]);
    seen.check_fraction();

    // No point marked reads nothing and ends at once.
    let (result, seen) = reported(None, |p| scored.rescore_points(&[false; 20], p));
    result.unwrap();
    assert!(seen.entries.is_empty());
    seen.check_fraction();

    cancel_at_each_entry(
        "0/10 points",
        |p| {
            let mut recon = sift_only.clone();
            let result = recon.rescore_points(&marked, p);
            (result, errors(&recon))
        },
        |(result, errors), at| {
            assert!(
                matches!(result, Err(ReconstructionError::Cancelled)),
                "cancelled at {at}"
            );
            assert!(errors.iter().all(|&e| e == -1.0), "cancelled at {at}");
        },
    );
}

/// More observations than one block holds are scored in blocks, and a cancel
/// between them leaves the points already scored as they were.
#[test]
fn many_points_are_rescored_in_blocks() {
    use crate::analysis::reprojection_noise::tests::{noisy_demo, reported};
    // Two observations a point: 70,000 of them, over one block of 65,536.
    let count = 35_000;
    let mut recon = noisy_demo(count, [0.5, 0.5], 32);
    for p in &mut recon.point_set.points {
        p.rms_reprojection_error = -1.0;
    }
    let marked = vec![true; count];
    let (result, seen) = reported(Some(0), |p| recon.rescore_points(&marked, p));
    assert!(matches!(result, Err(ReconstructionError::Cancelled)));
    assert_eq!(seen.entries, ["0/35000 points"]);
    let points = &recon.point_set.points;
    assert!(points.iter().all(|p| p.rms_reprojection_error == -1.0));

    let (result, seen) = reported(None, |p| recon.rescore_points(&marked, p));
    result.unwrap();
    let blocks = [0, super::OBSERVATION_BLOCK / 2, count];
    assert_eq!(seen.entries, blocks.map(|k| format!("{k}/{count} points")));
    seen.check_fraction();
    let points = &recon.point_set.points;
    assert!(points.iter().all(|p| p.rms_reprojection_error >= 0.0));
}

/// A patch straight behind a panorama, across its seam, has the affine shape it
/// has ahead: the camera turned half way round sees the same square half a
/// width along.
#[test]
fn an_affine_shape_across_a_panorama_s_seam_is_the_shape_ahead() {
    // The point to each side of the seam: both half-vectors lean towards `+x`,
    // so on one of the two sides both cross.
    for x in [1e-3, -1e-3] {
        affine_shape_ahead_and_behind(x);
    }
}

fn affine_shape_ahead_and_behind(x: f64) {
    use nalgebra::{Point3, UnitQuaternion, Vector3};

    let mut recon = SfmrReconstruction::demo(4);
    let camera = crate::CameraIntrinsics {
        model: crate::camera::CameraModel::Equirectangular,
        width: 1600,
        height: 800,
        rolling_shutter: None,
    };
    recon.image_set.cameras[0] = camera.clone();
    recon.point_set.points[0].position = Point3::new(x, 0.3, -4.0);
    let n = recon.point_set.points.len();
    let mut u = ndarray::Array2::<f32>::zeros((n, 3));
    let mut v = ndarray::Array2::<f32>::zeros((n, 3));
    for (k, half) in [0.3, 0.3].into_iter().enumerate() {
        u[[0, k]] = half;
        v[[0, k]] = [half, -half][k];
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    let [ahead, behind] = [0.0, std::f64::consts::PI].map(|turn| {
        let mut recon = recon.clone();
        let image = &mut recon.image_set.images[0];
        image.camera_index = 0;
        image.quaternion_wxyz = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), turn);
        image.translation_xyz = Vector3::zeros();
        let at = image.quaternion_wxyz * recon.point_set.points[0].position.coords;
        let (x, y) = camera.ray_to_pixel([at.x, at.y, at.z]).unwrap();
        let shape = recon
            .observation_affine_shape(0, 0, [x as f32, y as f32])
            .expect("a panorama sees the patch");
        (x, shape)
    });
    assert!((ahead.0 - 800.0).abs() < 1.0);
    assert!(behind.0 < 1.0 || behind.0 > 1599.0, "{}", behind.0);
    // 0.3 at a distance of 4 is about 0.075 radians, 19 px.
    assert!((ahead.1[0][0].abs() - 19.0).abs() < 0.5, "{:?}", ahead.1);
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (ahead.1[i][j] - behind.1[i][j]).abs() < 1e-3,
                "{:?} ahead, {:?} behind",
                ahead.1,
                behind.1
            );
        }
    }
}
