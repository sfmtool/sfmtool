// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn test_basic_correspondences() {
    // Source reconstruction: image 0 has features 10,20; image 1 has feature 30
    let src_img = [0, 0, 1];
    let src_feat = [10, 20, 30];
    let src_pts = [100, 200, 300];

    // Target reconstruction: image 0 has features 10,20; image 1 has feature 30
    let tgt_img = [0, 0, 1];
    let tgt_feat = [10, 20, 30];
    let tgt_pts = [500, 600, 700];

    // Shared images: source img 0 <-> target img 0, source img 1 <-> target img 1
    let shared_src = [0, 1];
    let shared_tgt = [0, 1];

    let result = find_point_correspondences(
        &src_img,
        &src_feat,
        &src_pts,
        &tgt_img,
        &tgt_feat,
        &tgt_pts,
        &shared_src,
        &shared_tgt,
    )
    .unwrap();

    assert_eq!(result.source_ids.len(), 3);
    assert_eq!(result.target_ids.len(), 3);

    // Verify all correspondences are present (order may vary due to HashMap)
    let corr: HashMap<u32, u32> = result
        .source_ids
        .iter()
        .zip(result.target_ids.iter())
        .map(|(&s, &t)| (s, t))
        .collect();
    assert_eq!(corr[&100], 500);
    assert_eq!(corr[&200], 600);
    assert_eq!(corr[&300], 700);
}

#[test]
fn test_no_shared_features() {
    // Source has feature 10 in image 0
    let src_img = [0];
    let src_feat = [10];
    let src_pts = [100];

    // Target has feature 20 in image 0 (different feature index)
    let tgt_img = [0];
    let tgt_feat = [20];
    let tgt_pts = [500];

    let shared_src = [0];
    let shared_tgt = [0];

    let result = find_point_correspondences(
        &src_img,
        &src_feat,
        &src_pts,
        &tgt_img,
        &tgt_feat,
        &tgt_pts,
        &shared_src,
        &shared_tgt,
    )
    .unwrap();

    assert!(result.source_ids.is_empty());
    assert!(result.target_ids.is_empty());
}

#[test]
fn test_deduplication_first_occurrence_wins() {
    // Source: point 100 is observed as feature 10 in both image 0 and image 1
    let src_img = [0, 1];
    let src_feat = [10, 10];
    let src_pts = [100, 100];

    // Target: feature 10 maps to point 500 in image 0, point 600 in image 1
    let tgt_img = [0, 1];
    let tgt_feat = [10, 10];
    let tgt_pts = [500, 600];

    // Both pairs are shared
    let shared_src = [0, 1];
    let shared_tgt = [0, 1];

    let result = find_point_correspondences(
        &src_img,
        &src_feat,
        &src_pts,
        &tgt_img,
        &tgt_feat,
        &tgt_pts,
        &shared_src,
        &shared_tgt,
    )
    .unwrap();

    // Source point 100 should appear only once
    assert_eq!(result.source_ids.len(), 1);
    assert_eq!(result.source_ids[0], 100);
    // First occurrence wins: mapped to target point 500 (from first shared pair)
    assert_eq!(result.target_ids[0], 500);
}

#[test]
fn test_missing_shared_image() {
    // Source has observations only in image 0
    let src_img = [0];
    let src_feat = [10];
    let src_pts = [100];

    // Target has observations only in image 0
    let tgt_img = [0];
    let tgt_feat = [10];
    let tgt_pts = [500];

    // Shared images reference image 5 which doesn't exist in either
    let shared_src = [5];
    let shared_tgt = [5];

    let result = find_point_correspondences(
        &src_img,
        &src_feat,
        &src_pts,
        &tgt_img,
        &tgt_feat,
        &tgt_pts,
        &shared_src,
        &shared_tgt,
    )
    .unwrap();

    assert!(result.source_ids.is_empty());
}

#[test]
fn test_merge_rejects_embedded_patches() {
    use crate::reconstruction::ObservationSource;

    // Merge keys on (image, feature_index), which embedded_patches lacks, so
    // the guard must refuse it up front rather than substitute a placeholder.
    let mut recon = SfmrReconstruction::demo(2);
    let n_obs = recon.point_set.tracks.len();
    let n_img = recon.image_set.images.len();
    recon.point_set.keypoints_xy = Some(ndarray::Array2::zeros((n_obs, 2)));
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; n_img],
    };

    // (MergedPointsAndTracks is not Debug, so match rather than expect_err.)
    let Err(err) = merge_points_and_tracks(&[&recon], &[], &[]) else {
        panic!("merge must reject embedded_patches");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::EmbeddedPatches {
            recon_idx: 0,
            feature_source: "embedded_patches".to_string(),
        }
    );
    assert!(
        err.to_string().contains("embedded_patches"),
        "unexpected error message: {err}"
    );
}

#[test]
fn test_merge_rejects_image_mapping_reconstruction_out_of_range() {
    let recon = SfmrReconstruction::demo(2);
    let Err(err) = merge_points_and_tracks(&[&recon], &[], &[vec![(5, 0)]]) else {
        panic!("merge must reject reconstruction 5 of 1");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::ReconstructionIndexOutOfRange {
            argument: "image_mapping",
            recon_idx: 5,
            num_reconstructions: 1,
        }
    );
    assert_eq!(
        err.to_string(),
        "image_mapping names reconstruction 5, out of range for 1 reconstructions"
    );
}

#[test]
fn test_merge_rejects_image_index_out_of_range() {
    let recon = SfmrReconstruction::demo(2);
    let num_images = recon.image_set.images.len();
    let past_end = num_images as u32;
    let Err(err) = merge_points_and_tracks(&[&recon], &[], &[vec![(0, past_end)]]) else {
        panic!("merge must reject an image past the end");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::ImageIndexOutOfRange {
            recon_idx: 0,
            image_idx: past_end,
            num_images,
        }
    );
}

#[test]
fn test_merge_rejects_correspondence_group_indexes_out_of_range() {
    let recon = SfmrReconstruction::demo(2);
    let num_points = recon.point_set.points.len();
    let Err(err) = merge_points_and_tracks(&[&recon], &[vec![(1, 0)]], &[]) else {
        panic!("merge must reject reconstruction 1 of 1");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::ReconstructionIndexOutOfRange {
            argument: "correspondence_groups",
            recon_idx: 1,
            num_reconstructions: 1,
        }
    );
    let past_end = num_points as u32;
    let Err(err) = merge_points_and_tracks(&[&recon], &[vec![(0, past_end)]], &[]) else {
        panic!("merge must reject a point past the end");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::PointIndexOutOfRange {
            recon_idx: 0,
            point_id: past_end,
            num_points,
        }
    );
}

/// The identity image mapping for `num_reconstructions` copies of a
/// reconstruction with `num_images` images: merged image `i` is image `i` of
/// every copy.
fn identity_mapping(num_reconstructions: usize, num_images: usize) -> Vec<Vec<(usize, u32)>> {
    (0..num_images as u32)
        .map(|i| (0..num_reconstructions).map(|r| (r, i)).collect())
        .collect()
}

/// Two copies of a four-point demo reconstruction whose points share every
/// observation, with the identity image mapping for each.
fn two_demo_copies() -> (
    SfmrReconstruction,
    SfmrReconstruction,
    Vec<Vec<(usize, u32)>>,
) {
    let a = SfmrReconstruction::demo(4);
    let b = a.clone();
    let mapping = identity_mapping(2, a.image_set.images.len());
    (a, b, mapping)
}

fn set_at_infinity(recon: &mut SfmrReconstruction, point_id: usize, direction: [f64; 3]) {
    let point = &mut recon.point_set.points[point_id];
    point.position = nalgebra::Point3::new(direction[0], direction[1], direction[2]);
    point.w = 0.0;
}

/// The merged point that holds the observation of feature `feature` in image
/// `image`.
fn merged_point(merged: &MergedPointsAndTracks, image: u32, feature: u32) -> usize {
    let row = (0..merged.track_image_indexes.len())
        .find(|&j| {
            merged.track_image_indexes[j] == image && merged.track_feature_indexes[j] == feature
        })
        .expect("the observation is in the merged tracks");
    merged.track_point_indexes[row] as usize
}

/// The position of [`merged_point`].
fn merged_xyzw(merged: &MergedPointsAndTracks, image: u32, feature: u32) -> [f64; 4] {
    merged.positions_xyzw[merged_point(merged, image, feature)]
}

#[test]
fn test_merge_keeps_points_at_infinity() {
    let (mut a, mut b, mapping) = two_demo_copies();
    // Demo point i is feature i in images i and i + 1, in both copies.
    // Point 0: finite in `a`, at infinity in `b`.
    set_at_infinity(&mut b, 0, [0.0, 0.0, 1.0]);
    // Point 1: at infinity in both, along different directions.
    set_at_infinity(&mut a, 1, [1.0, 0.0, 0.0]);
    set_at_infinity(&mut b, 1, [0.0, 1.0, 0.0]);
    // Point 2: at infinity in both, along opposite directions.
    set_at_infinity(&mut a, 2, [1.0, 0.0, 0.0]);
    set_at_infinity(&mut b, 2, [-1.0, 0.0, 0.0]);
    let finite_0 = a.point_set.points[0].position;
    let finite_3 = a.point_set.points[3].position;

    let Ok(merged) = merge_points_and_tracks(&[&a, &b], &[], &mapping) else {
        panic!("merge must succeed");
    };

    assert_eq!(merged.positions_xyzw.len(), 4);
    // A finite point and a point at infinity merge into the finite point.
    assert_eq!(
        merged_xyzw(&merged, 0, 0),
        [finite_0.x, finite_0.y, finite_0.z, 1.0]
    );
    // Points at infinity merge along the normalised sum of their directions.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let p1 = merged_xyzw(&merged, 1, 1);
    assert_eq!(p1[3], 0.0);
    for (got, want) in p1[..3].iter().zip([h, h, 0.0]) {
        assert!((got - want).abs() < 1e-12, "{p1:?}");
    }
    // Directions that cancel fall back to the first point's direction.
    assert_eq!(merged_xyzw(&merged, 2, 2), [1.0, 0.0, 0.0, 0.0]);
    // Two finite copies stay where they are.
    assert_eq!(
        merged_xyzw(&merged, 3, 3),
        [finite_3.x, finite_3.y, finite_3.z, 1.0]
    );
}

#[test]
fn test_merge_group_averages_only_its_finite_points() {
    let (a, mut b, _) = two_demo_copies();
    let mut c = a.clone();
    // Point 0 is finite in `a`, at infinity in `b`, and finite but moved in `c`.
    set_at_infinity(&mut b, 0, [0.0, 0.0, 1.0]);
    c.point_set.points[0].position.x += 2.0;
    let mapping = identity_mapping(3, a.image_set.images.len());
    let p = a.point_set.points[0].position;

    let groups = vec![vec![(0usize, 0u32), (1, 0), (2, 0)]];
    let Ok(merged) = merge_points_and_tracks(&[&a, &b, &c], &groups, &mapping) else {
        panic!("merge must succeed");
    };

    let got = merged_xyzw(&merged, 0, 0);
    assert_eq!(got[3], 1.0);
    for (got, want) in got[..3].iter().zip([p.x + 1.0, p.y, p.z]) {
        assert!((got - want).abs() < 1e-12);
    }
}

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const NO_NORMAL: [f32; 3] = [0.0; 3];

/// Give the four points of a demo copy these normals and confidences.
fn set_normals(
    recon: &mut SfmrReconstruction,
    normals: [[f32; 3]; 4],
    confidence: Option<[u8; 4]>,
) {
    recon.point_set.has_normals = true;
    for (point, normal) in recon.point_set.points.iter_mut().zip(normals) {
        point.normal = normal.into();
    }
    recon.point_set.normal_confidence = confidence.map(|c| c.to_vec());
}

/// Merge the inputs by their shared observations and return the normal and
/// the confidence of each demo point.
fn merged_normals(recons: &[&SfmrReconstruction]) -> (Option<[[f32; 3]; 4]>, Option<[u8; 4]>) {
    let mapping = identity_mapping(recons.len(), recons[0].image_set.images.len());
    let Ok(merged) = merge_points_and_tracks(recons, &[], &mapping) else {
        panic!("merge must succeed");
    };
    // Demo point i is feature i in images i and i + 1.
    let rows: [usize; 4] = std::array::from_fn(|i| merged_point(&merged, i as u32, i as u32));
    (
        merged.normals_xyz.map(|n| rows.map(|p| n[p])),
        merged.normal_confidence.map(|c| rows.map(|p| c[p])),
    )
}

#[test]
fn test_merge_copies_the_normal_of_the_best_supported_point() {
    let (mut a, mut b, _) = two_demo_copies();
    // Point 0: `b` is more confident. Point 1: `b` has more observations.
    // Point 2: nothing differs, so the first input's. Point 3: `a` has no
    // normal, whatever its confidence says.
    set_normals(&mut a, [X, X, X, NO_NORMAL], Some([0, 255, 255, 255]));
    set_normals(&mut b, [Y; 4], Some([255, 255, 255, 0]));
    // Drop point 1's second observation in `a`.
    let row = a.point_set.observation_offsets[1] + 1;
    a.point_set.tracks.remove(row);
    a.point_set.observation_counts[1] -= 1;
    let crate::reconstruction::ObservationSource::SiftFiles {
        feature_indexes, ..
    } = &mut a.point_set.observations
    else {
        panic!("the demo is sift_files");
    };
    feature_indexes.remove(row);
    let keypoints = a.point_set.keypoints_xy.as_mut().unwrap();
    keypoints.remove_index(ndarray::Axis(0), row);
    a.rebuild_derived_fields();

    let expected = (Some([Y, Y, X, Y]), Some([255, 255, 255, 0]));
    assert_eq!(merged_normals(&[&a, &b]), expected);

    // The confidence comes before the number of observations.
    b.point_set.normal_confidence = Some(vec![255, 254, 255, 0]);
    let expected = (Some([Y, X, X, Y]), Some([255, 255, 255, 0]));
    assert_eq!(merged_normals(&[&a, &b]), expected);

    // The same choice within a correspondence group.
    let mapping = identity_mapping(2, a.image_set.images.len());
    let Ok(merged) = merge_points_and_tracks(&[&a, &b], &[vec![(0, 0), (1, 0)]], &mapping) else {
        panic!("merge must succeed");
    };
    let p = merged_point(&merged, 0, 0);
    assert_eq!(merged.normals_xyz.unwrap()[p], Y);

    // Two points of one input that differ in nothing: the lower index.
    set_normals(&mut b, [X, Y, Y, Y], Some([255; 4]));
    let mapping = identity_mapping(1, b.image_set.images.len());
    let Ok(merged) = merge_points_and_tracks(&[&b], &[vec![(0, 2), (0, 0)]], &mapping) else {
        panic!("merge must succeed");
    };
    let p = merged_point(&merged, 0, 0);
    assert_eq!(merged.normals_xyz.unwrap()[p], X);
}

#[test]
fn test_merge_normals_when_an_input_lacks_a_column() {
    let (mut a, mut b, _) = two_demo_copies();
    for recon in [&mut a, &mut b] {
        set_normals(recon, [NO_NORMAL; 4], None);
        recon.point_set.has_normals = false;
    }
    assert_eq!(merged_normals(&[&a, &b]), (None, None));

    // Only the second input has normals, and no input has confidences.
    set_normals(&mut b, [Y; 4], None);
    assert_eq!(merged_normals(&[&a, &b]), (Some([Y; 4]), None));

    // An input without confidences counts as 0 beside one that has them.
    set_normals(&mut a, [X; 4], None);
    set_normals(&mut b, [Y; 4], Some([0, 1, 255, 0]));
    assert_eq!(
        merged_normals(&[&a, &b]),
        (Some([X, Y, Y, X]), Some([0, 1, 255, 0]))
    );
}

#[test]
fn test_merge_takes_no_normal_from_a_point_at_infinity() {
    let (mut a, mut b, _) = two_demo_copies();
    set_normals(&mut a, [X; 4], Some([255; 4]));
    set_normals(&mut b, [Y; 4], Some([9; 4]));
    // Point 0 is at infinity in `a` alone, point 1 in both.
    set_at_infinity(&mut a, 0, [0.0, 0.0, 1.0]);
    set_at_infinity(&mut a, 1, [0.0, 0.0, 1.0]);
    set_at_infinity(&mut b, 1, [0.0, 0.0, 1.0]);
    assert_eq!(
        merged_normals(&[&a, &b]),
        (Some([Y, NO_NORMAL, X, X]), Some([9, 0, 255, 255]))
    );
}

#[test]
fn test_correspondence_column_lengths_are_errors() {
    let err = find_point_correspondences(&[0, 0], &[0], &[0, 1], &[0], &[0], &[0], &[0], &[0])
        .expect_err("unequal source columns are an error");
    assert_eq!(
        err,
        PointCorrespondenceError::TrackColumnLength {
            side: "source",
            image_indexes: 2,
            feature_indexes: 1,
            point_indexes: 2,
        }
    );
    assert_eq!(
        err.to_string(),
        "the source track columns differ in length: 2 image indexes, \
         1 feature indexes and 2 point indexes"
    );
    assert_eq!(
        find_point_correspondences(&[0], &[0], &[0], &[0], &[0], &[], &[0], &[0]).err(),
        Some(PointCorrespondenceError::TrackColumnLength {
            side: "target",
            image_indexes: 1,
            feature_indexes: 1,
            point_indexes: 0,
        })
    );
    assert_eq!(
        find_point_correspondences(&[0], &[0], &[0], &[0], &[0], &[0], &[0, 1], &[0]).err(),
        Some(PointCorrespondenceError::SharedImagesLength {
            source: 2,
            target: 1,
        })
    );
}

fn feature_indexes_mut(recon: &mut SfmrReconstruction) -> &mut Vec<u32> {
    match &mut recon.point_set.observations {
        crate::reconstruction::ObservationSource::SiftFiles {
            feature_indexes, ..
        } => feature_indexes,
        _ => panic!("the demo is a sift_files reconstruction"),
    }
}

/// The merged track row of feature `feature` in image `image`.
fn merged_row(merged: &MergedPointsAndTracks, image: u32, feature: u32) -> usize {
    let is_it = |&j: &usize| {
        merged.track_image_indexes[j] == image && merged.track_feature_indexes[j] == feature
    };
    let mut rows = (0..merged.track_image_indexes.len()).filter(is_it);
    let row = rows
        .next()
        .expect("the observation is in the merged tracks");
    assert_eq!(rows.next(), None, "an observation is one row");
    row
}

/// Two demo copies whose first rows, both of feature 0 in image 0, differ:
/// the first copy's is feature 99, and every keypoint of the second is moved
/// by `shift`.
fn copies_with_an_observation_only_the_second_holds(
    shift: f32,
) -> (
    SfmrReconstruction,
    SfmrReconstruction,
    Vec<Vec<(usize, u32)>>,
) {
    let (mut a, mut b, mapping) = two_demo_copies();
    let first = a.point_set.tracks[0].image_index;
    assert_eq!((first, feature_indexes_mut(&mut a)[0]), (0, 0));
    feature_indexes_mut(&mut a)[0] = 99;
    *b.point_set.keypoints_xy.as_mut().unwrap() += shift;
    (a, b, mapping)
}

#[test]
fn test_merge_takes_the_first_inputs_keypoint() {
    let (a, b, mapping) = copies_with_an_observation_only_the_second_holds(0.25);
    let merged = merge_points_and_tracks(&[&a, &b], &[], &mapping).unwrap();
    let stored = |recon: &SfmrReconstruction, row: usize| -> [f32; 2] {
        let xy = recon.keypoints_xy().unwrap();
        [xy[[row, 0]], xy[[row, 1]]]
    };
    let merged_xy = |image, feature| merged.track_keypoints_xy[merged_row(&merged, image, feature)];

    let count = a.point_set.tracks.len();
    assert_eq!(merged.track_keypoints_xy.len(), count + 1);
    for (row, track) in a.point_set.tracks.iter().enumerate() {
        let feature = a.feature_indexes().unwrap()[row];
        assert_eq!(merged_xy(track.image_index, feature), stored(&a, row));
    }
    assert_eq!(merged_xy(0, 0), stored(&b, 0));
    assert_ne!(stored(&a, 0), stored(&b, 0));
    assert!(merged.track_observation_readings.is_none());
}

/// `recon` with readings under `options` whose first axis in row `j` is
/// `tag + j`, and whose scores are read.
fn with_readings(
    mut recon: SfmrReconstruction,
    tag: f32,
    options: ObservationReadingOptions,
) -> SfmrReconstruction {
    let rows = (0..recon.point_set.tracks.len()).map(|j| ObservationReading {
        ellipse_axes: [tag + j as f32, 1.0],
        cos_view_angle: 0.75,
        plain_bitmap_zncc: 0.9,
        blur_matched_bitmap_zncc: 0.95,
        ..ObservationReading::NOT_MEASURED
    });
    recon.point_set.observation_readings = Some(ObservationReadings {
        rows: rows.collect(),
        options,
    });
    recon
}

fn reading_options(resolution: usize) -> ObservationReadingOptions {
    crate::reconstruction::observation_reading_options(
        crate::camera::sampler::SamplerChoice::default(),
        resolution,
        crate::patch::normal_refine::PatchWindow::Uniform,
    )
}

/// The first axis of the merged reading of an observation, `None` where it is
/// not measured.
fn merged_axis(merged: &MergedPointsAndTracks, image: u32, feature: u32) -> Option<f32> {
    let readings = merged.track_observation_readings.as_ref().unwrap();
    assert_eq!(readings.rows.len(), merged.track_image_indexes.len());
    let row = readings.rows[merged_row(merged, image, feature)];
    assert!(row.plain_bitmap_zncc.is_nan() && row.blur_matched_bitmap_zncc.is_nan());
    row.is_measured().then_some(row.ellipse_axes[0])
}

#[test]
fn test_merge_takes_the_first_reading_at_the_merged_keypoint() {
    let options = reading_options(24);
    let (a, b, mapping) = copies_with_an_observation_only_the_second_holds(0.0);
    let (_, moved, _) = copies_with_an_observation_only_the_second_holds(0.25);
    // Row 2 is feature 1 in image 1.
    assert_eq!(a.point_set.tracks[2].image_index, 1);
    assert_eq!(a.feature_indexes().unwrap()[2], 1);
    let axes = |a: &SfmrReconstruction, b: &SfmrReconstruction| {
        let merged = merge_points_and_tracks(&[a, b], &[], &mapping).unwrap();
        [(0, 99), (0, 0), (1, 1)].map(|(image, feature)| merged_axis(&merged, image, feature))
    };

    let read = |recon: &SfmrReconstruction, tag| with_readings(recon.clone(), tag, options);
    // Both read every observation they hold: the first input's row is taken.
    assert_eq!(
        axes(&read(&a, 100.0), &read(&b, 200.0)),
        [Some(100.0), Some(200.0), Some(102.0)]
    );
    // Only the second was read, at the first's keypoints: its rows are taken.
    assert_eq!(axes(&a, &read(&b, 200.0)), [None, Some(200.0), Some(202.0)]);
    // At other keypoints, its row is taken only where the keypoint is its own.
    assert_eq!(axes(&a, &read(&moved, 200.0)), [None, Some(200.0), None]);
    // Readings under other options than the first input's are not mixed in.
    let other = with_readings(b.clone(), 200.0, reading_options(12));
    assert_eq!(
        axes(&read(&a, 100.0), &other),
        [Some(100.0), None, Some(102.0)]
    );
}

#[test]
fn test_merge_rejects_columns_of_another_length() {
    let error = |a: &SfmrReconstruction, b: &SfmrReconstruction, mapping: &[_]| {
        merge_points_and_tracks(&[a, b], &[], mapping).err()
    };
    let (a, mut b, mapping) = two_demo_copies();
    let count = b.point_set.tracks.len();
    b.point_set.keypoints_xy = Some(ndarray::Array2::zeros((count, 1)));
    assert_eq!(
        error(&a, &b, &mapping),
        Some(MergePointsAndTracksError::MissingKeypoints { recon_idx: 1 })
    );

    let (a, mut b, mapping) = two_demo_copies();
    feature_indexes_mut(&mut b).pop();
    assert_eq!(
        error(&a, &b, &mapping),
        Some(MergePointsAndTracksError::FeatureIndexCount {
            recon_idx: 1,
            num_feature_indexes: count - 1,
            observation_count: count,
        })
    );
}

#[test]
fn test_merge_rejects_an_input_without_keypoints() {
    let (a, mut b, mapping) = two_demo_copies();
    b.point_set.keypoints_xy = None;
    let Err(err) = merge_points_and_tracks(&[&a, &b], &[], &mapping) else {
        panic!("merge must reject an input without keypoints");
    };
    assert_eq!(
        err,
        MergePointsAndTracksError::MissingKeypoints { recon_idx: 1 }
    );
}
