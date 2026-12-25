// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A reconstruction is built only from columns whose lengths fit its counts
//! and whose indexes name a camera, an image and a point that are there.

use ndarray::{s, Array4};
use sfmtool_sfmr_format::SfmrData;

use super::*;

/// The message `from_sfmr_data` refuses `data` with.
fn refusal(data: SfmrData) -> String {
    match SfmrReconstruction::from_sfmr_data(data) {
        Ok(_) => panic!("the value was built"),
        Err(e) => e.to_string(),
    }
}

/// A change to the columns a reconstruction is built from.
type Edit = fn(&mut SfmrData);

#[test]
fn an_index_or_a_count_that_names_nothing_is_refused() {
    // Eight images of one camera, and two observations a point.
    let edits: [(&str, Edit); 7] = [
        (
            "camera_indexes row 7: camera index 1 out of range for 1 cameras",
            |d| d.camera_indexes[7] = 1,
        ),
        (
            "track row 0: image index 8 out of range for 8 images",
            |d| d.image_indexes[0] = 8,
        ),
        (
            "track row 9: point index 5 out of range for 5 points",
            |d| d.point_indexes[9] = 5,
        ),
        (
            "observation_counts row 4 is 3, but 2 track rows name point 4",
            |d| d.observation_counts[4] += 1,
        ),
        // The sum is right.
        (
            "observation_counts row 0 is 1, but 2 track rows name point 0",
            |d| {
                d.observation_counts[0] -= 1;
                d.observation_counts[1] += 1;
            },
        ),
        // A row that changes its point, which also puts it out of point order.
        (
            "observation_counts row 0 is 2, but 1 track rows name point 0",
            |d| d.point_indexes[0] = 3,
        ),
        (
            "normal_confidence length (4) must match point count (5)",
            |d| d.normal_confidence = Some(ndarray::Array1::zeros(4)),
        ),
    ];
    let demo = SfmrReconstruction::demo(5);
    for (message, edit) in edits {
        let mut data = demo.to_sfmr_data();
        edit(&mut data);
        let e = refusal(data);
        assert!(e.contains(message), "{e}");
    }
}

#[test]
fn a_column_of_another_length_than_its_count_is_refused() {
    let edits: [(&str, Edit); 13] = [
        ("camera_indexes", |d| {
            d.camera_indexes = d.camera_indexes.slice(s![..-1]).to_owned()
        }),
        ("quaternions_wxyz", |d| {
            d.quaternions_wxyz = d.quaternions_wxyz.slice(s![.., ..3]).to_owned()
        }),
        ("translations_xyz", |d| {
            d.translations_xyz = d.translations_xyz.slice(s![..-1, ..]).to_owned()
        }),
        ("observed_depth_histogram_counts", |d| {
            d.observed_depth_histogram_counts = d
                .observed_depth_histogram_counts
                .slice(s![..-1, ..])
                .to_owned()
        }),
        ("positions_xyzw", |d| {
            d.positions_xyzw = d.positions_xyzw.slice(s![.., ..3]).to_owned()
        }),
        ("colors_rgb", |d| {
            d.colors_rgb = d.colors_rgb.slice(s![..-1, ..]).to_owned()
        }),
        ("reprojection_errors", |d| {
            d.reprojection_errors = d.reprojection_errors.slice(s![..-1]).to_owned()
        }),
        ("normals_xyz", |d| {
            d.normals_xyz = Some(ndarray::Array2::zeros((4, 3)))
        }),
        ("observation_counts", |d| {
            d.observation_counts = d.observation_counts.slice(s![..-1]).to_owned()
        }),
        ("image_indexes", |d| {
            d.image_indexes = d.image_indexes.slice(s![..-1]).to_owned()
        }),
        ("point_indexes", |d| {
            d.point_indexes = d.point_indexes.slice(s![..-1]).to_owned()
        }),
        ("thumbnails_y_x_rgb", |d| {
            let side = crate::THUMBNAIL_SIZE;
            d.thumbnails_y_x_rgb = Some(Array4::zeros((3, side, side, 3)))
        }),
        // Adding images copies the rows into full-size ones.
        ("thumbnails_y_x_rgb", |d| {
            d.thumbnails_y_x_rgb = Some(Array4::zeros((8, 8, 8, 3)))
        }),
    ];
    let demo = SfmrReconstruction::demo(5);
    for (name, edit) in edits {
        let mut data = demo.to_sfmr_data();
        edit(&mut data);
        let e = refusal(data);
        assert!(e.contains(&format!("{name} has shape")), "{name}: {e}");
    }
}

/// Points with no observation, no points, no images, a point's rows in another
/// image order, and a depth histogram larger than its counts, which a write
/// takes too, are nothing to refuse.
#[test]
fn a_value_with_nothing_to_refuse_is_built() {
    let demo = SfmrReconstruction::demo(5);
    let built = |recon: &SfmrReconstruction| {
        SfmrReconstruction::from_sfmr_data(recon.to_sfmr_data()).unwrap()
    };

    let one_image = demo.subset_by_image_indices(&[0], false).unwrap();
    let one_image = built(&one_image);
    assert_eq!(one_image.point_count(), 5);
    assert!(one_image.point_set.observation_counts.contains(&0));

    let no_images = built(&demo.subset_by_image_indices(&[], false).unwrap());
    assert_eq!(
        (no_images.image_count(), no_images.observation_count()),
        (0, 0)
    );

    let no_points = built(&demo.filter_points_by_mask(&[false; 5]));
    assert_eq!((no_points.point_count(), no_points.image_count()), (0, 8));

    let mut data = demo.to_sfmr_data();
    data.image_indexes.swap(0, 1);
    let images = data.image_indexes.to_vec();
    assert!(images[0] > images[1]);
    let reordered = SfmrReconstruction::from_sfmr_data(data).unwrap();
    let kept: Vec<u32> = (reordered.point_set.tracks.iter())
        .map(|t| t.image_index)
        .collect();
    assert_eq!(kept, images);

    let mut data = demo.to_sfmr_data();
    let (n, buckets) = data.observed_depth_histogram_counts.dim();
    data.observed_depth_histogram_counts = ndarray::Array2::zeros((n + 1, buckets + 1));
    SfmrReconstruction::from_sfmr_data(data).unwrap();
}

/// The rows are not sorted beside a column of another length, and the message
/// names that column rather than the order.
#[test]
fn unsorted_track_rows_beside_a_short_column_are_refused_for_the_column() {
    let mut data = SfmrReconstruction::demo(5).to_sfmr_data();
    let last = data.point_indexes.len() - 1;
    data.point_indexes.swap(0, last);
    let keypoints = data.keypoints_xy.take().unwrap();
    data.keypoints_xy = Some(keypoints.slice(s![..-1, ..]).to_owned());
    let message = SfmrReconstruction::from_sfmr_data(data)
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("keypoints_xy row count"), "{message}");
}

/// A writer sorts rows that are out of point order, so a value built from them
/// is the one built from the sorted rows.
#[test]
fn track_rows_out_of_point_order_are_sorted() {
    let demo = SfmrReconstruction::demo(5);
    let sorted = demo.to_sfmr_data();
    let mut data = demo.to_sfmr_data();
    let m = data.point_indexes.len();
    let reversed: Vec<usize> = (0..m).rev().collect();
    let axis = ndarray::Axis(0);
    data.point_indexes = data.point_indexes.select(axis, &reversed);
    data.image_indexes = data.image_indexes.select(axis, &reversed);
    data.feature_indexes = data.feature_indexes.map(|c| c.select(axis, &reversed));
    data.keypoints_xy = data.keypoints_xy.map(|c| c.select(axis, &reversed));
    assert_ne!(data.point_indexes, sorted.point_indexes);

    let built = SfmrReconstruction::from_sfmr_data(data)
        .unwrap()
        .to_sfmr_data();
    assert_eq!(built.point_indexes, sorted.point_indexes);
    assert_eq!(built.image_indexes, sorted.image_indexes);
    assert_eq!(built.feature_indexes, sorted.feature_indexes);
    assert!(sorted.keypoints_xy.is_some());
    assert_eq!(built.keypoints_xy, sorted.keypoints_xy);
}
