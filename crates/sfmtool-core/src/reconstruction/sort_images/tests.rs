// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `sort_images_by_name` on the seoul_bull ground truth with its images put
//! out of order: every per-image value and every image reference follows its
//! image, looked up by name; images in order already; a rig refused; and the
//! sorted value saved and read back.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use ndarray::Array4;
use sfmtool_sfmr_format::{
    DistanceMeasurementEndpoint, DistanceMeasurementRow, DistanceMeasurementsData,
    EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, LengthUnit, NO_REFERENCE_IMAGE,
    POINT_CONSTRAINT_RANGED,
};

use super::{images_in_name_order, sort_images_by_name, SortImagesError};
use crate::progress::Progress;
use crate::reconstruction::data::test_support::with_test_patch_surface;
use crate::reconstruction::PointConstraintColumns;
use crate::{SfmrReconstruction, THUMBNAIL_SIZE};

fn test_data(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images")
        .join(path)
}

/// The seoul_bull v02 ground truth, whose camera varies all four per-image
/// parameters, with what it does not carry given in memory so that every
/// image reference has something to follow: a thumbnail column whose row `i`
/// is filled with `i`, an observation confidence that differs between
/// neighbouring observations, a patch surface whose visibility bits differ
/// between observations, a distance measurement between images 1 and 15, an
/// edge through images 3, 9 and 3 again, and point 0 measured from image 2.
fn ground_truth() -> SfmrReconstruction {
    let recon = SfmrReconstruction::load(
        &test_data("seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    let mut recon = recon.clone_for_edit();
    let n = recon.image_count();
    let mut thumbnails = Array4::<u8>::zeros((n, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3));
    for i in 0..n {
        thumbnails
            .index_axis_mut(ndarray::Axis(0), i)
            .fill(i as u8 + 1);
    }
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(thumbnails));
    let endpoint = |image: u32, xy: [f32; 2]| Some(DistanceMeasurementEndpoint { image, xy });
    recon.image_set.measurements.distance = Some(DistanceMeasurementsData::from_rows(&[
        DistanceMeasurementRow {
            endpoints: [endpoint(1, [100.0, 200.0]), endpoint(15, [120.5, 210.5])],
            distance: Some(1.5),
            unit: LengthUnit::Metre,
            label: "rail".to_string(),
        },
    ]));
    recon
        .image_set
        .measurements
        .set_metadata_counts(&mut recon.metadata);
    let vertex = |image: u32, xy: [f32; 2], tangent_xy: [f32; 2]| EdgeVertex {
        image,
        xy,
        tangent_xy,
        surface_left: true,
        surface_right: false,
    };
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[EdgeAnnotationRow {
        vertices: vec![
            vertex(3, [10.0, 20.0], [1.0, 0.0]),
            vertex(9, [30.5, 40.5], [0.0, 1.0]),
            vertex(3, [50.0, 60.0], [0.6, 0.8]),
        ],
        label: "plinth".to_string(),
    }]));
    recon
        .image_set
        .annotations
        .set_metadata_counts(&mut recon.metadata);
    let mut constraints = PointConstraintColumns::all_free(recon.point_count());
    constraints.point_constraints[0] = POINT_CONSTRAINT_RANGED;
    constraints.constraint_distances[0] = 4.0;
    constraints.constraint_reference_images[0] = 2;
    recon.point_set.point_constraints = Some(constraints);
    let observations = recon.point_set.tracks.len();
    recon.point_set.observation_confidence =
        Some((0..observations).map(|j| (j * 37 % 251) as u8).collect());
    with_test_patch_surface(&mut recon, 4);
    recon.validate_point_columns().unwrap();
    recon
}

/// `recon` with its images in another order, turned five places, so that no
/// image keeps its index and the first five follow the rest.
fn scrambled(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let n = recon.image_count() as u32;
    let order: Vec<u32> = (0..n).map(|i| (i + 5) % n).collect();
    recon.subset_by_image_indices(&order, false).unwrap()
}

/// Everything one image carries, as a string per value so that one
/// comparison covers them all, by image name.
fn image_facts(recon: &SfmrReconstruction) -> BTreeMap<String, Vec<String>> {
    let set = &recon.image_set;
    set.images
        .iter()
        .enumerate()
        .map(|(i, image)| {
            let thumbnail = set
                .thumbnails_y_x_rgb
                .as_ref()
                .map(|t| t.index_axis(ndarray::Axis(0), i).to_owned());
            let facts = vec![
                format!("{:?}", image.quaternion_wxyz),
                format!("{:?}", image.translation_xyz),
                format!("{}", image.camera_index),
                format!("{:?}", image.intrinsic_adjustment),
                format!("{:?}", image.readings),
                format!("{:?}", recon.image_file_hashes().map(|h| h[i])),
                format!("{thumbnail:?}"),
                format!("{:?}", set.depth_statistics.images[i]),
                format!("{:?}", set.depth_histogram_counts[i]),
                format!("{:?}", set.image_intrinsics(i)),
            ];
            (image.name.clone(), facts)
        })
        .collect()
}

/// Each point's observations, each as its image's name and every
/// per-observation value, in image name order; and its reference
/// observation the same way.
fn point_facts(recon: &SfmrReconstruction) -> Vec<(Vec<String>, Option<String>)> {
    let ps = &recon.point_set;
    let observation = |row: usize| {
        let image = &recon.image_set.images[ps.tracks[row].image_index as usize].name;
        let keypoint = ps.keypoints_xy.as_ref().map(|k| k.row(row).to_vec());
        let confidence = ps.observation_confidence.as_ref().map(|c| c[row]);
        let reading = ps.observation_readings.as_ref().map(|r| r.rows[row]);
        let bits = ps
            .patch_surface
            .as_ref()
            .map(|s| s.visibility_y_x_bits.row(row).to_vec());
        format!("{image} {keypoint:?} {confidence:?} {reading:?} {bits:?}")
    };
    (0..ps.points.len())
        .map(|p| {
            let start = ps.observation_offsets[p];
            let rows = start..ps.observation_offsets[p + 1];
            let mut observations: Vec<String> = rows.map(observation).collect();
            observations.sort();
            let reference = ps
                .reference_observations
                .as_ref()
                .and_then(|r| (r[p] >= 0).then(|| observation(start + r[p] as usize)));
            (observations, reference)
        })
        .collect()
}

/// The image each point is measured from, each measurement's endpoints and
/// each edge's vertices, by name.
fn reference_facts(recon: &SfmrReconstruction) -> Vec<String> {
    let name = |image: u32| recon.image_set.images[image as usize].name.clone();
    let mut facts: Vec<String> = recon
        .point_set
        .point_constraints
        .as_ref()
        .unwrap()
        .constraint_reference_images
        .iter()
        .map(|&c| {
            if c == NO_REFERENCE_IMAGE {
                String::new()
            } else {
                name(c)
            }
        })
        .collect();
    for row in recon
        .image_set
        .measurements
        .distance
        .as_ref()
        .unwrap()
        .rows()
    {
        for endpoint in row.endpoints.iter().flatten() {
            facts.push(format!("{} {:?}", name(endpoint.image), endpoint.xy));
        }
    }
    for row in recon.image_set.annotations.edge.as_ref().unwrap().rows() {
        for vertex in &row.vertices {
            facts.push(format!(
                "{} {:?} {:?}",
                name(vertex.image),
                vertex.xy,
                vertex.tangent_xy
            ));
        }
    }
    facts
}

#[test]
fn every_image_value_and_reference_follows_its_image() {
    let original = ground_truth();
    assert!(images_in_name_order(&original.image_set));
    let input = scrambled(&original);
    assert!(!images_in_name_order(&input.image_set));
    // The fixture states each optional per-observation and per-point column
    // that names an image or an observation, so each has something to follow.
    let ps = &input.point_set;
    assert!(ps.keypoints_xy.is_some());
    assert!(ps.reference_observations.is_some());
    assert!(ps.observation_readings.is_some());
    assert!(ps.observation_confidence.is_some());
    assert!(ps.patch_surface.is_some());

    let sorted = sort_images_by_name(&input).unwrap();
    let out = &sorted.reconstruction;
    assert!(images_in_name_order(&out.image_set));
    let n = input.image_count();
    assert_eq!(sorted.moved(), n);
    for (old, &new) in sorted.new_indexes.iter().enumerate() {
        assert_eq!(
            out.image_set.images[new as usize].name,
            input.image_set.images[old].name
        );
    }
    assert_eq!(image_facts(out), image_facts(&input));
    assert_eq!(point_facts(out), point_facts(&input));
    assert_eq!(reference_facts(out), reference_facts(&input));
    // No point moves.
    assert_eq!(out.point_set.points, input.point_set.points);
    assert_eq!(
        out.point_set.observation_counts,
        input.point_set.observation_counts
    );
    // The tracks are sorted by point, then image, as the format asks.
    assert!(out
        .point_set
        .tracks
        .windows(2)
        .all(|t| (t[0].point_index, t[0].image_index) <= (t[1].point_index, t[1].image_index)));
    out.validate_observation_columns().unwrap();
    out.validate_point_columns().unwrap();
    assert!(out.content_hash.content_xxh128.is_empty());

    // Sorting the scrambled value puts back the value it was scrambled from,
    // column for column: saved, both hash the same in every section. The
    // workspace marker beside them is what a load resolves the workspace by.
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        test_data("seoul_bull_sculpture/.sfm-workspace.json"),
        dir.path().join(".sfm-workspace.json"),
    )
    .unwrap();
    let save = |recon: &SfmrReconstruction, name: &str| {
        let path = dir.path().join(name);
        recon.save(&path, &Progress::none()).unwrap();
        let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).unwrap();
        assert!(valid, "{errors:?}");
        SfmrReconstruction::load(&path, &Progress::none()).unwrap()
    };
    let read = save(out, "sorted.sfmr");
    let want = save(&original, "original.sfmr");
    let (got, want) = (&read.content_hash, &want.content_hash);
    assert_eq!(got.images_xxh128, want.images_xxh128);
    assert_eq!(got.points3d_xxh128, want.points3d_xxh128);
    assert_eq!(got.tracks_xxh128, want.tracks_xxh128);
    assert_eq!(got.measurements_xxh128, want.measurements_xxh128);
    assert!(got.annotations_xxh128.is_some());
    assert_eq!(got.annotations_xxh128, want.annotations_xxh128);
    assert_eq!(got.derived_xxh128, want.derived_xxh128);
    assert_eq!(image_facts(&read), image_facts(out));
}

#[test]
fn images_in_order_already_move_none() {
    let original = SfmrReconstruction::load(
        &test_data("seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr"),
        &Progress::none(),
    )
    .unwrap();
    let sorted = sort_images_by_name(&original).unwrap();
    assert_eq!(sorted.moved(), 0);
    let identity: Vec<u32> = (0..original.image_count() as u32).collect();
    assert_eq!(sorted.new_indexes, identity);
    // Unchanged, so it still names the file it was read from.
    assert!(!sorted.reconstruction.content_hash.content_xxh128.is_empty());
    assert_eq!(
        sorted.reconstruction.content_hash.content_xxh128,
        original.content_hash.content_xxh128
    );
}

#[test]
fn the_order_is_the_image_name_order() {
    // A file number compares by value and a directory stays together, which
    // plain string order would not give.
    // The demo has eight images; the first four are renamed, and the other
    // four, `image_004.jpg` to `image_007.jpg`, stay last and in place.
    let mut recon = SfmrReconstruction::demo(4);
    assert_eq!(recon.image_count(), 8);
    for (image, name) in recon.image_set.images.iter_mut().zip([
        "b/f_1.jpg",
        "a/f_10.jpg",
        "a/f_9.jpg",
        "a/f_100.jpg",
    ]) {
        image.name = name.to_string();
    }
    assert!(!images_in_name_order(&recon.image_set));
    let sorted = sort_images_by_name(&recon).unwrap();
    let names: Vec<&str> = sorted
        .reconstruction
        .image_set
        .images
        .iter()
        .take(4)
        .map(|image| image.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["a/f_9.jpg", "a/f_10.jpg", "a/f_100.jpg", "b/f_1.jpg"]
    );
    assert_eq!(sorted.new_indexes, [3, 1, 0, 2, 4, 5, 6, 7]);
    // `a/f_10.jpg` is second in either order.
    assert_eq!(sorted.moved(), 3);
    // A `sift_files` value's per-image hashes follow too.
    assert_eq!(
        sorted.reconstruction.sift_content_hashes().unwrap()[0],
        recon.sift_content_hashes().unwrap()[2]
    );
}

#[test]
fn a_rig_is_refused() {
    let kerry = SfmrReconstruction::load(
        &test_data("kerry_park/kerry_park_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .unwrap();
    assert!(kerry.image_set.rig_frame_data.is_some());
    let error = sort_images_by_name(&kerry).err().expect("a rig is refused");
    assert_eq!(error, SortImagesError::Rig);
    assert!(error.to_string().contains("rig frames"), "{error}");
}
