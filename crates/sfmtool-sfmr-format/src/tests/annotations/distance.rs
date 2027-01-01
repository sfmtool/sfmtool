// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The distance kind of the annotations, under `annotations/distance/`: the
//! round trip, the hashes, the unit legend, and what write, read and verify
//! refuse.

use std::io::{Read, Write};
use std::path::Path;

use ndarray::{Array1, Array2, Array3};

use super::super::{
    archive_names, decompressed_entries, make_embedded_test_data, make_test_data,
    read_json_entry_of, rewrite_entries, write_restamped,
};
use crate::*;

/// Build `n` valid physical distances for `make_test_data`'s three
/// `1920x1080` images, cycling through all five units, both same-image and
/// cross-image endpoint pairs and UTF-8 labels. From row 3 on it also holds
/// the absent parts a row may have: row 3 states no distance (`NaN`) and has
/// no endpoint `0`, and row 4 has no endpoint `1`.
pub(crate) fn sample_distances(n: usize) -> DistanceAnnotationsData {
    let distances = Array1::from_iter((0..n).map(|i| 0.25 + (i as f32) * 12.5));
    let units =
        Array1::from_iter((0..n).map(|i| LengthUnit::ALL[i % LengthUnit::ALL.len()].code()));
    let image_indexes = Array2::from_shape_fn((n, 2), |(i, k)| {
        if i == 0 {
            // Same-image pair (`img_0 == img_1`) is valid.
            1
        } else {
            ((i + k) % 3) as u32
        }
    });
    let endpoints_xy = Array3::from_shape_fn((n, 2, 2), |(i, k, c)| {
        if c == 0 {
            100.5 + (i * 17 + k * 53) as f32
        } else {
            200.25 + (i * 11 + k * 37) as f32
        }
    });
    let labels = (0..n)
        .map(|i| match i % 3 {
            0 => "ruler edge — front".to_string(),
            1 => "door — height".to_string(),
            _ => format!("span #{i}"),
        })
        .collect();
    let mut m = DistanceAnnotationsData {
        distances,
        units,
        image_indexes,
        endpoints_xy,
        labels,
    };
    for (i, k) in [(3, 0), (4, 1)] {
        if i < n {
            m.image_indexes[[i, k]] = ABSENT_ENDPOINT_IMAGE;
            m.endpoints_xy[[i, k, 0]] = f32::NAN;
            m.endpoints_xy[[i, k, 1]] = f32::NAN;
        }
    }
    if n > 3 {
        m.distances[3] = f32::NAN;
    }
    m
}

/// XXH128 over the decompressed `annotations/` entries of a written file, in
/// lexicographic path order: the format's rule, spelled out independently of
/// the writer.
fn annotations_digest(path: &Path) -> u128 {
    let file = std::fs::File::open(path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let mut names: Vec<String> = archive
        .file_names()
        .map(Result::unwrap)
        .filter(|n| n.starts_with("annotations/"))
        .map(String::from)
        .collect();
    names.sort();
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    for name in &names {
        let mut compressed = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut compressed)
            .unwrap();
        hasher.update(&zstd::stream::decode_all(&compressed[..]).unwrap());
    }
    hasher.digest128()
}

/// Recompute every hash of `src` into `dst` after a surgical entry edit, so
/// `verify_sfmr` checks the structural rules with intact digests.
fn restamp(src: &Path, dst: &Path) {
    write_restamped(&decompressed_entries(src), dst);
}

#[test]
fn length_unit_table_agrees_with_world_space_units() {
    assert_eq!(LengthUnit::ALL.len(), WORLD_SPACE_UNITS.len());
    for (i, unit) in LengthUnit::ALL.into_iter().enumerate() {
        assert_eq!(unit.code() as usize, i);
        assert_eq!(LengthUnit::from_code(i as u8), Some(unit));
        assert_eq!(unit.name(), WORLD_SPACE_UNITS[i].0);
        assert_eq!(unit.name(), LengthUnit::NAMES[i]);
        assert_eq!(unit.in_metres(), WORLD_SPACE_UNITS[i].1);
        assert_eq!(LengthUnit::from_name(unit.name()), Some(unit));
        assert_eq!(
            world_space_unit_in_metres(unit.name()),
            Some(unit.in_metres())
        );
    }
    assert_eq!(LengthUnit::from_code(5), None);
    assert_eq!(LengthUnit::from_name("km"), None);
    assert_eq!(LengthUnit::from_name("M"), None);
}

#[test]
fn round_trip_with_distances_in_both_feature_sources() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let expected = sample_distances(5);

    for (name, mut data) in [
        ("sift.sfmr", make_test_data()),
        ("embedded.sfmr", make_embedded_test_data()),
    ] {
        data.annotations.distance = Some(expected.clone());
        let path = dir.join(name);
        write_sfmr(&path, &mut data).unwrap();
        assert_eq!(data.metadata.version, SFMR_FORMAT_VERSION);
        assert_eq!(data.metadata.annotation_distance_count, Some(5));

        let loaded = read_sfmr(&path).unwrap();
        assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);
        assert_eq!(loaded.metadata.annotation_distance_count, Some(5));
        assert_eq!(loaded.annotations.distance.as_ref(), Some(&expected));
        // The absent parts come back as absent, and the rows write the same
        // columns back.
        let rows = loaded.annotations.distance.as_ref().unwrap().rows();
        assert_eq!(rows[3].distance, None);
        assert_eq!(rows[3].endpoints[0], None);
        assert!(rows[3].endpoints[1].is_some());
        assert_eq!(rows[4].distance, Some(expected.distances[4]));
        assert!(rows[4].endpoints[0].is_some());
        assert_eq!(rows[4].endpoints[1], None);
        assert_eq!(DistanceAnnotationsData::from_rows(&rows), expected);

        // Canonical legend and count in annotations/distance/metadata.json.
        let meta = read_json_entry_of(&path, "annotations/distance/metadata.json.zst");
        assert_eq!(meta["annotation_distance_count"], serde_json::json!(5));
        assert_eq!(
            meta["unit_names"],
            serde_json::json!(["mm", "cm", "m", "in", "ft"])
        );

        // Section digest matches lexicographic XXH128 over annotations/ entries.
        let stored = read_sfmr_content_hash(&path).unwrap();
        assert_eq!(
            stored.annotations_xxh128.as_deref(),
            Some(format!("{:032x}", annotations_digest(&path)).as_str()),
            "{name}"
        );

        // content_hash_of agrees with what write_sfmr stored.
        let mut for_hash = loaded.clone_for_hash_test();
        let computed = content_hash_of(&mut for_hash, &WriteOptions::default()).unwrap();
        assert_eq!(computed.annotations_xxh128, stored.annotations_xxh128);
        assert_eq!(computed.content_xxh128, stored.content_xxh128);

        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(valid, "{name}: {errors:?}");
    }
}

#[test]
fn a_row_with_only_a_label_and_a_unit_round_trips() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("bare.sfmr");
    let row = DistanceAnnotationRow {
        endpoints: [None, None],
        distance: None,
        unit: LengthUnit::Inch,
        label: "measurement 1".into(),
    };
    let columns = DistanceAnnotationsData::from_rows(std::slice::from_ref(&row));
    assert_eq!(columns.image_indexes.as_slice().unwrap(), &[u32::MAX; 2]);
    assert!(columns.endpoints_xy.iter().all(|v| v.is_nan()));
    assert!(columns.distances[0].is_nan());
    let mut data = make_test_data();
    data.annotations.distance = Some(columns);
    write_sfmr(&path, &mut data).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.annotations.distance.unwrap().rows(), vec![row]);
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
}

impl SfmrData {
    fn clone_for_hash_test(&self) -> Self {
        Self {
            workspace_dir: self.workspace_dir.clone(),
            metadata: self.metadata.clone(),
            content_hash: self.content_hash.clone(),
            cameras: self.cameras.clone(),
            rig_frame_data: self.rig_frame_data.clone(),
            image_names: self.image_names.clone(),
            camera_indexes: self.camera_indexes.clone(),
            quaternions_wxyz: self.quaternions_wxyz.clone(),
            translations_xyz: self.translations_xyz.clone(),
            feature_tool_hashes: self.feature_tool_hashes.clone(),
            sift_content_hashes: self.sift_content_hashes.clone(),
            image_file_hashes: self.image_file_hashes.clone(),
            thumbnails_y_x_rgb: self.thumbnails_y_x_rgb.clone(),
            focal_adjustments: self.focal_adjustments.clone(),
            principal_point_adjustments_xy: self.principal_point_adjustments_xy.clone(),
            radial_bspline_adjustments: self.radial_bspline_adjustments.clone(),
            rolling_shutter_rates_xyz: self.rolling_shutter_rates_xyz.clone(),
            image_readings: self.image_readings.clone(),
            positions_xyzw: self.positions_xyzw.clone(),
            colors_rgb: self.colors_rgb.clone(),
            reprojection_errors: self.reprojection_errors.clone(),
            normals_xyz: self.normals_xyz.clone(),
            normal_confidence: self.normal_confidence.clone(),
            point_constraints: self.point_constraints.clone(),
            constraint_distances: self.constraint_distances.clone(),
            constraint_reference_images: self.constraint_reference_images.clone(),
            patch_u_halfvec_xyz: self.patch_u_halfvec_xyz.clone(),
            patch_v_halfvec_xyz: self.patch_v_halfvec_xyz.clone(),
            patch_bitmaps_y_x_rgba: self.patch_bitmaps_y_x_rgba.clone(),
            patch_surface: self.patch_surface.clone(),
            image_indexes: self.image_indexes.clone(),
            feature_indexes: self.feature_indexes.clone(),
            keypoints_xy: self.keypoints_xy.clone(),
            observation_confidence: self.observation_confidence.clone(),
            observation_readings: self.observation_readings.clone(),
            point_indexes: self.point_indexes.clone(),
            observation_counts: self.observation_counts.clone(),
            reference_observations: self.reference_observations.clone(),
            patch_parent_point_indexes: self.patch_parent_point_indexes.clone(),
            depth_statistics: self.depth_statistics.clone(),
            observed_depth_histogram_counts: self.observed_depth_histogram_counts.clone(),
            annotations: self.annotations.clone(),
            colour_model: self.colour_model.clone(),
            view_direction_terms: self.view_direction_terms.clone(),
        }
    }
}

#[test]
fn round_trip_without_distances_omits_section_and_keys() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("plain.sfmr");
    let mut data = make_test_data();
    assert!(data.annotations.is_empty());
    write_sfmr(&path, &mut data).unwrap();

    assert!(
        !archive_names(&path)
            .iter()
            .any(|n| n.starts_with("annotations/")),
        "no annotations/ entry should be written"
    );
    let top_meta = read_json_entry_of(&path, "metadata.json.zst");
    assert!(top_meta.get("annotation_distance_count").is_none());
    let hash_json = read_json_entry_of(&path, "content_hash.json.zst");
    assert!(hash_json.get("annotations_xxh128").is_none());

    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.metadata.annotation_distance_count.is_none());
    assert!(loaded.content_hash.annotations_xxh128.is_none());
    assert!(loaded.annotations.is_empty());
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
}

#[test]
fn every_distance_field_reaches_the_section_and_content_hash() {
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let hash_of = |edit: fn(&mut DistanceAnnotationsData)| {
        let mut data = make_test_data();
        let mut m = sample_distances(3);
        edit(&mut m);
        data.annotations.distance = Some(m);
        content_hash_of(&mut data, &options).unwrap()
    };
    let base = hash_of(|_| {});
    let mut bare_data = make_test_data();
    let bare = content_hash_of(&mut bare_data, &options).unwrap();
    assert_ne!(base.content_xxh128, bare.content_xxh128);
    assert!(base.annotations_xxh128.is_some());
    assert!(bare.annotations_xxh128.is_none());

    type Edit = fn(&mut DistanceAnnotationsData);
    let edits: [(&str, Edit); 5] = [
        ("distances", |m| m.distances[0] += 0.5),
        ("units", |m| m.units[0] = LENGTH_UNIT_FT),
        ("image_indexes", |m| m.image_indexes[[0, 1]] = 2),
        ("endpoints_xy", |m| m.endpoints_xy[[1, 0, 1]] += 1.0),
        ("labels", |m| m.labels[1] = "labelled".into()),
    ];
    for (what, edit) in edits {
        let changed = hash_of(edit);
        assert_ne!(
            changed.annotations_xxh128, base.annotations_xxh128,
            "{what} must change annotations_xxh128"
        );
        assert_ne!(
            changed.content_xxh128, base.content_xxh128,
            "{what} must change content_xxh128"
        );
        assert_eq!(changed.tracks_xxh128, base.tracks_xxh128);
    }
}

#[test]
fn distances_read_and_verify_through_permuted_and_subset_unit_legends() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(5));
    write_sfmr(&good, &mut data).unwrap();

    // 1. Permuted full legend: reversed canonical order.
    let permuted = [
        LengthUnit::Foot,
        LengthUnit::Inch,
        LengthUnit::Metre,
        LengthUnit::Centimetre,
        LengthUnit::Millimetre,
    ];
    let permuted_raw = dir.join("permuted_raw.sfmr");
    let permuted_path = dir.join("permuted.sfmr");
    rewrite_entries(&good, &permuted_raw, |name, raw| {
        if name == "annotations/distance/metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["unit_names"] = serde_json::json!(permuted.map(|u| u.name()));
            Some(serde_json::to_vec(&json).unwrap())
        } else if name == "annotations/distance/units.5.uint8.zst" {
            Some(
                raw.iter()
                    .map(|&code| {
                        let unit = LengthUnit::ALL[code as usize];
                        permuted.iter().position(|&u| u == unit).unwrap() as u8
                    })
                    .collect(),
            )
        } else {
            None
        }
    });
    restamp(&permuted_raw, &permuted_path);

    let loaded = read_sfmr(&permuted_path).unwrap();
    assert_eq!(
        loaded.annotations.distance.as_ref().unwrap().units.to_vec(),
        vec![
            LENGTH_UNIT_MM,
            LENGTH_UNIT_CM,
            LENGTH_UNIT_M,
            LENGTH_UNIT_IN,
            LENGTH_UNIT_FT,
        ]
    );
    assert_eq!(verify_sfmr(&permuted_path).unwrap(), (true, vec![]));

    // Resaving normalises back to the canonical legend and matches `good`.
    let resaved = dir.join("resaved.sfmr");
    let mut again = loaded;
    write_sfmr(&resaved, &mut again).unwrap();
    assert_eq!(
        read_sfmr_content_hash(&resaved).unwrap().annotations_xxh128,
        read_sfmr_content_hash(&good).unwrap().annotations_xxh128
    );

    // 2. Subset legend naming only the two units used by the rows.
    let mut sub_data = make_test_data();
    let mut m = sample_distances(2);
    m.units = Array1::from_vec(vec![LENGTH_UNIT_IN, LENGTH_UNIT_CM]);
    sub_data.annotations.distance = Some(m);
    let sub_good = dir.join("sub_good.sfmr");
    write_sfmr(&sub_good, &mut sub_data).unwrap();

    let subset = [LengthUnit::Centimetre, LengthUnit::Inch];
    let sub_raw = dir.join("sub_raw.sfmr");
    let sub_path = dir.join("sub.sfmr");
    rewrite_entries(&sub_good, &sub_raw, |name, raw| {
        if name == "annotations/distance/metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["unit_names"] = serde_json::json!(subset.map(|u| u.name()));
            Some(serde_json::to_vec(&json).unwrap())
        } else if name == "annotations/distance/units.2.uint8.zst" {
            Some(vec![1u8, 0u8]) // 1 -> "in", 0 -> "cm"
        } else {
            None
        }
    });
    restamp(&sub_raw, &sub_path);

    let loaded_sub = read_sfmr(&sub_path).unwrap();
    assert_eq!(
        loaded_sub.annotations.distance.unwrap().units.to_vec(),
        vec![LENGTH_UNIT_IN, LENGTH_UNIT_CM]
    );
    assert_eq!(verify_sfmr(&sub_path).unwrap(), (true, vec![]));
}

#[test]
fn malformed_unit_legend_is_rejected_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(5));
    write_sfmr(&good, &mut data).unwrap();

    type Case = (&'static str, Option<serde_json::Value>, &'static str);
    let cases: Vec<Case> = vec![
        (
            "a code past the end of the legend",
            Some(serde_json::json!(["mm", "cm"])),
            "past the 2 names its legend gives",
        ),
        (
            "a unit name the format does not define",
            Some(serde_json::json!(["mm", "cm", "km", "in", "ft"])),
            "not one of",
        ),
        (
            "a duplicate unit name",
            Some(serde_json::json!(["mm", "mm", "m", "in", "ft"])),
            "repeats",
        ),
        ("missing unit_names", None, "carries no unit_names"),
        (
            "unit_names is not a list of names",
            Some(serde_json::json!("mm")),
            "not a list of names",
        ),
        (
            "empty unit_names",
            Some(serde_json::json!([])),
            "names no unit at all",
        ),
    ];

    for (what, legend, expected) in cases {
        let path = dir.join("bad.sfmr");
        let _ = std::fs::remove_file(&path);
        rewrite_entries(&good, &path, |name, raw| {
            (name == "annotations/distance/metadata.json.zst").then(|| {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                let obj = json.as_object_mut().unwrap();
                match &legend {
                    Some(v) => {
                        obj.insert("unit_names".into(), v.clone());
                    }
                    None => {
                        obj.remove("unit_names");
                    }
                }
                serde_json::to_vec(&json).unwrap()
            })
        });

        let err = read_sfmr(&path)
            .err()
            .unwrap_or_else(|| panic!("{what}: reader accepted it"))
            .to_string();
        assert!(
            err.contains(expected),
            "{what}: expected {expected:?} in {err:?}"
        );
        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(!valid, "{what}: verify accepted it");
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "{what}: expected {expected:?} in {errors:?}"
        );
    }
}

#[test]
fn invalid_distances_are_rejected_on_write() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("bad.sfmr");

    type Case = (&'static str, Box<dyn Fn(&mut SfmrData)>, &'static str);
    let cases: Vec<Case> = vec![
        (
            "empty distance kind",
            Box::new(|d| {
                d.annotations.distance = Some(DistanceAnnotationsData {
                    distances: Array1::from_vec(vec![]),
                    units: Array1::from_vec(vec![]),
                    image_indexes: Array2::zeros((0, 2)),
                    endpoints_xy: Array3::zeros((0, 2, 2)),
                    labels: vec![],
                });
            }),
            "at least one distance",
        ),
        (
            "zero distance",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().distances[0] = 0.0),
            "finite and strictly positive",
        ),
        (
            "negative distance",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().distances[1] = -2.5),
            "finite and strictly positive",
        ),
        (
            "negative infinite distance",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().distances[0] = f32::NEG_INFINITY),
            "finite and strictly positive",
        ),
        (
            "empty label",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().labels[1] = String::new()),
            "labels row 1 is \"\", and a label must not be empty or only white space",
        ),
        (
            "white-space label",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().labels[2] = " \t".into()),
            "labels row 2 is \" \\t\", and a label must not be empty",
        ),
        (
            "absent image index with finite coordinates",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().image_indexes[[1, 0]] =
                    ABSENT_ENDPOINT_IMAGE
            }),
            "an absent endpoint, whose coordinates must both be NaN",
        ),
        (
            "absent image index with one NaN coordinate",
            Box::new(|d| {
                let m = d.annotations.distance.as_mut().unwrap();
                m.image_indexes[[1, 1]] = ABSENT_ENDPOINT_IMAGE;
                m.endpoints_xy[[1, 1, 0]] = f32::NAN;
            }),
            "an absent endpoint, whose coordinates must both be NaN",
        ),
        (
            "NaN coordinates with a present image index",
            Box::new(|d| {
                let m = d.annotations.distance.as_mut().unwrap();
                m.endpoints_xy[[2, 0, 0]] = f32::NAN;
                m.endpoints_xy[[2, 0, 1]] = f32::NAN;
            }),
            "an absent endpoint, but image_indexes[2, 0] is",
        ),
        (
            "infinite distance",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().distances[0] = f32::INFINITY),
            "finite and strictly positive",
        ),
        (
            "unit code out of range",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().units[0] = 5),
            "past the 5 names",
        ),
        (
            "units length mismatch",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().units = Array1::from_vec(vec![0])
            }),
            "annotations/distance/units len 1 != annotation_distance_count 3",
        ),
        (
            "image index out of range",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().image_indexes[[1, 1]] = 3),
            "out of range for 3 images",
        ),
        (
            "image_indexes shape mismatch",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().image_indexes = Array2::zeros((2, 2))
            }),
            "annotations/distance/image_indexes shape",
        ),
        (
            "NaN endpoint coordinate",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().endpoints_xy[[0, 1, 0]] = f32::NAN
            }),
            "not finite",
        ),
        (
            "infinite endpoint coordinate",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().endpoints_xy[[0, 0, 1]] = f32::INFINITY
            }),
            "not finite",
        ),
        (
            "negative endpoint x",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().endpoints_xy[[0, 0, 0]] = -0.1),
            "outside image bounds",
        ),
        (
            "endpoint x at width",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().endpoints_xy[[0, 0, 0]] = 1920.0),
            "outside image bounds",
        ),
        (
            "endpoint y at height",
            Box::new(|d| d.annotations.distance.as_mut().unwrap().endpoints_xy[[0, 1, 1]] = 1080.0),
            "outside image bounds",
        ),
        (
            "endpoints_xy shape mismatch",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().endpoints_xy = Array3::zeros((2, 2, 2))
            }),
            "annotations/distance/endpoints_xy shape",
        ),
        (
            "labels length mismatch",
            Box::new(|d| {
                d.annotations.distance.as_mut().unwrap().labels.pop();
            }),
            "annotations/distance/labels len 2 != annotation_distance_count 3",
        ),
        (
            "metadata.annotation_distance_count disagrees with distances len",
            Box::new(|d| d.metadata.annotation_distance_count = Some(9)),
            "metadata.annotation_distance_count (9) != distances len (3)",
        ),
        (
            "metadata.annotation_distance_count set while annotations.distance is None",
            Box::new(|d| {
                d.annotations.distance = None;
                d.metadata.annotation_distance_count = Some(1);
            }),
            "metadata.annotation_distance_count is set, but annotations.distance is None",
        ),
    ];

    for (what, break_it, expected) in cases {
        let _ = std::fs::remove_file(&path);
        let mut data = make_test_data();
        data.annotations.distance = Some(sample_distances(3));
        break_it(&mut data);
        let err = write_sfmr(&path, &mut data)
            .err()
            .unwrap_or_else(|| panic!("{what}: writer accepted it"))
            .to_string();
        assert!(
            err.contains(expected),
            "{what}: expected {expected:?} in {err:?}"
        );
        assert!(!path.exists(), "{what}: failed write left a file behind");
    }
}

#[test]
fn invalid_distances_in_archive_are_rejected_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(2));
    write_sfmr(&good, &mut data).unwrap();

    // 1. Bad distance (<= 0), bad image_index, bad endpoint, bad labels length,
    //    mismatched top-level annotation_distance_count, missing top-level annotation_distance_count,
    //    missing annotations_xxh128.
    type EditFn = Box<dyn Fn(&str, &[u8]) -> Option<Vec<u8>>>;
    let cases: Vec<(&str, EditFn, &str)> = vec![
        (
            "non-positive distance",
            Box::new(|name, raw| {
                (name == "annotations/distance/distances.2.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[0..4].copy_from_slice(&0.0f32.to_le_bytes());
                    out
                })
            }),
            "finite and strictly positive",
        ),
        (
            "infinite distance",
            Box::new(|name, raw| {
                (name == "annotations/distance/distances.2.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[4..8].copy_from_slice(&f32::INFINITY.to_le_bytes());
                    out
                })
            }),
            "finite and strictly positive",
        ),
        (
            "empty label",
            Box::new(|name, _| {
                (name == "annotations/distance/labels.json.zst")
                    .then(|| serde_json::to_vec(&vec!["ruler", ""]).unwrap())
            }),
            "labels row 1 is \"\", and a label must not be empty",
        ),
        (
            "absent image index with finite coordinates",
            Box::new(|name, raw| {
                (name == "annotations/distance/image_indexes.2.2.uint32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[4..8].copy_from_slice(&ABSENT_ENDPOINT_IMAGE.to_le_bytes());
                    out
                })
            }),
            "an absent endpoint, whose coordinates must both be NaN",
        ),
        (
            "NaN coordinates with a present image index",
            Box::new(|name, raw| {
                (name == "annotations/distance/endpoints_xy.2.2.2.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
                    out[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
                    out
                })
            }),
            "an absent endpoint, but image_indexes[0, 1] is",
        ),
        (
            "image index out of range",
            Box::new(|name, raw| {
                (name == "annotations/distance/image_indexes.2.2.uint32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[0..4].copy_from_slice(&99u32.to_le_bytes());
                    out
                })
            }),
            "out of range for 3 images",
        ),
        (
            "endpoint out of bounds",
            Box::new(|name, raw| {
                (name == "annotations/distance/endpoints_xy.2.2.2.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[0..4].copy_from_slice(&2000.0f32.to_le_bytes());
                    out
                })
            }),
            "outside image bounds",
        ),
        (
            "NaN endpoint",
            Box::new(|name, raw| {
                (name == "annotations/distance/endpoints_xy.2.2.2.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
                    out
                })
            }),
            "not finite",
        ),
        (
            "labels length mismatch",
            Box::new(|name, _| {
                (name == "annotations/distance/labels.json.zst")
                    .then(|| serde_json::to_vec(&vec!["only one"]).unwrap())
            }),
            "annotations/distance/labels len 1 != annotation_distance_count 2",
        ),
        (
            "top-level annotation_distance_count disagrees with section",
            Box::new(|name, raw| {
                (name == "metadata.json.zst").then(|| {
                    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    json["annotation_distance_count"] = serde_json::json!(7);
                    serde_json::to_vec(&json).unwrap()
                })
            }),
            "doesn't match top-level metadata annotation_distance_count",
        ),
        (
            "missing top-level annotation_distance_count when section is present",
            Box::new(|name, raw| {
                (name == "metadata.json.zst").then(|| {
                    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    json.as_object_mut()
                        .unwrap()
                        .remove("annotation_distance_count");
                    serde_json::to_vec(&json).unwrap()
                })
            }),
            "has no annotation_distance_count",
        ),
        (
            "missing annotations_xxh128 when section is present",
            Box::new(|name, raw| {
                (name == "content_hash.json.zst").then(|| {
                    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    json.as_object_mut().unwrap().remove("annotations_xxh128");
                    serde_json::to_vec(&json).unwrap()
                })
            }),
            "has no annotations_xxh128",
        ),
    ];

    for (what, edit, expected) in cases {
        let bad = dir.join("bad.sfmr");
        rewrite_entries(&good, &bad, |n, r| edit(n, r));
        let err = read_sfmr(&bad)
            .err()
            .unwrap_or_else(|| panic!("{what}: reader accepted it"))
            .to_string();
        assert!(
            err.contains(expected),
            "{what}: expected {expected:?} in {err:?}"
        );
        let (valid, errors) = verify_sfmr(&bad).unwrap();
        assert!(!valid, "{what}: verify accepted it");
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "{what}: expected {expected:?} in {errors:?}"
        );
    }

    // 2. Plain file (no annotations/) with stray annotation_distance_count or annotations_xxh128.
    let plain = dir.join("plain.sfmr");
    write_sfmr(&plain, &mut make_test_data()).unwrap();

    let extra_count = dir.join("extra_count.sfmr");
    rewrite_entries(&plain, &extra_count, |name, raw| {
        (name == "metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["annotation_distance_count"] = serde_json::json!(2);
            serde_json::to_vec(&json).unwrap()
        })
    });
    assert!(read_sfmr(&extra_count)
        .err()
        .unwrap()
        .to_string()
        .contains("no annotations/distance/ entries"));
    assert!(read_sfmr_content_hash(&extra_count)
        .err()
        .unwrap()
        .to_string()
        .contains("this file has one without the other"));
    let (valid, errors) = verify_sfmr(&extra_count).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("no annotations/distance/ entries"))
    );

    let extra_hash = dir.join("extra_hash.sfmr");
    rewrite_entries(&plain, &extra_hash, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["annotations_xxh128"] = serde_json::json!("0".repeat(32));
            serde_json::to_vec(&json).unwrap()
        })
    });
    assert!(read_sfmr(&extra_hash)
        .err()
        .unwrap()
        .to_string()
        .contains("no annotations/ section"));
    assert!(read_sfmr_content_hash(&extra_hash)
        .err()
        .unwrap()
        .to_string()
        .contains("this file has one without the other"));
    let (valid, errors) = verify_sfmr(&extra_hash).unwrap();
    assert!(!valid && errors.iter().any(|e| e.contains("no annotations/ section")));

    // 3. Stray annotations/ entry without annotations/distance/metadata.json.zst.
    let stray = dir.join("stray.sfmr");
    {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&good).unwrap()).unwrap();
        let mut out = zip::ZipWriter::new(std::fs::File::create(&stray).unwrap());
        for i in 0..archive.len() {
            let entry = archive.by_index_raw(i).unwrap();
            if entry.name().unwrap() != "annotations/distance/metadata.json.zst" {
                out.raw_copy_file(entry).unwrap();
            }
        }
        out.finish().unwrap();
    }
    assert!(read_sfmr(&stray)
        .err()
        .unwrap()
        .to_string()
        .contains("without annotations/distance/metadata.json.zst"));
    let (valid, errors) = verify_sfmr(&stray).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("without annotations/distance/metadata.json.zst"))
    );

    // 4. annotations/distance/metadata.json with annotation_distance_count == 0, while
    //    top-level annotation_distance_count and annotations_xxh128 are present so
    //    read_sfmr reaches the section_count == 0 guard.
    let zero_count = dir.join("zero_count.sfmr");
    {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&good).unwrap()).unwrap();
        let mut out = zip::ZipWriter::new(std::fs::File::create(&zero_count).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for i in 0..archive.len() {
            let entry = archive.by_index_raw(i).unwrap();
            if !entry.name().unwrap().starts_with("annotations/") {
                out.raw_copy_file(entry).unwrap();
            }
        }
        let add_entry = |zip: &mut zip::ZipWriter<std::fs::File>, name: &str, bytes: &[u8]| {
            zip.start_file(name, stored).unwrap();
            zip.write_all(&zstd::bulk::compress(bytes, 3).unwrap())
                .unwrap();
        };
        add_entry(
            &mut out,
            "annotations/distance/metadata.json.zst",
            br#"{"annotation_distance_count":0,"unit_names":["mm"]}"#,
        );
        add_entry(
            &mut out,
            "annotations/distance/distances.0.float32.zst",
            &[],
        );
        add_entry(
            &mut out,
            "annotations/distance/endpoints_xy.0.2.2.float32.zst",
            &[],
        );
        add_entry(
            &mut out,
            "annotations/distance/image_indexes.0.2.uint32.zst",
            &[],
        );
        add_entry(&mut out, "annotations/distance/labels.json.zst", b"[]");
        add_entry(&mut out, "annotations/distance/units.0.uint8.zst", &[]);
        out.finish().unwrap();
    }
    let err = read_sfmr(&zero_count).err().unwrap().to_string();
    assert!(
        err.contains(
            "annotations/distance/metadata.json.zst annotation_distance_count must be >= 1"
        ),
        "{err}"
    );
    let (valid, errors) = verify_sfmr(&zero_count).unwrap();
    assert!(
        !valid
            && errors.iter().any(|e| e.contains(
                "annotations/distance/metadata.json.zst annotation_distance_count must be >= 1"
            )),
        "{errors:?}"
    );
}

#[test]
fn top_level_zero_annotation_distance_count_is_refused_by_every_reader_and_verifier() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let plain = dir.join("plain.sfmr");
    write_sfmr(&plain, &mut make_test_data()).unwrap();

    let zero = dir.join("zero.sfmr");
    rewrite_entries(&plain, &zero, |name, raw| {
        (name == "metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["annotation_distance_count"] = serde_json::json!(0);
            serde_json::to_vec(&json).unwrap()
        })
    });

    let expected = "metadata.json.zst annotation_distance_count must be >= 1 when present";
    for (reader, error) in [
        ("read_sfmr", read_sfmr(&zero).err()),
        ("read_sfmr_metadata", read_sfmr_metadata(&zero).err()),
        ("read_sfmr_image_names", read_sfmr_image_names(&zero).err()),
        (
            "read_sfmr_content_hash",
            read_sfmr_content_hash(&zero).err(),
        ),
    ] {
        let err = error
            .unwrap_or_else(|| {
                panic!("{reader}: accepted top-level annotation_distance_count == 0")
            })
            .to_string();
        assert!(
            err.contains(expected),
            "{reader}: expected {expected:?} in {err:?}"
        );
    }
    let (valid, errors) = verify_sfmr(&zero).unwrap();
    assert!(
        !valid,
        "verify_sfmr accepted top-level annotation_distance_count == 0"
    );
    assert!(
        errors.iter().any(|e| e.contains(expected)),
        "expected {expected:?} in {errors:?}"
    );
}
