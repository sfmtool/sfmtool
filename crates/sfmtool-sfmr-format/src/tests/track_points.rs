// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rules that every image names a camera and that `observation_counts`
//! gives each point the track rows that name it: the check itself, the writer
//! and the verifier.

use super::*;

/// What [`validate_track_points`] says of `rows` and `counts`.
fn check(rows: &[u32], counts: &[u32]) -> Result<(), String> {
    validate_track_points(rows.iter().copied(), counts)
}

#[test]
fn track_points_pass_exactly_when_each_point_has_its_rows() {
    for (rows, counts) in [
        (&[][..], &[][..]),
        // Points no row names, first, between and last.
        (&[], &[0, 0]),
        (&[1, 1, 3], &[0, 2, 0, 1, 0]),
        (&[0, 0, 1], &[2, 1]),
    ] {
        assert_eq!(check(rows, counts), Ok(()), "{rows:?} {counts:?}");
    }
    for (rows, counts, message) in [
        (
            &[0, 2, 1][..],
            &[1, 1][..],
            "track row 1: point index 2 out of range for 2 points",
        ),
        (
            &[0],
            &[],
            "track row 0: point index 0 out of range for 0 points",
        ),
        // Counts past the rows, short of them, and moved between points.
        (
            &[0, 1],
            &[1, 2],
            "observation_counts row 1 is 2, but 1 track rows name point 1",
        ),
        (
            &[0, 1, 1],
            &[1, 1],
            "observation_counts row 1 is 1, but 2 track rows name point 1",
        ),
        (
            &[0, 0, 1],
            &[1, 2],
            "observation_counts row 0 is 1, but 2 track rows name point 0",
        ),
        // A count that no allocation or sum may be sized by.
        (
            &[0],
            &[u32::MAX],
            "observation_counts row 0 is 4294967295, but 1 track rows name point 0",
        ),
        (
            &[1, 1, 0],
            &[1, 2],
            "track row 2 names point 0, after a row that names point 1: the track rows must \
             be in point order",
        ),
    ] {
        assert_eq!(check(rows, counts), Err(message.to_string()));
    }
}

#[test]
fn a_camera_or_a_count_that_names_nothing_is_refused_by_the_writer_and_the_verifier() {
    let tmp = tempfile::tempdir().unwrap();
    let valid = tmp.path().join("valid.sfmr");
    write_sfmr(&valid, &mut make_test_data()).unwrap();
    assert_eq!(verify_sfmr(&valid).unwrap(), (true, vec![]));
    let refused = tmp.path().join("refused.sfmr");

    // What the verifier says of the valid file with one `u32` column changed.
    let edit = |prefix: &str, change: fn(&mut [u32])| {
        let mut entries = decompressed_entries(&valid);
        let (_, raw) = entries
            .iter_mut()
            .find(|(name, _)| name.starts_with(prefix))
            .unwrap();
        let mut values: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        change(&mut values);
        *raw = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = tmp.path().join("edited.sfmr");
        write_restamped(&entries, &path);
        verify_sfmr(&path).unwrap()
    };

    let cameras = make_test_data().cameras.len();
    let message =
        format!("camera_indexes row 1: camera index 9 out of range for {cameras} cameras");
    let mut data = make_test_data();
    data.camera_indexes[1] = 9;
    let err = write_sfmr(&refused, &mut data).unwrap_err().to_string();
    assert!(err.contains(&message), "{err}");
    let (ok, errors) = edit("images/camera_indexes.", |v| v[1] = 9);
    assert!(!ok && errors.contains(&message), "{errors:?}");

    // The sum stays the observation count, and every count is above zero.
    let mut data = make_test_data();
    assert!(data.observation_counts[0] > 1);
    let last = data.observation_counts.len() - 1;
    data.observation_counts[0] -= 1;
    data.observation_counts[last] += 1;
    let err = write_sfmr(&refused, &mut data).unwrap_err().to_string();
    assert!(err.contains("observation_counts row 0 is "), "{err}");
    let (ok, errors) = edit("tracks/observation_counts.", |v| {
        v[0] -= 1;
        *v.last_mut().unwrap() += 1;
    });
    assert!(
        !ok && errors.len() == 1 && errors[0].starts_with("observation_counts row 0 is "),
        "{errors:?}"
    );
    assert!(!refused.exists());
}

/// A file with track rows and no points, which no writer makes: the entries of
/// a file with neither, given one row in each per-observation column.
#[test]
fn a_track_row_in_a_file_without_points_is_refused_by_the_verifier() {
    let mut data = make_test_data();
    data.metadata.point_count = 0;
    data.metadata.infinity_point_count = 0;
    data.metadata.observation_count = 0;
    data.positions_xyzw = Array2::zeros((0, 4));
    data.colors_rgb = Array2::zeros((0, 3));
    data.reprojection_errors = Array1::zeros(0);
    data.normals_xyz = None;
    data.observation_counts = Array1::zeros(0);
    data.point_indexes = Array1::zeros(0);
    data.image_indexes = Array1::zeros(0);
    data.feature_indexes = Some(Array1::zeros(0));
    data.keypoints_xy = Some(Array2::zeros((0, 2)));
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("no_points.sfmr");
    write_sfmr(&path, &mut data).unwrap();
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));

    let mut entries = decompressed_entries(&path);
    for (name, raw) in &mut entries {
        if name.ends_with("metadata.json.zst") {
            let text = String::from_utf8(raw.clone()).unwrap();
            *raw = text
                .replace("\"observation_count\": 0", "\"observation_count\": 1")
                .replace("\"observation_count\":0", "\"observation_count\":1")
                .into_bytes();
        } else if name.starts_with("tracks/") && !name.contains("observation_counts") {
            let width = if name.contains("keypoints_xy") { 8 } else { 4 };
            *name = name.replacen(".0.", ".1.", 1);
            *raw = vec![0; width];
        }
    }
    let edited = tmp.path().join("edited.sfmr");
    write_restamped(&entries, &edited);
    assert_eq!(
        verify_sfmr(&edited).unwrap(),
        (
            false,
            vec!["1 track rows for 0 points: every row must name a point".to_string()]
        )
    );
}

/// Rows out of order are sorted with every column beside them, so one of
/// another length has to be refused before the sort reads it.
#[test]
fn unsorted_tracks_with_a_short_column_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("short.sfmr");
    type Cut = fn(&mut SfmrData);
    let cuts: [(&str, Cut); 3] = [
        ("image_indexes", |d| {
            d.image_indexes = d.image_indexes.slice(ndarray::s![..-1]).to_owned()
        }),
        ("keypoints_xy", |d| {
            let kp = d.keypoints_xy.as_mut().unwrap();
            *kp = kp.slice(ndarray::s![..-1, ..]).to_owned()
        }),
        ("feature_indexes", |d| {
            let c = d.feature_indexes.as_mut().unwrap();
            *c = c.slice(ndarray::s![..-1]).to_owned()
        }),
    ];
    for (name, cut) in cuts {
        let mut data = make_test_data();
        let last = data.point_indexes.len() - 1;
        data.point_indexes.swap(0, last);
        assert!(!data.point_indexes.iter().is_sorted());
        cut(&mut data);
        let err = write_sfmr(&path, &mut data).unwrap_err().to_string();
        assert!(err.contains(name), "{name}: {err}");
    }
}
