// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The parent of each patch, `points3d/patch_parent_point_indexes`: its
//! rules in the check itself, the writer, the reader and the verifier, which
//! files hold the column, and what a file older than it reads as.

use super::patch_surface::surfaced_test_data;
use super::*;

/// The column's entry in the five-point fixture.
const ENTRY: &str = "points3d/patch_parent_point_indexes.5.uint32.zst";

const NONE: u32 = NO_PATCH_PARENT;

/// The five-point fixture with a patch frame, `feature_source` `sift_files`,
/// and these parents. Point 3 has no patch, and points 2 and 4 are at
/// infinity.
fn data_with_parents(parents: [u32; 5]) -> SfmrData {
    let mut data = make_framed_test_data(vec![0, 0, 0, -1, 0]);
    data.patch_bitmaps_y_x_rgba = None;
    for p in [2, 4] {
        data.positions_xyzw[[p, 3]] = 0.0;
    }
    for half in [&mut data.patch_u_halfvec_xyz, &mut data.patch_v_halfvec_xyz] {
        half.as_mut().unwrap().row_mut(3).fill(0.0);
    }
    data.patch_parent_point_indexes = Some(Array1::from_vec(parents.to_vec()));
    data
}

/// A `u` row per entry of `has_patch`, zero where the point has none.
fn frame_rows(has_patch: &[bool]) -> Vec<f32> {
    let row = |&has: &bool| [0.0, if has { 0.5 } else { 0.0 }, 0.0];
    has_patch.iter().flat_map(row).collect()
}

/// The message of `error`, whichever variant the reader gave.
fn read_error(path: &std::path::Path) -> String {
    match problem_in(read_sfmr(path).err().expect("the file was read"), path) {
        SfmrError::InvalidFormat(m) | SfmrError::ShapeMismatch(m) => m,
        other => panic!("{other:?}"),
    }
}

#[test]
fn parents_round_trip_and_are_hashed_in_their_place() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("parents.sfmr");
    // A chain of finite patches against the row order, and a patch at infinity
    // inside another one.
    let parents = [1, NONE, 4, NONE, NONE];
    write_sfmr(&path, &mut data_with_parents(parents)).unwrap();
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    let read = read_sfmr(&path).unwrap();
    assert_eq!(
        read.patch_parent_point_indexes.unwrap().to_vec(),
        parents.to_vec()
    );
    let entries = decompressed_entries(&path);
    let stored = &entries.iter().find(|(n, _)| n == ENTRY).unwrap().1;
    let bytes: Vec<u8> = parents.iter().flat_map(|p| p.to_le_bytes()).collect();
    assert_eq!(*stored, bytes);

    // With a patch surface the column is hashed between the surface's two
    // columns, as the order of the entry names says.
    let mut data = surfaced_test_data();
    let plain = tmp.path().join("plain.sfmr");
    write_sfmr(&plain, &mut data).unwrap();
    data.patch_parent_point_indexes = Some(Array1::from_vec(vec![NONE, 0, 1, NONE, NONE]));
    write_sfmr(&path, &mut data).unwrap();
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    let hash = read_sfmr_content_hash(&path).unwrap();
    let expected = restamped_content_hash(&decompressed_entries(&path)).hash;
    assert_eq!(hash.points3d_xxh128, expected.points3d_xxh128);
    assert_ne!(
        hash.points3d_xxh128,
        read_sfmr_content_hash(&plain).unwrap().points3d_xxh128
    );
}

#[test]
fn each_rule_on_the_links_is_kept_by_the_writer_the_reader_and_the_verifier() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    let bad = tmp.path().join("bad.sfmr");
    write_sfmr(&good, &mut data_with_parents([NONE; 5])).unwrap();
    for (parents, message) in [
        (
            [NONE, 5, NONE, NONE, NONE],
            "row 1 = 5 is neither 4294967295 nor the index of one of the 5 points",
        ),
        (
            [NONE, NONE, NONE, 0, NONE],
            "row 3 = 0 gives a parent to a point that has no patch",
        ),
        (
            [3, NONE, NONE, NONE, NONE],
            "row 0 = 3 names a point that has no patch",
        ),
        (
            [NONE, NONE, 2, NONE, NONE],
            "makes the patch of point 2 its own ancestor",
        ),
        // A cycle of two that a third patch leads into.
        (
            [1, 2, 1, NONE, NONE],
            "makes the patch of point 1 its own ancestor",
        ),
    ] {
        let error = write_sfmr(&bad, &mut data_with_parents(parents)).unwrap_err();
        assert!(
            matches!(&error, SfmrError::InvalidFormat(m) if m.contains(message)),
            "{error:?}"
        );
        assert!(!bad.exists());
        let mut entries = decompressed_entries(&good);
        let raw = &mut entries.iter_mut().find(|(n, _)| n == ENTRY).unwrap().1;
        *raw = parents.iter().flat_map(|p| p.to_le_bytes()).collect();
        write_restamped(&entries, &bad);
        let read = read_error(&bad);
        assert!(read.contains(message), "{read}");
        assert_eq!(verify_sfmr(&bad).unwrap(), (false, vec![read]));
        std::fs::remove_file(&bad).unwrap();
    }

    // A column of another length: four rows handed to the writer, and four
    // rows' bytes under the name of five.
    let mut short = data_with_parents([NONE; 5]);
    short.patch_parent_point_indexes = Some(Array1::from_elem(4, NONE));
    let error = write_sfmr(&bad, &mut short).unwrap_err().to_string();
    assert!(
        error.contains("patch_parent_point_indexes len 4 != point_count 5"),
        "{error}"
    );
    let mut entries = decompressed_entries(&good);
    let raw = &mut entries.iter_mut().find(|(n, _)| n == ENTRY).unwrap().1;
    raw.truncate(16);
    write_restamped(&entries, &bad);
    assert!(read_sfmr(&bad).is_err());
    assert_eq!(
        verify_sfmr(&bad).unwrap(),
        (
            false,
            vec!["points3d/patch_parent_point_indexes holds 16 bytes, expected 20".to_string()]
        )
    );
}

#[test]
fn the_column_is_present_exactly_with_the_patch_frame() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("file.sfmr");
    let bad = tmp.path().join("bad.sfmr");

    // The writer, each way.
    let mut framed = data_with_parents([NONE; 5]);
    framed.patch_parent_point_indexes = None;
    let error = write_sfmr(&path, &mut framed).unwrap_err().to_string();
    assert!(
        error.contains("patch_parent_point_indexes is required with the patch frame"),
        "{error}"
    );
    let mut bare = make_test_data();
    bare.patch_parent_point_indexes = Some(Array1::from_elem(5, NONE));
    let error = write_sfmr(&path, &mut bare).unwrap_err().to_string();
    assert!(
        error.contains("patch_parent_point_indexes requires the patch frame"),
        "{error}"
    );

    // A file with the frame whose column is left out.
    write_sfmr(&path, &mut data_with_parents([NONE; 5])).unwrap();
    write_restamped(&without_patch_parents(decompressed_entries(&path)), &bad);
    let message = format!(
        "the file has no {ENTRY}, which every file of version 23 or later with the patch \
         frame carries"
    );
    assert_eq!(read_error(&bad), message);
    assert_eq!(verify_sfmr(&bad).unwrap(), (false, vec![message]));

    // A file without the frame has none, and one that holds it is refused.
    write_sfmr(&path, &mut make_test_data()).unwrap();
    assert!(!archive_names(&path)
        .iter()
        .any(|n| n.contains("patch_parent")));
    let read = read_sfmr(&path).unwrap();
    assert_eq!(read.metadata.feature_source, FEATURE_SOURCE_SIFT_FILES);
    assert!(read.patch_parent_point_indexes.is_none());
    let mut entries = decompressed_entries(&path);
    entries.push((ENTRY.into(), vec![0xff; 20]));
    write_restamped(&entries, &bad);
    let error = read_error(&bad);
    assert!(
        error.contains(ENTRY) && error.contains("has_uv_frames"),
        "{error}"
    );
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(!valid && errors.contains(&error), "{errors:?}");
}

#[test]
fn a_file_of_each_older_version_reads_with_no_parent_and_is_refused_with_the_column() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    let bare = tmp.path().join("bare.sfmr");
    let old = tmp.path().join("old.sfmr");
    let saved = tmp.path().join("saved.sfmr");
    write_sfmr(&current, &mut data_with_parents([1, NONE, 4, NONE, NONE])).unwrap();
    write_sfmr(&bare, &mut make_test_data()).unwrap();
    let as_version = |path: &std::path::Path, version: u32| {
        let entries = decompressed_entries(path);
        match version {
            16..18 => as_version_before_patch_surface(entries, version),
            18 => {
                relabel_version(path, &old, 18);
                decompressed_entries(&old)
            }
            19 => colour_model::as_version_19(entries),
            20 => colour_model::as_version_20(entries),
            _ => {
                relabel_version(path, &old, version.into());
                decompressed_entries(&old)
            }
        }
    };
    for version in SFMR_OLDEST_READ_VERSION..PATCH_PARENTS_FORMAT_VERSION {
        let entries = as_version(&current, version);
        write_restamped(&entries, &old);
        assert_eq!(
            verify_sfmr(&old).unwrap(),
            (true, vec![]),
            "version {version}"
        );
        let mut read = read_sfmr(&old).unwrap();
        assert_eq!(
            read.patch_parent_point_indexes.as_ref().unwrap().to_vec(),
            vec![NONE; 5],
            "version {version}"
        );
        write_sfmr(&saved, &mut read).unwrap();
        assert_eq!(read_sfmr_metadata(&saved).unwrap().version, 23);
        assert!(archive_names(&saved).iter().any(|n| n == ENTRY));

        // With the column, of this count or another, in the frame's file and in
        // one without the frame.
        let plain = as_version(&bare, version);
        for (mut entries, name) in [
            (entries.clone(), ENTRY),
            (plain, ENTRY),
            (entries, "points3d/patch_parent_point_indexes.9.uint32.zst"),
        ] {
            entries.push((name.into(), vec![0xff; 20]));
            write_restamped(&entries, &old);
            let message = format!(
                "version {version} .sfmr file must not carry {name} (introduced in version 23)"
            );
            for (reader, error) in every_reader_error(&old) {
                if reader == "read_sfmr_content_hash" {
                    continue;
                }
                let error = error.map(|e| e.to_string()).unwrap_or_default();
                assert!(error.contains(&message), "{reader}: {error}");
            }
            let (valid, errors) = verify_sfmr(&old).unwrap();
            assert!(!valid && errors.contains(&message), "{errors:?}");
        }
        // Without the frame an older file has no column to read.
        write_restamped(&as_version(&bare, version), &old);
        let read = read_sfmr(&old).unwrap();
        assert!(read.patch_parent_point_indexes.is_none());
    }
}

#[test]
fn a_chain_as_long_as_the_points_is_checked_and_its_cycle_found() {
    // Every patch is inside the next, against and with the row order. A
    // check that walked the whole chain from each point would take 5 * 10^11
    // steps, and one that recursed would overflow the stack.
    const N: u32 = 1_000_000;
    let u = frame_rows(&vec![true; N as usize]);
    let mut up: Vec<u32> = (1..N).chain([NONE]).collect();
    assert_eq!(validate_patch_parents(&up, &u), Ok(()));
    let down: Vec<u32> = [NONE].into_iter().chain(0..N - 1).collect();
    assert_eq!(validate_patch_parents(&down, &u), Ok(()));
    up[N as usize - 1] = N / 2;
    assert_eq!(
        validate_patch_parents(&up, &u),
        Err(format!(
            "points3d/patch_parent_point_indexes makes the patch of point {} its own ancestor",
            N / 2
        ))
    );
}

#[test]
fn a_file_of_no_points_has_an_empty_column() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("empty.sfmr");
    let mut data = make_framed_test_data(vec![]);
    data.metadata.point_count = 0;
    data.metadata.observation_count = 0;
    data.positions_xyzw = Array2::zeros((0, 4));
    data.colors_rgb = Array2::zeros((0, 3));
    data.reprojection_errors = Array1::zeros(0);
    data.normals_xyz = Some(Array2::zeros((0, 3)));
    data.patch_u_halfvec_xyz = Some(Array2::zeros((0, 3)));
    data.patch_v_halfvec_xyz = Some(Array2::zeros((0, 3)));
    data.patch_bitmaps_y_x_rgba = None;
    data.patch_parent_point_indexes = Some(Array1::zeros(0));
    data.point_indexes = Array1::zeros(0);
    data.image_indexes = Array1::zeros(0);
    data.feature_indexes = Some(Array1::zeros(0));
    data.keypoints_xy = Some(Array2::zeros((0, 2)));
    data.observation_counts = Array1::zeros(0);
    write_sfmr(&path, &mut data).unwrap();
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    let read = read_sfmr(&path).unwrap();
    assert_eq!(read.patch_parent_point_indexes.unwrap().len(), 0);
}
