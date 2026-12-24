// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `images/names.json.zst` holds image names, each once: the writer refuses a
//! name that is not one or that repeats another, and so do the readers and the
//! verifier of a file some other writer produced.

use super::*;

/// One of each form the image-name rule refuses.
const REFUSED: &[&str] = &[
    "",
    "../x.jpg",
    "a/../b.jpg",
    "./a/b.jpg",
    "a/./b.jpg",
    "a//b.jpg",
    "a/b/",
    "a\\b.jpg",
    "/abs/x.jpg",
    "//server/share/x.jpg",
    "C:/x.jpg",
    "C:x.jpg",
    "a\0b.jpg",
];

/// The error must name the refused name and its index, image 1 of three.
fn names_image_1(error: &str, name: &str) -> bool {
    error.contains(&format!("image name 1 {name:?}"))
}

#[test]
fn write_refuses_each_form_and_keeps_accepted_names() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("names.matches");
    for &name in REFUSED {
        let mut data = make_test_data();
        data.image_names[1] = name.to_string();
        let error = write_matches(&path, &data, 3).unwrap_err().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        assert!(!path.exists(), "{name:?} left a file behind");
    }

    let accepted = vec![
        "photos of the park/IMG 0001.jpg".to_string(),
        "Fotos/Straße/写真 ü.jpg".to_string(),
        "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/frame_0001.jpg".to_string(),
    ];
    let mut data = make_test_data();
    data.image_names = accepted.clone();
    write_matches(&path, &data, 3).unwrap();
    assert_eq!(read_matches(&path).unwrap().image_names, accepted);
}

#[test]
fn readers_and_verify_refuse_each_form() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("valid.matches");
    write_matches(&src, &make_test_data(), 3).unwrap();
    let valid_entries = load_archive_entries(&src);
    let path = dir.path().join("bad.matches");
    for &name in REFUSED {
        let mut entries = valid_entries.clone();
        mutate_entry(&mut entries, "images/names.json.zst", |bytes| {
            *bytes = serde_json::to_vec(&["frames/frame_000.jpg", name, "c.jpg"]).unwrap();
        });
        // The hashes are recomputed, so the name is the only thing wrong.
        rebuild_matches_archive(&entries, &path);

        let error = read_matches(&path).err().unwrap().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        let error = read_matches_image_names(&path).unwrap_err().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        let (valid, errors) = verify_matches(&path).unwrap();
        assert!(!valid, "{name:?}");
        assert_eq!(errors.len(), 1, "{name:?}: {errors:?}");
        assert!(names_image_1(&errors[0], name), "{name:?}: {errors:?}");
    }
}

/// An image appears in a file once: the writers refuse a value, the readers and
/// the verifier a file, and the cluster selection a value in memory, whose
/// image 2 repeats image 0's name, naming both indexes.
#[test]
fn a_repeated_name_is_refused_everywhere() {
    let names = ["a.jpg", "b.jpg", "a.jpg"].map(String::from).to_vec();
    let repeat = "image name 2 \"a.jpg\" repeats image name 0";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repeat.matches");

    let mut data = make_test_data();
    data.image_names = names.clone();
    let error = write_matches(&path, &data, 3).unwrap_err().to_string();
    assert!(error.contains(repeat), "{error}");
    let mut data = make_cluster_test_data();
    data.image_names = names.clone();
    let error = write_matches(&path, &data, 3).unwrap_err().to_string();
    assert!(error.contains(repeat), "{error}");
    assert!(!path.exists(), "a refused write left a file behind");
    for restrict_images in [None, Some(vec!["a.jpg".to_string(), "b.jpg".to_string()])] {
        let select = ClusterSelect {
            restrict_images,
            ..ClusterSelect::default()
        };
        let error = data.select_clusters(&select).unwrap_err().to_string();
        assert!(error.contains(repeat), "{error}");
    }

    let src = dir.path().join("valid.matches");
    write_matches(&src, &make_test_data(), 3).unwrap();
    let mut entries = load_archive_entries(&src);
    mutate_entry(&mut entries, "images/names.json.zst", |bytes| {
        *bytes = serde_json::to_vec(&names).unwrap();
    });
    // The hashes are recomputed, so the repeat is the only thing wrong.
    rebuild_matches_archive(&entries, &path);
    let error = read_matches(&path).err().unwrap().to_string();
    assert!(error.contains(repeat), "{error}");
    let error = read_matches_image_names(&path).unwrap_err().to_string();
    assert!(error.contains(repeat), "{error}");
    let (valid, errors) = verify_matches(&path).unwrap();
    assert!(!valid);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains(repeat), "{errors:?}");
}
