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
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("names.sfmr");
    for &name in REFUSED {
        let mut data = make_test_data();
        data.image_names[1] = name.to_string();
        let error = write_sfmr(&path, &mut data).unwrap_err().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        assert!(!path.exists(), "{name:?} left a file behind");
    }

    let accepted = [
        "photos of the park/IMG 0001.jpg".to_string(),
        "Fotos/Straße/写真 ü.jpg".to_string(),
        "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/frame_0001.jpg".to_string(),
    ];
    let mut data = make_test_data();
    data.image_names = accepted.to_vec();
    write_sfmr(&path, &mut data).unwrap();
    assert_eq!(read_sfmr(&path).unwrap().image_names, accepted);
}

#[test]
fn read_and_verify_refuse_each_form() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let src = dir.join("valid.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();
    let path = dir.join("bad.sfmr");
    for &name in REFUSED {
        let names = ["frame_001.jpg", name, "frame_003.jpg"];
        rewrite_entries(&src, &path, |entry, _| {
            (entry == "images/names.json.zst").then(|| serde_json::to_vec(&names).unwrap())
        });
        let error = read_sfmr(&path).err().unwrap().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        let error = read_sfmr_image_names(&path).err().unwrap().to_string();
        assert!(names_image_1(&error, name), "{name:?}: {error}");
        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(
            !valid && errors.iter().any(|e| names_image_1(e, name)),
            "{name:?}: {errors:?}"
        );
    }
}

/// An image appears in a file once: the writer refuses a value, and the
/// reader, the names-only reader and the verifier a file, whose image 2
/// repeats image 0's name, naming both indexes.
#[test]
fn write_read_and_verify_refuse_a_repeated_name() {
    let repeat = "image name 2 \"frame_001.jpg\" repeats image name 0";
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let path = dir.join("repeat_write.sfmr");
    let mut data = make_test_data();
    data.image_names = ["frame_001.jpg", "frame_002.jpg", "frame_001.jpg"]
        .map(String::from)
        .to_vec();
    let error = write_sfmr(&path, &mut data).unwrap_err().to_string();
    assert!(error.contains(repeat), "{error}");
    assert!(!path.exists(), "the refused write left a file behind");

    let src = dir.join("valid.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();
    let path = dir.join("repeat_read.sfmr");
    let names = ["frame_001.jpg", "frame_002.jpg", "frame_001.jpg"];
    rewrite_entries(&src, &path, |entry, _| {
        (entry == "images/names.json.zst").then(|| serde_json::to_vec(&names).unwrap())
    });
    let error = read_sfmr(&path).err().unwrap().to_string();
    assert!(error.contains(repeat), "{error}");
    let error = read_sfmr_image_names(&path).err().unwrap().to_string();
    assert!(error.contains(repeat), "{error}");
    let (valid, errors) = verify_sfmr(&path).unwrap();
    assert!(
        !valid && errors.iter().any(|e| e.contains(repeat)),
        "{errors:?}"
    );
}
