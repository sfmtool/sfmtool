// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The image-name rule: the names it accepts, and each form it refuses with
//! the reason it gives; the file number rule; the split of a name at its
//! file number; and the image name order.

use std::cmp::Ordering;

use super::{
    compare_image_names, file_number_span, image_name_order, image_name_parts, validate_image_name,
    validate_image_names, validate_unique_image_names, ImageNameParts,
};

#[test]
fn accepts_relative_slash_paths() {
    for name in [
        "a.jpg",
        "frames/DSC_0001.JPG",
        "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/frame_0001.jpg",
        "photos of the park/IMG 0001.jpg",
        "Fotos/Straße/bild_ü.jpg",
        "写真/画像.png",
        "..hidden/.x.jpg",
        "a/.../b.jpg",
        "a/x./b.jpg",
        "dir:with:colons/12:30:00.jpg",
        "ab:c/x.jpg",
        "1:/x.jpg",
    ] {
        assert_eq!(validate_image_name(name), Ok(()), "{name:?}");
    }
}

/// Every refused form, each with a fragment of the reason it must give, so a
/// name refused for the wrong reason fails as well as one let through.
#[test]
fn refuses_each_form_with_its_reason() {
    for (name, reason) in [
        ("", "it is empty"),
        ("../x.jpg", "'..' component"),
        ("a/../../x.jpg", "'..' component"),
        ("a/..", "'..' component"),
        ("./a/b.jpg", "'.' component"),
        ("a/./b.jpg", "'.' component"),
        (".", "'.' component"),
        ("a//b.jpg", "empty component"),
        ("a/b/", "empty component"),
        ("a\\b.jpg", "holds a '\\'"),
        ("\\\\server\\share\\x.jpg", "holds a '\\'"),
        ("/abs/x.jpg", "starts with '/'"),
        ("//server/share/x.jpg", "starts with '/'"),
        ("C:/x.jpg", "drive prefix 'C:'"),
        ("C:", "drive prefix 'C:'"),
        ("d:x.jpg", "drive prefix 'd:'"),
        ("a\0b.jpg", "control character U+0000"),
        ("a\nb.jpg", "control character U+000A"),
        ("a\u{7f}.jpg", "control character U+007F"),
        ("a\u{85}.jpg", "control character U+0085"),
    ] {
        let error = validate_image_name(name).expect_err(name);
        assert!(error.contains(reason), "{name:?}: {error}");
    }
}

#[test]
fn names_the_first_refused_name_and_its_index() {
    assert_eq!(validate_image_names::<&str>(&[]), Ok(()));
    assert_eq!(validate_image_names(&["a.jpg", "b/c.jpg"]), Ok(()));
    let error = validate_image_names(&[
        "a.jpg".to_string(),
        "b/c.jpg".to_string(),
        "../d.jpg".to_string(),
        "/e.jpg".to_string(),
    ])
    .unwrap_err();
    assert_eq!(
        error,
        "image name 2 \"../d.jpg\" is not a path relative to the workspace directory: it has a \
         '..' component"
    );
}

/// A repeated name is refused at its second appearance, naming both indexes;
/// names that differ only in case or file number padding are different names.
#[test]
fn unique_names_refuse_the_first_repeat_with_both_indexes() {
    assert_eq!(validate_unique_image_names::<&str>(&[]), Ok(()));
    assert_eq!(
        validate_unique_image_names(&["a.jpg", "A.jpg", "f_1.jpg", "f_01.jpg", "d/a.jpg"]),
        Ok(())
    );
    let error =
        validate_unique_image_names(&["a.jpg", "b.jpg", "c.jpg", "b.jpg", "a.jpg"]).unwrap_err();
    assert_eq!(
        error,
        "image name 3 \"b.jpg\" repeats image name 1; an image appears in the list only once"
    );
}

/// The file number rule: the digits at the end of the stem, parenthesized
/// digits first, and no number for every other ending.
#[test]
fn file_number_span_finds_the_digits_that_end_the_stem() {
    for (file_name, digits) in [
        ("file1.jpg", Some("1")),
        ("file123.jpg", Some("123")),
        ("photo_007.png", Some("007")),
        ("image42", Some("42")),
        ("file (1).jpg", Some("1")),
        ("photo (007).png", Some("007")),
        ("image (42)", Some("42")),
        ("file123(456).jpg", Some("456")),
        ("file(1)(2).jpg", Some("2")),
        ("f_1.", Some("1")),
        ("frame_0012.tar.gz", None),
        ("archive.123.tar.gz", None),
        ("file.jpg", None),
        ("file1a.jpg", None),
        ("123file.txt", None),
        ("no_extension", None),
        ("file().jpg", None),
        ("file(abc).jpg", None),
        ("file1).jpg", None),
        (".12", Some("12")),
        ("..12", Some("12")),
        ("x.12", None),
        ("", None),
        ("Straße_ü12.jpg", Some("12")),
    ] {
        let found = file_number_span(file_name).map(|span| &file_name[span]);
        assert_eq!(found, digits, "{file_name:?}");
    }
}

/// A name splits at the number of its file name, the directories in the
/// prefix, and the three parts join to the name again.
#[test]
fn image_name_parts_split_at_the_file_number() {
    for (name, prefix, number, suffix) in [
        ("frame_0012.jpg", "frame_", Some("0012"), ".jpg"),
        ("walk/a1/frame_7.jpg", "walk/a1/frame_", Some("7"), ".jpg"),
        ("Conch (12).jpg", "Conch (", Some("12"), ").jpg"),
        ("file123(456).jpg", "file123(", Some("456"), ").jpg"),
        // A directory's digits are not the file's number.
        ("take2/cover.jpg", "take2/cover.jpg", None, ""),
        ("archive.123.tar.gz", "archive.123.tar.gz", None, ""),
        ("image42", "image", Some("42"), ""),
    ] {
        let parts = image_name_parts(name);
        assert_eq!(
            parts,
            ImageNameParts {
                prefix,
                number,
                suffix
            },
            "{name:?}"
        );
        assert_eq!(
            format!("{prefix}{}{suffix}", number.unwrap_or("")),
            name,
            "{name:?}"
        );
    }
}

/// Numbers compare by value, so frames past the zero padding stay in
/// sequence, and each directory's images stay together.
#[test]
fn image_name_order_compares_file_numbers_by_value() {
    let names = [
        "f_10000.jpg",
        "b/f_1.jpg",
        "f_1018.jpg",
        "f_9999.jpg",
        "a/f_10.jpg",
        "a/f_9.jpg",
        "g_2.jpg",
        "f_10166.jpg",
    ];
    let sorted: Vec<&str> = image_name_order(&names).iter().map(|&i| names[i]).collect();
    assert_eq!(
        sorted,
        [
            "a/f_9.jpg",
            "a/f_10.jpg",
            "b/f_1.jpg",
            "f_1018.jpg",
            "f_9999.jpg",
            "f_10000.jpg",
            "f_10166.jpg",
            "g_2.jpg",
        ]
    );
}

/// Names without a number keep their plain order, a name with no number
/// sorts before the numbered names whose prefix it equals, the suffix orders
/// equal numbers, and the whole name orders two spellings of one number.
#[test]
fn image_name_order_places_unnumbered_names_and_breaks_ties() {
    let names = [
        "f_1.png",
        "f_1.jpg",
        "f_",
        "f_01.jpg",
        "f_b.jpg",
        "f_a.jpg",
        "f_2(3).jpg",
        "f_0.jpg",
        "f_000.jpg",
    ];
    let sorted: Vec<&str> = image_name_order(&names).iter().map(|&i| names[i]).collect();
    assert_eq!(
        sorted,
        [
            "f_",
            "f_0.jpg",
            "f_000.jpg",
            "f_01.jpg",
            "f_1.jpg",
            "f_1.png",
            "f_2(3).jpg",
            "f_a.jpg",
            "f_b.jpg",
        ]
    );
}

/// The order is a total order on every pair of a set that mixes numbered and
/// unnumbered names: antisymmetric, equal only for the same name, and
/// transitive. `f_5x.jpg` sits between `f_10.jpg` and `f_9.jpg` in plain
/// order, which would make a cycle for a comparison that took plain order
/// for a pair with one unnumbered name and number order for the rest.
#[test]
fn image_name_order_is_a_total_order() {
    let names = [
        "f_9.jpg",
        "f_10.jpg",
        "f_5x.jpg",
        "f_",
        "f_01.jpg",
        "f_1.jpg",
        "a/f_2.jpg",
        "a.jpg",
        "a-b.jpg",
        "a/b.jpg",
        "f (2).jpg",
        "f.jpg",
        "f2.jpg",
        "f_9.png",
    ];
    for a in names {
        for b in names {
            let ab = compare_image_names(a, b);
            assert_eq!(ab, compare_image_names(b, a).reverse(), "{a:?} {b:?}");
            assert_eq!(ab == Ordering::Equal, a == b, "{a:?} {b:?}");
            for c in names {
                if ab == Ordering::Less && compare_image_names(b, c) == Ordering::Less {
                    assert_eq!(
                        compare_image_names(a, c),
                        Ordering::Less,
                        "{a:?} {b:?} {c:?}"
                    );
                }
            }
        }
    }
}
