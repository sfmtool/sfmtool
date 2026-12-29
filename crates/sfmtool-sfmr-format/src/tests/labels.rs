// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule for a label as a file meets it: the labels of each kind of
//! measurement and annotation round-trip as given, and write, read and verify
//! refuse the same ones, naming the entry and the row. What the rule itself
//! accepts is tested in `label/tests.rs`.

use super::annotations::sample_edges;
use super::measurements::sample_measurements;
use super::{decompressed_entries, make_test_data, write_restamped};
use crate::*;

/// The labels entries of a file, each by its path without `.json.zst`.
const LABEL_ENTRIES: [&str; 2] = ["measurements/distance/labels", "annotations/edge/labels"];

/// Two distance measurements and two edges.
fn labelled() -> SfmrData {
    let mut data = make_test_data();
    data.measurements.distance = Some(sample_measurements(2));
    data.annotations.edge = Some(sample_edges());
    data
}

/// The labels of `entry` in `data`.
fn labels_of<'a>(data: &'a mut SfmrData, entry: &str) -> &'a mut Vec<String> {
    if entry == LABEL_ENTRIES[0] {
        &mut data.measurements.distance.as_mut().unwrap().labels
    } else {
        &mut data.annotations.edge.as_mut().unwrap().labels
    }
}

#[test]
fn labels_in_any_script_round_trip_as_given() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("labels.sfmr");
    // The third holds an accent as a combining character, which a
    // normalisation would change, and the last a joined emoji.
    let longest = "🏠".repeat(STORED_LABEL_MAX_CHARACTERS);
    for pair in [
        ["façade, côté nord", "正面の縁"],
        ["fac\u{327}ade", " spaces at the ends "],
        [&longest, "👩\u{200d}🔬 \"quoted\" \\ back"],
    ] {
        let labels = pair.map(str::to_string).to_vec();
        let mut data = labelled();
        for entry in LABEL_ENTRIES {
            *labels_of(&mut data, entry) = labels.clone();
        }
        write_sfmr(&path, &mut data).unwrap();
        let mut read = read_sfmr(&path).unwrap();
        for entry in LABEL_ENTRIES {
            assert_eq!(labels_of(&mut read, entry), &labels, "{entry}");
        }
        assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    }
}

#[test]
fn a_label_that_breaks_the_rule_is_refused_on_write_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    let bad = tmp.path().join("bad.sfmr");
    write_sfmr(&good, &mut labelled()).unwrap();
    let entries = decompressed_entries(&good);

    let cases = [
        ("  ".to_string(), "must not be empty or only white space"),
        (
            "é".repeat(513),
            "at most 512 characters, and this one has 513",
        ),
        ("é\0a".into(), "this one holds U+0000 at index 1"),
        ("é\na".into(), "this one holds U+000A at index 1"),
        ("é\ta".into(), "this one holds U+0009 at index 1"),
        ("é\u{85}a".into(), "this one holds U+0085 at index 1"),
        ("é\u{2028}a".into(), "the line break U+2028 at index 1"),
    ];
    for entry in LABEL_ENTRIES {
        for (label, why) in &cases {
            let mut data = labelled();
            labels_of(&mut data, entry)[1] = label.clone();
            let labels = serde_json::to_vec(labels_of(&mut data, entry)).unwrap();
            let written = write_sfmr(&bad, &mut data).unwrap_err().to_string();

            let edited: Vec<(String, Vec<u8>)> = entries
                .iter()
                .map(|(name, raw)| {
                    let edited = *name == format!("{entry}.json.zst");
                    (name.clone(), if edited { &labels } else { raw }.clone())
                })
                .collect();
            write_restamped(&edited, &bad);
            let read = read_sfmr(&bad).err().expect("the reader took it");
            let (valid, errors) = verify_sfmr(&bad).unwrap();
            assert!(!valid, "{entry} {label:?}: the verifier took it");
            for error in [written, read.to_string(), errors.join("\n")] {
                assert!(
                    error.contains(&format!("{entry} row 1 is \"")) && error.contains(why),
                    "{entry} {label:?}: {error}"
                );
            }
            std::fs::remove_file(&bad).unwrap();
        }
    }
}

/// A JSON string can spell a surrogate with no partner, which is not Unicode
/// text, so the entry does not parse.
#[test]
fn a_label_that_is_not_unicode_text_is_refused_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    let bad = tmp.path().join("bad.sfmr");
    write_sfmr(&good, &mut labelled()).unwrap();
    for entry in LABEL_ENTRIES {
        let mut entries = decompressed_entries(&good);
        let name = format!("{entry}.json.zst");
        let found = entries.iter_mut().find(|(n, _)| *n == name).unwrap();
        found.1 = br#"["ruler", "\ud800"]"#.to_vec();
        write_restamped(&entries, &bad);
        let read = read_sfmr(&bad).err().expect("the reader took it");
        assert!(read.to_string().contains("JSON error"), "{entry}: {read}");
        let (valid, errors) = verify_sfmr(&bad).unwrap();
        assert!(!valid, "{entry}: the verifier took it");
        assert!(
            errors
                .iter()
                .any(|e| e.contains(&format!("{name} does not parse"))),
            "{entry}: {errors:?}"
        );
    }
}
