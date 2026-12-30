// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Annotations (`annotations/`): here the edge kind under `annotations/edge/`,
//! and the section with both kinds in it; the distance kind is in
//! [`distance`], and the layout that kept distances in a section of their own
//! in [`distance_in_measurements`]. The round trip, the hashes, and what
//! write, read and verify refuse.

pub(super) mod distance;
mod distance_in_measurements;

use ndarray::{Array1, Array2};

use super::{
    archive_names, decompressed_entries, make_embedded_test_data, make_test_data,
    read_json_entry_of, relabel_version, write_restamped,
};
use crate::*;

/// The JSON of the `content_hash.json` that `entries` (decompressed) give.
fn hashes_of(entries: &[(String, Vec<u8>)]) -> serde_json::Value {
    let hashes = super::restamped_content_hash(entries);
    serde_json::from_slice(&super::content_hash_json(&hashes)).unwrap()
}

/// One vertex in `image` at `xy`, its tangent along `+x` and a surface on its
/// left only.
fn vertex(image: u32, xy: [f32; 2]) -> EdgeVertex {
    EdgeVertex {
        image,
        xy,
        tangent_xy: [1.0, 0.0],
        surface_left: true,
        surface_right: false,
    }
}

/// Two valid edges for `make_test_data`'s three `1920x1080` images: one of
/// three vertices across all three images, whose tangents and side flags
/// differ from vertex to vertex, and one of two vertices in one image.
pub(super) fn sample_edges() -> EdgeAnnotationsData {
    EdgeAnnotationsData::from_rows(&[
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, [100.5, 200.25]),
                EdgeVertex {
                    image: 1,
                    xy: [640.0, 360.5],
                    tangent_xy: [0.6, -0.8],
                    surface_left: false,
                    surface_right: true,
                },
                EdgeVertex {
                    image: 2,
                    xy: [1919.5, 1079.5],
                    tangent_xy: [0.0, 1.0],
                    surface_left: true,
                    surface_right: true,
                },
            ],
            label: "roof ridge".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![vertex(2, [0.0, 0.0]), vertex(2, [30.0, 40.0])],
            label: "Türrahmen".into(),
        },
    ])
}

/// [`sample_edges`] with one more vertex on the second edge: two edges of
/// six vertices together.
pub(super) fn sample_edges_of_six_vertices() -> EdgeAnnotationsData {
    let mut rows = sample_edges().rows();
    rows[1].vertices.push(vertex(0, [7.0, 9.0]));
    EdgeAnnotationsData::from_rows(&rows)
}

fn data_with_edges() -> SfmrData {
    let mut data = make_test_data();
    data.annotations.edge = Some(sample_edges());
    data
}

#[test]
fn edges_round_trip_in_both_feature_sources() {
    let tmp = tempfile::tempdir().unwrap();
    for (name, mut data) in [
        ("sift", make_test_data()),
        ("embedded", make_embedded_test_data()),
    ] {
        let path = tmp.path().join(format!("{name}.sfmr"));
        data.annotations.edge = Some(sample_edges());
        write_sfmr(&path, &mut data).unwrap();
        assert_eq!(data.metadata.annotation_edge_count, Some(2), "{name}");

        let loaded = read_sfmr(&path).unwrap();
        assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);
        assert_eq!(loaded.metadata.annotation_edge_count, Some(2));
        assert_eq!(loaded.annotations.edge, Some(sample_edges()), "{name}");
        assert_eq!(loaded.annotations.annotation_edge_count(), 2);
        assert_eq!(loaded.annotations.edge_vertex_count(), 5);
        assert_eq!(
            loaded.annotations.edge.as_ref().unwrap().rows()[1].label,
            "Türrahmen"
        );
        assert_eq!(
            read_sfmr_metadata(&path).unwrap().annotation_edge_count,
            Some(2)
        );
        assert_eq!(
            read_sfmr_content_hash(&path).unwrap().annotations_xxh128,
            loaded.content_hash.annotations_xxh128
        );
        assert_eq!(
            loaded
                .content_hash
                .annotations_xxh128
                .as_ref()
                .unwrap()
                .len(),
            32
        );
        assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]), "{name}");

        let mut under: Vec<String> = archive_names(&path)
            .into_iter()
            .filter(|n| n.starts_with("annotations/"))
            .collect();
        under.sort();
        assert_eq!(
            under,
            [
                "annotations/edge/image_indexes.5.uint32.zst",
                "annotations/edge/labels.json.zst",
                "annotations/edge/metadata.json.zst",
                "annotations/edge/vertex_counts.2.uint32.zst",
                "annotations/edge/vertex_sides_left_right.5.2.uint8.zst",
                "annotations/edge/vertex_tangents_xy.5.2.float32.zst",
                "annotations/edge/vertices_xy.5.2.float32.zst",
            ]
        );
        assert_eq!(
            read_json_entry_of(&path, "annotations/edge/metadata.json.zst"),
            serde_json::json!({"annotation_edge_count": 2, "edge_vertex_count": 5})
        );

        // What was read writes the same content again.
        let again = tmp.path().join(format!("{name}_again.sfmr"));
        let mut reread = loaded;
        write_sfmr(&again, &mut reread).unwrap();
        assert_eq!(
            read_sfmr_content_hash(&again).unwrap().annotations_xxh128,
            read_sfmr_content_hash(&path).unwrap().annotations_xxh128
        );
    }
}

#[test]
fn a_file_without_edges_has_no_section_and_no_keys() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("plain.sfmr");
    let mut data = make_test_data();
    write_sfmr(&path, &mut data).unwrap();

    assert!(archive_names(&path)
        .iter()
        .all(|n| !n.starts_with("annotations/")));
    let metadata = read_json_entry_of(&path, "metadata.json.zst");
    assert!(metadata.get("annotation_edge_count").is_none());
    let hashes = read_json_entry_of(&path, "content_hash.json.zst");
    assert!(hashes.get("annotations_xxh128").is_none());
    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.annotations.is_empty());
    assert_eq!(loaded.annotations.annotation_edge_count(), 0);
    assert_eq!(loaded.annotations.edge_vertex_count(), 0);

    // The section changes the content hash and nothing else that is hashed
    // but the metadata, which states the count.
    let with = tmp.path().join("with.sfmr");
    write_sfmr(&with, &mut data_with_edges()).unwrap();
    let (a, b) = (
        read_sfmr_content_hash(&path).unwrap(),
        read_sfmr_content_hash(&with).unwrap(),
    );
    assert_ne!(a.content_xxh128, b.content_xxh128);
    assert_ne!(a.metadata_xxh128, b.metadata_xxh128);
    assert_eq!(a.images_xxh128, b.images_xxh128);
    assert_eq!(a.tracks_xxh128, b.tracks_xxh128);
}

#[test]
fn every_edge_field_reaches_the_section_and_content_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let hashes_of = |name: &str, edges: EdgeAnnotationsData| {
        let path = tmp.path().join(format!("{name}.sfmr"));
        let mut data = make_test_data();
        data.annotations.edge = Some(edges);
        write_sfmr(&path, &mut data).unwrap();
        let h = read_sfmr_content_hash(&path).unwrap();
        (h.annotations_xxh128.unwrap(), h.content_xxh128)
    };
    let base = hashes_of("base", sample_edges());
    assert_eq!(base, hashes_of("same", sample_edges()));

    type Change = fn(&mut EdgeAnnotationsData);
    let changes: [(&str, Change); 6] = [
        ("vertex_counts", |e| {
            // The same five vertices, split three and two the other way.
            e.vertex_counts = Array1::from_vec(vec![2, 3]);
        }),
        ("image_indexes", |e| e.image_indexes[0] = 1),
        ("vertices_xy", |e| e.vertices_xy[[4, 1]] = 41.0),
        ("vertex_tangents_xy", |e| {
            e.vertex_tangents_xy
                .row_mut(3)
                .assign(&ndarray::arr1(&[0.0, -1.0]));
        }),
        ("vertex_sides_left_right", |e| {
            e.vertex_sides_left_right[[0, 1]] = 1;
        }),
        ("labels", |e| e.labels[0] = "eave".into()),
    ];
    for (name, change) in changes {
        let mut edges = sample_edges();
        change(&mut edges);
        let changed = hashes_of(name, edges);
        assert_ne!(changed.0, base.0, "{name}: annotations_xxh128");
        assert_ne!(changed.1, base.1, "{name}: content_xxh128");
    }
}

#[test]
fn a_tangent_is_accepted_within_the_length_tolerance_and_refused_beyond_it() {
    let cameras = make_test_data().cameras;
    let with_tangent = |tangent: [f32; 2]| {
        let mut edges = sample_edges();
        edges
            .vertex_tangents_xy
            .row_mut(0)
            .assign(&ndarray::arr1(&tangent));
        validate_edge_annotations(&edges, &[0, 0, 0], &cameras)
    };
    // 5e-6 from unit length passes and 2e-5 does not, on either side of 1.
    assert_eq!(with_tangent([1.000_005, 0.0]), Ok(()));
    assert_eq!(with_tangent([0.999_995, 0.0]), Ok(()));
    assert_eq!(with_tangent([-0.6, 0.8]), Ok(()));
    for tangent in [[1.000_02, 0.0], [0.999_98, 0.0], [0.0, 0.0], [1.0, 1.0]] {
        let error = with_tangent(tangent).unwrap_err();
        assert!(
            error.contains("vertex_tangents_xy: vertex 0 of edge 0 (row 0)")
                && error.contains("a tangent is a unit vector"),
            "{tangent:?}: {error}"
        );
    }
}

/// Every edit that makes [`sample_edges`] invalid, with what the refusal
/// says. Write, read and verify all refuse each one.
fn invalid_edges() -> Vec<(&'static str, EdgeAnnotationsData, &'static str)> {
    type Change = fn(&mut EdgeAnnotationsData);
    let cases: Vec<(&'static str, Change, &'static str)> = vec![
        (
            "an edge of one vertex",
            |e| e.vertex_counts = Array1::from_vec(vec![4, 1]),
            "vertex_counts row 1 is 1, and an edge has at least 2 vertices",
        ),
        (
            "an empty label",
            |e| e.labels[1] = " ".into(),
            "labels row 1 is \" \", and a label must not be empty",
        ),
        (
            "an image index out of range",
            |e| e.image_indexes[3] = 3,
            "vertex 0 of edge 1 (row 3) is in image 3, which is out of range for 3 images",
        ),
        (
            "a pixel that is not finite",
            |e| e.vertices_xy[[1, 0]] = f32::NAN,
            "vertices_xy: vertex 1 of edge 0 (row 1) is not finite",
        ),
        (
            "a pixel at the image width",
            |e| e.vertices_xy[[2, 0]] = 1920.0,
            "vertices_xy: vertex 2 of edge 0 (row 2) = (1920, 1079.5) is outside image bounds",
        ),
        (
            "a negative pixel",
            |e| e.vertices_xy[[4, 1]] = -0.5,
            "vertices_xy: vertex 1 of edge 1 (row 4) = (30, -0.5) is outside image bounds",
        ),
        (
            "a tangent that is not finite",
            |e| e.vertex_tangents_xy[[1, 1]] = f32::INFINITY,
            "vertex_tangents_xy: vertex 1 of edge 0 (row 1) is not finite",
        ),
        (
            "a tangent that is not a unit vector",
            |e| e.vertex_tangents_xy[[4, 0]] = 0.5,
            "vertex_tangents_xy: vertex 1 of edge 1 (row 4) = (0.5, 0) has length 0.5",
        ),
        (
            "a side flag that is neither 0 nor 1",
            |e| e.vertex_sides_left_right[[2, 0]] = 2,
            "vertex_sides_left_right: vertex 2 of edge 0 (row 2) is (2, 1), and each side flag \
             is 0 or 1",
        ),
        (
            "both side flags clear",
            |e| e.vertex_sides_left_right[[3, 0]] = 0,
            "vertex_sides_left_right: vertex 0 of edge 1 (row 3) has neither side flag set",
        ),
    ];
    cases
        .into_iter()
        .map(|(name, change, message)| {
            let mut edges = sample_edges();
            change(&mut edges);
            (name, edges, message)
        })
        .collect()
}

#[test]
fn invalid_edges_are_refused_on_write() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("refused.sfmr");
    let refusal = |edges: EdgeAnnotationsData| {
        let mut data = make_test_data();
        data.annotations.edge = Some(edges);
        let error = write_sfmr(&path, &mut data).unwrap_err().to_string();
        assert!(!path.exists(), "a refused write leaves no file: {error}");
        error
    };
    for (name, edges, message) in invalid_edges() {
        let error = refusal(edges);
        assert!(error.contains(message), "{name}: {error}");
    }

    // Columns that disagree in length, which only a value built by hand has.
    let mut no_edges = sample_edges();
    no_edges.vertex_counts = Array1::from_vec(vec![]);
    no_edges.labels.clear();
    assert!(refusal(no_edges).contains("must have at least one edge"));
    let mut short = sample_edges();
    short.image_indexes = Array1::from_vec(vec![0, 1, 2, 2]);
    assert!(refusal(short).contains("image_indexes len 4 != edge_vertex_count 5"));
    for column in 0..3 {
        let mut wide = sample_edges();
        let name = match column {
            0 => {
                wide.vertices_xy = Array2::zeros((4, 2));
                "vertices_xy"
            }
            1 => {
                wide.vertex_tangents_xy = Array2::zeros((5, 3));
                "vertex_tangents_xy"
            }
            _ => {
                wide.vertex_sides_left_right = Array2::ones((6, 2));
                "vertex_sides_left_right"
            }
        };
        let error = refusal(wide);
        assert!(
            error.contains(&format!("annotations/edge/{name} shape")),
            "{error}"
        );
    }
    let mut labels = sample_edges();
    labels.labels.push("one too many".into());
    assert!(refusal(labels).contains("labels len 3 != annotation_edge_count 2"));
    let mut overflow = sample_edges();
    overflow.vertex_counts = Array1::from_vec(vec![u32::MAX, 2]);
    assert!(refusal(overflow).contains("vertex_counts exceeds u32::MAX"));

    // A top-level count that disagrees with the edges, and one with no edges.
    let mut data = data_with_edges();
    data.metadata.annotation_edge_count = Some(3);
    let error = write_sfmr(&path, &mut data).unwrap_err().to_string();
    assert!(
        error.contains("metadata.annotation_edge_count (3) != edges len (2)"),
        "{error}"
    );
    let mut data = make_test_data();
    data.metadata.annotation_edge_count = Some(1);
    let error = write_sfmr(&path, &mut data).unwrap_err().to_string();
    assert!(
        error.contains("annotation_edge_count is set, but annotations.edge is None"),
        "{error}"
    );
    assert!(!path.exists());
}

/// The little-endian bytes of a column, as its archive entry holds them.
fn le_bytes<T: Copy, const N: usize>(
    values: impl IntoIterator<Item = T>,
    bytes: fn(T) -> [u8; N],
) -> Vec<u8> {
    values.into_iter().flat_map(bytes).collect()
}

/// The entries of a file holding [`sample_edges`], with the edge columns
/// replaced by those of `edges` under the names the sample's counts give, so
/// the archive is well formed and only the values are wrong.
fn entries_with_edge_columns(
    good: &std::path::Path,
    edges: &EdgeAnnotationsData,
) -> Vec<(String, Vec<u8>)> {
    decompressed_entries(good)
        .into_iter()
        .map(|(name, raw)| {
            let raw = match name.as_str() {
                "annotations/edge/vertex_counts.2.uint32.zst" => {
                    le_bytes(edges.vertex_counts.iter().copied(), u32::to_le_bytes)
                }
                "annotations/edge/image_indexes.5.uint32.zst" => {
                    le_bytes(edges.image_indexes.iter().copied(), u32::to_le_bytes)
                }
                "annotations/edge/vertices_xy.5.2.float32.zst" => {
                    le_bytes(edges.vertices_xy.iter().copied(), f32::to_le_bytes)
                }
                "annotations/edge/vertex_tangents_xy.5.2.float32.zst" => {
                    le_bytes(edges.vertex_tangents_xy.iter().copied(), f32::to_le_bytes)
                }
                "annotations/edge/vertex_sides_left_right.5.2.uint8.zst" => {
                    edges.vertex_sides_left_right.iter().copied().collect()
                }
                "annotations/edge/labels.json.zst" => serde_json::to_vec(&edges.labels).unwrap(),
                _ => raw,
            };
            (name, raw)
        })
        .collect()
}

/// What `verify_sfmr` reports of `path`, joined; `None` for a valid file.
fn verify_errors(path: &std::path::Path) -> Option<String> {
    let (valid, errors) = verify_sfmr(path).unwrap();
    (!valid).then(|| errors.join("\n"))
}

/// Assert that `read_sfmr` refuses `path` with `message` and that
/// `verify_sfmr` reports it.
fn assert_read_and_verify_refuse(path: &std::path::Path, what: &str, message: &str) {
    let error = read_sfmr(path).err().map(|e| e.to_string());
    assert!(
        error.as_deref().is_some_and(|e| e.contains(message)),
        "{what}: read gave {error:?}"
    );
    let (valid, errors) = verify_sfmr(path).unwrap();
    assert!(
        !valid && errors.iter().any(|e| e.contains(message)),
        "{what}: verify gave {errors:?}"
    );
}

#[test]
fn invalid_edges_in_an_archive_are_refused_on_read_and_verify() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr(&good, &mut data_with_edges()).unwrap();
    let bad = tmp.path().join("bad.sfmr");

    // The restamped copy of the good file reads, so each refusal below is of
    // the values and not of the copy.
    write_restamped(&decompressed_entries(&good), &bad);
    assert_eq!(
        read_sfmr(&bad).unwrap().annotations.edge,
        Some(sample_edges())
    );
    assert_eq!(verify_sfmr(&bad).unwrap(), (true, vec![]));

    for (name, edges, message) in invalid_edges() {
        write_restamped(&entries_with_edge_columns(&good, &edges), &bad);
        assert_read_and_verify_refuse(&bad, name, message);
    }

    // Vertex counts that do not sum to the stated number of vertices.
    let mut edges = sample_edges();
    edges.vertex_counts = Array1::from_vec(vec![3, 3]);
    write_restamped(&entries_with_edge_columns(&good, &edges), &bad);
    assert_read_and_verify_refuse(
        &bad,
        "a sum of vertex counts other than edge_vertex_count",
        "vertex_counts sums to 6, and annotations/edge/metadata.json.zst gives \
         edge_vertex_count as 5",
    );

    // Edits of the JSON entries, the hashes recomputed.
    type Edit = fn(&str, serde_json::Value) -> Option<serde_json::Value>;
    let json_cases: [(&str, Edit, &str); 6] = [
        (
            "a section count that disagrees with the top-level count",
            |name, mut json| {
                (name == "metadata.json.zst").then(|| {
                    json["annotation_edge_count"] = 3.into();
                    json
                })
            },
            "annotation_edge_count (2) doesn't match top-level metadata annotation_edge_count \
             (3)",
        ),
        (
            "no top-level count",
            |name, mut json| {
                (name == "metadata.json.zst").then(|| {
                    json.as_object_mut()
                        .unwrap()
                        .remove("annotation_edge_count");
                    json
                })
            },
            "annotations/edge/ is present, but metadata.json.zst has no annotation_edge_count",
        ),
        (
            "no edge_vertex_count",
            |name, mut json| {
                (name == "annotations/edge/metadata.json.zst").then(|| {
                    json.as_object_mut().unwrap().remove("edge_vertex_count");
                    json
                })
            },
            "annotations/edge/metadata.json.zst has no u32 edge_vertex_count",
        ),
        (
            "a section count that is not a u32",
            |name, mut json| {
                (name == "annotations/edge/metadata.json.zst").then(|| {
                    json["annotation_edge_count"] = "2".into();
                    json
                })
            },
            "annotations/edge/metadata.json.zst has no u32 annotation_edge_count",
        ),
        (
            "a section count of zero",
            |name, mut json| {
                (name == "annotations/edge/metadata.json.zst").then(|| {
                    json["annotation_edge_count"] = 0.into();
                    json
                })
            },
            "the metadata gives annotations/edge/vertex_counts.0.uint32.zst as the one entry of \
             its stem",
        ),
        (
            "one label too few",
            |name, json| {
                (name == "annotations/edge/labels.json.zst")
                    .then(|| json.as_array().unwrap()[..1].to_vec().into())
            },
            "labels len 1 != annotation_edge_count 2",
        ),
    ];
    for (what, edit, message) in json_cases {
        let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
            .into_iter()
            .map(|(name, raw)| {
                let edited = name
                    .ends_with(".json.zst")
                    .then(|| edit(&name, serde_json::from_slice(&raw).unwrap()))
                    .flatten()
                    .map(|json| serde_json::to_vec(&json).unwrap());
                (name, edited.unwrap_or(raw))
            })
            .collect();
        write_restamped(&entries, &bad);
        assert_read_and_verify_refuse(&bad, what, message);
    }

    // A section count of zero with the entry its name then has: no edges.
    let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
        .into_iter()
        .map(|(name, raw)| match name.as_str() {
            "annotations/edge/metadata.json.zst" => (
                name,
                br#"{"annotation_edge_count":0,"edge_vertex_count":5}"#.to_vec(),
            ),
            "annotations/edge/vertex_counts.2.uint32.zst" => (
                "annotations/edge/vertex_counts.0.uint32.zst".to_string(),
                Vec::new(),
            ),
            _ => (name, raw),
        })
        .collect();
    write_restamped(&entries, &bad);
    assert_read_and_verify_refuse(
        &bad,
        "a section count of zero",
        "annotations/edge/metadata.json.zst annotation_edge_count must be >= 1",
    );
}

#[test]
fn a_top_level_edge_count_of_zero_is_refused_by_every_reader() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr(&good, &mut make_test_data()).unwrap();
    let bad = tmp.path().join("bad.sfmr");
    let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
        .into_iter()
        .map(|(name, raw)| {
            if name != "metadata.json.zst" {
                return (name, raw);
            }
            let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            json["annotation_edge_count"] = 0.into();
            (name, serde_json::to_vec(&json).unwrap())
        })
        .collect();
    write_restamped(&entries, &bad);
    let message = "annotation_edge_count must be >= 1 when present";
    for error in [
        read_sfmr(&bad).err().map(|e| e.to_string()),
        read_sfmr_metadata(&bad).err().map(|e| e.to_string()),
        read_sfmr_content_hash(&bad).err().map(|e| e.to_string()),
        verify_errors(&bad),
    ] {
        assert!(
            error.as_deref().is_some_and(|e| e.contains(message)),
            "{error:?}"
        );
    }
}

#[test]
fn the_section_and_its_keys_are_present_together_or_not_at_all() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr(&good, &mut data_with_edges()).unwrap();
    let plain = tmp.path().join("plain.sfmr");
    write_sfmr(&plain, &mut make_test_data()).unwrap();
    let bad = tmp.path().join("bad.sfmr");

    // Write `entries` with `content_hash.json` edited after the restamp.
    let write_with_hash_edit = |entries: &[(String, Vec<u8>)], edit: fn(&mut serde_json::Value)| {
        let mut hashes = hashes_of(entries);
        edit(&mut hashes);
        use std::io::Write;
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&bad).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, raw) in entries {
            let raw = if name == "content_hash.json.zst" {
                serde_json::to_vec(&hashes).unwrap()
            } else {
                raw.clone()
            };
            zip.start_file(name.as_str(), stored).unwrap();
            zip.write_all(&zstd::bulk::compress(&raw, 3).unwrap())
                .unwrap();
        }
        zip.finish().unwrap();
    };

    // The section without its hash key: refused by the key's own reader too.
    write_with_hash_edit(&decompressed_entries(&good), |hashes| {
        hashes.as_object_mut().unwrap().remove("annotations_xxh128");
    });
    let presence = "carries annotations_xxh128 exactly when metadata.json.zst carries an \
                    annotation count";
    let error = read_sfmr_content_hash(&bad).unwrap_err().to_string();
    assert!(error.contains(presence), "{error}");
    let error = read_sfmr(&bad).err().unwrap().to_string();
    assert!(
        error.contains("section is present, but content_hash.json.zst has no annotations_xxh128"),
        "{error}"
    );
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e
                    .contains("annotations/ section is present, but content_hash.json.zst has no")),
        "{errors:?}"
    );

    // The hash key without the section.
    write_with_hash_edit(&decompressed_entries(&plain), |hashes| {
        hashes["annotations_xxh128"] = "0".repeat(32).into();
    });
    let error = read_sfmr_content_hash(&bad).unwrap_err().to_string();
    assert!(error.contains(presence), "{error}");
    let error = read_sfmr(&bad).err().unwrap().to_string();
    assert!(
        error.contains("sets annotations_xxh128, but the file has no annotations/ section"),
        "{error}"
    );
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("sets annotations_xxh128, but the file has no annotations/")),
        "{errors:?}"
    );

    // A wrong hash of the section.
    write_with_hash_edit(&decompressed_entries(&good), |hashes| {
        hashes["annotations_xxh128"] = "0".repeat(32).into();
    });
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("Annotations hash mismatch")),
        "{errors:?}"
    );

    // The top-level count with no section.
    let without_section: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
        .into_iter()
        .filter(|(name, _)| !name.starts_with("annotations/"))
        .collect();
    write_with_hash_edit(&without_section, |hashes| {
        hashes["annotations_xxh128"] = "0".repeat(32).into();
    });
    assert_read_and_verify_refuse(
        &bad,
        "a count with no section",
        "sets annotation_edge_count, but the file has no annotations/edge/ entries",
    );

    // The edge kind's columns without its metadata.
    let without_metadata: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
        .into_iter()
        .filter(|(name, _)| name != "annotations/edge/metadata.json.zst")
        .collect();
    write_restamped(&without_metadata, &bad);
    assert_read_and_verify_refuse(
        &bad,
        "columns without metadata",
        "annotations/edge/ entries are present without annotations/edge/metadata.json.zst",
    );
}

#[test]
fn a_file_of_an_earlier_version_is_refused_with_any_part_of_the_section() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr(&good, &mut data_with_edges()).unwrap();
    let earlier = u64::from(ANNOTATIONS_FORMAT_VERSION - 1);
    let bad = tmp.path().join("bad.sfmr");

    // The whole section, relabelled: the top-level count is refused first.
    relabel_version(&good, &bad, earlier);
    let message = "must not carry annotation_edge_count (introduced in version 21)";
    for error in [
        read_sfmr(&bad).err().map(|e| e.to_string()),
        read_sfmr_metadata(&bad).err().map(|e| e.to_string()),
        read_sfmr_image_names(&bad).err().map(|e| e.to_string()),
        read_sfmr_content_hash(&bad).err().map(|e| e.to_string()),
        verify_errors(&bad),
    ] {
        assert!(
            error.as_deref().is_some_and(|e| e.contains(message)),
            "{error:?}"
        );
    }

    // Without the count, the entries are refused; without those, the key.
    let relabelled = |keep_entries: bool, keep_key: bool| {
        let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
            .into_iter()
            .filter(|(name, _)| keep_entries || !name.starts_with("annotations/"))
            // The view-direction term entries are of the later version too.
            .filter(|(name, _)| !name.starts_with("colour_model/point_view_direction_"))
            .map(|(name, raw)| {
                let edited = match name.as_str() {
                    "metadata.json.zst" => {
                        let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                        json["version"] = earlier.into();
                        json.as_object_mut()
                            .unwrap()
                            .remove("annotation_edge_count");
                        serde_json::to_vec(&json).unwrap()
                    }
                    _ => raw,
                };
                (name, edited)
            })
            .collect();
        let mut hashes = hashes_of(&entries);
        if keep_key {
            hashes["annotations_xxh128"] = "0".repeat(32).into();
        }
        let entries: Vec<(String, Vec<u8>)> = entries
            .into_iter()
            .map(|(name, raw)| {
                if name == "content_hash.json.zst" {
                    (name, serde_json::to_vec(&hashes).unwrap())
                } else {
                    (name, raw)
                }
            })
            .collect();
        // `write_restamped` would recompute the key away, so the entries are
        // written as they are.
        use std::io::Write;
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&bad).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, raw) in &entries {
            zip.start_file(name.as_str(), stored).unwrap();
            zip.write_all(&zstd::bulk::compress(raw, 3).unwrap())
                .unwrap();
        }
        zip.finish().unwrap();
    };

    relabelled(true, false);
    assert_read_and_verify_refuse(
        &bad,
        "entries in an earlier version",
        "must not carry annotations/ entries (introduced in version 21)",
    );
    relabelled(false, true);
    assert_read_and_verify_refuse(
        &bad,
        "the hash key in an earlier version",
        "must not carry annotations_xxh128 (introduced in version 21)",
    );
    let error = read_sfmr_content_hash(&bad).unwrap_err().to_string();
    assert!(
        error.contains("must not carry annotations_xxh128"),
        "{error}"
    );
}

#[test]
fn rows_and_from_rows_are_inverse_and_rows_reads_short_columns_without_panicking() {
    let edges = sample_edges();
    let rows = edges.rows();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].vertices.len(), 3);
    assert_eq!(rows[0].vertices[1].tangent_xy, [0.6, -0.8]);
    assert!(!rows[0].vertices[1].surface_left && rows[0].vertices[1].surface_right);
    assert_eq!(rows[1].vertices[1].xy, [30.0, 40.0]);
    assert_eq!(EdgeAnnotationsData::from_rows(&rows), edges);
    assert_eq!((edges.len(), edges.vertex_count()), (2, 5));
    assert!(!edges.is_empty());

    // Columns shorter than the counts name: the vertices that are there.
    let mut short = edges.clone();
    short.image_indexes = Array1::from_vec(vec![0, 1, 2, 2]);
    short.labels.truncate(1);
    let rows = short.rows();
    assert_eq!(rows[0].vertices.len(), 3);
    assert_eq!(rows[1].vertices.len(), 1);
    assert_eq!(rows[1].label, "");
}
