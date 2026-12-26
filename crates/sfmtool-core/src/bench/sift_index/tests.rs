// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which row of an index is which image: over an index written here with one
//! feature in each of the images it names.

use super::*;
use crate::features::kdforest::{
    FeatureOrigin, KdForestParams, KdForestU8, KdfOpenOptions, KdfSiftSources,
    KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions,
};
use crate::progress::Progress;

/// An index whose image table names `names`, or that has no table, with the
/// directory it is in.
fn index_of(names: Option<&[&str]>) -> (tempfile::TempDir, LazyKdForestU8) {
    let count = names.map_or(1, <[&str]>::len);
    let forest = KdForestU8::build(
        &vec![0; count * 128],
        count,
        128,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("one descriptor per image");
    let sources = names.map(|names| KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "/ws".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: names.iter().map(|name| name.to_string()).collect(),
        feature_tool_hashes: vec![[0; 16]; count],
        sift_content_hashes: vec![[0; 16]; count],
        origins: (0..count as u32)
            .map(|image_index| FeatureOrigin {
                image_index,
                image_feature_index: 0,
            })
            .collect(),
        geometry: vec![[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]; count],
    });
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("index.kdf");
    forest
        .write_kdf(
            &path,
            sources.as_ref(),
            &KdfWriteOptions::default(),
            &Progress::none(),
        )
        .expect("the index is written");
    let forest = LazyKdForestU8::open(&path, KdfOpenOptions::default()).expect("it opens");
    (dir, forest)
}

/// The image of each of the first four rows, and the row of each of the first
/// four images.
fn both_ways(rows: &SiftIndexRows) -> ([Option<u32>; 4], [Option<u32>; 4]) {
    let each = [0, 1, 2, 3];
    (each.map(|r| rows.image(r)), each.map(|i| rows.row(i)))
}

#[test]
fn rows_are_matched_to_images_by_name() {
    let (_dir, forest) = index_of(Some(&["a.jpg", "b.jpg", "c.jpg"]));

    // In the index's order, every row is the image of its number, as
    // `in_order` has it.
    let same = SiftIndexRows::new(&forest, &["a.jpg", "b.jpg", "c.jpg"]);
    let each = [Some(0), Some(1), Some(2), None];
    assert_eq!(both_ways(&same), (each, each));
    assert_eq!(same, SiftIndexRows::in_order(&forest));

    // In another order.
    let permuted = SiftIndexRows::new(&forest, &["c.jpg", "a.jpg", "b.jpg"]);
    assert_eq!(
        both_ways(&permuted),
        (
            [Some(1), Some(2), Some(0), None],
            [Some(2), Some(0), Some(1), None]
        )
    );

    // A row of no image of the reconstruction, `b.jpg`, and an image with no
    // row, `d.jpg`.
    let partial = SiftIndexRows::new(&forest, &["c.jpg", "d.jpg", "a.jpg"]);
    assert_eq!(
        both_ways(&partial),
        (
            [Some(2), None, Some(0), None],
            [Some(2), None, Some(0), None]
        )
    );
    assert_eq!(partial.image_count(), 3);
}

#[test]
fn an_index_with_nothing_of_the_reconstruction_is_matched_to_no_image() {
    let (_dir, forest) = index_of(Some(&["a.jpg", "b.jpg"]));
    let foreign = SiftIndexRows::new(&forest, &["x.jpg", "y.jpg"]);
    assert_eq!(both_ways(&foreign), ([None; 4], [None; 4]));
    assert_eq!(foreign.image_count(), 0);

    // An index of descriptors alone names no image.
    let (_dir, forest) = index_of(None);
    let no_table = SiftIndexRows::new(&forest, &["a.jpg", "b.jpg"]);
    assert_eq!(both_ways(&no_table), ([None; 4], [None; 4]));
    assert_eq!(no_table.image_count(), 0);
    assert_eq!(SiftIndexRows::in_order(&forest).image_count(), 0);
}
