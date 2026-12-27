// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which row of an index is which image: over an index written here with one
//! feature in each of the images it names. And how the index of a workspace is
//! named, built and found: over a workspace of small `.sift` files.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use ndarray::{Array2, Array3};
use sfmtool_sift_format::{
    FeatureToolMetadata, SiftContentHash, SiftData, SiftMetadata, SIFT_FORMAT_VERSION,
};
use xxhash_rust::xxh3::xxh3_128;

use super::*;
use crate::features::kdforest::{
    FeatureOrigin, KdForestParams, KdForestU8, KdfOpenOptions, KdfSiftSources,
    KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions,
};
use crate::progress::{Event, Level, Progress};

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

/// The images of [`workspace`], in the reconstruction's order, which is not the
/// image name order: by name, `frame_9` is before `frame_10`.
const NAMES: [&str; 4] = [
    "walk/frame_10.jpg",
    "walk/frame_9.jpg",
    "cover.jpg",
    "walk/no_sift.jpg",
];

/// Write the `.sift` file of `recon`'s image `index`: `features` features whose
/// descriptors are all `value`.
fn write_sift(recon: &SfmrReconstruction, index: usize, features: usize, value: u8) {
    let path = recon.sift_path_for_image(index);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let data = SiftData {
        feature_tool_metadata: FeatureToolMetadata {
            feature_tool: "test".into(),
            feature_type: "sift".into(),
            feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
        },
        metadata: SiftMetadata {
            version: SIFT_FORMAT_VERSION,
            image_name: recon.image_set.images[index].name.clone(),
            image_file_xxh128: "0".repeat(32),
            image_file_size: 1,
            image_width: 640,
            image_height: 480,
            feature_count: features as u32,
            sharpness: 0.0,
            gradient_structure_tensor_xx_yy_xy: [0.0; 3],
        },
        content_hash: SiftContentHash::default(),
        positions_xy: Array2::from_elem((features, 2), index as f32),
        affine_shapes: Array3::zeros((features, 2, 2)),
        // A row of its own for each feature, so that one out of its place shows.
        descriptors: Array2::from_shape_fn((features, 128), |(row, column)| {
            value.wrapping_add((row * 128 + column) as u8)
        }),
        thumbnail_y_x_rgb: Array3::zeros((128, 128, 3)),
    };
    sfmtool_sift_format::write_sift(&path, &data, 3, &Progress::none()).unwrap();
}

/// A reconstruction of the images [`NAMES`] in a workspace at `dir`, each but
/// `no_sift.jpg` with a `.sift` file of as many features as its index plus one.
fn workspace(dir: &Path) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(4);
    recon.workspace_dir = dir.to_path_buf();
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_prefix_dir = "features/sift-test".into();
    recon.image_set.images.truncate(NAMES.len());
    for (image, name) in recon.image_set.images.iter_mut().zip(NAMES) {
        image.name = name.into();
    }
    for index in 0..NAMES.len() - 1 {
        write_sift(&recon, index, index + 1, 10 + index as u8);
    }
    recon
}

fn key(recon: &SfmrReconstruction) -> SiftIndexKey {
    SiftIndexKey::of(recon, &Progress::none())
        .expect("every .sift file reads")
        .expect("some image has one")
}

fn found(recon: &SfmrReconstruction) -> Result<FoundSiftIndex, SiftIndexAbsent> {
    find_sift_index(recon, &Progress::none()).expect("every file reads")
}

/// The names of the files in the index directory of the workspace at `dir`.
fn index_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir.join(SIFT_INDEX_DIR_NAME))
        .map(|entries| {
            entries
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// The key is the hash of the record its documentation gives, and names the
/// file.
#[test]
fn the_key_is_the_hash_of_the_images_with_a_sift_file_and_names_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let hash = |index: usize| {
        let path = recon.sift_path_for_image(index);
        let (_, _, hashes) = sfmtool_sift_format::read_sift_metadata(&path).unwrap();
        hashes.content_xxh128
    };
    let record = format!(
        concat!(
            r#"{{"feature_prefix_dir":"features/sift-test","images":[["cover.jpg","{}"],"#,
            r#"["walk/frame_9.jpg","{}"],["walk/frame_10.jpg","{}"]],"kdf_version":4}}"#
        ),
        hash(2),
        hash(1),
        hash(0)
    );
    let digits = format!("{:032x}", xxh3_128(record.as_bytes()));
    assert_eq!(key(&recon).to_string(), digits);
    assert_eq!(
        key(&recon).index_path(dir.path()),
        dir.path()
            .join(".sfm-sift-indexes")
            .join(format!("{digits}.kdf"))
    );
}

#[test]
fn the_key_changes_with_the_features_and_with_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let first = key(&recon);

    // The order of the images, an image without a `.sift` file, the poses and
    // the place of the workspace are not in it.
    let mut other = recon.clone();
    other.image_set.images.swap(0, 2);
    assert_eq!(key(&other), first);
    other.image_set.images.pop();
    assert_eq!(key(&other), first);
    other.image_set.images[0].translation_xyz.x += 1.0;
    assert_eq!(key(&other), first);
    let moved = tempfile::tempdir().unwrap();
    assert_eq!(key(&workspace(moved.path())), first);

    // An image with a `.sift` file gone, and one more.
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    assert_ne!(key(&fewer), first);
    write_sift(&recon, 3, 1, 1);
    let more = key(&recon);
    assert_ne!(more, first);
    std::fs::remove_file(recon.sift_path_for_image(3)).unwrap();
    assert_eq!(key(&recon), first);

    // The same images under another feature directory.
    let mut elsewhere = recon.clone();
    let contents = &mut elsewhere.metadata.workspace.contents;
    contents.feature_prefix_dir = "features/sift-other".into();
    assert_eq!(
        SiftIndexKey::of(&elsewhere, &Progress::none()).unwrap(),
        None
    );
    for index in 0..NAMES.len() - 1 {
        let to = elsewhere.sift_path_for_image(index);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(recon.sift_path_for_image(index), to).unwrap();
    }
    assert_ne!(key(&elsewhere), first);

    // A `.sift` file extracted again with the same count of features.
    write_sift(&recon, 1, 2, 99);
    assert_ne!(key(&recon), first);

    // Another format version of the `.kdf`.
    let of_version = |version| SiftIndexKey::of_images("f", vec![("a.jpg", 1)], version);
    assert_eq!(of_version(4), of_version(4));
    assert_ne!(of_version(4), of_version(5));
}

#[test]
fn an_index_is_built_at_its_keys_path_and_found_there() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    assert_eq!(found(&recon).err(), Some(SiftIndexAbsent::NotBuilt));

    let progress = Progress::none();
    let built = build_sift_index(&recon, &progress).expect("it builds");
    let first = key(&recon);
    assert_eq!(built.key, first);
    assert_eq!(built.path, first.index_path(dir.path()));
    assert_eq!((built.descriptors, built.images), (6, 3));
    assert_eq!(
        index_files(dir.path()),
        [format!("{first}.kdf"), "CACHEDIR.TAG".to_string()]
    );

    // A row per image with a `.sift` file, in the image name order, and each
    // row's features are its own.
    let table = built.forest.image_table().unwrap();
    assert_eq!(
        table.names,
        ["cover.jpg", "walk/frame_9.jpg", "walk/frame_10.jpg"]
    );
    let origins = built.forest.resolve_origins(&[0, 1, 2, 3, 4, 5]).unwrap();
    let origins = origins.expect("an index of .sift files");
    let rows: Vec<u32> = origins.iter().map(|origin| origin.image_index).collect();
    assert_eq!(rows, [0, 0, 0, 1, 1, 2]);
    let geometry = built.forest.resolve_feature_geometry(&[0, 3, 5]).unwrap();
    let geometry = geometry.expect("an index of .sift files");
    let at: Vec<f32> = geometry.iter().map(|row| row[0][0]).collect();
    assert_eq!(at, [2.0, 1.0, 0.0]);

    // The file says of itself what its name says, and finds the workspace.
    assert_eq!(SiftIndexKey::of_index(&built.forest), Some(first));
    let workspace = built.forest.workspace().unwrap();
    assert_eq!(workspace.relative_path, "..");
    assert_eq!(workspace.absolute_path, dir.path().to_string_lossy());

    // The same images in another order find it, and rebuilding writes no
    // second file.
    let mut reordered = recon.clone();
    reordered.image_set.images.reverse();
    let index = found(&reordered).expect("it is there");
    assert_eq!((index.path, index.key), (built.path.clone(), first));
    assert_eq!(index.forest.content_xxh128(), built.forest.content_xxh128());
    build_sift_index(&reordered, &progress).expect("it builds");
    assert_eq!(index_files(dir.path()).len(), 2);

    // Another image set has an index of its own, and the first one's stays.
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    assert_eq!(found(&fewer).err(), Some(SiftIndexAbsent::NotBuilt));
    build_sift_index(&fewer, &progress).expect("it builds");
    assert_eq!(index_files(dir.path()).len(), 3);
    assert_eq!(found(&recon).expect("it is there").key, first);
}

#[test]
fn a_file_that_is_not_the_index_of_its_name_is_not_used() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let built = build_sift_index(&recon, &Progress::none()).expect("it builds");
    let path = built.path.clone();
    drop(built);

    // The file a release before the workspace's directory wrote, beside the
    // `.sfmr`, is not looked for.
    let beside = dir.path().join("solve-sift-index.kdf");
    std::fs::rename(&path, &beside).unwrap();
    assert_eq!(found(&recon).err(), Some(SiftIndexAbsent::NotBuilt));

    let warned = |recon: &SfmrReconstruction| {
        let warnings = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Message {
                level: Level::Warn,
                text,
                ..
            } = event
            {
                warnings.lock().unwrap().push(text.to_string());
            }
        };
        let answer = find_sift_index(recon, &Progress::to(&sink)).expect("every file reads");
        assert_eq!(answer.err(), Some(SiftIndexAbsent::NotBuilt));
        warnings.into_inner().unwrap()
    };
    assert!(warned(&recon).is_empty());

    // An index of other features under this key's name.
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    let other = key(&fewer).index_path(dir.path());
    std::fs::copy(&beside, &other).unwrap();
    let warnings = warned(&fewer);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with(&other.display().to_string()));

    // One of an older format version under the name the current version gives.
    std::fs::copy(&beside, &path).unwrap();
    crate::workspace::upgrade::tests::as_kdf_version_3(&path);
    assert_eq!(warned(&recon).len(), 1);

    // One that is no `.kdf` at all is an error, which names it.
    std::fs::write(&path, b"not an archive").unwrap();
    let Err(error) = find_sift_index(&recon, &Progress::none()) else {
        panic!("a damaged index was used");
    };
    let named = path.display().to_string();
    assert!(error.to_string().contains(&named), "{error}");
    // A build replaces it.
    build_sift_index(&recon, &Progress::none()).expect("it builds");
    assert!(found(&recon).is_ok());
}

/// A damaged index is the kind of error the reader gives for the damage, which
/// decides the exception it is in Python, and names the file.
#[test]
fn an_error_of_an_index_file_keeps_its_kind_and_names_the_file() {
    let path = Path::new("some.kdf");
    let of = |error: KdfError| naming(path, error);
    let shape = of(KdfError::ShapeMismatch("why".into()));
    assert!(matches!(shape, KdfError::ShapeMismatch(_)), "{shape:?}");
    let digest = of(KdfError::Integrity("why".into()));
    assert!(matches!(digest, KdfError::Integrity(_)), "{digest:?}");
    let limit = of(KdfError::ResourceLimit("why".into()));
    assert!(matches!(limit, KdfError::ResourceLimit(_)), "{limit:?}");
    let scalar = of(KdfError::ScalarType {
        file: "why".into(),
        requested: "u8",
    });
    assert!(matches!(scalar, KdfError::InvalidFormat(_)), "{scalar:?}");
    for error in [shape, digest, limit, scalar] {
        let text = error.to_string();
        assert!(
            text.contains("some.kdf: ") && text.contains("why"),
            "{text}"
        );
    }
}

#[test]
fn a_reconstruction_with_no_features_has_no_index_and_builds_none() {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = workspace(dir.path());
    let read = |recon: &SfmrReconstruction| build_sift_index(recon, &Progress::none()).err();

    // A `.sift` file that does not read stops both, by name.
    let path = recon.sift_path_for_image(1);
    std::fs::write(&path, b"not an archive").unwrap();
    let named = path.display().to_string();
    std::fs::create_dir(dir.path().join(SIFT_INDEX_DIR_NAME)).unwrap();
    let Err(error) = find_sift_index(&recon, &Progress::none()) else {
        panic!("an index was found without its key");
    };
    assert!(error.to_string().contains(&named), "{error}");
    let error = read(&recon).expect("the build fails");
    assert!(error.to_string().contains(&named), "{error}");

    // Files with nothing in them.
    for index in 0..NAMES.len() - 1 {
        write_sift(&recon, index, 0, 0);
    }
    assert_eq!(read(&recon), Some(BuildSiftIndexError::NoFeatures));

    // No file.
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_prefix_dir = "features/sift-other".into();
    assert_eq!(found(&recon).err(), Some(SiftIndexAbsent::NoFeatures));
    assert_eq!(read(&recon), Some(BuildSiftIndexError::NoSiftFiles));
    assert_eq!(index_files(dir.path()), Vec::<String>::new());
}

/// A place the directory cannot be made in, as a read-only workspace is.
#[test]
fn a_workspace_the_index_cannot_be_written_in_is_an_error_that_names_it() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let directory = dir.path().join(SIFT_INDEX_DIR_NAME);
    std::fs::write(&directory, b"a file where the directory goes").unwrap();
    let Err(BuildSiftIndexError::Write { path, .. }) = build_sift_index(&recon, &Progress::none())
    else {
        panic!("the build had nowhere to write");
    };
    assert_eq!(path, directory);
    assert_eq!(found(&recon).err(), Some(SiftIndexAbsent::NotBuilt));
}

/// A build cancelled as each of its phases opens leaves what was there.
#[test]
fn a_cancelled_build_leaves_no_partial_file_and_keeps_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let cancelled_at = |name: &str| {
        let flag = AtomicBool::new(false);
        let sink = |event: Event<'_>| {
            if matches!(event, Event::Enter { phase, .. } if phase == name) {
                flag.store(true, Ordering::Relaxed);
            }
        };
        let progress = Progress::to(&sink).cancelled_by(&flag);
        build_sift_index(&recon, &progress).err()
    };
    let phases = ["read descriptors", "build forest", "write index"];
    for phase in phases {
        let error = cancelled_at(phase);
        assert_eq!(error, Some(BuildSiftIndexError::Cancelled), "{phase}");
        let left = index_files(dir.path());
        assert!(left.iter().all(|name| name == "CACHEDIR.TAG"), "{left:?}");
    }

    let built = build_sift_index(&recon, &Progress::none()).expect("it builds");
    let before = std::fs::read(&built.path).unwrap();
    assert_eq!(
        cancelled_at("write index"),
        Some(BuildSiftIndexError::Cancelled)
    );
    assert_eq!(std::fs::read(&built.path).unwrap(), before);
    assert_eq!(index_files(dir.path()).len(), 2);
}

/// A cancel while the `.sift` files are read stops the build where it is.
///
/// The flag goes up on the first image the second pass reports, which is inside
/// the parallel read rather than before it: what the workers still holding a
/// file do with it is the question.
#[test]
fn a_cancel_during_the_read_stops_it_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let (flag, reading) = (AtomicBool::new(false), AtomicBool::new(false));
    let units = Mutex::new(Vec::new());
    let forest = AtomicBool::new(false);
    let sink = |event: Event<'_>| match event {
        Event::Enter {
            phase: "build forest",
            ..
        } => forest.store(true, Ordering::Relaxed),
        Event::Enter {
            phase: "read features",
            ..
        } => reading.store(true, Ordering::Relaxed),
        Event::Count { unit, .. } if reading.load(Ordering::Relaxed) => {
            units.lock().unwrap().push(unit.to_string());
            flag.store(true, Ordering::Relaxed);
        }
        _ => {}
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    let error = build_sift_index(&recon, &progress).err();
    assert_eq!(error, Some(BuildSiftIndexError::Cancelled));
    assert!(!forest.into_inner(), "the forest was started");
    assert_eq!(index_files(dir.path()), Vec::<String>::new());
    let units = units.into_inner().unwrap();
    assert!(!units.is_empty() && units.iter().all(|unit| unit == "image"));

    // The read of the key stops too.
    let cancelled = Progress::none().cancelled_by(&flag);
    let key = SiftIndexKey::of(&recon, &cancelled);
    assert!(matches!(key, Err(KdfError::Cancelled(_))), "{key:?}");
}

/// Two unreadable files name the first of them in the image name order, every
/// time, whichever a worker reached first.
#[test]
fn an_unreadable_file_is_named_and_it_is_the_first_of_them() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    // `cover.jpg`, which is first by name, and `walk/frame_10.jpg`.
    let first = recon.sift_path_for_image(2);
    for path in [&first, &recon.sift_path_for_image(0)] {
        std::fs::write(path, b"not a .sift file").unwrap();
    }
    for _ in 0..8 {
        let error = build_sift_index(&recon, &Progress::none()).err();
        let Some(error @ BuildSiftIndexError::SiftFile { .. }) = error else {
            panic!("a build over an unreadable file did not name it: {error:?}");
        };
        assert!(matches!(&error, BuildSiftIndexError::SiftFile { path, .. } if *path == first));
        let text = error.to_string();
        assert_eq!(text.matches(&*first.to_string_lossy()).count(), 1, "{text}");
    }
    assert_eq!(index_files(dir.path()), Vec::<String>::new());
}

/// The whole build is the build of one thread, down to the bytes of the file,
/// which hold every array the parallel read fills.
#[test]
fn a_build_on_one_thread_writes_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    let build = || {
        let built = build_sift_index(&recon, &Progress::none()).expect("it builds");
        std::fs::read(&built.path).expect("written")
    };
    let many = build();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool of one");
    assert!(one.install(build) == many, "the files differ");
}

/// The bar moves through all three phases. The read is the first sixteenth, so
/// a fraction above it is the forest saying something, and one above five
/// eighths is the write.
#[test]
fn a_build_reports_through_the_forest_and_the_write() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    // Enough features that the forest has more than one leaf to report.
    for index in 0..NAMES.len() - 1 {
        write_sift(&recon, index, 60, 10 + index as u8);
    }
    let seen = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Fraction { of_whole } = event {
            seen.lock().unwrap().push(of_whole);
        }
    };
    build_sift_index(&recon, &Progress::to(&sink)).expect("it builds");
    let fractions = seen.into_inner().unwrap();
    // Not asserted in order: the forest's reports come from rayon's workers, so
    // two of them can reach one sink in the other order from the one they were
    // computed in.
    let within = |low: f32, high: f32| fractions.iter().any(|&f| f > low && f < high);
    assert!(within(0.0625, 0.625), "the forest: {fractions:?}");
    assert!(within(0.625, 1.0), "the write: {fractions:?}");
    assert!(fractions.iter().all(|f| (0.0..=1.0).contains(f)));
    assert_eq!(fractions.last().copied(), Some(1.0));
}
