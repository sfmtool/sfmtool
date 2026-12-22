// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use super::*;
use crate::features::sift::{image_readings_from_rgb, ImageToGray};
use crate::progress::Event;

const SEOUL_BULL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/images/seoul_bull_sculpture"
);

/// The `feature_prefix_dir` `sfm ws init --feature-tool sfmtool` writes for
/// the default options. `tests/test_workspace.py` holds the Python side to the
/// same string, so the two default folder names stay equal.
const WS_INIT_SFMTOOL_PREFIX: &str = "features/sift-sfmtool-fc19c88d9c98d94ebff1b97f2a345bb6";

/// The `feature_prefix_dir` of the default options without
/// `double_image_below_long_side`, which `sfm ws init` wrote before the key
/// existed. `tests/test_workspace.py` holds the Python side to it too.
const NO_DOUBLING_LIMIT_PREFIX: &str = "features/sift-sfmtool-9017ec0d2c5dfc401da610578062b53d";

/// Copies of the first `count` seoul_bull images under `images/` of a
/// temporary directory.
fn workspace_with_images(count: usize) -> (tempfile::TempDir, Vec<PathBuf>) {
    let dir = tempfile::tempdir().unwrap();
    let source = Path::new(SEOUL_BULL);
    let images_dir = dir.path().join("images");
    std::fs::create_dir(&images_dir).unwrap();
    let images = (1..=count)
        .map(|i| {
            let name = format!("seoul_bull_sculpture_{i:02}.jpg");
            let to = images_dir.join(&name);
            std::fs::copy(source.join(&name), &to).unwrap();
            to
        })
        .collect();
    (dir, images)
}

/// The defaults are what `sfm ws init` writes for the `sfmtool` tool, down to
/// the hash in the prefix directory.
#[test]
fn the_sfmtool_defaults_are_those_ws_init_writes() {
    let defaults = BuildSiftFilesOptions::sfmtool_defaults();
    assert_eq!(
        defaults.feature_prefix_dir,
        PathBuf::from(WS_INIT_SFMTOOL_PREFIX)
    );
    assert_eq!(
        defaults.feature_options["image_to_gray"],
        serde_json::json!({"formula": "0.2126*R + 0.7152*G + 0.0722*B"})
    );
    assert!(defaults.feature_options.get("gray_formula").is_none());
    assert_eq!(defaults.feature_options["max_num_features"], 8192);
    assert_eq!(
        defaults.feature_options["double_image_below_long_side"],
        4096
    );
    assert_eq!(defaults.concurrent_images, None);
    assert_eq!(
        defaults.sift_path_for_image(Path::new("a/b/x.jpg")),
        Path::new("a/b")
            .join(&defaults.feature_prefix_dir)
            .join("x.jpg.sift")
    );
    // The options are a valid extraction.
    SiftParams::from_feature_options(&defaults.feature_options).unwrap();
}

/// Options without `double_image_below_long_side` name the folder they named
/// before the key existed: the defaults without it are what `sfm ws init`
/// wrote then, and what sfmtool 0.4.1's `sfm ws upgrade` wrote from the
/// default version 1 options, as the test-data workspaces record.
#[test]
fn options_without_the_doubling_limit_keep_their_folder() {
    let mut options = BuildSiftFilesOptions::sfmtool_defaults().feature_options;
    options
        .as_object_mut()
        .unwrap()
        .remove("double_image_below_long_side")
        .unwrap();
    assert_eq!(
        crate::workspace::feature_prefix_dir(SFMTOOL_FEATURE_TOOL, SFMTOOL_FEATURE_TYPE, &options),
        NO_DOUBLING_LIMIT_PREFIX
    );
}

#[test]
fn a_built_file_holds_what_the_extractor_finds() {
    let (_dir, images) = workspace_with_images(2);
    let options = BuildSiftFilesOptions::sfmtool_defaults();
    let report = build_sift_files(&images, &options, &Progress::none()).unwrap();
    assert_eq!(report.extracted, 2);
    assert_eq!(report.skipped, 0);
    assert_eq!(
        report.sift_paths,
        images
            .iter()
            .map(|image| options.sift_path_for_image(image))
            .collect::<Vec<_>>()
    );

    let image = &images[0];
    let data =
        sfmtool_sift_format::read_sift(&report.sift_paths[0], &crate::progress::Progress::none())
            .unwrap();
    assert_eq!(data.feature_tool_metadata.feature_tool, "sfmtool");
    assert_eq!(data.feature_tool_metadata.feature_type, "sift");
    assert_eq!(
        data.feature_tool_metadata.feature_options,
        options.feature_options
    );
    let bytes = std::fs::read(image).unwrap();
    assert_eq!(data.metadata.image_name, "seoul_bull_sculpture_01.jpg");
    assert_eq!(data.metadata.image_file_size, bytes.len() as u64);
    assert_eq!(
        data.metadata.image_file_xxh128,
        format!("{:032x}", xxhash_rust::xxh3::xxh3_128(&bytes))
    );
    assert_eq!(
        (data.metadata.image_width, data.metadata.image_height),
        (270, 480)
    );

    // A version 2 file, whose readings are those of the same decode through the
    // options' conversion.
    let rgb = ImageU8::read_rgb(image).unwrap();
    let params = SiftParams::from_feature_options(&options.feature_options).unwrap();
    assert_eq!(
        data.metadata.version,
        sfmtool_sift_format::SIFT_FORMAT_VERSION
    );
    let readings = image_readings_from_rgb(270, 480, rgb.data(), &params.image_to_gray).unwrap();
    // The file holds the f32 readings as doubles, exactly.
    assert_eq!(data.metadata.sharpness, f64::from(readings.sharpness));
    assert_eq!(
        data.metadata.gradient_structure_tensor_xx_yy_xy,
        readings.gradient_structure_tensor_xx_yy_xy.map(f64::from)
    );
    assert!(readings.sharpness > 0.0);

    // The features are the extractor's on the same decode, in its order.
    let gray = gray_from_rgb(270, 480, rgb.data(), &params.image_to_gray).unwrap();
    let expected = extract_sift(&gray, &params);
    let n = expected.keypoints.len();
    assert!(n > 100, "{n} features");
    assert_eq!(data.metadata.feature_count as usize, n);
    for (i, kp) in expected.keypoints.iter().enumerate() {
        assert_eq!(data.positions_xy.row(i).to_vec(), [kp.x, kp.y]);
        let shape = data.affine_shapes.index_axis(ndarray::Axis(0), i);
        assert_eq!(
            [
                [shape[[0, 0]], shape[[0, 1]]],
                [shape[[1, 0]], shape[[1, 1]]]
            ],
            kp.affine_shape
        );
    }
    let descriptors: Vec<u8> = expected.descriptors.rows().concat();
    assert_eq!(data.descriptors.as_slice().unwrap(), &descriptors[..]);
    assert_eq!(
        data.thumbnail_y_x_rgb.as_slice().unwrap(),
        &thumbnail_from_rgb(rgb.data(), 270, 480)[..]
    );
    let sizes: Vec<f32> = expected.keypoints.iter().map(|kp| kp.scale()).collect();
    assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "sorted by size");
}

#[test]
fn an_up_to_date_file_is_skipped_and_a_newer_image_rebuilt() {
    let (_dir, images) = workspace_with_images(2);
    let options = BuildSiftFilesOptions {
        concurrent_images: Some(2),
        ..BuildSiftFilesOptions::sfmtool_defaults()
    };
    let first = build_sift_files(&images, &options, &Progress::none()).unwrap();
    assert_eq!((first.extracted, first.skipped), (2, 0));

    let again = build_sift_files(&images, &options, &Progress::none()).unwrap();
    assert_eq!((again.extracted, again.skipped), (0, 2));

    // An image modified after its .sift was written is extracted again.
    let sift_modified = std::fs::metadata(&first.sift_paths[1])
        .unwrap()
        .modified()
        .unwrap();
    std::fs::File::options()
        .write(true)
        .open(&images[1])
        .unwrap()
        .set_modified(sift_modified + std::time::Duration::from_secs(10))
        .unwrap();
    let rebuilt = build_sift_files(&images, &options, &Progress::none()).unwrap();
    assert_eq!((rebuilt.extracted, rebuilt.skipped), (1, 1));
}

#[test]
fn progress_counts_each_image_in_order_and_says_how_many_were_skipped() {
    let (_dir, images) = workspace_with_images(3);
    // Two images at once, so the two counts come from two workers.
    let options = BuildSiftFilesOptions {
        concurrent_images: Some(2),
        ..BuildSiftFilesOptions::sfmtool_defaults()
    };
    build_sift_files(&images[..1], &options, &Progress::none()).unwrap();

    // The sink holds the count of 1 back until the count of 2 has been
    // recorded, or for at most `HOLD`. A build that took a count and reported
    // it separately would let the other worker report 2 in that time, and the
    // last count recorded would be 1. One that reports under the lock it
    // counts with keeps the other worker waiting until the sink returns.
    const HOLD: Duration = Duration::from_millis(250);
    let second = (Mutex::new(false), Condvar::new());
    let events = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        let line = match event {
            Event::Enter { phase, .. } => format!("enter {phase}"),
            Event::Message { text, .. } => format!("message {text}"),
            Event::Count { done, total, unit } => format!("count {done}/{total:?} {unit}"),
            _ => return,
        };
        let (recorded, arrived) = &second;
        match event {
            Event::Count { done: 1, .. } => {
                let recorded = recorded.lock().unwrap();
                drop(arrived.wait_timeout_while(recorded, HOLD, |recorded| !*recorded));
                events.lock().unwrap().push(line);
            }
            Event::Count { done: 2, .. } => {
                events.lock().unwrap().push(line);
                *recorded.lock().unwrap() = true;
                arrived.notify_all();
            }
            _ => events.lock().unwrap().push(line),
        }
    };
    let report = build_sift_files(&images, &options, &Progress::to(&sink)).unwrap();
    assert_eq!((report.extracted, report.skipped), (2, 1));
    let events = events.into_inner().unwrap();
    assert_eq!(events[0], "enter build_sift_files");
    assert!(events.contains(&"message 1 of 3 images already have an up-to-date .sift file".into()));
    let counts: Vec<&str> = events
        .iter()
        .map(String::as_str)
        .filter(|line| line.starts_with("count "))
        .collect();
    assert_eq!(
        counts,
        [
            "count 0/Some(2) image",
            "count 1/Some(2) image",
            "count 2/Some(2) image"
        ]
    );
    assert_eq!(events.last().unwrap(), "count 2/Some(2) image");
}

#[test]
fn a_cancelled_build_writes_nothing_more() {
    let (_dir, images) = workspace_with_images(2);
    let options = BuildSiftFilesOptions::sfmtool_defaults();
    let cancel = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&cancel);
    assert_eq!(
        build_sift_files(&images, &options, &progress).unwrap_err(),
        BuildSiftFilesError::Cancelled
    );
    for image in &images {
        assert!(!options.sift_path_for_image(image).exists());
    }
}

#[test]
fn the_first_failing_image_in_input_order_is_the_error() {
    let (dir, mut images) = workspace_with_images(2);
    let images_dir = dir.path().join("images");
    for name in ["broken_a.jpg", "broken_b.jpg"] {
        std::fs::write(images_dir.join(name), b"not an image").unwrap();
    }
    images.insert(1, images_dir.join("broken_a.jpg"));
    images.push(images_dir.join("broken_b.jpg"));
    let options = BuildSiftFilesOptions {
        concurrent_images: Some(4),
        ..BuildSiftFilesOptions::sfmtool_defaults()
    };
    match build_sift_files(&images, &options, &Progress::none()).unwrap_err() {
        BuildSiftFilesError::Image { path, .. } => assert_eq!(path, images[1]),
        other => panic!("expected an image error, got {other}"),
    }
}

#[test]
fn invalid_feature_options_fail_before_anything_is_written() {
    let (dir, images) = workspace_with_images(1);
    let mut options = BuildSiftFilesOptions::sfmtool_defaults();
    options.feature_options["sigma"] = serde_json::json!("wide");
    let err = build_sift_files(&images, &options, &Progress::none()).unwrap_err();
    assert!(
        matches!(err, BuildSiftFilesError::FeatureOptions(_)),
        "{err}"
    );
    assert!(!dir.path().join("images/features").exists());
}

#[test]
fn concurrency_is_the_core_count_capped_by_memory() {
    // Plenty of memory: one image per core.
    assert_eq!(concurrent_images_for(64, Some(25_000_000), 64 << 30), 64);
    // A 2 GiB budget holds 7 images of 300 MB.
    assert_eq!(concurrent_images_for(64, Some(300_000_000), 2 << 30), 7);
    // Never fewer than one, and at most four when the footprint is unknown.
    assert_eq!(concurrent_images_for(8, Some(u64::MAX / 1024), 1), 1);
    assert_eq!(concurrent_images_for(8, Some(u64::MAX), u64::MAX), 1);
    assert_eq!(concurrent_images_for(16, None, 1 << 30), 4);
    assert_eq!(concurrent_images_for(2, None, 1 << 30), 2);
}

#[test]
fn the_footprint_follows_the_doubling_decision() {
    let limited = SiftParams {
        double_image_below_long_side: Some(4096),
        ..SiftParams::default()
    };
    let doubled = |w: u64, h: u64| Some(w * h * BYTES_PER_SOURCE_PIXEL_DOUBLED);
    let undoubled = |w: u64, h: u64| Some(w * h * BYTES_PER_SOURCE_PIXEL_UNDOUBLED);
    // A long side one short of the limit is doubled; at the limit, along
    // either side, it is not.
    assert_eq!(
        bytes_per_image(Some((4095, 4095)), &limited),
        doubled(4095, 4095)
    );
    assert_eq!(
        bytes_per_image(Some((4096, 3000)), &limited),
        undoubled(4096, 3000)
    );
    assert_eq!(
        bytes_per_image(Some((3000, 4096)), &limited),
        undoubled(3000, 4096)
    );
    // No limit doubles at any size, and `double_image` off doubles none.
    let unlimited = SiftParams::default();
    assert_eq!(
        bytes_per_image(Some((16320, 12240)), &unlimited),
        doubled(16320, 12240)
    );
    let off = SiftParams {
        double_image: false,
        ..SiftParams::default()
    };
    assert_eq!(bytes_per_image(Some((270, 480)), &off), undoubled(270, 480));
    // Unknown dimensions and an image with no pixels have no footprint.
    assert_eq!(bytes_per_image(None, &limited), None);
    assert_eq!(bytes_per_image(Some((0, 480)), &limited), None);
    // A footprint past 64 bits saturates.
    assert_eq!(
        bytes_per_image(Some((u32::MAX, u32::MAX)), &unlimited),
        Some(u64::MAX)
    );

    // A 200-megapixel photograph on 32 cores with a 32 GiB budget: at 192
    // bytes a source pixel one doubled image fits, at 64 two undoubled ones do.
    let photo = Some((16320, 12240));
    assert_eq!(
        concurrent_images_for(32, bytes_per_image(photo, &unlimited), 32 << 30),
        1
    );
    assert_eq!(
        concurrent_images_for(32, bytes_per_image(photo, &limited), 32 << 30),
        2
    );
    // A 12-megapixel photograph is doubled under the 4096 limit too: 14 fit.
    let twelve = Some((4000, 3000));
    assert_eq!(
        concurrent_images_for(32, bytes_per_image(twelve, &limited), 32 << 30),
        14
    );
}

#[test]
fn feature_options_override_the_defaults() {
    let defaults = SiftParams::from_feature_options(&serde_json::Value::Null).unwrap();
    assert_eq!(defaults.max_num_features, Some(8192));
    let params = SiftParams::from_feature_options(&serde_json::json!({
        "octave_layers": 4,
        "sigma": 2,
        "double_image": false,
        "max_num_features": null,
    }))
    .unwrap();
    assert_eq!(params.octave_layers, 4);
    assert_eq!(params.sigma, 2.0);
    assert!(!params.double_image);
    assert_eq!(params.max_num_features, None);

    // No `double_image_below_long_side`, or `null`, is no limit on doubling.
    assert_eq!(defaults.double_image_below_long_side, None);
    let no_limit = serde_json::json!({"double_image_below_long_side": null});
    assert_eq!(
        SiftParams::from_feature_options(&no_limit)
            .unwrap()
            .double_image_below_long_side,
        None
    );
    let limit = serde_json::json!({"double_image_below_long_side": 1});
    assert_eq!(
        SiftParams::from_feature_options(&limit)
            .unwrap()
            .double_image_below_long_side,
        Some(1)
    );

    let refused = |options: serde_json::Value| {
        SiftParams::from_feature_options(&options)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        refused(serde_json::json!({"octave_layers": 1.5})),
        "feature option 'octave_layers' has the wrong type"
    );
    assert_eq!(
        refused(serde_json::json!({"colour": 1})),
        "unknown feature option 'colour'"
    );
    assert_eq!(
        refused(serde_json::json!({"orientation_bins": 0})),
        "feature option 'orientation_bins' must be >= 1"
    );
    for bad in [
        serde_json::json!(0),
        serde_json::json!(-1),
        serde_json::json!(4096.5),
        serde_json::json!(true),
        serde_json::json!("4096"),
        serde_json::json!(1u64 << 32),
    ] {
        assert_eq!(
            refused(serde_json::json!({"double_image_below_long_side": bad})),
            "feature option 'double_image_below_long_side' must be an integer from 1 to \
             4294967295, or None",
            "{bad}"
        );
    }
    assert!(refused(serde_json::json!({"descriptor_width": 3})).contains("fixed at 4 and 8"));
    assert!(refused(serde_json::json!({"gray_formula": "R +"})).contains("gray formula"));
    assert!(
        refused(serde_json::json!({"image_to_gray": {"formula": "G", "quantize_bits": 0}}))
            .contains("feature option 'image_to_gray' is not valid")
    );
    assert!(refused(serde_json::json!({
        "image_to_gray": {"formula": "G"},
        "gray_formula": "G",
    }))
    .contains("cannot be given with 'image_to_gray'"));
    assert!(refused(serde_json::json!([1, 2])).contains("JSON object"));
}

#[test]
fn the_conversion_comes_from_image_to_gray_or_a_version_1_gray_formula() {
    let params = SiftParams::from_feature_options(&serde_json::json!({
        "image_to_gray": {"formula": "G", "quantize_bits": 8},
    }))
    .unwrap();
    assert_eq!(
        params.image_to_gray,
        ImageToGray::new("G", Some(8)).unwrap()
    );
    let v1 = SiftParams::from_feature_options(&serde_json::json!({"gray_formula": "R"})).unwrap();
    assert_eq!(
        v1.image_to_gray,
        ImageToGray::from_gray_formula("R").unwrap()
    );
}

#[test]
fn version_1_settings_are_refused_when_there_is_something_to_write() {
    let (dir, images) = workspace_with_images(1);
    let mut options = BuildSiftFilesOptions::sfmtool_defaults();
    let object = options
        .feature_options
        .as_object_mut()
        .unwrap()
        .remove("image_to_gray")
        .unwrap();
    options.feature_options["gray_formula"] = object["formula"].clone();
    let err = build_sift_files(&images, &options, &Progress::none()).unwrap_err();
    assert_eq!(err, BuildSiftFilesError::Version1Settings);
    assert!(
        err.to_string()
            .contains("sfmtool 0.4.1 is the last release that converts them"),
        "{err}"
    );
    assert!(!dir.path().join("images/features").exists());

    // With every file up to date there is nothing to write, so nothing is
    // refused.
    let v2 = BuildSiftFilesOptions::sfmtool_defaults();
    build_sift_files(&images, &v2, &Progress::none()).unwrap();
    let up_to_date = BuildSiftFilesOptions {
        feature_prefix_dir: v2.feature_prefix_dir.clone(),
        ..options
    };
    let report = build_sift_files(&images, &up_to_date, &Progress::none()).unwrap();
    assert_eq!((report.extracted, report.skipped), (0, 1));
}

#[test]
fn a_reading_that_is_not_finite_fails_naming_the_image_and_the_conversion() {
    let (_dir, images) = workspace_with_images(1);
    let mut options = BuildSiftFilesOptions::sfmtool_defaults();
    // R ** -1 is infinite where R is 0, and seoul_bull has black pixels.
    options.feature_options["image_to_gray"] =
        serde_json::json!({"formula": "R ** -1 + -1 ** 0.5"});
    let err = build_sift_files(&images, &options, &Progress::none()).unwrap_err();
    match &err {
        BuildSiftFilesError::Image { path, problem } => {
            assert_eq!(path, &images[0]);
            assert!(problem.contains("R ** -1 + -1 ** 0.5"), "{problem}");
        }
        other => panic!("expected an image error, got {other}"),
    }
    assert!(!options.sift_path_for_image(&images[0]).exists());
}

/// A temporary workspace whose file holds `mipmap_options` (none when it is
/// `None`), with a 1600 x 64 photograph, over the 1536 px threshold, and a
/// 60 x 40 one under `images/`, JPEGs without restart markers. Returns the
/// directory and the two paths.
fn mipmap_workspace(mipmap_options: Option<&str>) -> (tempfile::TempDir, [PathBuf; 2]) {
    use crate::camera::mipmap::test_support::{encode_jpeg, synthetic_rgb, JpegOptions};
    let dir = tempfile::tempdir().unwrap();
    let object = mipmap_options.map_or(String::new(), |o| format!(r#", "mipmap_options": {o}"#));
    std::fs::write(
        dir.path().join(crate::workspace::WORKSPACE_FILE_NAME),
        format!(r#"{{"version": 2{object}}}"#),
    )
    .unwrap();
    std::fs::create_dir(dir.path().join("images")).unwrap();
    let photograph = |name: &str, width, height| {
        let path = dir.path().join("images").join(name);
        let bytes = encode_jpeg(&synthetic_rgb(width, height), JpegOptions::default());
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let paths = [
        photograph("large.jpg", 1600, 64),
        photograph("small.jpg", 60, 40),
    ];
    (dir, paths)
}

/// In a workspace, a `.sift` build makes the mipmap of each out-of-core
/// photograph it reads, at the default qualities when the workspace file has
/// no `mipmap_options`, and reports only the build's messages, not its
/// phases.
#[test]
fn a_build_in_a_workspace_makes_the_out_of_core_mipmaps() {
    use crate::camera::mipmap::{check_mipmap, photograph_layout, MIPMAP_DIR_NAME};
    let (dir, images) = mipmap_workspace(None);
    let options = BuildSiftFilesOptions::sfmtool_defaults();
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    let report = build_sift_files(&images, &options, &Progress::to(&sink)).unwrap();
    assert_eq!(report.extracted, 2);
    assert_eq!(phases.into_inner().unwrap(), ["build_sift_files"]);
    for image in &images {
        assert!(options.sift_path_for_image(image).is_file());
    }

    let (layout, location) = photograph_layout(&images[0], PHOTOGRAPH_TILE_SIZE).unwrap();
    let location = location.expect("the large photograph is out of core");
    let source = MipmapSource::read(&images[0], &location).unwrap();
    // Not region-readable, so `-mip0` is written beside the reduced levels;
    // level 2, 400 x 16, is the first at most one tile on a side.
    assert!(!check_mipmap(&source, &location, &layout, &Progress::none()).unwrap());
    let mut names: Vec<String> = std::fs::read_dir(dir.path().join(MIPMAP_DIR_NAME).join("images"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "large.jpg-mip0-q95.jpg",
            "large.jpg-mip1-q95-gsRGB.jpg",
            "large.jpg-mip2-q95-gsRGB.jpg"
        ]
    );
}

/// A mipmap that cannot be made, under an invalid `mipmap_options`, is a
/// warning naming the photograph, with the `.sift` still written.
#[test]
fn a_mipmap_that_cannot_be_made_is_a_warning() {
    use crate::camera::mipmap::MIPMAP_DIR_NAME;
    let options = BuildSiftFilesOptions::sfmtool_defaults();
    let invalid = r#"{"jpeg_quality": 0, "full_resolution_jpeg_quality": 95}"#;
    let (dir, images) = mipmap_workspace(Some(invalid));
    let warnings = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Message { text, .. } = event {
            warnings.lock().unwrap().push(text.to_string());
        }
    };
    let report = build_sift_files(&images, &options, &Progress::to(&sink)).unwrap();
    assert_eq!(report.extracted, 2);
    for image in &images {
        assert!(options.sift_path_for_image(image).is_file());
    }
    assert!(!dir.path().join(MIPMAP_DIR_NAME).exists());
    let warnings = warnings.into_inner().unwrap();
    for image in &images {
        let named = format!("No mipmap was made for {}", image.display());
        assert!(
            warnings
                .iter()
                .any(|w| w.starts_with(&named) && w.contains("jpeg_quality")),
            "{warnings:?}"
        );
    }
}
