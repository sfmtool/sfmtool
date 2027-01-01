// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the baseline conversion reports, and what it does when it is asked to
//! stop.
//!
//! The fixture is the demo reconstruction with a real `.sift` file per image in
//! a temporary workspace: the default `FeatureSize` sizing reads each file's
//! affine shapes, and the keypoint copy reads each file's positions, so a
//! conversion with no files behind it would fail before it reported anything.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use ndarray::{Array2, Array3};
use tempfile::TempDir;

use super::*;
use crate::progress::{Event, Progress};

/// How many points the fixture carries. Small: what is under test is the
/// reporting and the stopping, not the arithmetic of the frames.
const POINTS: usize = 12;

/// The demo reconstruction without its inline keypoints, with a `.sift` file
/// per image under `dir`.
///
/// Each feature's affine column-0 norm is a positive `σ`, so every observation
/// resolves a readable keypoint scale and `FeatureSize` can size every patch;
/// each position is a distinct pixel, so the keypoints the conversion copies
/// can be told apart from zeros.
fn fixture(dir: &TempDir) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo_without_keypoints(POINTS);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.metadata.workspace.contents.feature_prefix_dir = "features".into();

    for image in 0..recon.image_set.images.len() {
        let count = recon.point_set.max_track_feature_index[image] as usize + 1;
        let mut positions = Array2::<f32>::zeros((count, 2));
        let mut affine = Array3::<f32>::zeros((count, 2, 2));
        for feature in 0..count {
            positions[[feature, 0]] = 100.0 + feature as f32;
            positions[[feature, 1]] = 200.0 + image as f32;
            affine[[feature, 0, 0]] = 2.0;
            affine[[feature, 1, 1]] = 2.0;
        }
        let data = sfmtool_sift_format::SiftData {
            feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
            },
            metadata: sfmtool_sift_format::SiftMetadata {
                version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
                image_name: recon.image_set.images[image].name.clone(),
                image_file_xxh128: "0".repeat(32),
                image_file_size: 1,
                image_width: recon.image_set.cameras[0].width,
                image_height: recon.image_set.cameras[0].height,
                feature_count: count as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: sfmtool_sift_format::SiftContentHash::default(),
            positions_xy: positions,
            affine_shapes: affine,
            descriptors: Array2::<u8>::zeros((count, 128)),
            thumbnail_y_x_rgb: Array3::<u8>::zeros((128, 128, 3)),
        };
        let path = recon.sift_path_for_image(image).unwrap();
        std::fs::create_dir_all(path.parent().expect("a feature directory")).unwrap();
        sfmtool_sift_format::write_sift(&path, &data, 3, &crate::progress::Progress::none())
            .unwrap();
    }
    recon.record_sift_content_hashes();
    recon
}

/// The conversion names its three stages, in order, with the frame builder's
/// own passes under the first of them, and says how much each one covered.
#[test]
fn the_conversion_names_its_stages() {
    let dir = tempfile::tempdir().unwrap();
    let recon = fixture(&dir);

    let left = Mutex::new(Vec::new());
    let images = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Leave { phase, note, .. } => left
            .lock()
            .unwrap()
            .push((phase.to_string(), note.map(str::to_string))),
        Event::Count { done, total, unit } => {
            images.lock().unwrap().push((done, total, unit.to_string()))
        }
        _ => {}
    };
    let embedded = recon
        .to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::default(),
            &Progress::to(&sink),
        )
        .expect("the fixture has a .sift file per image");

    let left = left.lock().unwrap();
    let names: Vec<&str> = left.iter().map(|(phase, _)| phase.as_str()).collect();
    // A parent closes after everything it contained, so the three passes the
    // frame build makes come out before the stage they sit inside.
    assert_eq!(
        names,
        [
            "read feature scales",
            "patch sizes",
            "finite patch frames",
            "patch frames",
            "read keypoints",
            "assemble",
        ]
    );
    assert_eq!(left[0].1.as_deref(), Some("8 images"));
    assert_eq!(left[1].1.as_deref(), Some("12 points"));
    assert_eq!(left[2].1.as_deref(), Some("12 points"));
    assert_eq!(left[3].1.as_deref(), Some("12 points"));
    assert_eq!(left[4].1.as_deref(), Some("8 images"));
    assert_eq!(left[5].1.as_deref(), Some("24 observations"));
    // One count per image, in order, against the total the caller knows: once
    // for the scale walk the frames are sized from, once for the keypoint read.
    let per_image: Vec<_> = (1..=8).map(|i| (i, Some(8), "image".to_string())).collect();
    assert_eq!(
        *images.lock().unwrap(),
        [per_image.clone(), per_image].concat()
    );

    assert_eq!(embedded.metadata.feature_source, "embedded_patches");
    assert_eq!(embedded.point_count(), recon.point_count());
    assert_eq!(embedded.image_count(), recon.image_count());
    // The keypoints are the detections the fixture wrote, not zeros.
    let keypoints = embedded
        .point_set
        .keypoints_xy()
        .expect("an embedded_patches value carries its keypoints");
    assert_eq!(keypoints[[0, 0]], 100.0);
}

/// Cancelled after the first image of the first `.sift` walk, it stops with
/// [`ReconstructionError::Cancelled`] and leaves the reconstruction it was
/// reading alone.
#[test]
fn a_cancel_between_the_images_stops_the_read() {
    let dir = tempfile::tempdir().unwrap();
    let recon = fixture(&dir);

    let flag = AtomicBool::new(false);
    let read = Mutex::new(0u64);
    // Set from the sink, so the flag is raised by the very count that says one
    // image is behind it: the next poll is the loop's own, one iteration later.
    let sink = |event: Event<'_>| {
        if let Event::Count { done, unit, .. } = event {
            if unit == "image" {
                *read.lock().unwrap() = done;
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);

    let error = match recon.to_embedded_patches(
        PatchNormal::MeanViewing,
        PatchExtent::default(),
        &progress,
    ) {
        Err(error) => error,
        Ok(_) => panic!("the cancel flag was raised while it read, and it produced a value"),
    };
    assert!(
        matches!(error, ReconstructionError::Cancelled),
        "{error:?} is not a cancellation"
    );
    assert_eq!(
        error.to_string(),
        "the operation was asked to stop before it had an answer, so nothing was produced"
    );
    // It stopped where it was told to rather than running the read out.
    assert_eq!(*read.lock().unwrap(), 1);
    // The input is untouched: the conversion is a function of it and builds a
    // new value, so a stopped one leaves nothing half-written behind.
    assert_eq!(recon.metadata.feature_source, "sift_files");
    assert!(recon.point_set.feature_indexes().is_some());
    assert!(recon.point_set.patch_u_halfvec_xyz.is_none());
}

/// A reconstruction with no `.sift` files behind it is refused by the sizing
/// step, in the frame builder's own words.
#[test]
fn a_missing_sift_file_is_refused_while_the_frames_are_built() {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SfmrReconstruction::demo(POINTS);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.metadata.workspace.contents.feature_prefix_dir = "features".into();

    let error = match recon.to_embedded_patches(
        PatchNormal::MeanViewing,
        PatchExtent::default(),
        &Progress::none(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("there is no .sift file to size a patch from"),
    };
    assert!(
        error.to_string().contains("building patch frames failed"),
        "{error}"
    );
}

/// The bar moves from the first stage to the last. The frame build is the
/// expensive one and it owns almost the whole range, so a conversion that
/// reported nothing until the keypoint read would sit at zero for as long as
/// the work took.
#[test]
fn the_bar_moves_through_every_stage() {
    let dir = tempfile::tempdir().unwrap();
    let recon = fixture(&dir);

    // The fractions, and where the `read keypoints` stage opened among them, so
    // that "something was reported while the frames were built" is a statement
    // about the stream rather than about a number chosen here.
    let fractions = Mutex::new(Vec::new());
    let before_the_read = Mutex::new(None);
    let sink = |event: Event<'_>| match event {
        Event::Fraction { of_whole } => fractions.lock().unwrap().push(of_whole),
        Event::Enter {
            phase: "read keypoints",
            ..
        } => {
            *before_the_read.lock().unwrap() = Some(fractions.lock().unwrap().len());
        }
        _ => {}
    };
    recon
        .to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::default(),
            &Progress::to(&sink),
        )
        .expect("the fixture has a .sift file per image");

    let fractions = fractions.into_inner().unwrap();
    assert!(
        fractions.iter().all(|f| (0.0..=1.0).contains(f)),
        "{fractions:?}"
    );
    // Within a float's width of ascending. Exact monotonicity is the
    // collector's guarantee rather than a kernel's, and the only dips here are
    // the last rounding bit of one stage's end against the next stage's start.
    assert!(
        fractions.windows(2).all(|w| w[1] >= w[0] - 1e-6),
        "the fractions ran backwards: {fractions:?}"
    );
    assert_eq!(
        fractions.last().copied(),
        Some(1.0),
        "a finished conversion ends at its end"
    );
    let framing = before_the_read
        .into_inner()
        .unwrap()
        .expect("the keypoint read opened");
    assert!(
        framing > 0,
        "the frame build reported nothing before the keypoint read began"
    );
    assert!(
        fractions[..framing].iter().any(|&f| f > 0.0),
        "the frame build's share never moved: {fractions:?}"
    );
}

#[test]
fn the_conversion_gives_every_point_an_empty_reference() {
    // The converted value has patch frames, so it carries the reference column,
    // with no point's bitmap yet a reference view's render.
    let dir = tempfile::tempdir().unwrap();
    let recon = fixture(&dir);
    let embedded = recon
        .to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::default(),
            &Progress::none(),
        )
        .expect("the fixture has a .sift file per image");
    assert_eq!(
        embedded.point_set.reference_observations,
        Some(vec![
            sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION;
            embedded.point_set.points.len()
        ])
    );
    // And the patch parents, with no patch having one.
    assert_eq!(recon.point_set.patch_parent_point_indexes, None);
    assert_eq!(
        embedded.point_set.patch_parent_point_indexes,
        Some(vec![
            sfmtool_sfmr_format::NO_PATCH_PARENT;
            embedded.point_set.points.len()
        ])
    );
}

#[test]
fn the_conversion_keeps_the_references_and_drops_the_old_bitmaps() {
    // An input with frames, bitmaps and references: the conversion replaces
    // the frames, which is a geometry change, so the references stay; the
    // bitmaps were rendered through the old frames, so they go, and a pick
    // only the display render made goes back to -1.
    let dir = tempfile::tempdir().unwrap();
    let mut recon = fixture(&dir);
    let n = recon.point_set.points.len();
    recon.point_set.patch_u_halfvec_xyz = Some(Array2::from_elem((n, 3), 0.1));
    recon.point_set.patch_v_halfvec_xyz = Some(Array2::from_elem((n, 3), 0.2));
    recon.point_set.patch_bitmaps_y_x_rgba =
        Some(std::sync::Arc::new(ndarray::Array4::zeros((n, 2, 2, 4))));
    recon.point_set.patch_bitmaps_for_display = true;
    let references: Vec<i32> = (0..n).map(|p| (p % 2) as i32).collect();
    recon.point_set.reference_observations = Some(references.clone());
    let mut marks = vec![false; n];
    marks[3] = true;
    recon.point_set.display_only_references = Some(marks);

    let embedded = recon
        .to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::default(),
            &Progress::none(),
        )
        .expect("the fixture has a .sift file per image");
    let mut want = references;
    want[3] = sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION;
    assert_eq!(embedded.point_set.reference_observations, Some(want));
    assert!(embedded.point_set.patch_bitmaps_y_x_rgba.is_none());
    assert!(!embedded.point_set.patch_bitmaps_for_display);
    assert!(embedded.point_set.display_only_references.is_none());
}

/// A value that holds a patch surface keeps it through the conversion, each
/// patch whose frame the conversion built again kept as it was and the one
/// it built otherwise resampled into its new frame.
#[test]
fn the_conversion_keeps_or_resamples_each_patch_of_the_surface() {
    use crate::reconstruction::data::test_support::{
        assert_carried_in_place, with_test_patch_surface,
    };
    let dir = tempfile::tempdir().unwrap();
    let mut recon = fixture(&dir);
    let convert = |recon: &SfmrReconstruction| {
        recon
            .to_embedded_patches(
                PatchNormal::MeanViewing,
                PatchExtent::default(),
                &Progress::none(),
            )
            .expect("the fixture has a .sift file per image")
    };
    // The conversion builds every patch frame from the features, whatever
    // frame the input held. Give the input the frames it builds, except point
    // 4's, which is grown, so one patch is built again as it was and one is
    // not.
    let built = convert(&recon);
    let mut u = built.point_set.patch_u_halfvec_xyz.clone().unwrap();
    let v = built.point_set.patch_v_halfvec_xyz.clone().unwrap();
    for c in 0..3 {
        u[[4, c]] *= 1.5;
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    with_test_patch_surface(&mut recon, 4);
    let embedded = convert(&recon);
    let counts = assert_carried_in_place(
        &recon.point_set,
        &embedded.point_set,
        crate::reconstruction::PatchFrameEdit::Compared,
    );
    assert_eq!(
        counts,
        crate::reconstruction::data::test_support::CarryCounts {
            unchanged: 11,
            resampled: 1,
            ..Default::default()
        }
    );
}
