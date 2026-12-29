// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What each reader that looks a feature up by its index does with a `.sift`
//! file of another extraction: here, of the same features in reverse order.

use crate::analysis::reprojection_noise::tests::{as_sift_only, noisy_demo};
use crate::camera::refit_intrinsics::RefitTarget;
use crate::geometry::resect_images::{resect_images, ResectImageOptions, ResectSource};
use crate::patch::cloud::{PatchCloud, PatchExtent, PatchNormal, ViewReduce};
use crate::progress::Progress;
use crate::reconstruction::outermost_keypoint::outermost_keypoints;
use crate::reconstruction::switch_camera_model::{switch_camera_model, SwitchCameraModelOptions};
use crate::SfmrReconstruction;

/// The image whose `.sift` file is another extraction.
const IMAGE: usize = 2;

/// A 20-point reconstruction built from the `.sift` files under `dir`, which
/// carries no inline keypoints, and the same one carrying them.
fn fixture(dir: &tempfile::TempDir) -> (SfmrReconstruction, SfmrReconstruction) {
    let demo = noisy_demo(20, [0.5, 0.5], 1);
    let recon = as_sift_only(&demo, dir);
    let mut inline = recon.clone();
    inline.point_set.keypoints_xy = demo.point_set.keypoints_xy;
    (recon, inline)
}

/// A reader's outcome: nothing, or its error's message.
type Outcome = Result<(), String>;

/// Every reader that fails on a `.sift` file it cannot use, by name.
fn failing_readers(
    recon: &SfmrReconstruction,
    inline: &SfmrReconstruction,
) -> Vec<(&'static str, Outcome)> {
    fn outcome<T, E: std::fmt::Display>(result: Result<T, E>) -> Outcome {
        result.map(|_| ()).map_err(|e| e.to_string())
    }
    let none = Progress::none();
    // An extent that reads no `.sift` file, so the conversion's own reads are
    // the ones that see the file.
    let embed = |recon: &SfmrReconstruction| {
        outcome(recon.to_embedded_patches(
            PatchNormal::MeanViewing,
            PatchExtent::PixelRadius {
                radius_px: 4.0,
                across: ViewReduce::Median,
            },
            &none,
        ))
    };
    vec![
        (
            "reprojection errors",
            outcome(recon.compute_observation_reprojection_errors(IMAGE)),
        ),
        (
            "resection",
            outcome(resect_images(
                recon,
                &[IMAGE],
                ResectSource::Tracks,
                &ResectImageOptions::default(),
            )),
        ),
        (
            "camera model switch",
            outcome(switch_camera_model(
                recon,
                &[0],
                &RefitTarget::from_name("SFMTOOL_PINHOLE", None).unwrap(),
                &SwitchCameraModelOptions::default(),
            )),
        ),
        (
            "points at infinity",
            outcome(inline.find_points_at_infinity(0.5, 200.0, 0.8, 2, None, Some(1.0), &none)),
        ),
        ("conversion", embed(recon)),
        ("conversion with inline keypoints", embed(inline)),
    ]
}

#[test]
fn a_reader_that_needs_the_file_refuses_another_extraction() {
    let dir = tempfile::tempdir().unwrap();
    let (recon, inline) = fixture(&dir);
    for (reader, outcome) in failing_readers(&recon, &inline) {
        assert_eq!(outcome, Ok(()), "{reader}");
    }

    recon.reverse_sift_features(IMAGE);
    let path = recon
        .sift_path_for_image(IMAGE)
        .unwrap()
        .display()
        .to_string();
    for (reader, outcome) in failing_readers(&recon, &inline) {
        let message = outcome.expect_err(reader);
        assert!(
            message.contains("content hash differs from the one the reconstruction records"),
            "{reader}: {message}"
        );
        assert_eq!(message.matches(&path).count(), 1, "{reader}: {message}");
    }

    // A reader that has the keypoints inline does not open the file.
    inline
        .compute_observation_reprojection_errors(IMAGE)
        .unwrap();
}

/// The two readers that go on without a missing file go on without this one:
/// they give what they give once the file is deleted, which is not what they
/// give with the right file.
#[test]
fn a_reader_that_can_do_without_the_file_does_not_use_another_extraction() {
    let dir = tempfile::tempdir().unwrap();
    let (recon, _) = fixture(&dir);
    let read = || {
        let sized = PatchCloud::from_reconstruction(
            &recon,
            PatchNormal::MeanViewing,
            PatchExtent::default(),
            false,
            &Progress::none(),
        )
        .unwrap();
        let sizes: Vec<_> = (0..sized.len())
            .map(|i| sized.patch(i).half_extent)
            .collect();
        (sizes, outermost_keypoints(&recon, &[0, 1], true))
    };
    let right = read();
    recon.reverse_sift_features(IMAGE);
    let other = read();
    std::fs::remove_file(recon.sift_path_for_image(IMAGE).unwrap()).unwrap();
    let missing = read();
    assert_eq!(other, missing);
    assert_ne!(other.0, right.0);
    assert_eq!(
        other.1[0].detected_images + 1,
        right.1[0].detected_images,
        "image {IMAGE} is of camera 0"
    );
}

#[test]
fn an_image_index_past_the_images_is_an_error() {
    let sift = SfmrReconstruction::demo(4);
    let embedded = super::demo_embedded_projected(4);
    let hash = sfmtool_sift_format::SiftContentHash::default();
    for recon in [&sift, &embedded] {
        let count = recon.image_count();
        for index in [count, usize::MAX] {
            let outcomes = [
                recon.sift_path_for_image(index).map(|_| ()),
                recon.checked_sift_path(index).map(|_| ()),
                recon.check_sift_content(index, &hash),
                recon.read_sift_positions(index, 1).map(|_| ()),
                recon
                    .compute_observation_reprojection_errors(index)
                    .map(|_| ()),
            ];
            for outcome in outcomes {
                assert_eq!(
                    outcome.expect_err("no such image").to_string(),
                    format!("image index {index} is out of range ({count} images)")
                );
            }
        }
    }
}

/// The path of an image by index and by name is the same one: the feature
/// folder is beside the photograph, in the directory the name gives.
#[test]
fn an_image_s_sift_path_is_in_the_feature_folder_beside_it() {
    let mut recon = SfmrReconstruction::demo(4);
    recon.workspace_dir = "workspace".into();
    recon.metadata.workspace.contents.feature_prefix_dir = "features/sift-x".into();
    recon.image_set.images[1].name = "left/frame_01.jpg".into();
    let expected = std::path::Path::new("workspace/left/features/sift-x/frame_01.jpg.sift");
    assert_eq!(recon.sift_path_for_image(1).unwrap(), expected);
    assert_eq!(
        recon.sift_path_for_image_name("left/frame_01.jpg"),
        expected
    );
}
