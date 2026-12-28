// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The camera rule of `choose_camera`, and `add_images` on the seoul_bull
//! ground truth: an image taken out in memory and added back from a copy of
//! its photograph, the rows it gets, the file it saves to, and each refusal.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use ndarray::{s, Array4};
use tempfile::TempDir;

use super::{add_images, choose_camera, AddImagesError, CameraChoice, ImageToAdd};
use crate::camera::image::ImageU8;
use crate::features::sift::{image_readings_from_rgb, ImageReadings, ImageToGray};
use crate::progress::Progress;
use crate::reconstruction::thumbnail::thumbnail_from_rgb;
use crate::{ImageSet, SfmrReconstruction, THUMBNAIL_SIZE};

// ── The camera rule ───────────────────────────────────────────────────────

/// An image set of `cameras`, each `(width, height)`, and of `images`, each
/// `(name, camera)`: the demo's first camera and image with those changed.
/// Only the cameras and the images' names and cameras are meaningful.
fn image_set(cameras: &[(u32, u32)], images: &[(&str, u32)]) -> ImageSet {
    let demo = SfmrReconstruction::demo(4).image_set;
    let mut set = demo.clone();
    set.cameras = cameras
        .iter()
        .map(|&(width, height)| {
            let mut camera = demo.cameras[0].clone();
            camera.width = width;
            camera.height = height;
            camera
        })
        .collect();
    set.images = images
        .iter()
        .map(|&(name, camera)| {
            let mut image = demo.images[0].clone();
            image.name = name.to_string();
            image.camera_index = camera;
            image
        })
        .collect();
    set
}

const SIZE: (u32, u32) = (640, 480);

fn choose(set: &ImageSet, name: &str) -> CameraChoice {
    choose_camera(set, name, SIZE.0, SIZE.1)
}

#[test]
fn the_nearest_number_of_the_sequence_gives_the_camera() {
    let set = image_set(
        &[SIZE, SIZE, SIZE],
        &[("f_0001.jpg", 0), ("f_0010.jpg", 1), ("f_0020.jpg", 2)],
    );
    assert_eq!(
        choose(&set, "f_0012.jpg"),
        CameraChoice::Sequence {
            camera: 1,
            image: 1
        }
    );
    assert_eq!(
        choose(&set, "f_0018.jpg"),
        CameraChoice::Sequence {
            camera: 2,
            image: 2
        }
    );
    // Past either end, the nearest end.
    assert_eq!(choose(&set, "f_0300.jpg").camera(), Some(2));
    assert_eq!(choose(&set, "f_0000.jpg").camera(), Some(0));
}

#[test]
fn a_tie_takes_the_image_before_then_the_image_name_order() {
    let set = image_set(&[SIZE, SIZE], &[("f_0010.jpg", 0), ("f_0020.jpg", 1)]);
    assert_eq!(
        choose(&set, "f_0015.jpg"),
        CameraChoice::Sequence {
            camera: 0,
            image: 0
        }
    );
    // The same set listed the other way round chooses the same image.
    let set = image_set(&[SIZE, SIZE], &[("f_0020.jpg", 1), ("f_0010.jpg", 0)]);
    assert_eq!(choose(&set, "f_0015.jpg").camera(), Some(0));

    // Two images with one number: the first in the image name order, which
    // puts `f_01.jpg` before `f_1.jpg`, whatever the images' order.
    let set = image_set(&[SIZE, SIZE], &[("f_1.jpg", 1), ("f_01.jpg", 0)]);
    assert_eq!(
        choose(&set, "f_2.jpg"),
        CameraChoice::Sequence {
            camera: 0,
            image: 1
        }
    );
}

#[test]
fn the_sequence_is_the_same_prefix_and_suffix() {
    let set = image_set(
        &[SIZE, SIZE, SIZE],
        &[
            ("a/f_0001.jpg", 0),
            ("b/f_0012.jpg", 1),
            ("a/f_0012.png", 2),
        ],
    );
    // Another directory and another suffix are other sequences, however near
    // their numbers.
    assert_eq!(
        choose(&set, "a/f_0013.jpg"),
        CameraChoice::Sequence {
            camera: 0,
            image: 0
        }
    );
}

#[test]
fn a_sequence_image_of_another_size_is_passed_over() {
    let set = image_set(&[SIZE, (480, 640)], &[("f_0001.jpg", 0), ("f_0012.jpg", 1)]);
    assert_eq!(
        choose(&set, "f_0013.jpg"),
        CameraChoice::Sequence {
            camera: 0,
            image: 0
        }
    );
}

#[test]
fn with_no_sequence_the_cameras_of_the_size_decide() {
    let other = (100, 100);
    // One camera of the size, and an unnumbered name, which has no sequence.
    let set = image_set(&[other, SIZE], &[("f_0001.jpg", 0)]);
    assert_eq!(
        choose(&set, "cover.jpg"),
        CameraChoice::OnlyCameraOfSize { camera: 1 }
    );
    // Its only sequence image is of another size.
    assert_eq!(
        choose(&set, "f_0002.jpg"),
        CameraChoice::OnlyCameraOfSize { camera: 1 }
    );
    // Several cameras of the size.
    let set = image_set(&[SIZE, other, SIZE], &[("g_0001.jpg", 1)]);
    let choice = choose(&set, "f_0002.jpg");
    assert_eq!(
        choice,
        CameraChoice::Ambiguous {
            cameras: vec![0, 2]
        }
    );
    assert_eq!(choice.camera(), None);
    // None of the size.
    let set = image_set(&[other], &[("f_0001.jpg", 0)]);
    assert_eq!(choose(&set, "f_0002.jpg"), CameraChoice::NoCameraOfSize);
}

#[test]
fn a_number_too_large_for_u128_is_outside_every_sequence() {
    let huge = format!("f_{}.jpg", "9".repeat(40));
    let set = image_set(&[SIZE, SIZE], &[(&huge, 1), ("g_0001.jpg", 0)]);
    // The only sequence image has a number past u128, so it gives no camera.
    assert_eq!(
        choose(&set, "f_0002.jpg"),
        CameraChoice::Ambiguous {
            cameras: vec![0, 1]
        }
    );
    // A new name with such a number has no sequence either.
    let set = image_set(&[SIZE, SIZE], &[("f_0001.jpg", 1)]);
    assert_eq!(
        choose(&set, &huge),
        CameraChoice::Ambiguous {
            cameras: vec![0, 1]
        }
    );
}

// ── The edit on the seoul_bull ground truth ─────────────────────────────────

/// The seoul_bull images directory, whose `.sfm-workspace.json` makes it the
/// workspace of its ground truths.
fn seoul_bull_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-data/images/seoul_bull_sculpture")
}

/// The image taken out and added back.
const NAME: &str = "seoul_bull_sculpture_08.jpg";

/// The seoul_bull v02 ground truth, whose camera varies all four per-image
/// parameters, with its workspace moved to a new temporary directory holding a
/// copy of [`NAME`]'s photograph; and the index of that image.
fn ground_truth() -> (SfmrReconstruction, usize, TempDir) {
    let dir = seoul_bull_dir();
    let mut recon = SfmrReconstruction::load(
        &dir.join("seoul_bull_sculpture_ground_truth_v02.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    let index = recon
        .image_set
        .images
        .iter()
        .position(|image| image.name == NAME)
        .expect("the ground truth holds the image");
    let workspace = tempfile::tempdir().unwrap();
    for file in [NAME, ".sfm-workspace.json"] {
        std::fs::copy(dir.join(file), workspace.path().join(file)).unwrap();
    }
    recon.workspace_dir = workspace.path().to_path_buf();
    (recon, index, workspace)
}

/// `recon` without image `index`, its observations dropped and its points
/// kept.
fn without(recon: &SfmrReconstruction, index: usize) -> SfmrReconstruction {
    let kept: Vec<u32> = (0..recon.image_count() as u32)
        .filter(|&i| i as usize != index)
        .collect();
    recon.subset_by_image_indices(&kept, false).unwrap()
}

/// Whether readings of one photograph computed on two machines agree: the
/// sharpness, `Exx` and `Eyy` within 1% of each other, and `Exy`, which can be
/// near 0, within 1% of `√(Exx · Eyy)`.
///
/// The ground truth's readings were computed on another machine, and the same
/// JPEG decodes to samples a level apart on some platforms (the decoders'
/// SIMD paths differ), and the sums run in another float order. On macOS
/// arm64 this photograph's `Exx` and `Exy` differ from the stored ones by
/// `3 · 10⁻⁴` and `6 · 10⁻⁴` of their size; `float16` storage of the
/// sharpness rounds it by up to `5 · 10⁻⁴`. 1% is the bound the demo scene's
/// tests put on decodings a level apart (`readings_within_one_level` in
/// `reconstruction/data/demo_scene/value/tests.rs`), and it still tells the
/// photograph's readings from another image's of the same scene.
fn readings_agree_across_machines(got: ImageReadings, want: ImageReadings) -> bool {
    let [gxx, gyy, gxy] = got.gradient_structure_tensor_xx_yy_xy.map(f64::from);
    let [wxx, wyy, wxy] = want.gradient_structure_tensor_xx_yy_xy.map(f64::from);
    let near = |g: f64, w: f64| (g - w).abs() <= 0.01 * w.abs();
    near(got.sharpness.into(), want.sharpness.into())
        && near(gxx, wxx)
        && near(gyy, wyy)
        && (gxy - wxy).abs() <= 0.01 * (wxx * wyy).max(0.0).sqrt()
}

fn add(name: &str, camera: Option<u32>) -> ImageToAdd {
    ImageToAdd {
        name: name.to_string(),
        camera,
    }
}

#[test]
fn an_image_taken_out_is_added_back_unposed_with_its_photographs_values() {
    let (original, index, workspace) = ground_truth();
    let flags = original.image_set.camera_per_image_adjustments(0);
    assert!(
        flags.focal && flags.principal_point && flags.radial_bspline && flags.rolling_shutter,
        "the fixture's camera varies every per-image parameter"
    );
    assert!(!original.image_set.images[index]
        .intrinsic_adjustment
        .is_zero());
    let removed = without(&original, index);
    let n = removed.image_count();

    let added = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();
    assert_eq!(added.image_count(), n + 1);
    let image = &added.image_set.images[n];
    assert_eq!(image.name, NAME);
    // Its readings are the crate's readings of the photograph, through the
    // reconstruction's conversion, computed here on the same machine.
    let photograph = ImageU8::read_rgb(&seoul_bull_dir().join(NAME)).unwrap();
    let expected = image_readings_from_rgb(
        photograph.width(),
        photograph.height(),
        photograph.data(),
        removed.image_set.image_to_gray.as_ref().unwrap(),
    )
    .unwrap();
    assert_eq!(image.readings, Some(expected));
    // Its sequence's nearest images, 07 and 09, both have camera 0.
    assert_eq!(image.camera_index, 0);
    assert!(!image.is_posed());
    assert!(image.intrinsic_adjustment.is_zero());
    assert_eq!(added.image_set.depth_statistics.images[n].observed.count, 0);
    assert_eq!(
        added.image_set.depth_statistics.images[n].histogram_min_z,
        None
    );
    assert_eq!(
        added.image_set.depth_histogram_counts[n],
        vec![0; added.image_set.depth_statistics.num_histogram_buckets as usize]
    );
    assert!(added
        .point_set
        .tracks
        .iter()
        .all(|t| t.image_index as usize != n));
    // Every other image and every point and observation is as it was.
    for (before, after) in removed.image_set.images.iter().zip(&added.image_set.images) {
        assert_eq!(before.name, after.name);
        assert_eq!(before.quaternion_wxyz, after.quaternion_wxyz);
        assert_eq!(before.intrinsic_adjustment, after.intrinsic_adjustment);
        assert_eq!(before.readings, after.readings);
    }
    assert_eq!(added.point_set.points, removed.point_set.points);
    assert_eq!(added.point_set.tracks, removed.point_set.tracks);
    assert_eq!(added.point_set.image_feature_to_point.len(), n + 1);
    assert!(added.content_hash.content_xxh128.is_empty());
    assert_eq!(
        added.image_file_hashes().unwrap()[n],
        original.image_file_hashes().unwrap()[index]
    );

    // It saves and reads back, with its readings as the file stores them, the
    // sharpness rounded to `float16`, near the readings the ground truth
    // stored for the photograph, and a zero row in each per-image adjustment
    // column.
    let path = workspace.path().join("added.sfmr");
    added.save(&path, &Progress::none()).unwrap();
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
    let read = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    assert_eq!(read.image_count(), n + 1);
    let image = &read.image_set.images[n];
    assert!(!image.is_posed());
    let stored = ImageReadings {
        sharpness: half::f16::from_f32(expected.sharpness).to_f32(),
        ..expected
    };
    assert_eq!(image.readings, Some(stored));
    let ground_truth = original.image_set.images[index].readings.unwrap();
    assert!(
        readings_agree_across_machines(stored, ground_truth),
        "{stored:?} and the ground truth's {ground_truth:?}"
    );
    // The bound tells the photograph from the one before it in its sequence.
    let before = original
        .image_set
        .images
        .iter()
        .find(|image| image.name == "seoul_bull_sculpture_07.jpg")
        .and_then(|image| image.readings)
        .unwrap();
    assert!(!readings_agree_across_machines(stored, before));
    assert_eq!(
        read.image_file_hashes().unwrap()[n],
        original.image_file_hashes().unwrap()[index]
    );
    let data = read.to_sfmr_data();
    assert_eq!(data.focal_adjustments.unwrap()[n], 0.0);
    assert_eq!(
        data.principal_point_adjustments_xy.unwrap().row(n).to_vec(),
        [0.0; 2]
    );
    assert_eq!(
        data.radial_bspline_adjustments.unwrap().row(n).to_vec(),
        [0.0; 2]
    );
    assert_eq!(
        data.rolling_shutter_rates_xyz.unwrap().row(n).to_vec(),
        [0.0; 3]
    );
    assert_eq!(read.point_set.points.len(), removed.point_set.points.len());
}

/// The images already there keep their indexes, so a stored edge is carried
/// as it is, and the value with the added image saves with it.
#[test]
fn an_added_image_leaves_the_stored_edges_as_they_are() {
    use crate::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};
    let (original, index, workspace) = ground_truth();
    let mut removed = without(&original, index);
    let n = removed.image_count() as u32;
    let vertex = |image: u32, xy: [f32; 2]| EdgeVertex {
        image,
        xy,
        tangent_xy: [0.0, 1.0],
        surface_left: false,
        surface_right: true,
    };
    let edges = EdgeAnnotationsData::from_rows(&[EdgeAnnotationRow {
        vertices: vec![vertex(0, [10.0, 20.0]), vertex(n - 1, [30.5, 40.5])],
        label: "plinth".to_string(),
    }]);
    removed.image_set.annotations.edge = Some(edges.clone());

    let added = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();
    assert_eq!(added.image_count() as u32, n + 1);
    assert_eq!(added.annotations().edge.as_ref(), Some(&edges));

    let path = workspace.path().join("added.sfmr");
    added.save(&path, &Progress::none()).unwrap();
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
    let loaded = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    assert_eq!(loaded.annotations().edge.as_ref(), Some(&edges));
    assert_eq!(loaded.metadata.annotation_edge_count, Some(1));
}

#[test]
fn an_added_image_is_not_calibrated_and_every_other_colour_record_is_kept() {
    use crate::reconstruction::colour_model::{ImageColourRecord, StoredColourModel};
    let (original, index, _workspace) = ground_truth();
    let calibrated = original
        .with_colour_model(StoredColourModel::for_tests(
            original.image_count(),
            original.camera_count(),
        ))
        .unwrap();
    let was = calibrated.colour_model().clone();
    assert!(was.model().images()[index].calibrated);
    let removed = without(&calibrated, index);
    let n = removed.image_count();
    let added = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();

    let model = added.colour_model();
    // The image that was taken out and added back holds no record: the one
    // it had went with it.
    assert_eq!(model.model().images()[n], ImageColourRecord::IDENTITY);
    assert!(model.image_record_standard_errors()[n]
        .to_array()
        .iter()
        .all(|e| e.is_nan()));
    // Every other image holds the record, the standard error and the
    // connected set it had, and the camera its curve.
    let kept: Vec<usize> = (0..original.image_count())
        .filter(|&i| i != index)
        .collect();
    let sets = &model.calibration().unwrap().image_connected_sets;
    let old_sets = &was.calibration().unwrap().image_connected_sets;
    for (new, &old) in kept.iter().enumerate() {
        assert_eq!(model.model().images()[new], was.model().images()[old]);
        assert_eq!(
            model.image_record_standard_errors()[new]
                .to_array()
                .map(f32::to_bits),
            was.image_record_standard_errors()[old]
                .to_array()
                .map(f32::to_bits)
        );
        assert_eq!(sets[new], old_sets[old]);
    }
    assert_eq!(model.model().vignetting(), was.model().vignetting());
    // The added image is in a set of its own, and the leftover the kept
    // records were judged against is still there to judge its record by.
    assert!(!sets[..n].contains(&sets[n]));
    assert_eq!(
        model.calibration().unwrap().held_out_leftover_stops_rgb,
        was.calibration().unwrap().held_out_leftover_stops_rgb
    );
}

#[test]
fn a_fitted_colour_model_out_of_step_with_the_cameras_refuses_the_call() {
    use crate::reconstruction::colour_model::StoredColourModel;
    let (original, index, _workspace) = ground_truth();
    let mut removed = without(&original, index)
        .with_colour_model(StoredColourModel::for_tests(
            original.image_count() - 1,
            original.camera_count(),
        ))
        .unwrap();
    // A camera added in place: the model holds a curve for one camera of two.
    let second = removed.image_set.cameras[0].clone();
    removed.image_set.cameras.push(second);
    match add_images(&removed, &[add(NAME, None)], &Progress::none()) {
        Err(AddImagesError::ColourModel { reason }) => assert_eq!(
            reason,
            "camera 1 is out of range for a colour model of 1 cameras"
        ),
        other => panic!("expected the colour model's refusal, got {:?}", other.err()),
    }
}

#[test]
fn a_reconstruction_with_thumbnails_gets_the_photographs_thumbnail() {
    let (original, index, _workspace) = ground_truth();
    let mut removed = without(&original, index);
    let n = removed.image_count();
    let old =
        Array4::<u8>::from_shape_fn((n, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3), |(i, y, x, c)| {
            (i * 7 + y + x + c) as u8
        });
    removed.image_set.thumbnails_y_x_rgb = Some(Arc::new(old.clone()));

    let added = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();
    let column = added.image_set.thumbnails_y_x_rgb.as_ref().unwrap();
    assert_eq!(column.shape(), [n + 1, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3]);
    assert_eq!(column.slice(s![..n, .., .., ..]), old);
    let photograph = ImageU8::read_rgb(&seoul_bull_dir().join(NAME)).unwrap();
    let expected = thumbnail_from_rgb(
        photograph.data(),
        photograph.width() as usize,
        photograph.height() as usize,
    );
    let row: Vec<u8> = column.slice(s![n, .., .., ..]).iter().copied().collect();
    assert_eq!(row, expected);
}

#[test]
fn a_value_that_records_no_conversion_gets_no_readings_row() {
    let (original, index, _workspace) = ground_truth();
    let mut removed = without(&original, index);
    removed.image_set.image_to_gray = None;
    for image in &mut removed.image_set.images {
        image.readings = None;
    }
    let added = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();
    let n = removed.image_count();
    assert_eq!(added.image_set.images[n].readings, None);
    assert_eq!(added.image_set.image_to_gray, None);
    assert_eq!(
        added.image_file_hashes().unwrap()[n],
        original.image_file_hashes().unwrap()[index]
    );
}

#[test]
fn a_named_camera_overrides_the_rule() {
    let (original, index, _workspace) = ground_truth();
    let mut removed = without(&original, index);
    let second = removed.image_set.cameras[0].clone();
    removed.image_set.cameras.push(second);
    let n = removed.image_count();
    let by_rule = add_images(&removed, &[add(NAME, None)], &Progress::none()).unwrap();
    assert_eq!(by_rule.image_set.images[n].camera_index, 0);
    let named = add_images(&removed, &[add(NAME, Some(1))], &Progress::none()).unwrap();
    assert_eq!(named.image_set.images[n].camera_index, 1);
}

#[test]
fn nothing_to_add_returns_the_value_unchanged() {
    let (original, _, _workspace) = ground_truth();
    let same = add_images(&original, &[], &Progress::none()).unwrap();
    assert_eq!(same.image_count(), original.image_count());
    assert_eq!(
        same.content_hash.content_xxh128,
        original.content_hash.content_xxh128
    );
    assert!(!same.content_hash.content_xxh128.is_empty());
}

// ── Refusals ────────────────────────────────────────────────────────────

/// The error `add_images` gives for `images` on `recon`, which must refuse.
fn refusal(recon: &SfmrReconstruction, images: &[ImageToAdd]) -> AddImagesError {
    match add_images(recon, images, &Progress::none()) {
        Ok(_) => panic!("{images:?} should be refused"),
        Err(e) => e,
    }
}

#[test]
fn a_rig_and_a_sift_files_value_are_refused() {
    let kerry = SfmrReconstruction::load(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .unwrap();
    assert!(kerry.image_set.rig_frame_data.is_some());
    assert_eq!(refusal(&kerry, &[add("x.jpg", None)]), AddImagesError::Rig);

    let demo = SfmrReconstruction::demo(4);
    assert_eq!(demo.feature_source(), "sift_files");
    let error = refusal(&demo, &[add("x.jpg", None)]);
    assert_eq!(error, AddImagesError::SiftFiles);
    assert!(error.to_string().contains("embedded patches"), "{error}");
}

#[test]
fn a_value_with_no_workspace_is_refused() {
    let (mut recon, _, _workspace) = ground_truth();
    recon.workspace_dir = PathBuf::new();
    assert_eq!(
        refusal(&recon, &[add(NAME, None)]),
        AddImagesError::NoWorkspace
    );
}

#[test]
fn each_bad_name_is_refused() {
    let (original, index, _workspace) = ground_truth();
    let removed = without(&original, index);
    assert!(matches!(
        refusal(&removed, &[add("../outside.jpg", None)]),
        AddImagesError::InvalidName { name, .. } if name == "../outside.jpg"
    ));
    let present = removed.image_set.images[0].name.clone();
    assert_eq!(
        refusal(&removed, &[add(&present, None)]),
        AddImagesError::AlreadyPresent { name: present }
    );
    assert_eq!(
        refusal(&removed, &[add(NAME, None), add(NAME, None)]),
        AddImagesError::Repeated {
            name: NAME.to_string()
        }
    );
}

/// Write `bytes` as the photograph `name` of `workspace`.
fn write_photograph(workspace: &Path, name: &str, bytes: &[u8]) {
    let path = workspace.join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn a_missing_or_unreadable_photograph_is_refused_and_refuses_the_call() {
    let (original, index, workspace) = ground_truth();
    let removed = without(&original, index);
    // The good image first: one bad image refuses the whole call.
    let error = refusal(&removed, &[add(NAME, None), add("missing_01.jpg", None)]);
    assert!(
        matches!(&error, AddImagesError::Photograph { name, .. } if name == "missing_01.jpg"),
        "{error:?}"
    );
    assert!(error.to_string().contains("does not exist"), "{error}");

    write_photograph(workspace.path(), "garbage.jpg", b"not a photograph");
    let error = refusal(&removed, &[add("garbage.jpg", None)]);
    assert!(
        matches!(&error, AddImagesError::Photograph { name, .. } if name == "garbage.jpg"),
        "{error:?}"
    );
    assert!(error.to_string().contains("cannot be read"), "{error}");
}

#[test]
fn a_photograph_that_does_not_decode_is_refused() {
    let (original, index, workspace) = ground_truth();
    let removed = without(&original, index);
    // The photograph as a PNG cut off half way: its header states its size,
    // so a camera fits, and its pixels do not decode.
    let photograph = ImageU8::read_rgb(&seoul_bull_dir().join(NAME)).unwrap();
    let png = photograph
        .encode(image::ImageFormat::Png, &Default::default())
        .unwrap();
    write_photograph(workspace.path(), "truncated.png", &png[..png.len() / 2]);
    let error = refusal(&removed, &[add("truncated.png", None)]);
    assert!(
        matches!(&error, AddImagesError::Photograph { name, .. } if name == "truncated.png"),
        "{error:?}"
    );
    assert!(error.to_string().contains("cannot be decoded"), "{error}");
}

#[test]
fn a_camera_that_does_not_fit_is_refused() {
    let (original, index, workspace) = ground_truth();
    let mut removed = without(&original, index);
    let (width, height) = (
        removed.image_set.cameras[0].width,
        removed.image_set.cameras[0].height,
    );
    assert_eq!(
        refusal(&removed, &[add(NAME, Some(1))]),
        AddImagesError::UnknownCamera {
            name: NAME.to_string(),
            camera: 1,
            count: 1
        }
    );

    // A second camera of another size, named.
    let mut other = removed.image_set.cameras[0].clone();
    other.width = width + 2;
    removed.image_set.cameras.push(other);
    assert_eq!(
        refusal(&removed, &[add(NAME, Some(1))]),
        AddImagesError::CameraSize {
            name: NAME.to_string(),
            camera: 1,
            camera_size: (width + 2, height),
            photograph_size: (width, height),
        }
    );

    // Two cameras of the size and a name with no sequence: the caller
    // chooses.
    let cover = "other/cover.jpg";
    std::fs::create_dir_all(workspace.path().join("other")).unwrap();
    std::fs::copy(seoul_bull_dir().join(NAME), workspace.path().join(cover)).unwrap();
    let mut two = without(&original, index);
    let same = two.image_set.cameras[0].clone();
    two.image_set.cameras.push(same);
    assert_eq!(
        refusal(&two, &[add(cover, None)]),
        AddImagesError::AmbiguousCamera {
            name: cover.to_string(),
            cameras: vec![0, 1]
        }
    );

    // No camera of the size.
    let mut none = without(&original, index);
    none.image_set.cameras[0].width = width + 2;
    assert_eq!(
        refusal(&none, &[add(cover, None)]),
        AddImagesError::NoCameraOfSize {
            name: cover.to_string(),
            photograph_size: (width, height)
        }
    );
}

#[test]
fn a_cancelled_call_adds_nothing() {
    let (original, index, _workspace) = ground_truth();
    let removed = without(&original, index);
    let cancel = AtomicBool::new(true);
    assert_eq!(
        add_images(
            &removed,
            &[add(NAME, None)],
            &Progress::none().cancelled_by(&cancel)
        )
        .err(),
        Some(AddImagesError::Cancelled)
    );
}

#[test]
fn a_conversion_that_gives_no_readings_refuses_the_photograph() {
    let (original, index, _workspace) = ground_truth();
    let mut removed = without(&original, index);
    // The square root of -1 is NaN at every sample.
    removed.image_set.image_to_gray = Some(ImageToGray::from_gray_formula("-1 ** 0.5").unwrap());
    let error = refusal(&removed, &[add(NAME, None)]);
    assert!(
        matches!(&error, AddImagesError::Photograph { name, .. } if name == NAME),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("gives no image readings"),
        "{error}"
    );
}

/// Each refusal's message names what the caller needs to act on it.
#[test]
fn each_refusal_says_what_was_refused() {
    let name = || "f_01.jpg".to_string();
    for (error, parts) in [
        (AddImagesError::Rig, &["rig frames"][..]),
        (
            AddImagesError::ColourModel {
                reason: "camera 1 is out of range".into(),
            },
            &["colour model does not fit", "camera 1 is out of range"],
        ),
        (AddImagesError::NoWorkspace, &["no workspace directory"]),
        (
            AddImagesError::InvalidName {
                name: "../x.jpg".into(),
                reason: "it leaves the workspace".into(),
            },
            &["\"../x.jpg\"", "it leaves the workspace"],
        ),
        (
            AddImagesError::AlreadyPresent { name: name() },
            &["f_01.jpg is already an image"],
        ),
        (
            AddImagesError::Repeated { name: name() },
            &["f_01.jpg is given more than once"],
        ),
        (
            AddImagesError::UnknownCamera {
                name: name(),
                camera: 3,
                count: 2,
            },
            &["f_01.jpg", "camera 3 does not exist", "has 2 camera(s)"],
        ),
        (
            AddImagesError::CameraSize {
                name: name(),
                camera: 1,
                camera_size: (640, 480),
                photograph_size: (480, 640),
            },
            &["f_01.jpg", "is 480 x 640 pixels", "camera 1 is 640 x 480"],
        ),
        (
            AddImagesError::AmbiguousCamera {
                name: name(),
                cameras: vec![0, 2],
            },
            &["f_01.jpg", "cameras [0, 2]", "name the camera"],
        ),
        (
            AddImagesError::NoCameraOfSize {
                name: name(),
                photograph_size: (480, 640),
            },
            &["f_01.jpg", "no camera", "480 x 640 pixels"],
        ),
        (AddImagesError::Cancelled, &["cancelled"]),
    ] {
        let message = error.to_string();
        for part in parts {
            assert!(message.contains(part), "{message:?} lacks {part:?}");
        }
    }
}
