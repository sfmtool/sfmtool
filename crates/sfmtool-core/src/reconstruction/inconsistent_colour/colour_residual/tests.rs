// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residual on photographs of one colour each, where its value
//! follows from the definition by hand, on the calibrated demo scene, and on
//! `seoul_bull_sculpture`'s own photographs against a second implementation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use sfmtool_sfmr_format::{ColourCalibrationRecord, ViewDirectionTermFigures};

use super::*;
use crate::camera::sampler::test_pool;
use crate::numeric::splitmix64;
use crate::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, ColourModel, ImageColourRecord, ImageRecordStandardErrors,
    StoredColourModel,
};
use crate::reconstruction::inconsistent_colour::tests::{
    calibrated_only, demo, demo_pixels, painted, with_terms, Photographs, Pixels, FIGURES,
};
use crate::reconstruction::{view_direction_term_values, EditedReconstruction};

/// Rounding, in stops, of a residual whose value is worked out by hand: a
/// view's light goes through the stored encoding and back in `f32`.
const ROUNDING: f32 = 1e-4;

/// The stored value 186 decodes to about twice the light 137 does.
const DIM: u8 = 137;
const BRIGHT: u8 = 186;

/// By how many stops [`BRIGHT`] is brighter than [`DIM`].
fn step() -> f32 {
    let light = |v: u8| sfmtool_sfmr_format::colour_srgb_decode(f32::from(v));
    let step = (light(BRIGHT) / light(DIM)).log2();
    assert!((0.9..1.1).contains(&step), "{step}");
    step
}

/// `recon` with every image calibrated at the records `records`, whose
/// standard errors are `errors`, every camera with `vignetting`, and `record`
/// as the calibration's record, without a colour test or figures of
/// view-direction terms.
fn with_model(
    recon: &SfmrReconstruction,
    records: impl Fn(usize) -> (f32, [f32; 3]),
    errors: impl Fn(usize) -> [f32; 2],
    vignetting: CameraVignetting,
    record: &ColourCalibrationRecord,
) -> SfmrReconstruction {
    let images = recon.image_count();
    let cameras = recon.image_set.cameras.len();
    let model = ColourModel::new(
        (0..images)
            .map(|i| {
                let (exposure_offset, channel_offsets) = records(i);
                ImageColourRecord {
                    exposure_offset,
                    channel_offsets,
                    calibrated: true,
                }
            })
            .collect(),
        vec![vignetting; cameras],
        vec![CameraResponse::default(); cameras],
    )
    .unwrap();
    let errors = (0..images)
        .map(|i| {
            let [exposure_offset_stops, channel_offset_stops] = errors(i);
            ImageRecordStandardErrors {
                exposure_offset_stops,
                channel_offset_stops,
            }
        })
        .collect();
    let record = ColourCalibrationRecord {
        image_connected_sets: vec![0; images],
        view_direction_term: None,
        colour_test: None,
        ..record.clone()
    };
    recon
        .with_colour_model(StoredColourModel::new(model, errors, Some(record)).unwrap())
        .unwrap()
}

fn demo_record() -> &'static ColourCalibrationRecord {
    demo().colour_model().calibration().unwrap()
}

/// The demo scene's first three five-view points, whose views `5 p` to
/// `5 p + 4` are in images 0 to 4, under a model that changes nothing.
fn plain() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| {
        let first: Vec<bool> = (0..demo().point_count()).map(|p| p < 3).collect();
        with_model(
            &demo().filter_points_by_mask(&first),
            |_| (0.0, [0.0; 3]),
            |_| [0.0; 2],
            CameraVignetting::default(),
            demo_record(),
        )
    })
}

/// The demo scene's photographs, each filled with one colour.
fn coloured(values: [[u8; 3]; 5]) -> Vec<Pixels> {
    (demo_pixels().into_iter().zip(values))
        .map(|((w, h, data), value)| (w, h, value.repeat(data.len() / 3)))
        .collect()
}

/// The demo scene's photographs, each filled with one grey value.
fn filled(values: [u8; 5]) -> Vec<Pixels> {
    coloured(values.map(|value| [value; 3]))
}

fn read_points(
    recon: &SfmrReconstruction,
    pixels: &[Pixels],
    points: Option<&[u32]>,
) -> Vec<ObservationColourResidual> {
    let photographs = Photographs::new(recon, pixels);
    colour_residuals_at_views(
        recon,
        &photographs.views(),
        points,
        test_pool(),
        &Progress::none(),
    )
    .unwrap()
}

/// The residuals of point 0's five views.
fn read_first(recon: &SfmrReconstruction, pixels: &[Pixels]) -> Vec<ColourResidual> {
    read_points(recon, pixels, Some(&[0]))
        .iter()
        .map(|o| o.residual.unwrap())
        .collect()
}

#[track_caller]
fn assert_near(value: f32, expected: f32) {
    assert!(
        (value - expected).abs() <= ROUNDING,
        "{value} is not {expected}"
    );
}

/// Point 0's patch and views, all `in`, from `views`.
fn first_point<'a>(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'a>>],
) -> (OrientedPatch, Vec<ColourResidualView<'a>>) {
    let patch = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap()
        .patches[0]
        .clone();
    let keypoints = recon.keypoints_xy().unwrap();
    let views = (0..5)
        .map(|j| ColourResidualView {
            image: j as u32,
            view: views[j],
            keypoint: Some([0, 1].map(|axis| f64::from(keypoints[[j, axis]]))),
            is_in: true,
        })
        .collect();
    (patch, views)
}

// ---- Values worked out by hand ----

#[test]
fn a_brighter_view_is_off_by_its_stops_less_what_it_moves_its_point_s_level() {
    let k = step();
    let pixels = filled([BRIGHT, DIM, DIM, DIM, DIM]);
    // Of five views one does not move a median: x is k and 0, s is 0.
    let five = read_first(plain(), &pixels);
    for (j, r) in five.iter().enumerate() {
        let expected = if j == 0 { k } else { 0.0 };
        for r in r.stops_rgb {
            assert_near(r, expected);
        }
        assert_near(r.level_stops, expected);
        assert_near(r.chroma_stops, 0.0);
        assert_eq!((r.read_texels, r.view_count), (24 * 24, 5));
    }
    // Of two views the median M of the light is their mean, which cancels in
    // the residual, and the level is the mean of the two x: each view is off
    // by half of k.
    let two = calibrated_only(plain(), [true, true, false, false, false]);
    let two = read_points(&two, &pixels, Some(&[0]));
    for (j, expected) in [(0, 0.5 * k), (1, -0.5 * k)] {
        let r = two[j].residual.unwrap();
        assert_near(r.level_stops, expected);
        assert_eq!(r.view_count, 2);
    }
    // Of four views with two of them brighter, both medians lie between the
    // pairs, so each view is off by half of k again.
    let four = calibrated_only(plain(), [true, true, true, true, false]);
    let four = read_points(&four, &filled([BRIGHT, BRIGHT, DIM, DIM, DIM]), Some(&[0]));
    for (j, expected) in [0.5, 0.5, -0.5, -0.5].into_iter().enumerate() {
        assert_near(four[j].residual.unwrap().level_stops, expected * k);
    }
}

#[test]
fn a_shift_of_the_channels_against_each_other_is_chroma_and_not_level() {
    // The same photographs, with image 0's record saying it stores red 0.3
    // stops brighter and green and blue darker than the others: in the
    // common colour space it is off by the opposite, and its mean by nothing.
    let offsets = [0.3_f32, -0.1, -0.2];
    let recon = with_model(
        plain(),
        |i| (0.0, if i == 0 { offsets } else { [0.0; 3] }),
        |_| [0.0; 2],
        CameraVignetting::default(),
        demo_record(),
    );
    let read = read_first(&recon, &filled([DIM; 5]));
    for (r, offset) in read[0].stops_rgb.into_iter().zip(offsets) {
        assert_near(r, -offset);
    }
    assert_near(read[0].level_stops, 0.0);
    assert_near(read[0].chroma_stops, (0.14_f32 / 3.0).sqrt());
    for r in &read[1..] {
        assert_near(r.level_stops, 0.0);
        assert_near(r.chroma_stops, 0.0);
    }
}

#[test]
fn a_point_s_term_is_taken_off_each_view_at_its_own_direction() {
    // Every photograph shows the same light, so a view is off by what the
    // point's term says of its direction, against the median of the views'.
    let b = [0.5, -0.4, 0.3];
    let recon = with_terms(plain(), FIGURES, b, &[1, 2]);
    let pixels = filled([DIM; 5]);
    let read = read_points(&recon, &pixels, Some(&[0, 1]));
    let edited = EditedReconstruction::new(std::sync::Arc::new(recon.clone()));
    let intrinsics = recon.image_set.all_image_intrinsics();
    let values =
        view_direction_term_values(&recon.image_set, &intrinsics, &edited.point(0).unwrap());
    let stops: Vec<f32> = (values.unwrap().iter())
        .map(|value| value.unwrap().stops as f32)
        .collect();
    let mut sorted = stops.clone();
    sorted.sort_by(f32::total_cmp);
    assert!(sorted[4] - sorted[0] > 0.1, "{stops:?}");
    for (o, stops) in read[..5].iter().zip(&stops) {
        let r = o.residual.unwrap();
        for r in r.stops_rgb {
            assert_near(r, sorted[2] - stops);
        }
        // Nothing but the leftover: no record error, no spread of texels.
        assert_near(r.level_uncertainty_stops, FIGURES.leftover_stops);
    }
    // Point 1 of the same reconstruction has no term.
    for o in &read[5..] {
        let r = o.residual.unwrap();
        assert_near(r.level_stops, 0.0);
        assert_near(
            r.level_uncertainty_stops,
            FIGURES.leftover_without_term_stops,
        );
    }
}

#[test]
fn an_out_view_is_compared_with_the_in_views_and_changes_none_of_them() {
    let k = step();
    let recon = plain();
    let reader = ColourResidualReader::new(recon).unwrap();
    let read = |pixels: &[Pixels], images: &[usize], out: &[usize]| {
        let photographs = Photographs::new(recon, pixels);
        let (patch, views) = first_point(recon, &photographs.views());
        let views: Vec<_> = images
            .iter()
            .map(|&j| ColourResidualView {
                is_in: !out.contains(&j),
                ..views[j]
            })
            .collect();
        reader
            .read(&patch, None, None, &views, test_pool(), &Progress::none())
            .unwrap()
    };
    // Against two views it is not among, a view is off by all of k, and they
    // by nothing. `in`, it would be off by k less the pull of three medians.
    let pixels = filled([BRIGHT, DIM, DIM, DIM, DIM]);
    let two = read(&pixels, &[1, 0, 2], &[0]);
    for (residual, expected) in two.iter().zip([0.0, k, 0.0]) {
        let r = residual.unwrap();
        assert_near(r.level_stops, expected);
        assert_eq!(r.view_count, 2);
    }
    // On the scene's own photographs the `in` views read as they do with the
    // `out` one not there at all.
    let pixels = demo_pixels();
    let with = read(&pixels, &[0, 1, 2, 3], &[1]);
    let without = read(&pixels, &[0, 2, 3], &[]);
    assert_eq!([with[0], with[2], with[3]], without[..]);
    assert_ne!(with, read(&pixels, &[0, 1, 2, 3], &[]));
    // One `in` view is nothing to compare with.
    let few = Err(NoColourResidualReason::TooFewCalibratedViews);
    assert_eq!(read(&pixels, &[0, 1], &[1]), [few; 2]);
}

#[test]
fn a_clipped_pixel_s_texels_are_not_read() {
    // A white block over most of view 0's tile but its left side. The texels
    // left are read, and the view is off by nothing: read, the block would
    // make the median of the view's ratios that of white.
    let recon = plain();
    let keypoints = recon.keypoints_xy().unwrap();
    let (x, y) = (keypoints[[0, 0]] as i64, keypoints[[0, 1]] as i64);
    let pixels = painted(&filled([DIM; 5]), 0, x - 3, y - 100, 200, 255);
    let read = read_first(recon, &pixels);
    let texels = 24 * 24;
    assert!(
        (1..texels / 2).contains(&read[0].read_texels),
        "{}",
        read[0].read_texels
    );
    for (j, r) in read.iter().enumerate() {
        assert_near(r.level_stops, 0.0);
        assert!(j == 0 || r.read_texels == texels);
    }
}

#[test]
fn a_texel_with_a_channel_at_zero_is_read_in_its_other_channels() {
    // View 0 is brighter in red and green, and black in blue, over most of
    // its tile, and like the others on the left side. Red and green are read
    // on the whole tile, so their median is the block's. Blue is read on the
    // left side alone, where it is off by nothing: a zero read as a dark
    // value would make the median of its ratios that of the block.
    let k = step();
    let recon = plain();
    let keypoints = recon.keypoints_xy().unwrap();
    let (x, y) = (keypoints[[0, 0]] as i64, keypoints[[0, 1]] as i64);
    let mut pixels = painted(&filled([DIM; 5]), 0, x - 3, y - 100, 200, 0);
    for pixel in pixels[0].2.as_chunks_mut::<3>().0 {
        if *pixel == [0; 3] {
            *pixel = [BRIGHT, BRIGHT, 0];
        }
    }
    for (j, r) in read_first(recon, &pixels).iter().enumerate() {
        let expected = if j == 0 { [k, k, 0.0] } else { [0.0; 3] };
        for (r, expected) in r.stops_rgb.into_iter().zip(expected) {
            assert_near(r, expected);
        }
        assert_eq!((r.read_texels, r.view_count), (24 * 24, 5));
    }
}

#[test]
fn a_view_with_no_light_in_a_channel_has_no_residual_and_is_in_the_others_levels() {
    let k = step();
    let recon = plain();
    let read = |values| -> Vec<Result<ColourResidual, NoColourResidualReason>> {
        read_points(recon, &coloured(values), Some(&[0]))
            .iter()
            .map(|o| o.residual)
            .collect()
    };
    let none = Err(NoColourResidualReason::NoTexelRead);
    #[track_caller]
    fn assert_rgb(read: Result<ColourResidual, NoColourResidualReason>, expected: [f32; 3]) {
        let r = read.unwrap();
        for (r, expected) in r.stops_rgb.into_iter().zip(expected) {
            assert_near(r, expected);
        }
        assert_near(r.level_stops, expected.iter().sum::<f32>() / 3.0);
    }

    // View 1 is black in blue. Its red is one of three bright ones among
    // five, so red's median is bright; without it two of four would be, and
    // each view off by half of k.
    let (d, b) = (DIM, BRIGHT);
    let one = read([[b, d, d], [b, d, 0], [b, d, d], [d, d, d], [d, d, d]]);
    assert_eq!(one[1], none);
    for (j, red) in [(0, 0.0), (2, 0.0), (3, -k), (4, -k)] {
        assert_rgb(one[j], [red, 0.0, 0.0]);
        // Blue's level is over four views, red's and green's over five.
        assert_eq!(one[j].unwrap().view_count, 4);
    }

    // Three of the five views are black in blue, so the middle of the five
    // lights there is zero. Blue's median is over the two that hold light.
    let middle = read([[d, d, b], [d, d, d], [d, d, 0], [d, d, 0], [d, d, 0]]);
    assert_rgb(middle[0], [0.0, 0.0, 0.5 * k]);
    assert_rgb(middle[1], [0.0, 0.0, -0.5 * k]);
    assert_eq!(middle[0].unwrap().view_count, 2);
    assert_eq!(middle[2..], [none; 3]);

    // Blue in one view alone has nothing to be compared with.
    let alone = read([[d, d, d], [d, d, 0], [d, d, 0], [d, d, 0], [d, d, 0]]);
    assert_eq!(alone, [none; 5]);

    // A view black in every channel is in no median and no level.
    let black = read([[b; 3], [0; 3], [d; 3], [d; 3], [0; 3]]);
    assert_eq!([black[1], black[4]], [none; 2]);
    for (j, expected) in [(0, k), (2, 0.0), (3, 0.0)] {
        assert_rgb(black[j], [expected; 3]);
        assert_eq!(black[j].unwrap().view_count, 3);
    }

    // Each of three `in` views is black in another channel, so none has a
    // residual, and an `out` view is still compared with the two that hold
    // light in each.
    let pixels = coloured([[b; 3], [d, d, 0], [d, 0, d], [0, d, d], [d; 3]]);
    let photographs = Photographs::new(recon, &pixels);
    let (patch, mut views) = first_point(recon, &photographs.views());
    views[0].is_in = false;
    let reader = ColourResidualReader::new(recon).unwrap();
    let out = reader
        .read(
            &patch,
            None,
            None,
            &views[..4],
            test_pool(),
            &Progress::none(),
        )
        .unwrap();
    assert_rgb(out[0], [k; 3]);
    assert_eq!(out[0].unwrap().view_count, 2);
    assert_eq!(out[1..], [none; 3]);
}

#[test]
fn a_measured_surface_is_read_at_its_included_texels() {
    // The right half of the field is off the surface.
    let recon = plain();
    let codes: Vec<i8> = (0..24 * 24)
        .map(|t| if t % 24 < 12 { 0 } else { -128 })
        .collect();
    let surface = PatchSurfaceHeights::from_codes(&codes, 24).unwrap();
    let photographs = Photographs::new(recon, &demo_pixels());
    let (patch, views) = first_point(recon, &photographs.views());
    let reader = ColourResidualReader::new(recon).unwrap();
    let read = |surface: &PatchSurfaceHeights| {
        reader.read(
            &patch,
            Some(surface),
            None,
            &views,
            test_pool(),
            &Progress::none(),
        )
    };
    for residual in read(&surface).unwrap() {
        assert_eq!(residual.unwrap().read_texels, 12 * 24);
    }
    let coarse = PatchSurfaceHeights::from_codes(&[0; 4], 2).unwrap();
    assert!(matches!(
        read(&coarse),
        Err(ColourResidualError::SurfaceResolution {
            surface: 2,
            tiles: 24
        })
    ));
}

#[test]
fn a_point_at_infinity_has_residuals_and_no_term() {
    // Point 2 goes to infinity along its ray from image 0, its patch as wide
    // from there as it was, and the other points have a term.
    let far = 2;
    let mut recon = plain().clone_for_edit();
    let center = recon.image_set.images[0].camera_center();
    let set = &mut recon.point_set;
    let ray = set.points[far].position - center;
    set.points[far].position = nalgebra::Point3::from(ray.normalize());
    set.points[far].w = 0.0;
    for column in [&mut set.patch_u_halfvec_xyz, &mut set.patch_v_halfvec_xyz] {
        for value in column.as_mut().unwrap().row_mut(far) {
            *value /= ray.norm() as f32;
        }
    }
    recon.rebuild_derived_fields();
    let recon = with_terms(&recon, FIGURES, [0.5, 0.0, 0.0], &[far]);
    let k = step();
    let pixels = filled([BRIGHT, DIM, DIM, DIM, DIM]);
    let read = read_points(&recon, &pixels, Some(&[far as u32]));
    assert_eq!(read.len(), 5);
    for (j, o) in read.iter().enumerate() {
        let r = o.residual.unwrap();
        assert_near(r.level_stops, if j == 0 { k } else { 0.0 });
        assert_near(
            r.level_uncertainty_stops,
            FIGURES.leftover_without_term_stops,
        );
    }
    // A term given for it is not used, neither in the value nor in what is
    // stated of it.
    let photographs = Photographs::new(&recon, &pixels);
    let (mut patch, views) = first_point(&recon, &photographs.views());
    let reader = ColourResidualReader::new(&recon).unwrap();
    patch.w = 0.0;
    patch.center = recon.point_set.points[far].position;
    let of = |term| {
        reader
            .read(&patch, None, term, &views, test_pool(), &Progress::none())
            .unwrap()
    };
    assert!(of(None).iter().all(Result::is_ok));
    assert_eq!(of(Some([0.5, 0.0, 0.0])), of(None));
}

// ---- Views with no residual, and errors ----

#[test]
fn a_view_with_no_residual_says_which_reason_holds() {
    use NoColourResidualReason::*;
    let pixels = demo_pixels();
    let reasons = |read: Vec<ObservationColourResidual>| -> Vec<Option<NoColourResidualReason>> {
        read.iter().map(|o| o.residual.err()).collect()
    };
    let calibrated = |images| calibrated_only(plain(), images);

    let recon = calibrated([true, false, true, true, true]);
    assert_eq!(
        reasons(read_points(&recon, &pixels, Some(&[0]))),
        [None, Some(ImageNotCalibrated), None, None, None]
    );
    let recon = calibrated([true, false, false, false, false]);
    let mut expected = [Some(ImageNotCalibrated); 5];
    expected[0] = Some(TooFewCalibratedViews);
    assert_eq!(reasons(read_points(&recon, &pixels, Some(&[0]))), expected);

    // Image 1 has no photograph, and image 2's is not of its camera's size.
    let photographs = Photographs::new(plain(), &pixels);
    let mut small = pixels.clone();
    small[2] = (8, 8, vec![DIM; 8 * 8 * 3]);
    let small = Photographs::new(plain(), &small);
    let mut views = photographs.views();
    views[1] = None;
    views[2] = small.views()[2];
    let read =
        colour_residuals_at_views(plain(), &views, Some(&[0]), test_pool(), &Progress::none())
            .unwrap();
    assert_eq!(
        reasons(read),
        [None, Some(NoPhotograph), Some(NoPhotograph), None, None]
    );

    // A point whose frame is not stored, whose neighbour's is.
    let mut recon = plain().clone_for_edit();
    let u = recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap();
    u.row_mut(1).fill(0.0);
    let read = read_points(&recon, &pixels, Some(&[1, 0]));
    assert_eq!(reasons(read), [[Some(NoPatch); 5], [None; 5]].concat());

    // White is clipped at every pixel, and black has no light to compare.
    let read = read_points(plain(), &filled([DIM, 255, DIM, 0, DIM]), Some(&[0]));
    assert_eq!(
        reasons(read),
        [None, Some(NoTexelRead), None, Some(NoTexelRead), None]
    );
}

#[test]
fn input_the_residuals_cannot_be_read_from_is_an_error() {
    let photographs = Photographs::new(plain(), &demo_pixels());
    let views = photographs.views();
    let read = |recon: &SfmrReconstruction,
                views: &[Option<ProjectedImage<'_>>],
                points: Option<&[u32]>,
                progress: &Progress<'_>| {
        colour_residuals_at_views(recon, views, points, test_pool(), progress).unwrap_err()
    };
    let none = Progress::none();
    assert!(matches!(
        read(plain(), &views[..4], None, &none),
        ColourResidualError::ViewCount {
            views: 4,
            images: 5
        }
    ));
    let error = read(plain(), &views, Some(&[0, 3]), &none);
    assert_eq!(
        error.to_string(),
        "colour residuals: point 3 was asked for but the reconstruction has 3 points"
    );
    let uncalibrated = calibrated_only(plain(), [false; 5]);
    assert!(matches!(
        read(&uncalibrated, &views, None, &none),
        ColourResidualError::NotCalibrated
    ));
    assert!(matches!(
        ColourResidualReader::new(&uncalibrated),
        Err(ColourResidualError::NotCalibrated)
    ));
    let mut no_keypoints = plain().clone();
    no_keypoints.point_set.keypoints_xy = None;
    assert!(matches!(
        read(&no_keypoints, &views, None, &none),
        ColourResidualError::NoInlineKeypoints
    ));
    let mut torn = plain().clone_for_edit();
    torn.point_set.patch_v_halfvec_xyz = None;
    assert!(matches!(
        read(&torn, &views, None, &none),
        ColourResidualError::PatchFrames(_)
    ));
    let flag = AtomicBool::new(false);
    flag.store(true, Ordering::Relaxed);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert!(matches!(
        read(plain(), &views, None, &cancelled),
        ColourResidualError::Cancelled
    ));
}

/// One point's read stops at a view once it is cancelled, over photographs in
/// memory, whose tiles are read without looking for a cancel.
#[test]
fn a_cancelled_read_of_one_point_reads_no_view() {
    let photographs = Photographs::new(plain(), &demo_pixels());
    let views = photographs.views();
    let keypoints = plain().keypoints_xy().unwrap();
    let cloud = PatchCloud::from_stored_patch_frames(plain()).unwrap();
    let patch = &cloud.unwrap().patches[0];
    let of_point: Vec<ColourResidualView<'_>> = (0..views.len())
        .map(|row| ColourResidualView {
            image: row as u32,
            view: views[row],
            keypoint: Some([0, 1].map(|axis| f64::from(keypoints[[row, axis]]))),
            is_in: true,
        })
        .collect();
    let reader = ColourResidualReader::new(plain()).unwrap();
    let read =
        |progress: &Progress<'_>| reader.read(patch, None, None, &of_point, test_pool(), progress);
    assert!(read(&Progress::none()).unwrap().iter().all(Result::is_ok));
    let flag = AtomicBool::new(true);
    assert!(matches!(
        read(&Progress::none().cancelled_by(&flag)),
        Err(ColourResidualError::Cancelled)
    ));
}

// ---- The calibrated demo scene ----

#[test]
fn the_residuals_of_a_scene_the_model_describes_are_within_their_uncertainty() {
    let read = read_points(demo(), &demo_pixels(), None);
    // With no points named, entry `i` is observation `i`.
    let tracks = &demo().point_set.tracks;
    assert_eq!(read.len(), tracks.len());
    for (i, (o, track)) in read.iter().zip(tracks).enumerate() {
        assert_eq!((o.observation as usize, o.image), (i, track.image_index));
        assert_eq!(o.point as usize, i / 5);
    }
    // The scene's photographs differ from what the model says by less than a
    // hundredth of a stop, in the calibration's figures. Its views are
    // rendered with no noise but the rounding of a stored value, so most are
    // off by far less than is stated: 19 in 20 by less than the uncertainty,
    // and half by less than a tenth of it.
    type Figure = fn(&ColourResidual) -> [f32; 2];
    let figures: [(&str, Figure); 2] = [
        ("level", |r| {
            [r.level_stops.abs(), r.level_uncertainty_stops]
        }),
        ("chroma", |r| [r.chroma_stops, r.chroma_uncertainty_stops]),
    ];
    for (of, figure) in figures {
        let ratios: Vec<f32> = (read.iter())
            .map(|o| {
                let [size, uncertainty] = figure(&o.residual.unwrap());
                assert!(uncertainty < 0.01, "{of}: {uncertainty}");
                size / uncertainty
            })
            .collect();
        let within = ratios.iter().filter(|&&ratio| ratio < 1.0).count();
        assert!(within * 20 >= ratios.len() * 19, "{of}: {within} within");
        assert!(median(&ratios) < 0.1, "{of}: {}", median(&ratios));
    }
}

#[test]
fn views_off_by_errors_of_the_stated_size_have_residuals_of_about_that_size() {
    // The same photographs, each image's record off by a drawn error whose
    // variance is what is stated of a view: the squared leftover and the
    // record's own squared standard error, in the exposure or in the
    // channels.
    let record = demo_record();
    let kappa_x2 = record.held_out_view_spread_chromatic_stops.unwrap().powi(2)
        / (1.0 + record.held_out_record_variance_ratio_chromatic.unwrap());
    let (sigma_t, sigma_x) = (0.1_f32, 0.05_f32);
    let eta = FIGURES.leftover_without_term_stops;
    let level_sd = (eta * eta + sigma_t * sigma_t).sqrt();
    let chroma_sd = (kappa_x2 + sigma_x * sigma_x).sqrt();
    let mut state = 11;
    let mut normal = || -> f32 {
        let mut unit = || (splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
        let (radius, angle) = ((1.0 - unit()).ln(), std::f64::consts::TAU * unit());
        ((-2.0 * radius).sqrt() * angle.cos()) as f32
    };
    let photographs = Photographs::new(plain(), &filled([DIM; 5]));
    let views = photographs.views();
    let draws = 60;
    let mut size_of = |errors_in: &str| -> f32 {
        let (exposure, channels) = match errors_in {
            "level" => (level_sd, 0.0),
            _ => (0.0, chroma_sd),
        };
        let mut squares = 0.0_f32;
        for _ in 0..draws {
            let records: Vec<(f32, [f32; 3])> = (0..5)
                .map(|_| {
                    let drawn = [(); 3].map(|()| normal());
                    let mean = drawn.iter().sum::<f32>() / 3.0;
                    // Less their mean, three values keep two thirds of their
                    // variance.
                    let offsets = drawn.map(|v| (v - mean) * channels * 1.5_f32.sqrt());
                    (exposure * normal(), offsets)
                })
                .collect();
            let recon = with_model(
                plain(),
                |i| records[i],
                |_| [sigma_t, sigma_x],
                CameraVignetting::default(),
                record,
            );
            // Point 0 has no term; the others' is there for the figures.
            let recon = with_terms(&recon, FIGURES, [0.0; 3], &[0]);
            let read = colour_residuals_at_views(
                &recon,
                &views,
                Some(&[0]),
                test_pool(),
                &Progress::none(),
            );
            for o in read.unwrap() {
                let r = o.residual.unwrap();
                assert_near(r.level_uncertainty_stops, level_sd);
                assert_near(r.chroma_uncertainty_stops, chroma_sd);
                squares += match errors_in {
                    "level" => r.level_stops / r.level_uncertainty_stops,
                    _ => r.chroma_stops / r.chroma_uncertainty_stops,
                }
                .powi(2);
            }
        }
        (squares / (5 * draws) as f32).sqrt()
    };
    // A value less the median of five, itself among them, has the variance
    // `1 + 0.287 - 2/5` of one value, for normal values: a root mean square
    // of 0.94 of the stated size. The chroma's is 0.93, since the three
    // channels' medians need not sum to zero. About 260 of the 300 residuals are free,
    // so their root mean square is off by 4% of itself at one standard
    // error, and 13% is three.
    let expected = (1.0 + crate::numeric::median_variance(5) - 0.4).sqrt();
    assert!((expected - 0.94).abs() < 0.01, "{expected}");
    for errors_in in ["level", "chroma"] {
        let size = size_of(errors_in);
        assert!(
            (size / expected - 1.0).abs() < 0.13,
            "{errors_in}: {size}, not about {expected}"
        );
    }
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let points: Vec<u32> = (0..12).collect();
    let photographs = Photographs::new(demo(), &demo_pixels());
    let read_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            colour_residuals_at_views(
                demo(),
                &photographs.views(),
                Some(&points),
                test_pool(),
                &Progress::none(),
            )
            .unwrap()
        })
    };
    let one = read_on(1);
    assert_eq!(one.len(), 60);
    assert_eq!(one, read_on(4));
}

// ---- seoul_bull against a second implementation ----

/// The figures the second implementation states its uncertainties from.
const SEOUL_FIGURES: ViewDirectionTermFigures = ViewDirectionTermFigures {
    leftover_stops: 0.04,
    leftover_without_term_stops: 0.09,
    ..FIGURES
};

/// The middle of `values`, or the mean of the two middle ones.
fn middle(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    let n = values.len();
    0.5 * (values[(n - 1) / 2] + values[n / 2])
}

/// Per view and texel, a view's light in each channel, where it is read.
type Lights = Vec<Vec<Option<[f64; 3]>>>;

/// `x_j` of each view: the middle, over the texels where `of` reads light
/// above zero in at least two views, of the log2 ratio of what it reads of
/// the view's light to the middle of theirs; with the spread of the ratios
/// about it and their count.
fn ratios(lights: &Lights, of: impl Fn([f64; 3]) -> f64) -> Vec<(f64, f64, usize)> {
    let mut ratios = vec![Vec::new(); lights.len()];
    for t in 0..lights[0].len() {
        let here: Vec<(usize, f64)> = (0..lights.len())
            .filter_map(|j| Some((j, of(lights[j][t]?))))
            .filter(|&(_, l)| l > 0.0)
            .collect();
        if here.len() >= 2 {
            let m = middle(&here.iter().map(|&(_, l)| l).collect::<Vec<_>>());
            for (j, l) in here {
                ratios[j].push((l / m).log2());
            }
        }
    }
    (ratios.iter())
        .map(|ratios| {
            let x = middle(ratios);
            let deviations: Vec<f64> = ratios.iter().map(|v| (v - x).abs()).collect();
            (x, 1.4826 * middle(&deviations), ratios.len())
        })
        .collect()
}

#[test]
fn residuals_of_photographs_on_disk_are_those_of_a_second_implementation() {
    // seoul_bull's photographs under records and a vignetting curve of the
    // sizes a calibration finds, with a term on every other point.
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let dir = tempfile::TempDir::new().unwrap();
    let name = "seoul_bull_sculpture_ground_truth_v01.sfmr";
    for file in [name, ".sfm-workspace.json"] {
        std::fs::copy(source.join(file), dir.path().join(file)).unwrap();
    }
    let recon = SfmrReconstruction::load(&dir.path().join(name), &Progress::none()).unwrap();
    let count = recon.point_set.observation_offsets.clone();
    let views_of = |p: usize| count[p + 1] - count[p];
    // Three points of few views, two of them with a term, and one image of
    // theirs without its photograph.
    let points: Vec<u32> = (0..recon.point_count())
        .filter(|&p| (4..=6).contains(&views_of(p)))
        .map(|p| p as u32)
        .take(3)
        .collect();
    let without = points[1] as usize;
    let record = ColourCalibrationRecord {
        held_out_view_spread_common_stops: Some(0.12),
        held_out_view_spread_chromatic_stops: Some(0.1),
        held_out_record_variance_ratio_common: Some(0.5),
        held_out_record_variance_ratio_chromatic: Some(0.4),
        ..demo_record().clone()
    };
    let recon = with_model(
        &recon,
        |i| (0.03 * (i as f32 - 8.0), [0.02, -0.03, 0.01]),
        |i| [0.01 + 0.001 * i as f32, 0.02],
        CameraVignetting {
            coefficients_rgb: [[-0.3, 0.1, 0.0], [-0.25, 0.1, 0.0], [-0.2, 0.05, 0.0]],
            covered_radius: 0.9,
        },
        &record,
    );
    let b = [0.6, -0.5, 0.4];
    let no_term: Vec<usize> = (0..recon.point_count())
        .filter(|&p| p == without || !points.contains(&(p as u32)))
        .collect();
    let recon = with_terms(&recon, SEOUL_FIGURES, b, &no_term);
    let set = &recon.point_set;
    let rows =
        |p: u32| set.observation_offsets[p as usize]..set.observation_offsets[p as usize + 1];
    let missing = set.tracks[rows(points[0]).start].image_index;
    for (i, image) in recon.image_set.images.iter().enumerate() {
        if i != missing as usize {
            std::fs::copy(source.join(&image.name), dir.path().join(&image.name)).unwrap();
        }
    }
    let cache = PhotographCache::new(Default::default());
    let read = colour_residuals(
        &recon,
        &cache,
        Some(&points),
        test_pool(),
        &Progress::none(),
    )
    .unwrap();

    let wanted = vec![true; recon.image_count()];
    let photographs = read_photographs(&recon, &cache, Some(&wanted), &Progress::none()).unwrap();
    let views = photographs.available_views();
    assert!(views[missing as usize].is_none());
    let edited = EditedReconstruction::new(std::sync::Arc::new(recon.clone()));
    let intrinsics = recon.image_set.all_image_intrinsics();
    let kappa_x2 = 0.1_f64.powi(2) / 1.4;
    let mut entries = read.iter();
    let mut most_noise2 = 0.0_f64;
    for &p in &points {
        let point = edited.point(p).unwrap();
        let terms = view_direction_term_values(&recon.image_set, &intrinsics, &point);
        assert_eq!(terms.is_none(), p as usize == without);
        let patch = point.patch_frame().unwrap();
        // Each view with a photograph: its place in the track, its light and
        // what the term predicts for it.
        let mut of_point = Vec::new();
        let mut lights: Lights = Vec::new();
        for (j, row) in rows(p).enumerate() {
            let image = set.tracks[row].image_index as usize;
            let Some(view) = &views[image] else {
                continue;
            };
            let how = ViewRead {
                resolution: 24,
                sampler: SamplerChoice::default(),
                pool: test_pool(),
            };
            let keypoint = recon.keypoints_xy().unwrap().row(row).mapv(f64::from);
            let record = recon.colour_model().model().photograph_record(
                image,
                recon.image_set.images[image].camera_index as usize,
                view.camera.width,
                view.camera.height,
            );
            let Ok(view) = read_view(
                &patch,
                None,
                row,
                view,
                Some([keypoint[0], keypoint[1]]),
                &record.unwrap(),
                RecordVariance::default(),
                &how,
                &Progress::none(),
            ) else {
                panic!("view {row} was not read");
            };
            let light = (view.read.iter().zip(&view.encoded))
                .map(|(&read, e)| {
                    read.then(|| e.map(|e| f64::from(sfmtool_sfmr_format::colour_srgb_decode(e))))
                })
                .collect();
            lights.push(light);
            let predicted = terms.as_ref().map_or(0.0, |terms| terms[j].unwrap().stops);
            of_point.push((j, image, predicted));
        }
        let x = [0, 1, 2].map(|c| ratios(&lights, |l| l[c]));
        let summed = ratios(&lights, |l| l.iter().sum());
        let expected: Vec<[f64; 3]> = (0..of_point.len())
            .map(|k| [0, 1, 2].map(|c| x[c][k].0 - of_point[k].2))
            .collect();
        let s = [0, 1, 2].map(|c| middle(&expected.iter().map(|v| v[c]).collect::<Vec<_>>()));
        let mut spread = 0.0_f64;
        for j in 0..rows(p).len() {
            let o = entries.next().unwrap();
            assert_eq!((o.point, o.observation as usize), (p, rows(p).start + j));
            let Some(k) = of_point.iter().position(|&(of, ..)| of == j) else {
                assert_eq!(o.image, missing);
                assert_eq!(o.residual, Err(NoColourResidualReason::NoPhotograph));
                continue;
            };
            let r = o.residual.unwrap();
            for c in 0..3 {
                assert_near(r.stops_rgb[c], (expected[k][c] - s[c]) as f32);
                spread = spread.max((expected[k][c] - s[c]).abs());
            }
            let level = (0..3).map(|c| expected[k][c] - s[c]).sum::<f64>() / 3.0;
            let chroma2 = (0..3)
                .map(|c| (expected[k][c] - s[c] - level).powi(2))
                .sum::<f64>()
                / 3.0;
            assert_near(r.level_stops, level as f32);
            assert_near(r.chroma_stops, chroma2.sqrt() as f32);
            let (_, texel_spread, n) = summed[k];
            assert_eq!(
                (r.read_texels as usize, r.view_count as usize),
                (n, of_point.len())
            );
            let eta = if p as usize == without { 0.09 } else { 0.04 };
            let sigma_t = 0.01 + 0.001 * of_point[k].1 as f64;
            let noise2 = 1.5 * texel_spread * texel_spread / n as f64;
            most_noise2 = most_noise2.max(noise2);
            assert_near(
                r.level_uncertainty_stops,
                (eta * eta + sigma_t * sigma_t + noise2).sqrt() as f32,
            );
            assert_near(
                r.chroma_uncertainty_stops,
                (kappa_x2 + 0.02 * 0.02).sqrt() as f32,
            );
        }
        assert!(spread > 0.02, "the views of point {p} do not differ");
    }
    assert!(entries.next().is_none());
    // The noise of the readings is a part of the uncertainty that shows.
    assert!(most_noise2 > 2e-5, "{most_noise2}");

    // With no figures of view-direction terms, the common view spread stands
    // in place of the leftover and of the reading's noise, and a standard
    // error that is not known counts as none.
    let unknown = f32::NAN;
    let bare = with_model(
        plain(),
        |_| (0.0, [0.0; 3]),
        |_| [unknown; 2],
        CameraVignetting::default(),
        &record,
    );
    let common2 = 0.12_f64.powi(2) / 1.5;
    for r in read_first(&bare, &demo_pixels()) {
        assert_near(r.level_uncertainty_stops, common2.sqrt() as f32);
        assert_near(r.chroma_uncertainty_stops, kappa_x2.sqrt() as f32);
    }
}
