// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour rule of the masked-plane normal's visibility bits, on the demo
//! scene's five-view points with a block of one photograph tinted: a view of
//! an image the colour model calibrates has its bits cleared where the colour
//! test of clearing inconsistent colour flags it, a view of an image that is
//! not calibrated keeps the cell-shift rule, and the stored bitmap's
//! reference view is judged on the geometry alone.
//!
//! The block is a tint, not a grey square. The surface's texels are decided
//! before its bits, by whether the views' grey renders agree, and with five
//! views a grey square in one of them leaves the texels under it out of the
//! surface for every view, so no bit is left there to clear. A tint keeps
//! the grey values, so the texels stay included and only the colour differs.
//! The demo scene's cameras are too far apart to form near-identical pairs,
//! so its bar is read from every view against its consensus and is high; the
//! tint is strong enough to pass it.

use std::sync::Arc;

use sfmtool_sfmr_format::{unpack_visibility_bits, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};

use crate::bench::{
    masked_plane_normal, refine_normals, track_of_point, MaskedPlaneNormalOptions, NormalEstimate,
    RefineNormalsOptions, RefineNormalsStep,
};
use crate::camera::sampler::test_pool;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, ColourModel, ImageColourRecord, StoredColourModel,
};
use crate::reconstruction::data::test_support::surface_rows;
use crate::reconstruction::edited::EditedReconstruction;
use crate::reconstruction::inconsistent_colour::tests::{
    calibrated_only, demo, demo_pixels, keypoint_pixel, Photographs, Pixels,
};
use crate::reconstruction::inconsistent_colour::{
    clear_inconsistent_colour_at_views, ClearInconsistentColourOptions,
};
use crate::reconstruction::SfmrReconstruction;

/// The point the tests measure: the demo scene's first five-view point,
/// whose observations are its rows 0 to 4 in images 0 to 4.
const POINT: u32 = 0;

/// The side of the square tinted in a photograph, in pixels, and how far
/// right of and below the keypoint it starts: a corner of the point's tile,
/// clear of the patch centre, about a seventh of the tile.
const BLOCK: i64 = 10;
const BLOCK_OFFSET: i64 = 3;

/// `pixels` with a square of side [`BLOCK`] at `(x0, y0)` of photograph
/// `image` tinted red: 90 levels added to red and 45 taken from green and
/// from blue, which leaves the mean of the three channels as it was.
fn tinted(pixels: &[Pixels], image: usize, x0: i64, y0: i64) -> Vec<Pixels> {
    let mut pixels = pixels.to_vec();
    let (w, h, data) = &mut pixels[image];
    for y in y0.max(0)..(y0 + BLOCK).min(i64::from(*h)) {
        for x in x0.max(0)..(x0 + BLOCK).min(i64::from(*w)) {
            let k = (y * i64::from(*w) + x) as usize * 3;
            data[k] = data[k].saturating_add(90);
            data[k + 1] = data[k + 1].saturating_sub(45);
            data[k + 2] = data[k + 2].saturating_sub(45);
        }
    }
    pixels
}

/// The demo scene's five-view points in a value that holds patch surfaces,
/// every point unmeasured, with the colour model calibrating the images
/// `calibrated` marks.
fn value(calibrated: [bool; 5]) -> SfmrReconstruction {
    let recon = demo().to_patch_surfaces(&Progress::none()).unwrap();
    if calibrated == [true; 5] {
        recon
    } else {
        calibrated_only(&recon, calibrated)
    }
}

/// The demo scene's photographs with a tinted square in the lower right of
/// the tile of [`POINT`]'s view in each of `images`.
fn with_blocks(images: &[usize]) -> Vec<Pixels> {
    let mut pixels = demo_pixels();
    for &image in images {
        // The point's observation in image `i` is row `i`.
        let (x, y) = keypoint_pixel(demo(), image);
        pixels = tinted(&pixels, image, x + BLOCK_OFFSET, y + BLOCK_OFFSET);
    }
    pixels
}

/// What the masked-plane normal left of [`POINT`].
struct Measured {
    /// The surface's height codes.
    codes: Vec<i8>,
    /// Per image 0 to 4, its visibility bits.
    bits: Vec<Vec<bool>>,
    /// The image of the observation the track's bitmap is rendered from.
    reference: usize,
    /// The image of the view the masked fit's cells are cut from.
    reading_reference: usize,
    /// The edited value the step ran on, which keeps what it read of its
    /// base.
    edited: EditedReconstruction,
}

impl Measured {
    /// The included texels image `image`'s view has no bit at.
    fn cleared(&self, image: usize) -> Vec<bool> {
        (self.codes.iter().zip(&self.bits[image]))
            .map(|(&code, &bit)| code != PATCH_HEIGHT_EXCLUDED && !bit)
            .collect()
    }

    fn cleared_count(&self, image: usize) -> usize {
        self.cleared(image).iter().filter(|&&c| c).count()
    }

    /// The included texels.
    fn included(&self) -> Vec<bool> {
        (self.codes.iter())
            .map(|&code| code != PATCH_HEIGHT_EXCLUDED)
            .collect()
    }

    /// The images of the point's views that are neither reference, in
    /// order: the views the third rule judges.
    fn judged_images(&self) -> Vec<usize> {
        (0..5)
            .filter(|&image| image != self.reference && image != self.reading_reference)
            .collect()
    }
}

/// Run the masked-plane normal on [`POINT`]'s track over `recon` with the
/// photographs `pixels`, at its defaults.
fn measure(recon: &SfmrReconstruction, pixels: &[Pixels]) -> Measured {
    let photographs = Photographs::new(recon, pixels);
    let views: Vec<ProjectedImage<'_>> = photographs.views().into_iter().flatten().collect();
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let track = track_of_point(&edited, POINT, None).unwrap();
    let (turned, report) = masked_plane_normal(
        &track,
        &edited,
        &views,
        test_pool(),
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let payload = turned.track().unwrap();
    let surface = payload.patch_surface.as_deref().unwrap();
    assert_eq!(surface.status, PatchSurfaceStatus::Measured);
    let texels = surface.resolution * surface.resolution;
    let images: Vec<u32> = surface.visibility_y_x_bits.iter().map(|b| b.0).collect();
    assert_eq!(images, [0, 1, 2, 3, 4]);
    Measured {
        codes: surface.height_codes_y_x.clone(),
        bits: (surface.visibility_y_x_bits.iter())
            .map(|(_, bits)| unpack_visibility_bits(bits, texels))
            .collect(),
        reference: turned.observations[payload.reference.unwrap()].image as usize,
        reading_reference: match &report.estimate {
            NormalEstimate::MaskedPlane(fit) => {
                turned.observations[fit.reference.unwrap()].image as usize
            }
            other => panic!("not a masked-plane estimate: {other:?}"),
        },
        edited,
    }
}

/// The fewest and the most texels a tinted block clears in a view by colour:
/// the block covers about 80 of the tile's 576 texels, and the minimum
/// region of the demo scene's test is 22.
const BLOCK_TEXELS: std::ops::RangeInclusive<usize> = 30..=140;

#[test]
fn a_block_in_one_photograph_clears_that_views_bits_under_it_by_colour_alone() {
    let calibrated = value([true; 5]);
    // With no block, no view of the point loses a bit.
    let clean = measure(&calibrated, &demo_pixels());
    assert!(clean.included().iter().all(|&included| included));
    for image in 0..5 {
        assert_eq!(clean.cleared_count(image), 0, "image {image}");
    }
    // A block in the photograph of a view that is neither reference.
    let image = clean.judged_images()[0];
    let pixels = with_blocks(&[image]);
    let blocked = measure(&calibrated, &pixels);
    assert_eq!(
        (blocked.reference, blocked.reading_reference),
        (clean.reference, clean.reading_reference)
    );
    // The tint leaves the texels under it in the surface, and that view
    // loses the bits there: a region about the block's size. No other view
    // loses one.
    assert_eq!(blocked.included(), clean.included());
    let cleared = blocked.cleared_count(image);
    assert!(BLOCK_TEXELS.contains(&cleared), "{cleared} texels cleared");
    for other in (0..5).filter(|&other| other != image) {
        assert_eq!(blocked.cleared_count(other), 0, "image {other}");
    }

    // With no image calibrated, the view's bits are the cell-shift rule's,
    // and they are the same with and without the block, which the grey
    // renders the cells are matched on do not show. So the colour test is
    // what cleared the bits above.
    let uncalibrated = value([false; 5]);
    let by_shift = measure(&uncalibrated, &pixels);
    assert_eq!(by_shift.included(), blocked.included());
    assert_ne!(by_shift.bits[image], blocked.bits[image]);
    let under_block: Vec<usize> = (0..576).filter(|&k| blocked.cleared(image)[k]).collect();
    let by_shift_there = (under_block.iter())
        .filter(|&&k| by_shift.cleared(image)[k])
        .count();
    assert!(
        4 * by_shift_there < under_block.len(),
        "{by_shift_there} of {}",
        under_block.len()
    );
}

#[test]
fn a_view_of_an_image_that_is_not_calibrated_keeps_the_cell_shift_rule() {
    let clean = measure(&value([true; 5]), &demo_pixels());
    // Blocks in the photographs of two views, neither of them a reference.
    // The colour model calibrates every image but the first of the two.
    let judged = clean.judged_images();
    let (first, second) = (judged[0], judged[1]);
    let pixels = with_blocks(&[first, second]);
    let mut calibrated = [true; 5];
    calibrated[first] = false;
    let mixed = measure(&value(calibrated), &pixels);
    // The view of the image that is not calibrated has exactly the bits the
    // cell-shift rule gives it, which are those of a value with no image
    // calibrated; the calibrated view under the other block is cleared by
    // colour, which the cell-shift rule does not do.
    let none = measure(&value([false; 5]), &pixels);
    assert_eq!(mixed.codes, none.codes);
    assert_eq!(mixed.bits[first], none.bits[first]);
    // The cell-shift rule clears some of that view's texels, which the
    // geometry alone would not.
    assert!(none.cleared_count(first) > 0);
    let cleared = mixed.cleared_count(second);
    assert!(BLOCK_TEXELS.contains(&cleared), "{cleared} texels cleared");
    assert_ne!(mixed.bits[second], none.bits[second]);
    // Calibrated, the first view is cleared under its block too.
    let all = measure(&value([true; 5]), &pixels);
    let cleared = all.cleared_count(first);
    assert!(BLOCK_TEXELS.contains(&cleared), "{cleared} texels cleared");
    assert_ne!(all.bits[first], mixed.bits[first]);
}

#[test]
fn a_model_that_calibrates_no_image_gives_the_bits_of_a_value_with_no_model() {
    // Blocks in two photographs.
    let pixels = with_blocks(&[0, 3]);
    // A model that is not the identity and calibrates no image: its camera
    // has a vignetting curve.
    let vignetting = CameraVignetting {
        coefficients_rgb: [[-0.25, 0.0, 0.0]; 3],
        covered_radius: 1.0,
    };
    let model = ColourModel::new(
        vec![ImageColourRecord::IDENTITY; 5],
        vec![vignetting],
        vec![CameraResponse::default()],
    )
    .unwrap();
    let stored = StoredColourModel::new(model, vec![[f32::NAN; 3]; 5], None).unwrap();
    let none_calibrated = value([true; 5]).with_colour_model(stored).unwrap();
    assert!(!none_calibrated.colour_model().model().is_identity());
    let (no_model, _) = none_calibrated.drop_colour_model();
    assert!(no_model.colour_model().model().is_identity());
    let (a, b) = (
        measure(&none_calibrated, &pixels),
        measure(&no_model, &pixels),
    );
    assert_eq!(a.codes, b.codes);
    assert_eq!(a.bits, b.bits);
    // Neither read a colour test, and neither would.
    for run in [&a, &b] {
        assert!(!run.edited.base_colour_test_is_unread());
        let photographs = Photographs::new(&run.edited.base, &pixels);
        let views: Vec<ProjectedImage<'_>> = photographs.views().into_iter().flatten().collect();
        let test = run
            .edited
            .base_colour_test(&views, test_pool(), &Progress::none())
            .unwrap();
        assert!(test.is_none());
    }
}

#[test]
fn the_reference_views_keep_their_bits_under_a_block_and_the_other_views_theirs() {
    let calibrated = value([true; 5]);
    let clean = measure(&calibrated, &demo_pixels());
    // The stored bitmap's reference view and the view the cells are cut
    // from are two views of this point.
    assert_ne!(clean.reference, clean.reading_reference);
    for reference in [clean.reference, clean.reading_reference] {
        // A block in that view's photograph, and one in the photograph of a
        // view that is neither reference.
        let judged = clean.judged_images()[0];
        let blocked = measure(&calibrated, &with_blocks(&[reference, judged]));
        assert_eq!(
            (blocked.reference, blocked.reading_reference),
            (clean.reference, clean.reading_reference)
        );
        assert_eq!(blocked.included(), clean.included());
        // The reference view is judged on the geometry alone, so it keeps
        // every bit, while the other view under a block loses its bits
        // there. The three views with no block keep theirs: each block is
        // in one photograph of five.
        let cleared = blocked.cleared_count(judged);
        assert!(BLOCK_TEXELS.contains(&cleared), "{cleared} texels cleared");
        for image in (0..5).filter(|&image| image != judged) {
            assert_eq!(blocked.cleared_count(image), 0, "image {image}");
        }
    }
}

#[test]
fn the_bar_is_the_one_clearing_inconsistent_colour_reads_from_the_value_read_once() {
    let calibrated = value([true; 5]);
    let image = measure(&calibrated, &demo_pixels()).judged_images()[0];
    let pixels = with_blocks(&[image]);
    let photographs = Photographs::new(&calibrated, &pixels);
    let views: Vec<ProjectedImage<'_>> = photographs.views().into_iter().flatten().collect();

    // A value that can give a test has none until a step asks for it.
    let fresh = EditedReconstruction::new(Arc::new(calibrated.clone()));
    assert!(fresh.base_colour_test_is_unread());
    // One point on the bench reads the test of the whole value: the bar and
    // the minimum region are those the step reads from the same value at its
    // default options.
    let bench = measure(&calibrated, &pixels);
    assert!(!bench.edited.base_colour_test_is_unread());
    let read = |edited: &EditedReconstruction| {
        edited
            .base_colour_test(&views, test_pool(), &Progress::none())
            .unwrap()
            .unwrap()
    };
    let test = read(&bench.edited);
    let (_, step) = clear_inconsistent_colour_at_views(
        &calibrated,
        &photographs.views(),
        test_pool(),
        &ClearInconsistentColourOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(step.bar.is_finite());
    assert_eq!(
        (test.bar(), test.min_region_texels()),
        (step.bar, step.min_region_texels)
    );
    // It is read once per base: a version cloned from the value holds the
    // same test, and a cancelled call still gets it, having nothing to read.
    let version = bench.edited.clone();
    assert!(Arc::ptr_eq(&read(&version), &test));
    let flag = std::sync::atomic::AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert!(Arc::ptr_eq(
        &version
            .base_colour_test(&views, test_pool(), &cancelled)
            .unwrap()
            .unwrap(),
        &test
    ));
    // A cancelled call on a value whose test is not read gives no test and
    // keeps none.
    assert!(fresh
        .base_colour_test(&views, test_pool(), &cancelled)
        .is_err());
    assert!(fresh.base_colour_test_is_unread());

    // A run over the value reads the same test, so it stores for the point
    // the bits the bench measured for it.
    let (out, _) = refine_normals(
        &calibrated,
        &views,
        test_pool(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::MaskedPlane(Box::default()),
            point_indexes: Some(vec![POINT]),
        },
        &Progress::none(),
    )
    .unwrap();
    let (codes, bits) = surface_rows(&out.point_set, POINT as usize);
    assert_eq!(codes, bench.codes);
    let texels = codes.len();
    for (row, packed) in bits.iter().enumerate() {
        // The point's observation in image `i` is its row `i`.
        assert_eq!(
            unpack_visibility_bits(packed, texels),
            bench.bits[row],
            "image {row}"
        );
    }
    let cleared = bench.cleared_count(image);
    assert!(BLOCK_TEXELS.contains(&cleared), "{cleared} texels cleared");
}
