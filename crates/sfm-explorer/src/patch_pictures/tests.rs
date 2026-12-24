// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the patch pictures both Track View and the Track Table draw, and
//! the whole-pyramid crop the region reads are held to.

use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use ndarray::Array3;
use sfmtool_core::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use sfmtool_core::camera::remap::sample_bilinear_u8;
use sfmtool_core::camera::sampler::{RegionPool, REGION_POOL_BYTES_PER_THREAD};
use sfmtool_core::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::patch::cloud::OrientedPatch;

use super::crop::{cluster_outline, context, image, patch_outline, region, Region};
use super::marks::ProjectionOf;
use super::stored_patch_image;

/// A patch bitmap of one, three or four channels becomes an opaque picture of
/// its colours, and an all-zero bitmap, which is how no patch is written,
/// becomes none.
#[test]
fn a_stored_patch_image_reads_any_channel_count() {
    let image = |channels: usize, fill: &[u8]| {
        let bitmap = Array3::from_shape_fn((2, 3, channels), |(_, _, c)| fill[c]);
        stored_patch_image(bitmap.view())
    };
    let grey = image(1, &[40]).expect("a grey patch");
    assert_eq!(grey.resolution(), [3, 2]);
    assert_eq!(grey.pixels()[0], egui::Color32::from_rgb(40, 40, 40));
    let grey_alpha = image(2, &[40, 9]).expect("a grey patch with alpha");
    assert_eq!(grey_alpha.pixels()[0], egui::Color32::from_rgb(40, 40, 40));
    let rgb = image(3, &[10, 20, 30]).expect("an RGB patch");
    assert_eq!(rgb.pixels()[5], egui::Color32::from_rgb(10, 20, 30));
    let rgba = image(4, &[10, 20, 30, 7]).expect("an RGBA patch");
    assert_eq!(
        rgba.pixels()[0],
        egui::Color32::from_rgb(10, 20, 30),
        "a texel with colour is drawn opaque, whatever its alpha above 0"
    );
    assert!(image(4, &[0, 0, 0, 0]).is_none(), "an empty patch drew");
}

/// A patch behind a full panorama lies across its left and right edges. Its
/// outline, its axes and the crop around it have the size the same patch has
/// straight ahead, and the projection is as far from the keypoint.
#[test]
fn a_patch_across_a_panorama_s_seam_keeps_its_size() {
    let camera = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 1000,
        rolling_shutter: None,
    };
    let pose = RigidTransform::identity();
    let outline = |z: f64| {
        let centre = Point3::new(0.0, 0.0, z);
        let patch = OrientedPatch::new(centre, Vector3::x(), Vector3::y(), [0.05, 0.05]);
        let at = camera
            .project_homogeneous(&pose, centre.coords, 1.0)
            .unwrap();
        // Three pixels into the photograph from where the centre lands.
        let keypoint = [
            if at[0] > 1500.0 {
                at[0] - 3.0
            } else {
                at[0] + 3.0
            },
            at[1],
        ];
        patch_outline(
            &patch,
            &camera,
            &pose,
            keypoint,
            centre,
            ProjectionOf::Point,
        )
    };
    let (ahead, behind) = (outline(-4.0), outline(4.0));
    let (tile, seam) = (region(&ahead).unwrap(), region(&behind).unwrap());
    assert!(tile.size[0] < 20, "{tile:?}");
    assert!(
        (seam.size[0] - tile.size[0]).abs() <= 1,
        "{seam:?} against {tile:?}"
    );
    let past = behind.samples.iter().flatten().filter(|p| p[0] > 2000.0);
    assert!(past.count() > 0, "the outline does not reach the seam");
    for (a, b) in ahead.axes_px.iter().zip(&behind.axes_px) {
        assert!((a.unwrap() - b.unwrap()).abs() < 1e-6);
    }
    let off = |o: &super::crop::Outline| (o.projection.unwrap()[0] - o.keypoint[0]).abs();
    assert!((off(&ahead) - 3.0).abs() < 1e-9 && (off(&behind) - 3.0).abs() < 1e-9);
    // The half-width the bench states in pixels, and the outline is sampled by
    // its size, not by the width of the photograph.
    // Its edge is towards `+x`, so of the two sides of the seam one has it across.
    let [near, right, left] = [(0.0, -4.0), (1e-3, 4.0), (-1e-3, 4.0)].map(|(x, z)| {
        let centre = Point3::new(x, 0.0, z);
        let patch = OrientedPatch::new(centre, Vector3::x(), Vector3::y(), [0.05, 0.05]);
        crate::bench::geometry::half_width_px(&patch, &camera, &pose).expect("it projects")
    });
    assert!((near - 3.98).abs() < 0.01, "{near}");
    for seam in [right, left] {
        assert!((near - seam).abs() < 1e-3, "{near} {seam}");
    }
    assert_eq!(ahead.samples.len(), behind.samples.len());
}

/// A texel whose alpha is 0 carries no colour and is transparent, whether its
/// colour bytes are 0, as this repository writes them, or hold a colour
/// another writer left there; its neighbours keep their own colour, and a
/// three-channel bitmap, which has no alpha, has no transparent texel.
#[test]
fn a_stored_patch_images_texels_without_colour_are_transparent() {
    let mut bitmap = Array3::from_shape_fn((3, 3, 4), |(_, _, c)| [90u8, 120, 150, 255][c]);
    for (row, col, bytes) in [(1, 1, [0u8, 0, 0, 0]), (0, 2, [250, 10, 10, 0])] {
        for c in 0..4 {
            bitmap[[row, col, c]] = bytes[c];
        }
    }
    let image = stored_patch_image(bitmap.view()).expect("a patch");
    let at = |row: usize, col: usize| image.pixels()[row * 3 + col];
    assert_eq!(at(1, 1), egui::Color32::TRANSPARENT);
    assert_eq!(at(0, 2), egui::Color32::TRANSPARENT);
    for (row, col) in [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)] {
        assert_eq!(at(row, col), egui::Color32::from_rgb(90, 120, 150));
    }
    let grey = Array3::from_shape_fn((2, 2, 2), |(r, _, c)| if c == 0 { 70 } else { r as u8 });
    let grey = stored_patch_image(grey.view()).expect("a grey patch");
    assert_eq!(grey.pixels()[0], egui::Color32::TRANSPARENT);
    assert_eq!(grey.pixels()[2], egui::Color32::from_rgb(70, 70, 70));
    let rgb = Array3::from_shape_fn((2, 2, 3), |(r, _, _)| if r == 0 { 0 } else { 60 });
    let rgb = stored_patch_image(rgb.view()).expect("an RGB patch");
    assert_eq!(rgb.pixels()[0], egui::Color32::from_rgb(0, 0, 0));
}

/// The pixels of the crop `crop`, or with `in_context` of its hover view, as
/// the whole pyramid gives them at `texels`: the picture's part of the
/// photograph sampled at its texels, each texel inside the photograph `sample_bilinear_u8` of the level
/// whose pixel is the largest not wider than the step, at the texel's centre.
/// The crop's read before it read view-region pyramids, which the tests hold
/// the region reads to.
pub(crate) fn whole_pyramid_pixels(
    src: &ImageU8Pyramid,
    crop: Region,
    texels: [usize; 2],
    in_context: bool,
) -> egui::ColorImage {
    let region = if in_context {
        Region {
            min: [crop.min[0] - crop.size[0], crop.min[1] - crop.size[1]],
            size: crop.size.map(|side| side * 3),
        }
    } else {
        crop
    };
    let step = [
        region.size[0] as f64 / texels[0] as f64,
        region.size[1] as f64 / texels[1] as f64,
    ];
    let level = (step[0].min(step[1]).log2().floor().max(0.0) as usize)
        .min(src.num_levels().saturating_sub(1));
    let scale = (1u64 << level) as f64;
    let img = src.level(level);
    let full = src.level(0);
    let (width, height) = (f64::from(full.width()), f64::from(full.height()));
    let channels = img.channels().max(1);
    let mut rgba = Vec::with_capacity(texels[0] * texels[1] * 4);
    for j in 0..texels[1] {
        let y = region.min[1] as f64 + (j as f64 + 0.5) * step[1];
        for i in 0..texels[0] {
            let x = region.min[0] as f64 + (i as f64 + 0.5) * step[0];
            if x < 0.0 || y < 0.0 || x >= width || y >= height {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let (lx, ly) = ((x / scale) as f32, (y / scale) as f32);
            let value = |c: u32| {
                (sample_bilinear_u8(img, lx, ly, c.min(channels - 1)) + 0.5).clamp(0.0, 255.0) as u8
            };
            rgba.extend_from_slice(&[value(0), value(1), value(2), 255]);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied(texels, &rgba)
}

/// A photograph of 1100 x 1050 px, three by three photograph tiles of 512 px
/// at level 0, with detail at every level: its pixels hash their position.
fn tiled_crop_photograph() -> Arc<ImageU8Pyramid> {
    let (w, h) = (1100u32, 1050u32);
    let data = (0..w * h * 3)
        .map(|i: u32| (i.wrapping_mul(2654435761) >> 13) as u8)
        .collect();
    let image = ImageU8::new(w, h, 3, data).unwrap();
    Arc::new(ImageU8Pyramid::build(&image, ImageU8Pyramid::full_levels(w, h), Gamma::SRGB).unwrap())
}

/// A crop and its hover view read through view-region pyramids equal the
/// crop and hover view the whole pyramid gives, byte for byte, through a
/// region copied from a panel's pool and through photograph tiles: at 1, 3
/// and 40 photograph pixels per texel (levels 0, 1 and 5), over outlines
/// across the tile edges at 512 px, at and off each of the image's corners,
/// and for a crop that covers the whole photograph and more.
#[test]
fn crops_read_through_regions_equal_the_whole_pyramid_crops() {
    let pyramid = tiled_crop_photograph();
    let level0 = pyramid.level(0);
    let source = TiledPhotograph::from_image(
        ImageU8::new(
            level0.width(),
            level0.height(),
            level0.channels(),
            level0.data().to_vec(),
        )
        .unwrap(),
        Gamma::SRGB,
    );
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let sheared = [[1.0, 0.35], [-0.2, 0.9]];
    let keypoints = [
        [512.3, 511.6],
        [1024.0, 512.0],
        [2.5, 3.5],
        [1098.7, 1048.2],
        [-6.0, 520.0],
        [550.0, 1056.0],
    ];
    // Half-widths whose crops are about 42, 384 and 5120 px: one texel per
    // pixel, about 3 pixels per texel and about 40, read from levels 0, 1
    // and 5.
    let steps = [(20.0, 1.0), (191.0, 3.0), (2559.0, 40.0)];
    let mut compared = 0;
    for (radius, step) in steps {
        for keypoint in keypoints {
            for shape in [identity, sheared] {
                let outline = cluster_outline(keypoint, shape, radius);
                for panel_pool in [true, false] {
                    let pool = if panel_pool {
                        RegionPool::with_capacity(REGION_POOL_BYTES_PER_THREAD)
                    } else {
                        RegionPool::with_capacity(0)
                    };
                    let crop = image(&outline, &source, &pool)
                        .expect("a photograph in memory reads")
                        .expect("a crop");
                    let context = context(&outline, &source, &pool)
                        .expect("a photograph in memory reads")
                        .expect("a hover view");
                    if shape == identity {
                        let side = crop.crop.size[0] as f64;
                        let texel = side / crop.image.resolution()[0] as f64;
                        assert!(
                            (texel - step).abs() < 0.05 * step,
                            "radius {radius}: a crop of {side} px at {texel} px a texel"
                        );
                    }
                    assert_eq!(Some(crop.crop), region(&outline));
                    assert_eq!(context.crop, crop.crop);
                    assert!(
                        crop.image
                            == whole_pyramid_pixels(
                                &pyramid,
                                crop.crop,
                                crop.image.resolution(),
                                false
                            ),
                        "the crop at {keypoint:?}, radius {radius}, shape {shape:?}, \
                         panel pool {panel_pool}"
                    );
                    assert!(
                        context.image
                            == whole_pyramid_pixels(
                                &pyramid,
                                context.crop,
                                context.image.resolution(),
                                true
                            ),
                        "the hover view at {keypoint:?}, radius {radius}, shape {shape:?}, \
                         panel pool {panel_pool}"
                    );
                    let stats = pool.stats();
                    if panel_pool {
                        assert_eq!(stats.tiled_reads, 0, "{stats:?}");
                    } else {
                        assert_eq!((stats.copied_reads, stats.tiled_reads), (0, 2));
                    }
                    assert_eq!(pool.held_bytes(), 0, "a cut picture kept its regions");
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 3 * 6 * 2 * 2);
}
