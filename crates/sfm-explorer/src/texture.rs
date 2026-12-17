// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! RGB → RGBA expansion for the egui texture uploads of the display
//! thumbnails.
//!
//! egui wants `ColorImage` (RGBA), and a display thumbnail is 3-channel RGB: a
//! file's [`ImageSet::thumbnails_y_x_rgb`], or the rows the open built. The
//! Image Browser uploads each through [`thumbnail_color_image`], which reads
//! the extent off the thumbnail rather than assuming the 128-pixel edge the
//! `.sfmr` format stores. Both the extent and the bytes come from the one view
//! because [`egui::ColorImage::from_rgba_unmultiplied`] asserts
//! `size[0] * size[1] * 4 == rgba.len()`: an extent named apart from the bytes
//! would abort on a reconstruction whose thumbnails have another size.
//!
//! Image Detail's photograph tiles, which have one to four channels, are not
//! expanded here: `image_detail::photograph_tiles` converts them itself.
//!
//! [`ImageSet::thumbnails_y_x_rgb`]: sfmtool_core::ImageSet::thumbnails_y_x_rgb

use ndarray::ArrayView3;

/// Expand tightly-packed 3-channel RGB bytes into an opaque [`egui::ColorImage`].
///
/// `rgb` must hold `width * height` pixels in row-major order; the alpha
/// channel is filled with 255. Panics if the length disagrees with the extent,
/// via the assertion inside [`egui::ColorImage::from_rgba_unmultiplied`] —
/// callers derive both from one source rather than naming a size twice.
pub(crate) fn rgb_to_color_image(rgb: &[u8], [width, height]: [usize; 2]) -> egui::ColorImage {
    let mut rgba = Vec::with_capacity(width * height * 4);
    for pixel in rgb.as_chunks::<3>().0.iter() {
        rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
    }
    egui::ColorImage::from_rgba_unmultiplied([width, height], &rgba)
}

/// Build a [`egui::ColorImage`] from one image's `(y, x, rgb)` thumbnail view.
///
/// The extent is read off `view`, so this tracks whatever thumbnail size the
/// loaded reconstruction actually carries instead of the format's current
/// 128×128. A non-contiguous view (any slicing upstream of the caller) is
/// copied element-wise rather than rejected.
pub(crate) fn thumbnail_color_image(view: ArrayView3<u8>) -> egui::ColorImage {
    let (height, width) = (view.shape()[0], view.shape()[1]);
    match view.as_slice() {
        Some(contiguous) => rgb_to_color_image(contiguous, [width, height]),
        None => {
            let owned: Vec<u8> = view.iter().copied().collect();
            rgb_to_color_image(&owned, [width, height])
        }
    }
}

#[cfg(test)]
mod tests;
