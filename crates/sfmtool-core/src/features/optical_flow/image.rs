// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`GrayImage`], the single-channel f32 image the flow pipeline reads.
//!
//! Pixel centers are at `(col + 0.5, row + 0.5)`, matching the
//! `.sfmr` / `.sift` (COLMAP) convention. Used well beyond optical flow —
//! `sift::scale_space` documents its conventions as following this type.

use super::params::{check_data_length, pixel_count};
use super::{interp, OpticalFlowError};
use crate::features::sift::gray::{gray_from_rgb, ImageToGray};

/// The formula of [`matcher_image_to_gray`]: BT.601 luma.
pub const MATCHER_GRAY_FORMULA: &str = "0.299*R + 0.587*G + 0.114*B";

/// The grey the optical flow and the patch matchers read: BT.601 luma rounded
/// to 8 bits, [`MATCHER_GRAY_FORMULA`] with `quantize_bits` 8.
///
/// It is the 8-bit grey image those matchers were built and tuned on, made by
/// sfmtool's one RGB-to-grey conversion
/// ([`ImageToGray::gray_row`]). It is within one level of OpenCV's
/// `cvtColor(..., COLOR_RGB2GRAY)` on every 8-bit colour and equal to it on
/// all but 0.12% of them. The flow kernels and Find nearby tracks' patch reads
/// take their grey from it, and Python reaches it as
/// `sfmtool.flow.matcher_image_to_gray()`.
pub fn matcher_image_to_gray() -> ImageToGray {
    ImageToGray::new(MATCHER_GRAY_FORMULA, Some(8)).expect("the matcher grey conversion is valid")
}

/// An interleaved 8-bit RGB image, `3 * width * height` bytes, as the
/// [`GrayImage`] the matchers read: [`gray_from_rgb`] through
/// [`matcher_image_to_gray`], each sample `k / 255` for its 8-bit level `k`.
///
/// # Errors
///
/// [`OpticalFlowError::EmptySize`] or [`OpticalFlowError::SizeTooLarge`] for a
/// size no [`GrayImage`] has, and [`OpticalFlowError::DataLength`] when `rgb`
/// is not `3 * width * height` bytes.
pub fn matcher_gray_from_rgb(
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<GrayImage, OpticalFlowError> {
    gray_from_rgb(width, height, rgb, &matcher_image_to_gray())
}

/// Simple wrapper for grayscale image data.
///
/// Coordinate convention: pixel centers are at (col + 0.5, row + 0.5), matching the
/// .sfmr/.sift format convention (COLMAP convention). Sampling at (0.5, 0.5)
/// returns the exact value of the top-left pixel.
///
/// An image is at least one pixel and at most [`MAX_SIDE`](super::MAX_SIDE) on
/// each side: the constructors refuse any other size.
#[derive(Debug)]
pub struct GrayImage {
    width: u32,
    height: u32,
    /// Pixel data normalized to [0, 1], row-major.
    data: Vec<f32>,
}

impl GrayImage {
    /// Create a new image from raw f32 data, `width * height` values,
    /// row-major.
    ///
    /// # Errors
    ///
    /// [`OpticalFlowError::EmptySize`] or [`OpticalFlowError::SizeTooLarge`]
    /// for a size no image has, and [`OpticalFlowError::DataLength`] when
    /// `data` does not hold `width * height` values.
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Result<Self, OpticalFlowError> {
        check_data_length("the image", data.len(), width, height, 1)?;
        Ok(Self::from_parts(width, height, data))
    }

    /// [`new`](Self::new) for an image a kernel has computed, whose size comes
    /// from one it was given and whose `data` it allocated for that size. The
    /// length is checked in every build, since the SSE2 loads depend on it.
    pub(crate) fn from_parts(width: u32, height: u32, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), (width as usize) * (height as usize));
        Self {
            width,
            height,
            data,
        }
    }

    /// Create a constant-valued image.
    ///
    /// # Errors
    ///
    /// [`OpticalFlowError::EmptySize`] or [`OpticalFlowError::SizeTooLarge`]
    /// for a size no image has.
    pub fn new_constant(width: u32, height: u32, value: f32) -> Result<Self, OpticalFlowError> {
        let n = pixel_count(width, height)?;
        Ok(Self::from_parts(width, height, vec![value; n]))
    }

    /// Create from u8 data, normalizing to [0, 1].
    ///
    /// # Errors
    ///
    /// The errors of [`new`](Self::new).
    pub fn from_u8(width: u32, height: u32, data: &[u8]) -> Result<Self, OpticalFlowError> {
        check_data_length("the image", data.len(), width, height, 1)?;
        let data = data.iter().map(|&v| v as f32 / 255.0).collect();
        Ok(Self::from_parts(width, height, data))
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The value at grid position `(col, row)`, or `None` when `col` or `row`
    /// is past the image's width or height.
    pub fn get_pixel(&self, col: u32, row: u32) -> Option<f32> {
        (col < self.width && row < self.height).then(|| self.pixel(col, row))
    }

    /// [`get_pixel`](Self::get_pixel) for a position the caller knows is in
    /// the image: the flow kernels' per-pixel loops over `0..width` and
    /// `0..height`, and the bilinear sampler after it clamps, read through
    /// this, without the bounds check.
    #[inline]
    pub(crate) fn pixel(&self, col: u32, row: u32) -> f32 {
        self.data[(row as usize) * (self.width as usize) + (col as usize)]
    }

    /// Set the value at grid position `(col, row)`, which is in the image.
    #[cfg(test)]
    pub(crate) fn set_pixel(&mut self, col: u32, row: u32, value: f32) {
        assert!(col < self.width);
        self.data[(row as usize) * (self.width as usize) + (col as usize)] = value;
    }

    /// Access raw data as a slice.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Access raw data as a mutable slice.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Create a synthetic checkerboard pattern for testing.
    #[cfg(test)]
    pub(crate) fn checkerboard(width: u32, height: u32) -> Self {
        let mut data = vec![0.0f32; (width as usize) * (height as usize)];
        for row in 0..height {
            for col in 0..width {
                let checker = ((col / 8) + (row / 8)) % 2;
                data[(row as usize) * (width as usize) + (col as usize)] =
                    if checker == 0 { 0.2 } else { 0.8 };
            }
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Create an image shifted by integer pixels from a source image.
    /// Pixels that fall outside the source are filled with 0.
    pub fn shifted(src: &GrayImage, shift_x: f32, shift_y: f32) -> Self {
        let w = src.width;
        let h = src.height;
        let mut data = vec![0.0f32; (w as usize) * (h as usize)];
        for row in 0..h {
            for col in 0..w {
                let sx = col as f32 + 0.5 - shift_x;
                let sy = row as f32 + 0.5 - shift_y;
                data[(row as usize) * (w as usize) + (col as usize)] =
                    interp::sample_bilinear(src, sx, sy);
            }
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }
}
