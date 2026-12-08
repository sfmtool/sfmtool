// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Atlas packing: square RGB tiles laid out in a grid over one or more pages,
//! each tile ringed by a one-texel border copied from its own edge, and the
//! one-byte coverage pages of the same grid.

use crate::camera::image::{ImageEncodeOptions, ImageU8, JpegChroma};

/// Where the tiles of one atlas go: the same grid on every page, the last page
/// cut short to the rows it uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasLayout {
    /// Tile edge without the border, in texels.
    pub size: usize,
    /// Tile edge with the border, `size + 2`.
    pub tile: usize,
    /// Tiles per row, on every page.
    pub cols: usize,
    /// Rows on a full page.
    pub rows_per_page: usize,
    /// Tiles in the atlas.
    pub count: usize,
}

/// Where one tile landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtlasCell {
    /// Page index.
    pub page: usize,
    /// Cell index within the page, row major over [`AtlasLayout::cols`].
    pub cell: usize,
}

impl AtlasLayout {
    /// Lay `count` tiles of `size` texels (plus the border) over pages at most
    /// `max_page` texels on a side.
    ///
    /// A set that fits one page is laid out close to square, so a small scene
    /// writes a small page. A larger one fills full pages of
    /// `max_page / tile` columns and rows. `None` when there is nothing to lay
    /// out or one bordered tile is larger than a page.
    pub fn new(count: usize, size: usize, max_page: usize) -> Option<Self> {
        let tile = size + 2;
        let across = max_page / tile;
        if count == 0 || size == 0 || across == 0 {
            return None;
        }
        let (cols, rows_per_page) = if count <= across * across {
            let cols = (count as f64).sqrt().ceil() as usize;
            let cols = cols.clamp(1, across);
            (cols, count.div_ceil(cols))
        } else {
            (across, across)
        };
        Some(Self {
            size,
            tile,
            cols,
            rows_per_page,
            count,
        })
    }

    /// Tiles on a full page.
    pub fn per_page(&self) -> usize {
        self.cols * self.rows_per_page
    }

    /// Pages the atlas takes.
    pub fn page_count(&self) -> usize {
        self.count.div_ceil(self.per_page())
    }

    /// Width and height of page `page`, in texels.
    pub fn page_dims(&self, page: usize) -> (usize, usize) {
        let on_page = (self.count - page * self.per_page()).min(self.per_page());
        (
            self.cols * self.tile,
            on_page.div_ceil(self.cols) * self.tile,
        )
    }

    /// Where tile `k` goes.
    pub fn place(&self, k: usize) -> AtlasCell {
        AtlasCell {
            page: k / self.per_page(),
            cell: k % self.per_page(),
        }
    }

    /// Texel of the top-left corner of `cell`'s bordered tile on its page.
    pub fn origin(&self, cell: usize) -> (usize, usize) {
        (
            (cell % self.cols) * self.tile,
            (cell / self.cols) * self.tile,
        )
    }

    /// The RGB pages, with tile `k` taken from `tile_rgb(k)`, `size * size * 3`
    /// bytes row major. Texels no tile covers are black.
    pub fn pack(&self, tile_rgb: impl Fn(usize) -> Vec<u8>) -> Vec<RgbPage> {
        let mut pages: Vec<RgbPage> = (0..self.page_count())
            .map(|page| {
                let (width, height) = self.page_dims(page);
                RgbPage {
                    width,
                    height,
                    pixels: vec![0; width * height * 3],
                }
            })
            .collect();
        for k in 0..self.count {
            let AtlasCell { page, cell } = self.place(k);
            let (x0, y0) = self.origin(cell);
            let rgb = tile_rgb(k);
            let page = &mut pages[page];
            write_bordered_tile(&mut page.pixels, page.width, 3, x0, y0, &rgb, self.size);
        }
        pages
    }

    /// The one-byte pages of the same grid, with tile `k` taken from
    /// `tile_coverage(k)`, `size * size` bytes row major: where each tile's
    /// texels are, page for page and cell for cell as [`Self::pack`] lays
    /// them out, ringed by the same copied border. Texels no tile covers are
    /// 0.
    pub fn pack_coverage<'a>(
        &self,
        tile_coverage: impl Fn(usize) -> &'a [u8],
    ) -> Vec<CoveragePage> {
        let mut pages: Vec<CoveragePage> = (0..self.page_count())
            .map(|page| {
                let (width, height) = self.page_dims(page);
                CoveragePage {
                    width,
                    height,
                    pixels: vec![0; width * height],
                }
            })
            .collect();
        for k in 0..self.count {
            let AtlasCell { page, cell } = self.place(k);
            let (x0, y0) = self.origin(cell);
            let page = &mut pages[page];
            let width = page.width;
            write_bordered_tile(
                &mut page.pixels,
                width,
                1,
                x0,
                y0,
                tile_coverage(k),
                self.size,
            );
        }
        pages
    }
}

/// One atlas page before encoding.
#[derive(Debug, Clone)]
pub struct RgbPage {
    /// Width in texels.
    pub width: usize,
    /// Height in texels.
    pub height: usize,
    /// `height` rows of `width` RGB texels.
    pub pixels: Vec<u8>,
}

impl RgbPage {
    /// The page as a baseline JPEG at `quality` with 4:4:4 chroma, encoded
    /// by [`ImageU8::encode`].
    ///
    /// The errors are
    /// [`ImageError::Parameter`](image::ImageError::Parameter) for a
    /// `quality` outside 1 to 100, for `pixels` whose length is not
    /// `width * height * 3`, and for a side of 0 or over 65535; and those of
    /// [`ImageU8::encode`].
    pub fn to_jpeg(&self, quality: u8) -> Result<Vec<u8>, image::ImageError> {
        page_image(self.width, self.height, 3, &self.pixels)?.encode(
            image::ImageFormat::Jpeg,
            &ImageEncodeOptions {
                jpeg_quality: quality,
                jpeg_chroma: JpegChroma::Full444,
                ..ImageEncodeOptions::default()
            },
        )
    }
}

/// One page of a patch atlas's coverage before encoding: for each texel of
/// the colour page at the same place, the share of its area that carries
/// colour, 0 to 255.
#[derive(Debug, Clone)]
pub struct CoveragePage {
    /// Width in texels.
    pub width: usize,
    /// Height in texels.
    pub height: usize,
    /// `height` rows of `width` bytes.
    pub pixels: Vec<u8>,
}

impl CoveragePage {
    /// The page as an 8-bit greyscale PNG, which keeps every byte, encoded by
    /// [`ImageU8::encode`].
    ///
    /// The errors are
    /// [`ImageError::Parameter`](image::ImageError::Parameter) for `pixels`
    /// whose length is not `width * height` and for a side of 0; and those
    /// of [`ImageU8::encode`].
    pub fn to_png(&self) -> Result<Vec<u8>, image::ImageError> {
        page_image(self.width, self.height, 1, &self.pixels)?
            .encode(image::ImageFormat::Png, &ImageEncodeOptions::default())
    }
}

/// A page's pixels as an [`ImageU8`] of `channels` channels, or
/// [`ImageError::Parameter`](image::ImageError::Parameter) when they do not
/// fit its size.
fn page_image(
    width: usize,
    height: usize,
    channels: u32,
    pixels: &[u8],
) -> Result<ImageU8, image::ImageError> {
    use image::error::{ParameterError, ParameterErrorKind};
    let parameter_error = |message: String| {
        image::ImageError::Parameter(ParameterError::from_kind(ParameterErrorKind::Generic(
            message,
        )))
    };
    let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) else {
        return Err(parameter_error(format!(
            "a {width} x {height} atlas page is too large to encode"
        )));
    };
    ImageU8::new(w, h, channels, pixels.to_vec())
        .map_err(|e| parameter_error(format!("an atlas page's pixels do not fit it: {e}")))
}

/// Copy a `size` x `size` tile of `channels` bytes a texel into `pixels`, a
/// page `width` texels wide, with its top-left bordered corner at `(x0, y0)`:
/// the tile at `(x0 + 1, y0 + 1)`, and the ring around it a copy of the
/// tile's nearest edge texel, so bilinear sampling at the tile's edge reads
/// the tile and never its neighbour.
fn write_bordered_tile(
    pixels: &mut [u8],
    width: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    texels: &[u8],
    size: usize,
) {
    debug_assert_eq!(texels.len(), size * size * channels);
    let tile = size + 2;
    for ty in 0..tile {
        let sy = ty.saturating_sub(1).min(size - 1);
        let row = (y0 + ty) * width;
        for tx in 0..tile {
            let sx = tx.saturating_sub(1).min(size - 1);
            let src = (sy * size + sx) * channels;
            let dst = (row + x0 + tx) * channels;
            pixels[dst..dst + channels].copy_from_slice(&texels[src..src + channels]);
        }
    }
}
