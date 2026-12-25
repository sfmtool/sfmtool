// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Every level's size for a photograph's size, its tier and how many of its
//! levels its mipmap stores.

use super::{MipmapOptions, MAX_JPEG_SIDE, OUT_OF_CORE_LONG_SIDE};
use crate::camera::image::{Gamma, ImageU8Pyramid};

/// Whether a photograph of `width` x `height` in a workspace is out of core:
/// a side is over [`OUT_OF_CORE_LONG_SIDE`] and both sides are at least 2 px,
/// so it has a level 1 for its mipmap to store. One 1 px high or wide is in
/// core, decoded whole, whatever its other side.
pub(crate) fn is_out_of_core_size(width: u32, height: u32) -> bool {
    width.max(height) > OUT_OF_CORE_LONG_SIDE && width.min(height) >= 2
}

/// Every level's size for a photograph's size, whether it is out of core, and
/// how many levels its mipmap stores.
///
/// Level `l` is `floor(width / 2^l)` by `floor(height / 2^l)`, as repeated
/// [`ImageU8::downsample_2x`](crate::camera::image::ImageU8::downsample_2x)
/// makes it, and there are [`ImageU8Pyramid::full_levels`] levels, so every
/// level has both sides at least 1 px. An out-of-core photograph's mipmap
/// stores levels 1 to `K`, where `K` is the first level whose longer side is
/// at most one tile, or the last level if none is; the levels below `K` are
/// box-filtered from it in memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyramidLayout {
    width: u32,
    height: u32,
    levels: usize,
    stored_levels: usize,
    tile_size: u32,
    options: Option<MipmapOptions>,
    gamma: Gamma,
}

impl PyramidLayout {
    /// The layout of a `width` x `height` photograph under `options`, its
    /// workspace's `mipmap_options` (`None` for a photograph in no workspace,
    /// which is in core), with tiles of `tile_size` px (a size of 0 is taken
    /// as 1). A photograph in a workspace is out of core when a side is over
    /// [`OUT_OF_CORE_LONG_SIDE`] and both sides are at least 2 px.
    ///
    /// `None` when a side is over [`MAX_JPEG_SIDE`], since every pyramid
    /// reader refuses such a photograph, and when a side is 0, which no
    /// readable photograph has.
    pub fn for_size(
        width: u32,
        height: u32,
        options: Option<&MipmapOptions>,
        tile_size: u32,
    ) -> Option<Self> {
        let sides = 1..=MAX_JPEG_SIDE;
        if !sides.contains(&width) || !sides.contains(&height) {
            return None;
        }
        let tile_size = tile_size.max(1);
        let levels = ImageU8Pyramid::full_levels(width, height);
        let out_of_core = options.is_some() && is_out_of_core_size(width, height);
        let stored_levels = if out_of_core {
            // Both sides are at least 2 px, so there is a level 1.
            (1..levels)
                .find(|&l| (width >> l).max(height >> l) <= tile_size)
                .unwrap_or(levels - 1)
        } else {
            0
        };
        Some(Self {
            width,
            height,
            levels,
            stored_levels,
            tile_size,
            options: options.copied(),
            gamma: options.map_or(Gamma::SRGB, |options| options.gamma),
        })
    }

    /// The layout of a pyramid held in memory, with `levels` levels of a
    /// `width` x `height` level 0 and tiles of `tile_size` px (a size of 0 is
    /// taken as 1), its reduced levels averaged through `gamma`: in core, so
    /// no level is stored.
    pub(crate) fn in_memory(
        width: u32,
        height: u32,
        levels: usize,
        tile_size: u32,
        gamma: Gamma,
    ) -> Self {
        Self {
            width,
            height,
            levels,
            stored_levels: 0,
            tile_size: tile_size.max(1),
            options: None,
            gamma,
        }
    }

    /// The number of levels, [`ImageU8Pyramid::full_levels`] of the size.
    pub fn levels(&self) -> usize {
        self.levels
    }

    /// The size of level `level`, level 0's halved `level` times; `(0, 0)`
    /// past the last level.
    pub fn level_size(&self, level: usize) -> (u32, u32) {
        if level >= self.levels {
            return (0, 0);
        }
        // `levels` is at most 17 for a side of at most 65535, so the shift
        // cannot overflow.
        (self.width >> level, self.height >> level)
    }

    /// `K`, the coarsest level the mipmap stores: at least 1 for an
    /// out-of-core photograph, and 0 for an in-core one, which has no mip
    /// level files.
    pub fn stored_levels(&self) -> usize {
        self.stored_levels
    }

    /// Whether the photograph is out of core: it is in a workspace, a side
    /// is over [`OUT_OF_CORE_LONG_SIDE`] and both sides are at least 2 px.
    pub fn is_out_of_core(&self) -> bool {
        self.options.is_some() && is_out_of_core_size(self.width, self.height)
    }

    /// The workspace's `mipmap_options` the layout was made under, `None`
    /// for a photograph in no workspace.
    pub fn options(&self) -> Option<&MipmapOptions> {
        self.options.as_ref()
    }

    /// The gamma the reduced levels are averaged through: the workspace's,
    /// and sRGB for a photograph in no workspace. Two layouts of one
    /// photograph that differ in it are not equal, since their levels hold
    /// other pixels.
    pub fn gamma(&self) -> Gamma {
        self.gamma
    }

    /// The photograph tile size the layout was made with.
    pub fn tile_size(&self) -> u32 {
        self.tile_size
    }

    /// The number of tile columns and rows of level `level`; `(0, 0)` past
    /// the last level.
    pub fn tiles(&self, level: usize) -> (u32, u32) {
        let (w, h) = self.level_size(level);
        (w.div_ceil(self.tile_size), h.div_ceil(self.tile_size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPTIONS: MipmapOptions = MipmapOptions {
        jpeg_quality: 95,
        full_resolution_jpeg_quality: 95,
        gamma: Gamma::SRGB,
    };

    fn layout(width: u32, height: u32) -> PyramidLayout {
        PyramidLayout::for_size(width, height, Some(&OPTIONS), 512).unwrap()
    }

    #[test]
    fn stored_levels_follow_the_size() {
        // The rows of the table in `specs/core/camera/mipmaps.md` § "Levels
        // by size", and the edge where level 3 of a 4097 px side is exactly
        // one tile.
        for (w, h, levels, k, coarsest) in [
            (16320, 12240, 14, 5, (510, 382)),
            (6000, 4000, 12, 4, (375, 250)),
            (4097, 2304, 12, 3, (512, 288)),
            (30000, 1000, 10, 6, (468, 15)),
        ] {
            let l = layout(w, h);
            assert!(l.is_out_of_core());
            assert_eq!(l.levels(), levels, "{w} x {h}");
            assert_eq!(l.stored_levels(), k, "{w} x {h}");
            assert_eq!(l.level_size(k), coarsest, "{w} x {h}");
        }
    }

    #[test]
    fn every_level_has_a_pixel_on_each_side_and_the_next_would_not() {
        let sides = || (1..=70).chain([127, 128, 1023, 1537, 4000, 32768, 65535]);
        for (w, h) in sides().flat_map(|w| sides().map(move |h| (w, h))) {
            for options in [None, Some(&OPTIONS)] {
                let l = PyramidLayout::for_size(w, h, options, 512).unwrap();
                let last = l.levels() - 1;
                for level in 0..=last {
                    let size = l.level_size(level);
                    assert_eq!(size, (w >> level, h >> level), "{w} x {h}");
                    assert!(size.0 >= 1 && size.1 >= 1, "{w} x {h}, level {level}");
                }
                let (lw, lh) = l.level_size(last);
                assert_eq!(lw.min(lh), 1, "{w} x {h} stops early");
                assert!(l.stored_levels() <= last, "{w} x {h}");
            }
        }
        for (w, h, levels) in [(1, 5, 1), (5, 1, 1), (4000, 3, 2), (4000, 2, 2)] {
            assert_eq!(layout(w, h).levels(), levels, "{w} x {h}");
        }
        for (w, h) in [(0, 5), (5, 0), (0, 0)] {
            assert!(PyramidLayout::for_size(w, h, None, 512).is_none());
        }
    }

    #[test]
    fn the_threshold_and_the_workspace_decide_the_tier() {
        assert_eq!(OUT_OF_CORE_LONG_SIDE, 1536);
        for (w, h) in [(1536, 1536), (1536, 10), (10, 1536)] {
            let at = layout(w, h);
            assert!(!at.is_out_of_core(), "{w} x {h}");
            assert_eq!(at.stored_levels(), 0);
        }
        for (w, h) in [(1537, 10), (10, 1537)] {
            assert!(layout(w, h).is_out_of_core(), "{w} x {h}");
        }
        // A photograph in no workspace is in core whatever its size.
        let none = PyramidLayout::for_size(16320, 12240, None, 512).unwrap();
        assert!(!none.is_out_of_core());
        assert_eq!(none.stored_levels(), 0);
        assert_eq!(none.levels(), 14);
    }

    #[test]
    fn the_test_photograph_has_several_levels_and_many_tiles() {
        // The 1600 x 200 synthetic photograph of the tests, with tiles of
        // 128: level 3 is 200 x 25, so level 4 (100 x 12) is the first whose
        // longer side is at most 128 px, and is K.
        let l = PyramidLayout::for_size(1600, 200, Some(&OPTIONS), 128).unwrap();
        assert!(l.is_out_of_core());
        assert_eq!(l.levels(), 8);
        assert_eq!(l.stored_levels(), 4);
        assert_eq!(l.level_size(4), (100, 12));
        assert_eq!(l.tiles(0), (13, 2));
        assert_eq!(l.tiles(4), (1, 1));
        assert_eq!(l.level_size(8), (0, 0));
        assert_eq!(l.tiles(8), (0, 0));
    }

    #[test]
    fn a_photograph_one_pixel_high_or_wide_is_in_core() {
        // Level 1 of a 1600 x 1 photograph would be 0 px high, so it has no
        // level for a mipmap to store, and is in core; one 2 px high has a
        // level 1.
        for (w, h) in [(1600, 1), (1, 1600)] {
            let l = PyramidLayout::for_size(w, h, Some(&OPTIONS), 32).unwrap();
            assert!(!l.is_out_of_core(), "{w} x {h}");
            assert_eq!((l.levels(), l.stored_levels()), (1, 0), "{w} x {h}");
        }
        for (w, h) in [(1600, 2), (2, 1600)] {
            let l = PyramidLayout::for_size(w, h, Some(&OPTIONS), 32).unwrap();
            assert!(l.is_out_of_core(), "{w} x {h}");
            assert_eq!(l.stored_levels(), 1, "{w} x {h}");
        }
    }

    #[test]
    fn a_side_over_the_jpeg_limit_has_no_layout() {
        let l = PyramidLayout::for_size(65535, 100, Some(&OPTIONS), 32).unwrap();
        assert!(l.is_out_of_core());
        assert!(PyramidLayout::for_size(65536, 100, Some(&OPTIONS), 32).is_none());
        assert!(PyramidLayout::for_size(100, 65536, None, 32).is_none());
    }
}
