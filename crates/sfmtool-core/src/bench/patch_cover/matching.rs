// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Matching one photograph against the reference photograph through a
//! measured patch: where the patch's centre is in it, how well the whole
//! square agrees, and how well each texel does.
//!
//! The bench's localizer is not used here because it gives one score for a
//! view, over a flat or a stored square, and searches within a fixed number of
//! samples; a cover needs a score for each texel through a surface that no
//! reconstruction holds yet, and a search whose reach is a share of the
//! square. The projection through the heights ([`WarpMap`]), the reads of the
//! photographs ([`read_source_rect`]) and their grey (`grey_values`) are the
//! crate's.
//!
//! Grey values, samples and scores are `f32`: a photograph's pixel has 8 bits,
//! and a score is compared with bars of two digits. The running sums of the
//! local scores are `f64`, because a sum of squares over the whole grid is
//! subtracted from another of nearly the same size.

use nalgebra::Vector3;

use crate::bench::nearby::grey_values;
use crate::camera::sampler::{read_source_rect, LevelRect, RegionPool};
use crate::camera::{PhotographReadError, WarpMap};
use crate::patch::cloud::OrientedPatch;
use crate::progress::Progress;

use super::starts::Photo;
use super::RESOLUTION;

/// A patch as the cover measures it: its square, the height of its surface at
/// each texel, and the texels that are on its surface.
#[derive(Clone)]
pub(super) struct Surface {
    pub(super) patch: OrientedPatch,
    /// Per texel, the height along the normal in half-extents, `0` where the
    /// texel is not on the surface.
    pub(super) heights: Vec<f64>,
    /// Per texel, whether it is on the surface.
    pub(super) included: Vec<bool>,
}

impl Surface {
    /// The flat square of `patch`, every texel on it.
    pub(super) fn flat(patch: OrientedPatch) -> Self {
        Self {
            patch,
            heights: vec![0.0; RESOLUTION * RESOLUTION],
            included: vec![true; RESOLUTION * RESOLUTION],
        }
    }

    /// The square's centre.
    pub(super) fn centre(&self) -> Vector3<f64> {
        self.patch.center.coords
    }

    /// The square's half-extent.
    pub(super) fn half(&self) -> f64 {
        self.patch.half_extent[0]
    }

    /// The height at `(s, t)`, bilinear between the texels' centres and kept
    /// at the outermost ones past them. Unlike a stored surface's height
    /// (`PatchSurfaceHeights::height_at`) it has one everywhere, so the parts
    /// of a square the step did not measure are judged too, as flat.
    pub(super) fn height_at(&self, s: f64, t: f64) -> f64 {
        let half = 0.5 * RESOLUTION as f64;
        let last = (RESOLUTION - 1) as f64;
        let x = ((s + 1.0) * half - 0.5).clamp(0.0, last);
        let y = ((1.0 - t) * half - 0.5).clamp(0.0, last);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(RESOLUTION - 1), (y0 + 1).min(RESOLUTION - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let at = |row: usize, col: usize| self.heights[row * RESOLUTION + col];
        (1.0 - fy) * ((1.0 - fx) * at(y0, x0) + fx * at(y0, x1))
            + fy * ((1.0 - fx) * at(y1, x0) + fx * at(y1, x1))
    }

    /// The pixels of `photo` that `side × side` samples of the surface project
    /// to.
    fn map(&self, photo: &Photo<'_>, side: usize) -> Option<WarpMap> {
        let step = 2.0 / side as f64;
        let heights: Vec<f64> = (0..side * side)
            .map(|k| {
                let (row, col) = (k / side, k % side);
                self.height_at(
                    (col as f64 + 0.5) * step - 1.0,
                    1.0 - (row as f64 + 0.5) * step,
                )
            })
            .collect();
        WarpMap::from_patch_texel_heights(
            &self.patch,
            &heights,
            photo.view.camera,
            photo.view.cam_from_world,
        )
    }

    /// The square's side in `photo`, in its pixels, were it facing the camera.
    pub(super) fn side_px(&self, photo: &Photo<'_>) -> f64 {
        2.0 * self.half() * photo.scale(&self.centre())
    }
}

/// How large the window of a texel's score is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Window {
    /// The same number of the reference's pixels at every size of square,
    /// [`WINDOW_TEXELS`] texels of the smallest square.
    Pixels,
    /// The same share of the square at every size, [`WINDOW_SHARE`].
    Share,
}

/// The side of [`Window::Pixels`], in texels of the smallest square. A window
/// needs a number of pixels to tell a match from chance, and that number does
/// not change with the size of the square. At 1.5 pixels a texel it is 21.
const WINDOW_TEXELS: f64 = 14.0;
/// The side of [`Window::Share`], as a share of the square's.
const WINDOW_SHARE: f64 = 13.0 / 120.0;
/// The fewest and the most samples a side of a texel its score is read on.
const MIN_SAMPLES_PER_TEXEL: usize = 2;
const MAX_SAMPLES_PER_TEXEL: f64 = 7.0;
/// About how many samples a side the search for the shift is scored on.
const SEARCH_GRID: usize = 42;
/// The fewest samples a score is made from.
const MIN_SAMPLES: usize = 20;
/// The search stops once its step is at most this many pixels.
const SEARCH_END_PX: f64 = 0.2;
/// The variance, in squared grey levels of 255, under which a window of the
/// reference has nothing to match.
const MIN_TEXTURE_VARIANCE: f64 = 9.0;

/// How far from where it is expected a photograph's keypoint is sought.
#[derive(Debug, Clone, Copy)]
pub(super) struct Reach {
    /// Pixels at any size, in texels of the smallest square: the error of a
    /// keypoint or of a projection.
    pub(super) texels: f64,
    /// And this share of the square's side in the photograph: the error of the
    /// square's depth and tilt.
    pub(super) share: f64,
}

/// What a photograph shows of a patch.
pub(super) struct Match {
    /// Where the patch's centre is in it.
    pub(super) keypoint: [f64; 2],
    /// The whole square's score.
    pub(super) zncc: f32,
    /// Per window asked for, each texel's score, `NaN` where the photographs
    /// or the texture do not allow one.
    pub(super) texels: Vec<Vec<f32>>,
}

/// What the matching reads the photographs through.
pub(super) struct Matcher<'a> {
    pub(super) photos: &'a [Photo<'a>],
    pub(super) pool: &'a RegionPool,
    pub(super) progress: &'a Progress<'a>,
    /// Photograph pixels a texel of the smallest square spans.
    pub(super) min_texel_px: f64,
}

/// The reference photograph's samples of one surface.
pub(super) struct Template<'s> {
    surface: &'s Surface,
    /// Samples a side of the texels' grid, and of the search's.
    fine: usize,
    coarse: usize,
    coarse_grey: Vec<f32>,
    /// The texels' grid, where any window was asked for.
    fine_grey: Vec<f32>,
    windows: Vec<usize>,
}

impl Matcher<'_> {
    /// The samples of `surface` in the reference photograph `image`, its
    /// centre at `keypoint`, for matches scored with `windows`. `None` where
    /// the photograph shows none of it.
    pub(super) fn template<'s>(
        &self,
        surface: &'s Surface,
        image: u32,
        keypoint: [f64; 2],
        windows: &[Window],
    ) -> Result<Option<Template<'s>>, PhotographReadError> {
        let photo = &self.photos[image as usize];
        let side_px = surface.side_px(photo);
        let per_texel = side_px / RESOLUTION as f64;
        let per_texel = per_texel.min(MAX_SAMPLES_PER_TEXEL).round() as usize;
        let fine = per_texel.max(MIN_SAMPLES_PER_TEXEL) * RESOLUTION;
        let coarse = fine / (fine / SEARCH_GRID).max(2);
        let Some(offset) = offset_of(surface, photo, keypoint) else {
            return Ok(None);
        };
        let read = |side: usize, blur: f64| -> Result<Option<Vec<f32>>, PhotographReadError> {
            let Some(map) = surface.map(photo, side) else {
                return Ok(None);
            };
            let spacing = side_px / side as f64 / blur;
            let tile = self.tile(photo, &map, offset, 0.0, spacing)?;
            Ok(tile.map(|tile| tile.samples(&map, offset)))
        };
        let Some(mut coarse_grey) = read(coarse, COARSE_BLUR)? else {
            return Ok(None);
        };
        for (k, grey) in coarse_grey.iter_mut().enumerate() {
            let texel = |i: usize| (2 * i + 1) * RESOLUTION / (2 * coarse);
            if !surface.included[texel(k / coarse) * RESOLUTION + texel(k % coarse)] {
                *grey = f32::NAN;
            }
        }
        let fine_grey = if windows.is_empty() {
            Vec::new()
        } else {
            match read(fine, 1.0)? {
                Some(grey) => grey,
                None => return Ok(None),
            }
        };
        let windows = windows
            .iter()
            .map(|window| {
                let share = match window {
                    Window::Pixels => WINDOW_TEXELS * self.min_texel_px / side_px,
                    Window::Share => WINDOW_SHARE,
                };
                (((share * fine as f64).round() as usize).clamp(5, fine)) | 1
            })
            .collect();
        Ok(Some(Template {
            surface,
            fine,
            coarse,
            coarse_grey,
            fine_grey,
            windows,
        }))
    }

    /// Where photograph `image` shows `template`'s patch, sought within
    /// `reach` of `expected`, and how well it agrees there. `None` where no
    /// shift within reach has enough samples on both photographs.
    ///
    /// The search scores the nine shifts of a 3 × 3 grid, takes the best as
    /// the next grid's middle, and halves the grid's step.
    pub(super) fn find(
        &self,
        template: &Template<'_>,
        image: u32,
        expected: [f64; 2],
        reach: Reach,
    ) -> Result<Option<Match>, PhotographReadError> {
        self.progress
            .check_cancel()
            .map_err(|_| PhotographReadError::Cancelled)?;
        let photo = &self.photos[image as usize];
        let surface = template.surface;
        let Some(offset) = offset_of(surface, photo, expected) else {
            return Ok(None);
        };
        let side_px = surface.side_px(photo);
        let reach = reach.texels * self.min_texel_px + reach.share * side_px;
        let Some(map) = surface.map(photo, template.coarse) else {
            return Ok(None);
        };
        let spacing = side_px / template.coarse as f64 / COARSE_BLUR;
        let Some(tile) = self.tile(photo, &map, offset, reach, spacing)? else {
            return Ok(None);
        };
        let mut best: Option<(f32, [f64; 2])> = None;
        let mut step = reach / 3.0;
        while step > SEARCH_END_PX {
            let middle = best.map_or([0.0; 2], |(_, shift)| shift);
            for dx in [-1.0, 0.0, 1.0] {
                for dy in [-1.0, 0.0, 1.0] {
                    let shift: [f64; 2] = [middle[0] + dx * step, middle[1] + dy * step];
                    if shift[0].abs().max(shift[1].abs()) > reach {
                        continue;
                    }
                    let at = [offset[0] + shift[0], offset[1] + shift[1]];
                    let samples = tile.samples(&map, at);
                    if let Some(zncc) = zncc(&samples, &template.coarse_grey) {
                        if best.is_none_or(|(most, _)| zncc > most) {
                            best = Some((zncc, shift));
                        }
                    }
                }
            }
            if best.is_none() {
                return Ok(None);
            }
            step /= 2.0;
        }
        let Some((zncc, shift)) = best else {
            return Ok(None);
        };
        let mut texels = Vec::with_capacity(template.windows.len());
        if !template.windows.is_empty() {
            let n = template.fine;
            let at = [offset[0] + shift[0], offset[1] + shift[1]];
            let Some(map) = surface.map(photo, n) else {
                return Ok(None);
            };
            let Some(tile) = self.tile(photo, &map, at, 0.0, side_px / n as f64)? else {
                return Ok(None);
            };
            let sums = Sums::new(&tile.samples(&map, at), &template.fine_grey, n);
            for &window in &template.windows {
                texels.push(sums.texel_scores(window));
            }
        }
        Ok(Some(Match {
            keypoint: [expected[0] + shift[0], expected[1] + shift[1]],
            zncc,
            texels,
        }))
    }

    /// The grey of the part of `photo` the positions of `map` moved by
    /// `offset` read, `reach` px further on every side, at the pyramid level
    /// whose pixels are nearest `spacing` px wide. `None` where no position is
    /// on the photograph.
    fn tile(
        &self,
        photo: &Photo<'_>,
        map: &WarpMap,
        offset: [f64; 2],
        reach: f64,
        spacing: f64,
    ) -> Result<Option<GreyTile>, PhotographReadError> {
        let layout = photo.view.source.layout();
        // The next level is taken once its pixels are at most 2^0.25 = 1.19
        // times as wide as the spacing.
        let level = (spacing.max(1e-3).log2() + 0.25).floor().max(0.0) as usize;
        let level = level.min(layout.levels().saturating_sub(1));
        let (width, height) = layout.level_size(level);
        let scale = 1.0 / f64::from(1u32 << level);
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for row in 0..map.height() {
            for col in 0..map.width() {
                if let Some((x, y)) = map.get(col, row) {
                    for (axis, v) in [f64::from(x), f64::from(y)].into_iter().enumerate() {
                        low[axis] = low[axis].min(v);
                        high[axis] = high[axis].max(v);
                    }
                }
            }
        }
        let bounds = |axis: usize, size: u32| {
            let first = ((low[axis] + offset[axis] - reach) * scale - 0.5).floor();
            let last = ((high[axis] + offset[axis] + reach) * scale - 0.5).floor() + 2.0;
            let clip = |v: f64| v.clamp(0.0, f64::from(size)) as u32;
            (clip(first), clip(last))
        };
        let ((x0, x1), (y0, y1)) = (bounds(0, width), bounds(1, height));
        if low[0] > high[0] || x1 < x0 + 2 || y1 < y0 + 2 {
            return Ok(None);
        }
        let rect = LevelRect { x0, y0, x1, y1 };
        let read = read_source_rect(photo.view.source, self.pool, level, rect, self.progress)?;
        Ok(Some(GreyTile {
            grey: grey_values(read.image()),
            width: rect.width() as usize,
            height: rect.height() as usize,
            origin: [f64::from(x0), f64::from(y0)],
            scale,
        }))
    }
}

/// How many times finer than the spacing of its samples the search reads the
/// photographs: smoothed to the whole spacing, neighbouring shifts would score
/// too much alike for the last steps of the search.
const COARSE_BLUR: f64 = 1.5;

/// How far `keypoint` is from where `surface`'s centre projects in `photo`.
pub(super) fn offset_of(
    surface: &Surface,
    photo: &Photo<'_>,
    keypoint: [f64; 2],
) -> Option<[f64; 2]> {
    let centre = photo.camera.project(&surface.centre())?;
    Some(photo.camera.pixel_offset(centre, keypoint))
}

/// A rectangle of a photograph's pyramid level, in grey.
struct GreyTile {
    grey: Vec<f32>,
    width: usize,
    height: usize,
    /// The level's pixel the rectangle starts at.
    origin: [f64; 2],
    /// Level pixels a photograph pixel.
    scale: f64,
}

impl GreyTile {
    /// The bilinear samples at `map`'s positions moved by `offset`, `NaN`
    /// where one is off the rectangle.
    fn samples(&self, map: &WarpMap, offset: [f64; 2]) -> Vec<f32> {
        let mut out = Vec::with_capacity(map.width() as usize * map.height() as usize);
        for row in 0..map.height() {
            for col in 0..map.width() {
                out.push(
                    map.get(col, row)
                        .and_then(|(x, y)| {
                            let x = (f64::from(x) + offset[0]) * self.scale - 0.5 - self.origin[0];
                            let y = (f64::from(y) + offset[1]) * self.scale - 0.5 - self.origin[1];
                            if !(x >= 0.0 && y >= 0.0) {
                                return None;
                            }
                            let (x0, y0) = (x as usize, y as usize);
                            if x0 + 1 >= self.width || y0 + 1 >= self.height {
                                return None;
                            }
                            let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
                            let at = y0 * self.width + x0;
                            let g = &self.grey;
                            let top = g[at] + fx * (g[at + 1] - g[at]);
                            let below = at + self.width;
                            let bottom = g[below] + fx * (g[below + 1] - g[below]);
                            Some(top + fy * (bottom - top))
                        })
                        .unwrap_or(f32::NAN),
                );
            }
        }
        out
    }
}

/// The normalised correlation of the samples both `a` and `b` have, `None`
/// with fewer than [`MIN_SAMPLES`].
fn zncc(a: &[f32], b: &[f32]) -> Option<f32> {
    let both = || {
        a.iter()
            .zip(b)
            .filter(|(a, b)| !a.is_nan() && !b.is_nan())
            .map(|(&a, &b)| (a, b))
    };
    let (mut n, mut sum_a, mut sum_b) = (0usize, 0f32, 0f32);
    for (a, b) in both() {
        n += 1;
        sum_a += a;
        sum_b += b;
    }
    if n < MIN_SAMPLES {
        return None;
    }
    let (mean_a, mean_b) = (sum_a / n as f32, sum_b / n as f32);
    let (mut aa, mut bb, mut ab) = (0f32, 0f32, 0f32);
    for (a, b) in both() {
        let (a, b) = (a - mean_a, b - mean_b);
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    // A square with no texture at all agrees with nothing.
    Some(ab / (aa * bb + 1e-6).sqrt())
}

/// The running sums over an `n × n` grid that a window's correlation is read
/// from, over the samples both photographs have.
struct Sums {
    n: usize,
    /// `(n + 1)²` entries of: the count, `Σa`, `Σb`, `Σa²`, `Σb²`, `Σab`.
    table: Vec<[f64; 6]>,
}

impl Sums {
    fn new(a: &[f32], b: &[f32], n: usize) -> Self {
        let mut table = vec![[0.0; 6]; (n + 1) * (n + 1)];
        for row in 0..n {
            let mut line = [0.0; 6];
            for col in 0..n {
                let (a, b) = (f64::from(a[row * n + col]), f64::from(b[row * n + col]));
                if !a.is_nan() && !b.is_nan() {
                    for (sum, v) in line.iter_mut().zip([1.0, a, b, a * a, b * b, a * b]) {
                        *sum += v;
                    }
                }
                let above = table[row * (n + 1) + col + 1];
                let at = &mut table[(row + 1) * (n + 1) + col + 1];
                for k in 0..6 {
                    at[k] = above[k] + line[k];
                }
            }
        }
        Self { n, table }
    }

    /// The sums over rows `y0..y1` and columns `x0..x1`.
    fn over(&self, y0: usize, y1: usize, x0: usize, x1: usize) -> [f64; 6] {
        let at = |y: usize, x: usize| &self.table[y * (self.n + 1) + x];
        let (a, b, c, d) = (at(y1, x1), at(y0, x1), at(y1, x0), at(y0, x0));
        std::array::from_fn(|k| a[k] - b[k] - c[k] + d[k])
    }

    /// Per texel, the mean over its samples of the correlation in a window of
    /// `window` samples a side about each; `NaN` where half of its samples or
    /// fewer have one. A sample has one where both photographs show it and the
    /// reference has texture in its window.
    fn texel_scores(&self, window: usize) -> Vec<f32> {
        let (n, half) = (self.n, window / 2);
        let per = n / RESOLUTION;
        let mut sums = vec![(0usize, 0f64); RESOLUTION * RESOLUTION];
        for row in 0..n {
            let (y0, y1) = (row.saturating_sub(half), (row + half + 1).min(n));
            for col in 0..n {
                if self.over(row, row + 1, col, col + 1)[0] < 0.5 {
                    continue;
                }
                let (x0, x1) = (col.saturating_sub(half), (col + half + 1).min(n));
                let [count, a, b, aa, bb, ab] = self.over(y0, y1, x0, x1);
                let (a, b) = (a / count, b / count);
                let var_a = (aa / count - a * a).max(1e-3);
                let var_b = (bb / count - b * b).max(1e-3);
                if var_b <= MIN_TEXTURE_VARIANCE {
                    continue;
                }
                let sum = &mut sums[row / per * RESOLUTION + col / per];
                sum.0 += 1;
                sum.1 += (ab / count - a * b) / (var_a * var_b).sqrt();
            }
        }
        sums.iter()
            .map(|&(count, sum)| {
                if 2 * count > per * per {
                    (sum / count as f64) as f32
                } else {
                    f32::NAN
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pattern with texture in every window.
    fn pattern(n: usize) -> Vec<f32> {
        (0..n * n)
            .map(|k| {
                let (y, x) = ((k / n) as f32, (k % n) as f32);
                120.0 + 50.0 * (0.9 * x).sin() * (0.7 * y + 0.3 * x).cos()
            })
            .collect()
    }

    /// A texel's score is the correlation of its windows: 1 against the same
    /// picture with another brightness and contrast, -1 against the negative,
    /// and absent where the reference has no texture or one photograph has no
    /// sample.
    #[test]
    fn a_texels_score_follows_the_picture_and_not_its_brightness() {
        let n = 2 * RESOLUTION;
        let reference = pattern(n);
        let brighter: Vec<f32> = reference.iter().map(|v| 0.5 * v + 90.0).collect();
        let negative: Vec<f32> = reference.iter().map(|v| 255.0 - v).collect();
        let scores = |a: &[f32], b: &[f32]| Sums::new(a, b, n).texel_scores(9);
        assert!(scores(&brighter, &reference).iter().all(|z| *z > 0.999));
        assert!(scores(&negative, &reference).iter().all(|z| *z < -0.999));

        let flat = vec![120.0; n * n];
        assert!(scores(&reference, &flat).iter().all(|z| z.is_nan()));
        let mut left_only = brighter.clone();
        for (k, v) in left_only.iter_mut().enumerate() {
            if k % n >= n / 2 {
                *v = f32::NAN;
            }
        }
        for (k, z) in scores(&left_only, &reference).iter().enumerate() {
            assert_eq!(z.is_nan(), k % RESOLUTION >= RESOLUTION / 2, "texel {k}");
        }
    }
}
