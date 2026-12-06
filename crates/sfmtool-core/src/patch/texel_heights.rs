// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-texel height reading of a measured patch surface: for each texel,
//! the height offset from its base height at which the views that see it
//! agree best, how well they agree there, and how sharply that agreement
//! peaks.
//!
//! `specs/core/patch/texel-height-reading.md` is the design.
//! [`read_texel_heights`] reads one patch, at base heights the caller gives;
//! [`read_reconstruction_texel_heights`] reads the measured points of a
//! reconstruction at their stored heights, through their observations'
//! visibility bits.
//!
//! **Precision.** The geometry (the patch frame, the heights and the
//! projections) is `f64`, as every warp map builds it. The grey samples, their
//! normalisation and the residual sums are `f32`: a sample is a blend of 8-bit
//! pixels, so it holds under three significant digits, and is kept unrounded
//! because an offset that moves a view by a fraction of a pixel changes it
//! by a fraction of a level; a texel's sums run
//! over at most `(2ρ + 1)²` samples of each view (`ρ` the window radius), a
//! few hundred terms whose `f32` rounding bound, about `n · 2⁻²⁴`, is under
//! `10⁻⁴` of the sum, far below the differences between neighbouring offsets
//! that the reading compares. The reported offsets are `f32`: the height
//! codes' finest step is about `0.0016` half-extents, a thousand times an
//! `f32`'s rounding at a height of `1`.

use std::fmt;
use std::sync::atomic::AtomicUsize;

use rayon::prelude::*;

use crate::camera::image::ImageF32WithGrad;
use crate::camera::sampler::{
    render_source_tile_with_grad_into, RegionPool, SamplerChoice, ViewRegions,
};
use crate::camera::warp_map::surface_displacement;
use crate::camera::{PhotographReadError, WarpMap};
use crate::features::optical_flow::MATCHER_GRAY_FORMULA;
use crate::features::sift::gray::ImageToGray;
use crate::numeric::median;
use crate::patch::cloud::{HalfvecArraysError, OrientedPatch, PatchCloud};
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::SfmrReconstruction;
use sfmtool_sfmr_format::{decode_patch_height, unpack_visibility_bits, PatchSurfaceStatus};

#[cfg(test)]
mod tests;

/// The most height offsets one reading renders each view at. Each offset
/// renders every view once, so a search past it is a mistake in the call
/// rather than a reading: `±1` half-extent at the default step is 41.
pub const MAX_TEXEL_HEIGHT_OFFSETS: usize = 1001;

/// Scale from a median absolute deviation to the standard deviation of a
/// normal distribution, `1 / Φ⁻¹(3/4)`.
const MAD_TO_SIGMA: f32 = 1.482_6;

/// The least grey spread a view is normalised by: one level of the 8-bit
/// tile, below which a spread is the tile's own rounding.
const MIN_GREY_SPREAD: f32 = 1.0 / 255.0;

/// How [`read_texel_heights`] searches.
///
/// `specs/core/patch/texel-height-reading.md` § "Parameters" says what each
/// default is set against.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelHeightOptions {
    /// How far the offsets reach either side of each texel's base height, in
    /// half-extents. The search is the offsets `j · step` for every integer
    /// `j` with `|j| ≤ round(search / step)`. Finite and above `0`. `1`.
    pub search_half_extents: f64,
    /// The spacing of the offsets, in half-extents. Finite, above `0` and at
    /// most [`Self::search_half_extents`]. `0.05`.
    pub step_half_extents: f64,
    /// The window a texel's agreement is read over: the texels at most this
    /// many columns and rows from it, `(2ρ + 1)²` of them inside the grid.
    /// A radius past the grid reads the whole grid. `1`.
    pub window_radius: usize,
    /// The sampler each view renders with, chosen once per view from its
    /// tile's Jacobian on the base heights' flat frame and kept at every
    /// offset. [`SamplerChoice::per_view`].
    pub sampler: SamplerChoice,
}

impl Default for TexelHeightOptions {
    fn default() -> Self {
        Self {
            search_half_extents: 1.0,
            step_half_extents: 0.05,
            window_radius: 1,
            sampler: SamplerChoice::per_view(),
        }
    }
}

impl TexelHeightOptions {
    /// The offsets the search renders, ascending and symmetric about `0`, in
    /// half-extents, or the error naming the option out of its range: a
    /// search or a step that is not finite and above `0`, a step past the
    /// search, or more than [`MAX_TEXEL_HEIGHT_OFFSETS`] offsets.
    pub fn offsets(&self) -> Result<Vec<f64>, TexelHeightError> {
        let bad = |what: String| Err(TexelHeightError::Options(what));
        let (search, step) = (self.search_half_extents, self.step_half_extents);
        if !(search.is_finite() && search > 0.0) {
            return bad(format!(
                "search_half_extents must be finite and above 0, got {search}"
            ));
        }
        if !(step.is_finite() && step > 0.0 && step <= search) {
            return bad(format!(
                "step_half_extents must be finite, above 0 and at most search_half_extents \
                 ({search}), got {step}"
            ));
        }
        let half = (search / step).round();
        if 2.0 * half + 1.0 > MAX_TEXEL_HEIGHT_OFFSETS as f64 {
            return bad(format!(
                "a search of {search} half-extents at a step of {step} renders {} offsets, \
                 more than {MAX_TEXEL_HEIGHT_OFFSETS}",
                2.0 * half + 1.0
            ));
        }
        let half = half as i64;
        Ok((-half..=half).map(|j| j as f64 * step).collect())
    }
}

/// One view of the patch [`read_texel_heights`] reads.
#[derive(Clone)]
pub struct TexelHeightView<'a> {
    /// The view's camera, pose and photograph.
    pub view: ProjectedImage<'a>,
    /// Where the view's photograph shows the patch centre, in source-image
    /// px; the view renders through the patch re-anchored on it
    /// ([`OrientedPatch::seen_at_keypoint`]), as every stored bitmap and
    /// observation reading does. `None` renders through the patch itself.
    pub keypoint: Option<[f64; 2]>,
    /// Per texel of the `R × R` grid, row-major: whether the view sees the
    /// surface there, its visibility bit.
    pub visible: Vec<bool>,
}

/// What [`read_texel_heights`] read: per texel of the `R × R` grid,
/// row-major, the offset from the texel's base height at which the views
/// agree best and what was read there.
///
/// A texel is read where its base height is given and at least two views see
/// it at some offset; every column holds `NaN` (and `view_counts` `0`) at a
/// texel not read.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelHeightReading {
    /// `R`, the grid's edge.
    pub resolution: usize,
    /// The best offset, in half-extents along the patch normal, added to the
    /// base height: the offset of least residual, refined between its two
    /// neighbours by the parabola through the three. At the end of the
    /// search, or beside an offset no residual was read at, it is that grid
    /// offset unrefined.
    pub offsets: Vec<f32>,
    /// The residual at the best grid offset, the least over the search: the
    /// views' variance about their mean, pooled over the window's samples,
    /// in units of each view's grey spread squared ([`read_texel_heights`]).
    /// `0` where the views agree exactly, about `1` where they share nothing
    /// but each normalised view's spread.
    pub residuals: Vec<f32>,
    /// The residual at the base height, offset `0`.
    pub base_residuals: Vec<f32>,
    /// The second derivative of the residual in the offset at the best
    /// offset, per half-extent squared, from the parabola through the best
    /// grid offset and its two neighbours: how sharply the agreement peaks.
    /// `NaN` where the offset is not refined.
    pub curvatures: Vec<f32>,
    /// The standard deviation of the best offset, in half-extents,
    /// `sqrt(2 · residual / (n · curvature))` with `n` the window's residual
    /// degrees of freedom at the best grid offset. Infinite where the
    /// curvature is `0`, and `NaN` where the curvature is `NaN`.
    pub sigmas: Vec<f32>,
    /// How many views see the texel at the best grid offset: its visibility
    /// bit is set and it lands on the photograph.
    pub view_counts: Vec<u16>,
    /// Per view given, then per texel (`views.len() · R²`): that view's
    /// squared deviation from the views' mean over the window at the best
    /// grid offset, scaled so that its expected value is the residual's,
    /// `NaN` where the view does not see the texel there or the texel is not
    /// read.
    pub view_residuals: Vec<f32>,
}

/// Why [`read_texel_heights`] or [`read_reconstruction_texel_heights`]
/// could not read.
#[derive(Debug, Clone, PartialEq)]
pub enum TexelHeightError {
    /// An option is out of its range; the text says which.
    Options(String),
    /// The base heights are not `R²` long for an `R` of at least `2`.
    Heights {
        /// The length given.
        len: usize,
    },
    /// A view's visibility is not one entry per texel.
    Visibility {
        /// The view, as an index into the views given.
        view: usize,
        /// The length given.
        len: usize,
        /// The grid's texel count.
        texels: usize,
    },
    /// The patch is a point at infinity, whose heights have no meaning: a
    /// height along its normal moves no view's projection.
    AtInfinity,
    /// The patch frame gives no normal (its half-extent vectors are zero or
    /// parallel).
    NoNormal,
    /// The reconstruction holds no patch surface.
    NoPatchSurface,
    /// The reconstruction carries no inline keypoints to anchor the views
    /// on.
    NoInlineKeypoints,
    /// The reconstruction's stored patch frames are inconsistent.
    Frames(HalfvecArraysError),
    /// A point asked for is past the reconstruction's points.
    PointOutOfRange {
        /// The point given.
        point: usize,
        /// The reconstruction's point count.
        points: usize,
    },
    /// The views are not one per image of the reconstruction.
    ViewCount {
        /// The views given.
        views: usize,
        /// The reconstruction's image count.
        images: usize,
    },
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The reading was cancelled.
    Cancelled,
}

impl fmt::Display for TexelHeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Options(what) => write!(f, "{what}"),
            Self::Heights { len } => write!(
                f,
                "the base heights must hold R² values for a grid of R ≥ 2 texels a side, \
                 got {len}"
            ),
            Self::Visibility { view, len, texels } => write!(
                f,
                "view {view}'s visibility has {len} entries, not one per texel ({texels})"
            ),
            Self::AtInfinity => write!(
                f,
                "the patch is a point at infinity, whose heights move no view's projection"
            ),
            Self::NoNormal => write!(f, "the patch frame gives no normal"),
            Self::NoPatchSurface => write!(f, "the reconstruction holds no patch surface"),
            Self::NoInlineKeypoints => write!(
                f,
                "the reconstruction has no inline keypoints to anchor the views on"
            ),
            Self::Frames(e) => write!(f, "patch frames: {e}"),
            Self::PointOutOfRange { point, points } => {
                write!(f, "point {point} is past the {points} points")
            }
            Self::ViewCount { views, images } => write!(
                f,
                "{views} views were given for a reconstruction of {images} images"
            ),
            Self::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            Self::Cancelled => write!(f, "the texel height reading was cancelled"),
        }
    }
}

impl std::error::Error for TexelHeightError {}

impl From<Cancelled> for TexelHeightError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhotographReadError> for TexelHeightError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// Read the height of each texel of `patch`'s surface from `views`: for
/// each texel, the offset from its base height in `heights` at which the
/// views that see it agree best, the residual there and at the base height,
/// how sharply the residual rises either side, and how many views saw it.
///
/// `heights` holds the base height of each texel of the `R × R` grid,
/// row-major, in half-extents along the patch normal; a `NaN` texel is off
/// the surface: no view samples it and it is not read. Each view is rendered
/// as an `R × R` tile through the patch re-anchored on its keypoint, at the
/// base heights plus each offset of [`TexelHeightOptions::offsets`], one
/// offset shared by every texel of a render; a sample counts for a view where
/// its visibility bit is set and it lands on the photograph. Each view's
/// grey in each render is normalised by its median and its median absolute
/// deviation over the samples it sees in that render.
///
/// At each offset and each sample that at least two views see, the residual
/// is the views' squared deviations from their mean, and a texel's residual
/// is their sum over its window divided by the window's degrees of freedom,
/// the sum of each sample's view count less one. A texel takes a residual
/// at an offset only where at least two views see the texel itself there.
/// The best offset is the one of least residual, ties going to the offset
/// nearest `0`, refined by the parabola through it and its two neighbours
/// ([`TexelHeightReading`]). No view is a reference: every view that sees a
/// sample counts the same there.
///
/// Reports through `progress` only by passing it to each tile render, and
/// stops when it is cancelled.
///
/// # Errors
///
/// [`TexelHeightError`] for options out of their range, base heights that
/// are not `R²` long for an `R` of at least `2`, a visibility that is not one
/// entry per texel, a point at infinity, a frame that gives no normal, a
/// photograph that could not be read, or a cancelled call.
pub fn read_texel_heights(
    patch: &OrientedPatch,
    heights: &[f64],
    views: &[TexelHeightView<'_>],
    pool: &RegionPool,
    options: &TexelHeightOptions,
    progress: &Progress<'_>,
) -> Result<TexelHeightReading, TexelHeightError> {
    let offsets = options.offsets()?;
    let r = heights.len().isqrt();
    if r < 2 || r * r != heights.len() {
        return Err(TexelHeightError::Heights { len: heights.len() });
    }
    let texels = r * r;
    for (view, v) in views.iter().enumerate() {
        if v.visible.len() != texels {
            return Err(TexelHeightError::Visibility {
                view,
                len: v.visible.len(),
                texels,
            });
        }
    }
    if patch.w == 0.0 {
        return Err(TexelHeightError::AtInfinity);
    }
    if surface_displacement(patch).is_none() {
        return Err(TexelHeightError::NoNormal);
    }
    let renders = views
        .iter()
        .map(|v| render_view(patch, heights, v, &offsets, pool, options, progress))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(read_renders(
        &renders,
        heights,
        r,
        &offsets,
        options.window_radius.min(r - 1),
    ))
}

/// One view's normalised grey at each offset, and where it sees the surface.
struct ViewRender {
    /// Per offset, then per sample: the normalised grey.
    z: Vec<f32>,
    /// Per offset, then per sample: whether the view sees the sample.
    seen: Vec<bool>,
}

/// Render `v` at the base heights plus each of `offsets`, `None` where the
/// view sees no sample at any of them.
#[allow(clippy::too_many_arguments)]
fn render_view(
    patch: &OrientedPatch,
    heights: &[f64],
    v: &TexelHeightView<'_>,
    offsets: &[f64],
    pool: &RegionPool,
    options: &TexelHeightOptions,
    progress: &Progress<'_>,
) -> Result<Option<ViewRender>, TexelHeightError> {
    let texels = heights.len();
    if !v.visible.iter().any(|&b| b) {
        return Ok(None);
    }
    let view = &v.view;
    let r = texels.isqrt();
    let frame = patch.seen_at_keypoint(view.camera, view.cam_from_world, v.keypoint);
    let sampler =
        options
            .sampler
            .for_patch_frame(&frame, view.camera, view.cam_from_world, r as u32);
    let mut regions = ViewRegions::new(view.source, pool);
    let to_gray =
        ImageToGray::new(MATCHER_GRAY_FORMULA, None).expect("the matcher's grey formula is valid");
    let mut grey = Vec::with_capacity(offsets.len() * texels);
    let mut seen = Vec::with_capacity(offsets.len() * texels);
    let mut shifted = vec![0.0; texels];
    let mut tile = ImageF32WithGrad::empty();
    for &offset in offsets {
        progress.check_cancel()?;
        for (s, &h) in shifted.iter_mut().zip(heights) {
            *s = h + offset;
        }
        let Some(mut map) =
            WarpMap::from_patch_texel_heights(&frame, &shifted, view.camera, view.cam_from_world)
        else {
            // The frame was checked to give a normal and the heights to be
            // a square, so the map is always built.
            return Err(TexelHeightError::NoNormal);
        };
        // The tile's unrounded values: an offset that moves a view by a
        // fraction of a pixel changes them by a fraction of an 8-bit level,
        // which a tile rounded to 8 bits would turn into steps.
        render_source_tile_with_grad_into(&mut regions, &mut map, sampler, &mut tile, progress)?;
        let channels = tile.channels() as usize;
        let values = tile.value();
        grey.extend((0..texels).map(|k| {
            let at = k * channels;
            let [red, green, blue] = if channels >= 3 {
                [values[at], values[at + 1], values[at + 2]]
            } else {
                [values[at]; 3]
            };
            to_gray.gray(red / 255.0, green / 255.0, blue / 255.0)
        }));
        seen.extend(
            (0..texels).map(|k| v.visible[k] && map.is_valid((k % r) as u32, (k / r) as u32)),
        );
    }
    // Normalise each render by its own median and spread over the samples
    // the view sees in it. A normalisation fixed at the base heights would
    // shrink the residual wherever an offset moves a view onto a region of
    // lower contrast, and pull the best offset there.
    let mut z = vec![0.0f32; grey.len()];
    for j in 0..offsets.len() {
        let at = j * texels;
        let values: Vec<f64> = (at..at + texels)
            .filter(|&i| seen[i])
            .map(|i| f64::from(grey[i]))
            .collect();
        if values.is_empty() {
            continue;
        }
        let centre = median(&values);
        let deviations: Vec<f64> = values.iter().map(|g| (g - centre).abs()).collect();
        let spread = (MAD_TO_SIGMA * median(&deviations) as f32).max(MIN_GREY_SPREAD);
        let centre = centre as f32;
        for i in at..at + texels {
            z[i] = (grey[i] - centre) / spread;
        }
    }
    if !seen.iter().any(|&s| s) {
        return Ok(None);
    }
    Ok(Some(ViewRender { z, seen }))
}

/// Per offset, the per-sample sums the window reads.
struct OffsetSums {
    /// Per sample: the views' mean normalised grey, where at least two
    /// views see it.
    mean: Vec<f32>,
    /// Per sample: the views' summed squared deviation from their mean.
    squares: Vec<f32>,
    /// Per sample: how many views see it.
    count: Vec<u16>,
}

/// The reading of the views' renders.
fn read_renders(
    renders: &[Option<ViewRender>],
    heights: &[f64],
    r: usize,
    offsets: &[f64],
    radius: usize,
) -> TexelHeightReading {
    let texels = r * r;
    let n_offsets = offsets.len();
    let views: Vec<&ViewRender> = renders.iter().flatten().collect();
    let sums: Vec<OffsetSums> = (0..n_offsets)
        .map(|j| {
            let mut mean = vec![f32::NAN; texels];
            let mut squares = vec![0.0f32; texels];
            let mut count = vec![0u16; texels];
            for i in 0..texels {
                let at = j * texels + i;
                let (mut n, mut sum) = (0u16, 0.0f32);
                for v in views.iter().filter(|v| v.seen[at]) {
                    n += 1;
                    sum += v.z[at];
                }
                count[i] = n;
                if n < 2 {
                    continue;
                }
                let m = sum / f32::from(n);
                mean[i] = m;
                squares[i] = views
                    .iter()
                    .filter(|v| v.seen[at])
                    .map(|v| (v.z[at] - m) * (v.z[at] - m))
                    .sum();
            }
            OffsetSums {
                mean,
                squares,
                count,
            }
        })
        .collect();
    let window = |c: usize| {
        let (x, y) = (c % r, c / r);
        let ys = y.saturating_sub(radius)..=(y + radius).min(r - 1);
        let xs = x.saturating_sub(radius)..=(x + radius).min(r - 1);
        ys.flat_map(move |yy| xs.clone().map(move |xx| yy * r + xx))
            .filter(|&i| !heights[i].is_nan())
    };
    // Per offset and texel: the residual and its degrees of freedom.
    let residual = |j: usize, c: usize| -> Option<(f32, f32)> {
        let s = &sums[j];
        if heights[c].is_nan() || s.count[c] < 2 {
            return None;
        }
        let (mut squares, mut dof) = (0.0f32, 0.0f32);
        for i in window(c) {
            if s.count[i] >= 2 {
                squares += s.squares[i];
                dof += f32::from(s.count[i] - 1);
            }
        }
        Some((squares / dof, dof))
    };
    let all_views = renders.len();
    let mut reading = TexelHeightReading {
        resolution: r,
        offsets: vec![f32::NAN; texels],
        residuals: vec![f32::NAN; texels],
        base_residuals: vec![f32::NAN; texels],
        curvatures: vec![f32::NAN; texels],
        sigmas: vec![f32::NAN; texels],
        view_counts: vec![0; texels],
        view_residuals: vec![f32::NAN; all_views * texels],
    };
    let base = n_offsets / 2;
    let step = if n_offsets > 1 {
        (offsets[1] - offsets[0]) as f32
    } else {
        0.0
    };
    for c in 0..texels {
        let costs: Vec<Option<(f32, f32)>> = (0..n_offsets).map(|j| residual(j, c)).collect();
        // Least residual, ties to the offset nearest 0, then the lower one.
        let Some(best) = (0..n_offsets)
            .filter(|&j| costs[j].is_some())
            .min_by(|&a, &b| {
                let (ca, cb) = (costs[a].map_or(0.0, |x| x.0), costs[b].map_or(0.0, |x| x.0));
                ca.total_cmp(&cb)
                    .then(a.abs_diff(base).cmp(&b.abs_diff(base)))
                    .then(a.cmp(&b))
            })
        else {
            continue;
        };
        let (at_best, dof) = costs[best].unwrap_or((f32::NAN, f32::NAN));
        reading.base_residuals[c] = costs[base].map_or(f32::NAN, |x| x.0);
        reading.view_counts[c] = sums[best].count[c];
        let around = (best > 0 && best + 1 < n_offsets)
            .then(|| Some((costs[best - 1]?.0, costs[best + 1]?.0)))
            .flatten();
        match around {
            Some((below, above)) => {
                let bend = below - 2.0 * at_best + above;
                let curvature = bend / (step * step);
                let shift = if bend > 0.0 {
                    0.5 * step * (below - above) / bend
                } else {
                    0.0
                };
                reading.offsets[c] = offsets[best] as f32 + shift;
                reading.residuals[c] = at_best;
                reading.curvatures[c] = curvature;
                reading.sigmas[c] = if curvature > 0.0 {
                    (2.0 * at_best / (dof * curvature)).sqrt()
                } else {
                    f32::INFINITY
                };
            }
            None => {
                reading.offsets[c] = offsets[best] as f32;
                reading.residuals[c] = at_best;
            }
        }
        // Each view's own part of the residual at the best grid offset.
        let s = &sums[best];
        let mut v = 0;
        for render in renders {
            let Some(render) = render else {
                v += 1;
                continue;
            };
            let at = best * texels;
            if render.seen[at + c] {
                let (mut total, mut n) = (0.0f32, 0u32);
                for i in window(c) {
                    let k = s.count[i];
                    if k >= 2 && render.seen[at + i] {
                        let d = render.z[at + i] - s.mean[i];
                        total += d * d * f32::from(k) / f32::from(k - 1);
                        n += 1;
                    }
                }
                reading.view_residuals[v * texels + c] = total / n as f32;
            }
            v += 1;
        }
    }
    reading
}

/// The texel height readings of a reconstruction's measured points: each
/// point read, with what was read, and the points asked for that could not
/// be read, by why.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReconstructionTexelHeights {
    /// The points read, ascending, each with its reading. The reading's
    /// [`TexelHeightReading::view_residuals`] has one row per observation of
    /// the point, in track order, `NaN` for an observation whose photograph
    /// is not to hand.
    pub readings: Vec<(usize, TexelHeightReading)>,
    /// Points asked for whose patch surface is not measured.
    pub unmeasured: Vec<usize>,
    /// Measured points asked for that are points at infinity, whose heights
    /// have no meaning ([`TexelHeightError::AtInfinity`]).
    pub at_infinity: Vec<usize>,
}

/// Read the texel heights of `points` of `recon`, or of every point whose
/// patch surface is measured where `points` is `None`, at their stored
/// heights ([`read_texel_heights`]), parallel across points (rayon).
///
/// Each point is read through its stored patch frame, from each of its
/// observations whose photograph `views` holds (`views[image]`), anchored on
/// the observation's stored keypoint and through its visibility bits; an
/// excluded texel is off the surface. A point asked for that is not measured,
/// or is a point at infinity, is listed by why rather than read. Duplicates
/// in `points` are read once. `patches_done`, when given, is bumped once per
/// point read, and `progress` receives a `patches` count about every
/// hundredth of the way.
///
/// # Errors
///
/// Before reading anything: [`TexelHeightError::NoPatchSurface`],
/// [`TexelHeightError::NoInlineKeypoints`], [`TexelHeightError::Frames`],
/// [`TexelHeightError::PointOutOfRange`] for a point past the points,
/// [`TexelHeightError::ViewCount`] where `views` is not one per image, and
/// options out of their range. While reading: a photograph that could not be
/// read, and a cancelled call.
#[allow(clippy::too_many_arguments)]
pub fn read_reconstruction_texel_heights(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[usize]>,
    pool: &RegionPool,
    options: &TexelHeightOptions,
    patches_done: Option<&AtomicUsize>,
    progress: &Progress<'_>,
) -> Result<ReconstructionTexelHeights, TexelHeightError> {
    options.offsets()?;
    let set = &recon.point_set;
    let columns = set
        .patch_surface()
        .ok_or(TexelHeightError::NoPatchSurface)?;
    let keypoints = recon
        .keypoints_xy()
        .ok_or(TexelHeightError::NoInlineKeypoints)?;
    if views.len() != recon.image_count() {
        return Err(TexelHeightError::ViewCount {
            views: views.len(),
            images: recon.image_count(),
        });
    }
    let point_count = recon.point_count();
    let asked: Vec<usize> = match points {
        Some(points) => {
            if let Some(&point) = points.iter().find(|&&p| p >= point_count) {
                return Err(TexelHeightError::PointOutOfRange {
                    point,
                    points: point_count,
                });
            }
            let mut asked = points.to_vec();
            asked.sort_unstable();
            asked.dedup();
            asked
        }
        None => (0..point_count)
            .filter(|&p| columns.status_of(p) == Some(PatchSurfaceStatus::Measured))
            .collect(),
    };
    let cloud = PatchCloud::from_stored_patch_frames(recon).map_err(TexelHeightError::Frames)?;
    let mut patch_of: Vec<Option<usize>> = vec![None; point_count];
    if let Some(cloud) = &cloud {
        for (i, &p) in cloud.point_indexes.iter().enumerate() {
            if let Some(slot) = patch_of.get_mut(p as usize) {
                *slot = Some(i);
            }
        }
    }
    let mut out = ReconstructionTexelHeights::default();
    let mut to_read: Vec<(usize, &OrientedPatch)> = Vec::new();
    for &p in &asked {
        let patch = patch_of[p].and_then(|i| cloud.as_ref().map(|c| &c.patches[i]));
        match patch {
            Some(patch) if columns.status_of(p) == Some(PatchSurfaceStatus::Measured) => {
                if patch.w == 0.0 {
                    out.at_infinity.push(p);
                } else {
                    to_read.push((p, patch));
                }
            }
            _ => out.unmeasured.push(p),
        }
    }
    let r = columns.resolution;
    let texels = r * r;
    let offsets_of = &set.observation_offsets;
    let counter = PatchCounter::new(to_read.len(), patches_done, progress);
    let read: Vec<Result<(usize, TexelHeightReading), TexelHeightError>> = to_read
        .par_iter()
        .map(|&(p, patch)| {
            progress.check_cancel()?;
            let heights: Vec<f64> = columns
                .height_codes_y_x
                .index_axis(ndarray::Axis(0), p)
                .iter()
                .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
                .collect();
            let observations = offsets_of[p]..offsets_of[p + 1];
            let mut rows = Vec::new();
            let mut point_views = Vec::new();
            for (k, j) in observations.clone().enumerate() {
                let Some(view) = views[set.tracks[j].image_index as usize] else {
                    continue;
                };
                rows.push(k);
                point_views.push(TexelHeightView {
                    view,
                    keypoint: Some([f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])]),
                    visible: unpack_visibility_bits(
                        &columns.visibility_y_x_bits.row(j).to_vec(),
                        texels,
                    ),
                });
            }
            let mut reading =
                read_texel_heights(patch, &heights, &point_views, pool, options, progress)?;
            // One row per observation of the track.
            let mut by_track = vec![f32::NAN; observations.len() * texels];
            for (v, &k) in rows.iter().enumerate() {
                by_track[k * texels..(k + 1) * texels]
                    .copy_from_slice(&reading.view_residuals[v * texels..(v + 1) * texels]);
            }
            reading.view_residuals = by_track;
            counter.finished();
            Ok((p, reading))
        })
        .collect();
    progress.check_cancel()?;
    for result in read {
        out.readings.push(result?);
    }
    Ok(out)
}
