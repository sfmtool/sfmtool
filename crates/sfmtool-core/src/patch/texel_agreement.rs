// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-texel agreement reading of a measured patch surface: for each
//! texel, how well the views that see it agree there, each view's own part
//! of that disagreement, and how many views saw it.
//!
//! `specs/core/patch/texel-agreement-reading.md` is the design.
//! [`read_texel_agreement`] reads one patch at heights the caller gives;
//! [`read_reconstruction_texel_agreement`] reads the measured points of a
//! reconstruction at their stored heights, through their observations'
//! visibility bits. An optional offset search reads the agreement at offsets
//! from the heights as well, as a diagnostic: the spec says why its best
//! offsets are not heights to use.
//!
//! **Precision.** The geometry (the patch frame, the heights and the
//! projections) is `f64`, as every warp map builds it. The grey samples, their
//! normalisation and the residual sums are `f32`: a sample is a blend of 8-bit
//! pixels, so it holds under three significant digits, and is kept unrounded
//! because an offset that moves a view by a fraction of a pixel changes it
//! by a fraction of a level; a texel's sums run over at most `(2ρ + 1)²`
//! samples of each view (`ρ` the window radius), a few hundred terms whose
//! `f32` rounding bound, about `n · 2⁻²⁴`, is under `10⁻⁴` of the sum.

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

/// The most height offsets one offset search renders each view at. Each
/// offset renders every view once, so a search past it is a mistake in the
/// call rather than a reading.
pub const MAX_TEXEL_OFFSETS: usize = 1001;

/// Scale from a median absolute deviation to the standard deviation of a
/// normal distribution, `1 / Φ⁻¹(3/4)`.
const MAD_TO_SIGMA: f32 = 1.482_6;

/// The least grey spread a view is normalised by: one level of an 8-bit
/// photograph, below which a spread is the photograph's own rounding.
const MIN_GREY_SPREAD: f32 = 1.0 / 255.0;

/// A diagnostic search of the agreement at offsets from the heights.
///
/// `specs/core/patch/texel-agreement-reading.md` § "The offset search" says
/// what its best offsets are and are not: they are not heights to use.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelOffsetSearch {
    /// How far the offsets reach either side of each texel's height, in
    /// half-extents: the offsets `j · step` for every integer `j` with
    /// `|j| ≤ round(search / step)`. Finite and above `0`.
    pub search_half_extents: f64,
    /// The spacing of the offsets, in half-extents. Finite, above `0` and at
    /// most [`Self::search_half_extents`].
    pub step_half_extents: f64,
}

impl Default for TexelOffsetSearch {
    /// `±1` half-extent in steps of `0.05`: 41 offsets.
    fn default() -> Self {
        Self {
            search_half_extents: 1.0,
            step_half_extents: 0.05,
        }
    }
}

/// How [`read_texel_agreement`] reads.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelAgreementOptions {
    /// The window a texel's agreement is read over: the texels at most this
    /// many columns and rows from it, `(2ρ + 1)²` of them inside the grid.
    /// A radius past the grid reads the whole grid. `1`.
    pub window_radius: usize,
    /// The sampler each view renders with, chosen once per view from its
    /// tile's Jacobian on the flat patch frame. [`SamplerChoice::per_view`].
    pub sampler: SamplerChoice,
    /// The diagnostic offset search, or `None` to read at the heights alone.
    /// `None`.
    pub offset_search: Option<TexelOffsetSearch>,
}

impl Default for TexelAgreementOptions {
    fn default() -> Self {
        Self {
            window_radius: 1,
            sampler: SamplerChoice::per_view(),
            offset_search: None,
        }
    }
}

impl TexelAgreementOptions {
    /// The offsets the reading renders, ascending and symmetric about `0`,
    /// in half-extents: `[0]` with no search. Or the error naming the option
    /// out of its range: a search or a step that is not finite and above `0`,
    /// a step past the search, or more than [`MAX_TEXEL_OFFSETS`] offsets.
    pub fn offsets(&self) -> Result<Vec<f64>, TexelAgreementError> {
        let Some(search) = &self.offset_search else {
            return Ok(vec![0.0]);
        };
        let bad = |what: String| Err(TexelAgreementError::Options(what));
        let (extent, step) = (search.search_half_extents, search.step_half_extents);
        if !(extent.is_finite() && extent > 0.0) {
            return bad(format!(
                "search_half_extents must be finite and above 0, got {extent}"
            ));
        }
        if !(step.is_finite() && step > 0.0 && step <= extent) {
            return bad(format!(
                "step_half_extents must be finite, above 0 and at most search_half_extents \
                 ({extent}), got {step}"
            ));
        }
        let half = (extent / step).round();
        if 2.0 * half + 1.0 > MAX_TEXEL_OFFSETS as f64 {
            return bad(format!(
                "a search of {extent} half-extents at a step of {step} renders {} offsets, \
                 more than {MAX_TEXEL_OFFSETS}",
                2.0 * half + 1.0
            ));
        }
        let half = half as i64;
        Ok((-half..=half).map(|j| j as f64 * step).collect())
    }
}

/// One view of the patch [`read_texel_agreement`] reads.
#[derive(Clone)]
pub struct TexelAgreementView<'a> {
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

/// What [`read_texel_agreement`] read at the heights: per texel of the
/// `R × R` grid, row-major.
///
/// A texel is read where its height is given and at least two views see it;
/// at a texel not read the float columns hold `NaN` and the counts `0`.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelAgreement {
    /// `R`, the grid's edge.
    pub resolution: usize,
    /// The residual: the views' variance about their mean, pooled over the
    /// window's samples, in units of each view's grey spread squared
    /// ([`read_texel_agreement`]). `0` where the views agree exactly, about
    /// `1` where they share nothing but each normalised view's spread.
    pub residuals: Vec<f32>,
    /// The residual's degrees of freedom: over the window's samples, each
    /// sample's view count less one.
    pub degrees_of_freedom: Vec<u32>,
    /// How many views see the texel: its visibility bit is set and it lands
    /// on the photograph.
    pub view_counts: Vec<u32>,
    /// Per view given, then per texel (`views.len() · R²`): that view's
    /// squared deviation from the views' mean over the window, scaled so
    /// that its expected value is the residual's, `NaN` where the view does
    /// not see the texel or the texel is not read.
    pub view_residuals: Vec<f32>,
    /// The diagnostic offset search's reading, where one was asked for.
    pub offset_search: Option<TexelOffsetReading>,
}

/// What the diagnostic offset search read: per texel, row-major, the grid
/// offset of least residual and that residual, `NaN` where no offset was
/// read. Not a height to use: `specs/core/patch/texel-agreement-reading.md`
/// § "The offset search" gives the cross-checks that say so.
#[derive(Debug, Clone, PartialEq)]
pub struct TexelOffsetReading {
    /// The offset of least residual, in half-extents along the patch normal
    /// from the height given, ties going to the offset nearest `0`.
    pub offsets: Vec<f32>,
    /// The residual at that offset.
    pub residuals: Vec<f32>,
}

/// Why [`read_texel_agreement`] or [`read_reconstruction_texel_agreement`]
/// could not read.
#[derive(Debug, Clone, PartialEq)]
pub enum TexelAgreementError {
    /// An option is out of its range; the text says which.
    Options(String),
    /// The heights are not `R²` long for an `R` of at least `2`.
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
    /// More views than the counts hold: a window's degrees of freedom, at
    /// most its texels times one less than the views, must fit in a `u32`.
    TooManyViews {
        /// The views given.
        views: usize,
        /// The texels in the window.
        window: usize,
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

impl fmt::Display for TexelAgreementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Options(what) => write!(f, "{what}"),
            Self::Heights { len } => write!(
                f,
                "the heights must hold R² values for a grid of R ≥ 2 texels a side, got {len}"
            ),
            Self::Visibility { view, len, texels } => write!(
                f,
                "view {view}'s visibility has {len} entries, not one per texel ({texels})"
            ),
            Self::TooManyViews { views, window } => write!(
                f,
                "{views} views over a window of {window} texels give more degrees of freedom than a count holds ({})",
                u32::MAX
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
            Self::Cancelled => write!(f, "the texel agreement reading was cancelled"),
        }
    }
}

impl std::error::Error for TexelAgreementError {}

impl From<Cancelled> for TexelAgreementError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhotographReadError> for TexelAgreementError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// Read how well `views` agree at each texel of `patch`'s surface at
/// `heights`: the pooled residual, its degrees of freedom, the view count
/// and each view's own part of the residual, and, with an offset search, the
/// diagnostic best offset of each texel.
///
/// `heights` holds the height of each texel of the `R × R` grid, row-major,
/// in half-extents along the patch normal; a `NaN` texel is off the surface:
/// no view samples it and it is not read. Heights need not lie in the
/// `.sfmr` codes' range. Each view is rendered as an `R × R` tile through the
/// patch re-anchored on its keypoint, at the heights (plus each offset of the
/// search, one offset shared by every texel of a render); a sample counts
/// for a view where its visibility bit is set and it lands on the
/// photograph. Each view's grey in each render is normalised by its median
/// and its median absolute deviation over the samples it sees in that
/// render.
///
/// At each sample that at least two views see, the views' squared deviations
/// from their mean are summed, and a texel's residual is their sum over its
/// window divided by the window's degrees of freedom, the sum of each
/// sample's view count less one. A texel is read only where at least two
/// views see the texel itself. No view is a reference: every view that sees
/// a sample counts the same there.
///
/// Reports through `progress` only by passing it to each tile render, and
/// stops when it is cancelled.
///
/// # Errors
///
/// [`TexelAgreementError`] for options out of their range, heights that are
/// not `R²` long for an `R` of at least `2`, a visibility that is not one
/// entry per texel, more views than the counts hold (a window's texels times
/// one less than the views past `u32::MAX`), a point at infinity, a frame
/// that gives no normal, a photograph that could not be read, or a cancelled
/// call.
pub fn read_texel_agreement(
    patch: &OrientedPatch,
    heights: &[f64],
    views: &[TexelAgreementView<'_>],
    pool: &RegionPool,
    options: &TexelAgreementOptions,
    progress: &Progress<'_>,
) -> Result<TexelAgreement, TexelAgreementError> {
    let offsets = options.offsets()?;
    let r = heights.len().isqrt();
    if r < 2 || r * r != heights.len() {
        return Err(TexelAgreementError::Heights { len: heights.len() });
    }
    let texels = r * r;
    for (view, v) in views.iter().enumerate() {
        if v.visible.len() != texels {
            return Err(TexelAgreementError::Visibility {
                view,
                len: v.visible.len(),
                texels,
            });
        }
    }
    // A window's degrees of freedom are at most its texels times one less
    // than the views, and are counted in a `u32`.
    let radius = options.window_radius.min(r - 1);
    let window = (2 * radius + 1) * (2 * radius + 1);
    let most = views.len().saturating_sub(1).checked_mul(window);
    if most.is_none_or(|most| u32::try_from(most).is_err()) || u32::try_from(views.len()).is_err() {
        return Err(TexelAgreementError::TooManyViews {
            views: views.len(),
            window,
        });
    }
    if patch.w == 0.0 {
        return Err(TexelAgreementError::AtInfinity);
    }
    if surface_displacement(patch).is_none() {
        return Err(TexelAgreementError::NoNormal);
    }
    let renders = views
        .iter()
        .map(|v| render_view(patch, heights, v, &offsets, pool, options, progress))
        .collect::<Result<Vec<_>, _>>()
        .map_err(TexelAgreementError::from)?;
    Ok(read_renders(
        &renders,
        heights,
        r,
        &offsets,
        radius,
        options.offset_search.is_some(),
    ))
}

/// One view's normalised grey at each offset, and where it sees the surface.
pub(crate) struct ViewRender {
    /// Per offset, then per sample: the normalised grey.
    pub(crate) z: Vec<f32>,
    /// Per offset, then per sample: whether the view sees the sample.
    pub(crate) seen: Vec<bool>,
}

/// Why [`render_view`] could not render a view.
#[derive(Debug)]
pub(crate) enum RenderError {
    /// The reading was cancelled.
    Cancelled,
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The patch frame gives no normal, so no warp map is built.
    NoNormal,
}

impl From<Cancelled> for RenderError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhotographReadError> for RenderError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

impl From<RenderError> for TexelAgreementError {
    fn from(e: RenderError) -> Self {
        match e {
            RenderError::Cancelled => Self::Cancelled,
            RenderError::Photograph(e) => Self::Photograph(e),
            RenderError::NoNormal => Self::NoNormal,
        }
    }
}

/// Render `v` at the heights plus each of `offsets`, `None` where the view
/// sees no sample at any of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_view(
    patch: &OrientedPatch,
    heights: &[f64],
    v: &TexelAgreementView<'_>,
    offsets: &[f64],
    pool: &RegionPool,
    options: &TexelAgreementOptions,
    progress: &Progress<'_>,
) -> Result<Option<ViewRender>, RenderError> {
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
            return Err(RenderError::NoNormal);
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
    // the view sees in it. A normalisation fixed at the heights given would
    // shrink an offset's residual wherever it moves a view onto a region of
    // lower contrast.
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
    count: Vec<u32>,
}

/// The offset of least residual among `residuals` (one per offset, `None`
/// where not read), ties going to the offset nearest `base`, then the lower
/// one; `None` where no offset was read.
fn least_residual(residuals: &[Option<f32>], base: usize) -> Option<usize> {
    (0..residuals.len())
        .filter_map(|j| residuals[j].map(|r| (j, r)))
        .min_by(|&(a, ra), &(b, rb)| {
            ra.total_cmp(&rb)
                .then(a.abs_diff(base).cmp(&b.abs_diff(base)))
                .then(a.cmp(&b))
        })
        .map(|(j, _)| j)
}

/// The reading of the views' renders.
fn read_renders(
    renders: &[Option<ViewRender>],
    heights: &[f64],
    r: usize,
    offsets: &[f64],
    radius: usize,
    searched: bool,
) -> TexelAgreement {
    let texels = r * r;
    let views: Vec<&ViewRender> = renders.iter().flatten().collect();
    let sums: Vec<OffsetSums> = (0..offsets.len())
        .map(|j| {
            let mut mean = vec![f32::NAN; texels];
            let mut squares = vec![0.0f32; texels];
            let mut count = vec![0u32; texels];
            for i in 0..texels {
                let at = j * texels + i;
                let (mut n, mut sum) = (0u32, 0.0f32);
                for v in views.iter().filter(|v| v.seen[at]) {
                    n += 1;
                    sum += v.z[at];
                }
                count[i] = n;
                if n < 2 {
                    continue;
                }
                let m = sum / n as f32;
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
    // At offset `j` and texel `c`: the residual and its degrees of freedom.
    let residual = |j: usize, c: usize| -> Option<(f32, u32)> {
        let s = &sums[j];
        if heights[c].is_nan() || s.count[c] < 2 {
            return None;
        }
        let (mut squares, mut dof) = (0.0f32, 0u32);
        for i in window(c) {
            if s.count[i] >= 2 {
                squares += s.squares[i];
                dof += s.count[i] - 1;
            }
        }
        Some((squares / dof as f32, dof))
    };
    let base = offsets.len() / 2;
    let mut reading = TexelAgreement {
        resolution: r,
        residuals: vec![f32::NAN; texels],
        degrees_of_freedom: vec![0; texels],
        view_counts: vec![0; texels],
        view_residuals: vec![f32::NAN; renders.len() * texels],
        offset_search: searched.then(|| TexelOffsetReading {
            offsets: vec![f32::NAN; texels],
            residuals: vec![f32::NAN; texels],
        }),
    };
    let s = &sums[base];
    let at = base * texels;
    for c in 0..texels {
        if let Some(search) = &mut reading.offset_search {
            let costs: Vec<Option<f32>> = (0..offsets.len())
                .map(|j| residual(j, c).map(|x| x.0))
                .collect();
            if let Some(best) = least_residual(&costs, base) {
                search.offsets[c] = offsets[best] as f32;
                search.residuals[c] = costs[best].unwrap_or(f32::NAN);
            }
        }
        let Some((res, dof)) = residual(base, c) else {
            continue;
        };
        reading.residuals[c] = res;
        reading.degrees_of_freedom[c] = dof;
        reading.view_counts[c] = s.count[c];
        // Each view's own part of the residual.
        for (v, render) in renders.iter().enumerate() {
            let Some(render) = render else {
                continue;
            };
            if !render.seen[at + c] {
                continue;
            }
            let (mut total, mut n) = (0.0f32, 0u32);
            for i in window(c) {
                let k = s.count[i];
                if k >= 2 && render.seen[at + i] {
                    let d = render.z[at + i] - s.mean[i];
                    total += d * d * k as f32 / (k - 1) as f32;
                    n += 1;
                }
            }
            reading.view_residuals[v * texels + c] = total / n as f32;
        }
    }
    reading
}

/// The texel agreement readings of a reconstruction's measured points: each
/// point read, with what was read, and the points asked for that could not
/// be read, by why.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReconstructionTexelAgreement {
    /// The points read, ascending, each with its reading. The reading's
    /// [`TexelAgreement::view_residuals`] has one row per observation of the
    /// point, in track order, `NaN` for an observation whose photograph is
    /// not to hand.
    pub readings: Vec<(usize, TexelAgreement)>,
    /// Points asked for whose patch surface is not measured.
    pub unmeasured: Vec<usize>,
    /// Measured points asked for that are points at infinity, whose heights
    /// have no meaning ([`TexelAgreementError::AtInfinity`]).
    pub at_infinity: Vec<usize>,
}

/// Read the texel agreement of `points` of `recon`, or of every point whose
/// patch surface is measured where `points` is `None`, at their stored
/// heights ([`read_texel_agreement`]), parallel across points (rayon).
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
/// Before reading anything: [`TexelAgreementError::NoPatchSurface`],
/// [`TexelAgreementError::NoInlineKeypoints`], [`TexelAgreementError::Frames`],
/// [`TexelAgreementError::PointOutOfRange`] for a point past the points,
/// [`TexelAgreementError::ViewCount`] where `views` is not one per image, and
/// options out of their range. While reading: a photograph that could not be
/// read, and a cancelled call.
#[allow(clippy::too_many_arguments)]
pub fn read_reconstruction_texel_agreement(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[usize]>,
    pool: &RegionPool,
    options: &TexelAgreementOptions,
    patches_done: Option<&AtomicUsize>,
    progress: &Progress<'_>,
) -> Result<ReconstructionTexelAgreement, TexelAgreementError> {
    options.offsets()?;
    let set = &recon.point_set;
    let columns = set
        .patch_surface()
        .ok_or(TexelAgreementError::NoPatchSurface)?;
    let keypoints = recon
        .keypoints_xy()
        .ok_or(TexelAgreementError::NoInlineKeypoints)?;
    if views.len() != recon.image_count() {
        return Err(TexelAgreementError::ViewCount {
            views: views.len(),
            images: recon.image_count(),
        });
    }
    let point_count = recon.point_count();
    let asked: Vec<usize> = match points {
        Some(points) => {
            if let Some(&point) = points.iter().find(|&&p| p >= point_count) {
                return Err(TexelAgreementError::PointOutOfRange {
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
    let cloud = PatchCloud::from_stored_patch_frames(recon).map_err(TexelAgreementError::Frames)?;
    let mut patch_of: Vec<Option<usize>> = vec![None; point_count];
    if let Some(cloud) = &cloud {
        for (i, &p) in cloud.point_indexes.iter().enumerate() {
            if let Some(slot) = patch_of.get_mut(p as usize) {
                *slot = Some(i);
            }
        }
    }
    let mut out = ReconstructionTexelAgreement::default();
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
    let read: Vec<Result<(usize, TexelAgreement), TexelAgreementError>> = to_read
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
                point_views.push(TexelAgreementView {
                    view,
                    keypoint: Some([f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])]),
                    visible: unpack_visibility_bits(
                        &columns.visibility_y_x_bits.row(j).to_vec(),
                        texels,
                    ),
                });
            }
            let mut reading =
                read_texel_agreement(patch, &heights, &point_views, pool, options, progress)?;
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
