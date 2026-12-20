// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch-keypoint localization: every view of a point aligned to its
//! reference render, in one pass.
//!
//! See `specs/core/patch/patch-keypoint-localization.md` and
//! `specs/core/patch/keypoint-localization-search-cache.md`. Given one 3D point
//! with its oriented patch, its patch views, and a starting keypoint per view,
//! [`localize_patch_keypoints`] moves each view's keypoint to where its tile best
//! matches the point's reference render, and reports which views it kept.
//!
//! The template is the point's stored bitmap as the starting keypoints render
//! it: the `R×R` render of the reference observation at its own keypoint, never
//! blurred. The reference is the caller's (the point's stored reference, or the
//! reference a bench track holds), or where there is none the reference-view
//! rule picks one from the views' renders at their starting keypoints. Where
//! the rule finds no eligible view there is no template, and every view keeps
//! its starting keypoint, unscored. The reference observation's
//! keypoint is returned as given. Every other view
//! has one context tile rendered around its starting keypoint, its own tile is
//! read by the member self-similarity gate, and the tile is searched once for
//! the shift whose ZNCC against the template is highest, refined to sub-pixel
//! by a quadratic fit over the 3×3 neighbourhood of the integer peak. The
//! search reads the flat square; for a measured point the 3×3 scores the
//! quadratic is fitted to are read through the patch's surface
//! ([`localize_patch_keypoints`]). Views
//! whose tile does not fix a 2D position of its own, move too far from
//! the point's projection, leave the frame, or match the template too poorly
//! are dropped. Nothing is iterated: the template does not change while the
//! views are aligned.
//!
//! The render and z-normalization machinery is the same as
//! [normal refinement](super::normal_refine) and
//! [view selection](super::view_selection); the kernel here is the per-view
//! windowed-ZNCC translation search against a fixed template.

pub mod prof;

mod align;
mod kernels;
mod params;
mod reference;
mod search;
mod seed;
mod surface;

use crate::camera::sampler::{render_phase, render_source_tile, RegionPool, ViewRegions};
use crate::camera::{PhotographReadError, WarpMap};
use crate::patch::cloud::{OrientedPatch, PatchCloud};
#[cfg(test)]
use crate::patch::normal_refine::{build_support, PatchWindow};
use crate::patch::normal_refine::{
    weighted_moments_pub, ProjectedImage, Sampler, Support, FLAT_NORM_SQ_EPS,
};
use crate::patch::self_similarity::{zncc_self_similarity_radius, PatchTile, SelfSimilarityParams};
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::{PatchCounter, PatchInputError, PatchKernelError};
use crate::progress::{Cancelled, Progress};
use nalgebra::Point3;
use rayon::prelude::*;

// Public API, re-exported at the historical `keypoint_localize::` paths.
pub use params::{
    KeypointLocalization, KeypointLocalizeParams, SearchStrategy,
    DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS,
};
pub use reference::{NoTemplate, TemplateKind, TrackReferences, ViewScore, ViewSearch};
pub use seed::keypoint_grid_offset;

pub(in crate::patch) use params::MIN_WINDOW_COVERAGE;

pub(crate) use align::resolve_reference;
pub(super) use seed::seed_frame;
#[cfg(test)]
pub(super) use seed::seed_offset;

// Search machinery, re-exported into this module's namespace for the sibling
// test module's `use super::*`.
#[cfg(test)]
use reference::second_search_reading;
#[cfg(test)]
use search::{search_shift, search_shift_plus_descent, window_reading, SearchScratch, ShiftResult};

// Correlation kernels re-exported into this module's namespace only for the
// sibling test module's `use super::*`; production callers reach them through
// `search`, so the re-export is test-gated to stay warning-clean in release.
#[cfg(test)]
use kernels::{
    compute_channel_grids, compute_channel_grids_scalar, score_cell_one_channel,
    score_cell_one_channel_scalar, support_offsets,
};

/// `f32` lanes per destination pixel the render scratch behind one context tile
/// holds: the warp map's interleaved `(x, y)`, its per-pixel 2x2 Jacobian, and
/// the SVD's two singular values and major direction.
///
/// Counted so a tile's cost can be stated before it is asked for
/// ([`view_cache_bytes`]) and so the size can be tested fallibly in front of the
/// render, which allocates it where no refusal can be threaded.
const RENDER_SCRATCH_LANES: usize = 10;

/// Tile size above which the render scratch is probed before it is built, in
/// bytes.
///
/// Sixteen MB is well past every tile a solve renders -- the production default
/// is tens of KB -- and well short of any size an allocator would refuse, so
/// the probe costs nothing where it would never have fired and is made
/// everywhere it might.
const PROBE_ABOVE_BYTES: usize = 16 << 20;

/// Why a localization could not be run to its end.
///
/// The kernel's buffers are sized by the caller's `search` radius and they grow
/// as its square, so a caller that widens the window far enough asks for a tile
/// no machine has the memory for. An allocation that fails inside a global
/// allocator **aborts the process**, which takes the window and everything
/// unsaved in it; every buffer whose size the caller controls is therefore
/// reserved fallibly, and what would have been an abort arrives here as a
/// refusal a step can report.
///
/// The caller's views, keypoints and per-patch lists are checked before
/// anything is read, and what does not fit together is
/// [`LocalizeError::Input`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalizeError {
    /// A buffer the search needs could not be allocated.
    OutOfMemory {
        /// What was asked for, in bytes.
        bytes: usize,
    },
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The caller asked the operation to stop.
    Cancelled,
    /// The caller's input, refused before anything was read: an image index
    /// past `views`, or keypoints or per-patch lists not parallel to the
    /// views or patches they belong to.
    Input(PatchInputError),
}

impl std::fmt::Display for LocalizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LocalizeError::OutOfMemory { bytes } => write!(
                f,
                "the localizer could not allocate {bytes} bytes for its search buffers"
            ),
            LocalizeError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            LocalizeError::Cancelled => write!(f, "the operation was cancelled"),
            LocalizeError::Input(e) => write!(f, "{e}"),
        }
    }
}

impl From<PatchInputError> for LocalizeError {
    fn from(e: PatchInputError) -> Self {
        LocalizeError::Input(e)
    }
}

/// A kernel's refusal of its input is the localizer's; a cancelled read is
/// [`LocalizeError::Cancelled`].
impl From<PatchKernelError> for LocalizeError {
    fn from(e: PatchKernelError) -> Self {
        match e {
            PatchKernelError::Input(e) => LocalizeError::Input(e),
            PatchKernelError::Photograph(e) => e.into(),
        }
    }
}

impl std::error::Error for LocalizeError {}

impl From<Cancelled> for LocalizeError {
    fn from(_: Cancelled) -> Self {
        LocalizeError::Cancelled
    }
}

/// A cancelled read is the localizer's own [`LocalizeError::Cancelled`].
impl From<PhotographReadError> for LocalizeError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => LocalizeError::Cancelled,
            e => LocalizeError::Photograph(e),
        }
    }
}

/// A zeroed `f32` buffer of `len` lanes, or [`LocalizeError::OutOfMemory`].
///
/// `try_reserve_exact` asks the allocator the same question `vec![0.0; len]`
/// asks and hands back the refusal instead of aborting on it.
pub(super) fn try_zeroed_f32(len: usize) -> Result<Vec<f32>, LocalizeError> {
    let mut buffer: Vec<f32> = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| LocalizeError::OutOfMemory {
            bytes: len.saturating_mul(std::mem::size_of::<f32>()),
        })?;
    buffer.resize(len, 0.0);
    Ok(buffer)
}

/// A `false`-filled `bool` buffer of `len` entries, or
/// [`LocalizeError::OutOfMemory`].
fn try_false_bools(len: usize) -> Result<Vec<bool>, LocalizeError> {
    let mut buffer: Vec<bool> = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| LocalizeError::OutOfMemory { bytes: len })?;
    buffer.resize(len, false);
    Ok(buffer)
}

/// The bytes one view's search costs at `params`, over a photograph of
/// `channels` channels.
///
/// Every buffer sized by the search radius, counted once: the rendered context
/// tile the search reads from (its centered planes, its invalidity plane and
/// its validity map), and the warp map and remapped image the render builds on
/// the way to it. The side of that tile is `R + 2 · margin`, so the answer
/// grows as the **square** of the search radius, which is what makes a widened
/// window worth budgeting for before it is attempted rather than after.
///
/// The shift grids of the search scratch are not here: there is one set of them
/// per call rather than one per view, and they are an order smaller than the
/// tiles they slide over. The views are searched one after another, so one
/// tile is held at a time.
///
/// # Example
///
/// ```
/// # use sfmtool_core::patch::keypoint_localize::{view_cache_bytes, KeypointLocalizeParams};
/// let params = KeypointLocalizeParams::default();
/// // A three-channel photograph at the production defaults: tens of KB.
/// assert!(view_cache_bytes(&params, 3) < 1 << 20);
/// ```
pub fn view_cache_bytes(params: &KeypointLocalizeParams, channels: usize) -> usize {
    let resolution = params.resolution.max(2);
    let margin = params.search.ceil().max(1.0) as i64;
    let side = (resolution as usize).saturating_add(2 * margin.max(0) as usize);
    let pixels = side.saturating_mul(side);
    let istride = cache_istride(side);
    let f32_size = std::mem::size_of::<f32>();
    // The tile: one centered plane per channel plus the invalidity plane, each
    // `istride · side` lanes, and the `bool` validity map.
    let tile = istride
        .saturating_mul(side)
        .saturating_mul(channels + 1)
        .saturating_mul(f32_size)
        .saturating_add(pixels);
    // The render scratch it is built from: the warp map (two lanes of `(x, y)`,
    // four of Jacobian and four of SVD) and the remapped `u8` image.
    let render = pixels
        .saturating_mul(RENDER_SCRATCH_LANES)
        .saturating_mul(f32_size)
        .saturating_add(pixels.saturating_mul(channels));
    tile.saturating_add(render)
}

/// A rendered context tile for one view: source colour over a
/// `cache_res × cache_res` grid (larger than the scored `R×R` core so the shift
/// search can slide), plus per-pixel validity from the warp map (an invalid pixel
/// is out of frame, rendered black, and must not be scored).
///
/// The localizer renders it **once per view**, centred on the view's starting
/// keypoint and `2 · margin` wider than the core, and scores every shift of the
/// search window from it. Because the patch frame is fixed during localization,
/// an integer in-plane shift is an integer tile-index shift, so a read at an
/// integer offset is bit-identical to re-warping the patch at that offset (see
/// `specs/core/patch/keypoint-localization-search-cache.md`).
///
/// **Layout (stage 1 of the SIMD search kernel).** The cache is **planar per
/// channel** in **centered `f32`**: `planes[c][row · istride + col]` holds
/// `I − means[c]` (the channel mean over the cache). Centering is load-bearing —
/// the windowed-ZNCC denominator `S2 − S1²/W` is a catastrophic-cancellation trap
/// in `f32` when `I ~ 10²` (`S2 ~ 10⁷`); centering makes `S1 ≈ 0` and `S2 ≈
/// variance · W`, so `f32` accumulation is accurate. The numerator is recovered
/// exactly by `Ncross = Ncross' + mean · Σ kern` — algebraically identical to
/// z-normalize-then-dot for any template. Rows are padded to `istride =
/// align_up(cacheW − 1 + 16, 8)` so a 16-wide aligned `f32` load from any support
/// column stays in bounds; the pad columns hold `0` (= the mean after centering,
/// harmless — they only feed discarded grid cells). The per-pixel invalidity
/// plane (`1.0` out of frame, else `0.0`) lives alongside in the same `istride`
/// row layout for the SIMD validity pass; the `bool` `valid` map is kept too for
/// the integer-tracked core read (`extract_core`).
struct ContextTile {
    /// Side length of the (square) tile, in patch-grid px.
    res: usize,
    /// Row stride of each plane in `f32` lanes: `align_up(res − 1 + 16, 8)` so a
    /// 16-wide aligned load from any support column stays in bounds.
    istride: usize,
    /// Channel count.
    channels: usize,
    /// Per-channel mean over the cache (the value subtracted to produce
    /// [`planes`](Self::planes)). Used to recover original-scale values on the
    /// core read (`extract_core`) and to fold back into the numerator
    /// (`Ncross = Ncross' + mean · Σ kern`).
    means: Vec<f32>,
    /// Centered per-channel planes: `planes[c][row · istride + col] = I_c − means[c]`.
    /// Length `channels`, each plane length `istride · res`.
    planes: Vec<Vec<f32>>,
    /// Per-pixel invalidity plane in the same `istride` row layout (`1.0` invalid,
    /// `0.0` valid). Drives the SIMD validity count pass that gates `−∞` shifts.
    invalid_plane: Vec<f32>,
    /// Per-pixel validity (`true` in frame), `[row · res + col]`. The `bool` form
    /// is what the core read (`extract_core`) checks.
    valid: Vec<bool>,
    /// Whether every pixel of [`valid`](Self::valid) is in frame, recorded when
    /// the tile is built. Then [`invalid_plane`](Self::invalid_plane) is all
    /// zero, so the search skips its validity count.
    all_valid: bool,
}

/// Compute the row stride for the centered planar cache: enough lanes to admit a
/// 16-wide aligned `f32` load starting at any column in `[0, res)`. `align_up`
/// to 8 lanes (one `__m256`) keeps row starts naturally aligned for AVX2.
#[inline]
fn cache_istride(res: usize) -> usize {
    // The widest load needed is 16 f32s (two `__m256`s) starting at column
    // `res − 1`, which reads through `res − 1 + 15`; the buffer must hold
    // through `res − 1 + 16` (cap). Round up to a multiple of 8.
    let need = res - 1 + 16;
    need.div_ceil(8) * 8
}

/// Project a homogeneous world point `(p, w)` into a view **without** the
/// frame-bounds test: `None` only when the point falls behind the camera or
/// outside the camera model's valid domain. `w = 1` is a finite point; `w = 0` is
/// a direction (a point at infinity), rotated into the camera frame without
/// translation and projected as a ray.
///
/// This is the form a *residual* wants: a reprojection a pixel outside the frame
/// is a small error, not a missing measurement, so [candidate
/// spawning](super::spawn) measures against this while the visibility-gated
/// [`project`] decides which views a patch can be rendered in at all.
pub(crate) fn project_unclipped(
    view: &ProjectedImage<'_>,
    p: &Point3<f64>,
    w: f64,
) -> Option<(f64, f64)> {
    view.camera
        .project_homogeneous(view.cam_from_world, p.coords, w)
        .map(|[x, y]| (x, y))
}

/// Project a homogeneous world point `(p, w)` into a view; `None` when it falls
/// behind the camera or outside the frame. See [`project_unclipped`] for the
/// variant that skips the frame test.
pub(super) fn project(view: &ProjectedImage<'_>, p: &Point3<f64>, w: f64) -> Option<(f64, f64)> {
    let (px, py) = project_unclipped(view, p, w)?;
    let (iw, ih) = (view.camera.width as f64, view.camera.height as f64);
    (px >= 0.0 && py >= 0.0 && px < iw && py < ih).then_some((px, py))
}

/// The centre of `patch` moved within its own plane by an offset `(au, av)` in
/// patch-grid px: `X_p + au·wpp_u·û − av·wpp_v·v̂`. Grid rows count *downward*
/// from `+v̂` (they map to `−v_axis`, matching `WarpMap::from_patch`), so a
/// positive `av` steps along `−v̂`.
pub(crate) fn shifted_center(
    patch: &OrientedPatch,
    au: f64,
    av: f64,
    wpp_u: f64,
    wpp_v: f64,
) -> Point3<f64> {
    patch.center + patch.u_axis * (au * wpp_u) - patch.v_axis * (av * wpp_v)
}

/// Render one view's context tile / cache with the patch centre at in-plane
/// offset `(au, av)` (patch-grid px). The context patch spans `context_res / R`
/// times the core extent, rendered at `context_res`, so each context pixel equals
/// one core pixel in scene units. The localizer calls it **once per view**, on
/// the view's frame slid onto its starting keypoint (`seed_frame`) with
/// `(au, av) = (0, 0)`: the core at shift `(0, 0)`
/// then sits at tile offset `(context_res − R) / 2`.
///
/// **The buffers are reserved before the render, and fallibly.** Their side is
/// `R + 2 · margin`, so a caller that widens its search window asks for a tile
/// that grows as the square of the radius; an allocation the global allocator
/// refuses aborts the process, and an abort takes the window with it. So the
/// planes this will fill are reserved first, through
/// [`try_zeroed_f32`], and the render scratch -- the warp map and the remapped
/// image, which are allocated inside kernels no refusal can be threaded through
/// -- is asked for at its own size and released first whenever the tile is big
/// enough for the answer to be no, so a refusal comes back as
/// [`LocalizeError::OutOfMemory`] before either is built.
///
/// `regions` reads `view`'s photograph ([`render_source_tile`]); a read that
/// fails comes back as [`LocalizeError::Photograph`].
#[allow(clippy::too_many_arguments)]
fn render_context(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    au: f64,
    av: f64,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    context_res: u32,
    sampler: Sampler,
    progress: &Progress<'_>,
) -> Result<ContextTile, LocalizeError> {
    // The tile the search will read, allocated **before** the render: the
    // warp map and the remapped image are of the same order, and asking for
    // this first means an impossible size is refused here rather than aborting
    // the process inside one of them. `try_zeroed_f32` asks for exactly what
    // will be filled below.
    let cr = context_res as usize;
    let channels = view.source.channels() as usize;
    let istride = cache_istride(cr);
    let mut planes: Vec<Vec<f32>> = Vec::new();
    planes
        .try_reserve_exact(channels)
        .map_err(|_| LocalizeError::OutOfMemory {
            bytes: channels.saturating_mul(std::mem::size_of::<Vec<f32>>()),
        })?;
    for _ in 0..channels {
        planes.push(try_zeroed_f32(istride.saturating_mul(cr))?);
    }
    let mut invalid_plane = try_zeroed_f32(istride.saturating_mul(cr))?;
    let mut valid = try_false_bools(cr.saturating_mul(cr))?;

    // The render's own scratch is bigger than the tile it produces -- the warp
    // map carries ten `f32` lanes per pixel against the tile's four per channel
    // -- and it is allocated inside `WarpMap` and the remap, where no refusal
    // can be threaded. So a tile big enough to be refused has that size asked
    // for here first and released: what the allocator says about it is what it
    // will say a line later, and this is the line that can still report it.
    //
    // Only above the threshold, because this runs once per view per point of a
    // whole cloud and an allocator does not refuse a few hundred KB: a probe at
    // the production tile size would be an allocation and a free per render,
    // bought against a refusal that cannot happen.
    let scratch_lanes = cr.saturating_mul(cr).saturating_mul(RENDER_SCRATCH_LANES);
    if scratch_lanes.saturating_mul(std::mem::size_of::<f32>()) > PROBE_ABOVE_BYTES {
        let mut probe: Vec<f32> = Vec::new();
        probe
            .try_reserve_exact(scratch_lanes)
            .map_err(|_| LocalizeError::OutOfMemory {
                bytes: scratch_lanes.saturating_mul(std::mem::size_of::<f32>()),
            })?;
    }

    let center = shifted_center(patch, au, av, wpp_u, wpp_v);
    let scale = context_res as f64 / resolution as f64;
    let mut ctx_patch = OrientedPatch::from_center_normal(
        center,
        patch.normal(),
        patch.v_axis,
        [patch.half_extent[0] * scale, patch.half_extent[1] * scale],
    );
    // Preserve the anchor's homogeneous weight so a point at infinity renders as
    // a direction patch (corners are directions), not a finite surfel.
    ctx_patch.w = patch.w;
    let mut map = prof::RENDER_PROJECT
        .time(|| WarpMap::from_patch(&ctx_patch, view.camera, view.cam_from_world, context_res));
    if sampler.needs_svd() {
        prof::RENDER_SVD.time(|| map.compute_svd());
    }
    let img = prof::RENDER_REMAP.time(|| {
        let _phase = render_phase(progress, sampler, 1);
        render_source_tile(regions, &mut map, sampler, progress)
    })?;
    debug_assert_eq!(channels, img.channels() as usize);

    // Per-channel sum → mean over the cache. We accumulate in `f64` to keep the
    // centering exact to the last `f32` ulp (one mean per channel; cheap).
    let means: Vec<f32> = prof::RENDER_MEAN.time(|| {
        let mut sums = vec![0.0f64; channels];
        let total = (cr * cr) as f64;
        for row in 0..context_res {
            for col in 0..context_res {
                for (ch, slot) in sums.iter_mut().enumerate() {
                    *slot += img
                        .get_pixel(col, row, ch as u32)
                        .expect("the pixel is inside the tile") as f64;
                }
            }
        }
        sums.iter().map(|&s| (s / total) as f32).collect()
    });

    // Centered planar planes. Pad columns past `cr` stay at `0.0` (= the mean
    // after centering, harmless — those columns only feed discarded grid cells
    // past the search window).
    let mut all_valid = true;
    prof::RENDER_CENTER.time(|| {
        for row in 0..context_res {
            for col in 0..context_res {
                let r = row as usize;
                let c = col as usize;
                let row_off = r * istride + c;
                let v = map.is_valid(col, row);
                valid[r * cr + c] = v;
                all_valid &= v;
                invalid_plane[row_off] = if v { 0.0 } else { 1.0 };
                for ch in 0..channels {
                    let p = img
                        .get_pixel(col, row, ch as u32)
                        .expect("the pixel is inside the tile") as f32;
                    planes[ch][row_off] = p - means[ch];
                }
            }
        }
    });
    Ok(ContextTile {
        res: cr,
        istride,
        channels,
        means,
        planes,
        invalid_plane,
        valid,
        all_valid,
    })
}

/// Extract the raw (un-normalized) core of `tile` at window offset `(oy, ox)`
/// into `out`, flat `[channel * n + support_index]`. Returns `false` (leaving
/// `out` untouched) when any support pixel is invalid (out of frame) — the slid
/// core then can't be scored. The tile is a render on the flat square, so
/// `support` is one for flat renders ([`Support::debug_assert_scores_flat`]).
fn extract_core(
    tile: &ContextTile,
    support: &Support,
    resolution: usize,
    oy: usize,
    ox: usize,
    out: &mut [f32],
) -> bool {
    support.debug_assert_scores_flat();
    let ch = tile.channels;
    let n = support.pixels.len();
    let tile_res = tile.res;
    let istride = tile.istride;
    for (k, &p) in support.pixels.iter().enumerate() {
        let (r, c) = (p / resolution, p % resolution);
        // The `valid` plane stays in the tight `tile_res`-stride layout (it's a
        // per-pixel mask for the core read, not part of the SIMD hot
        // loop); the centered planes live in the padded `istride` layout.
        if !tile.valid[(oy + r) * tile_res + (ox + c)] {
            return false;
        }
        let cp = (oy + r) * istride + (ox + c);
        // Add back the per-channel mean so a core read recovers the original
        // source value (the centered representation is an internal optimization
        // for the SIMD search; `znorm_core` and the rest of the pipeline see
        // the same values as the old interleaved cache).
        for cc in 0..ch {
            out[cc * n + k] = tile.planes[cc][cp] + tile.means[cc];
        }
    }
    true
}

/// Whether a ZNCC against the template fails the **absolute** floor: finite and
/// below `floor`. A `NaN` (the view was not scored) has no verdict to fail, and a
/// `floor` of `0.0` or below disables the gate exactly — a negative correlation
/// is only refused when the caller asks for a positive floor.
#[inline]
fn below_absolute_floor(zncc: f64, floor: f64) -> bool {
    floor > 0.0 && zncc.is_finite() && zncc < floor
}

/// One view's **own** core's ZNCC self-similarity radius, the number the
/// member gate ([`KeypointLocalizeParams::max_member_zncc_self_similarity_radius`])
/// judges: the `R×R` core at window offset `(oy, ox)` of `tile`, the tile the
/// caller already rendered for that view, in the core's grid px, read the
/// overlap way with the default [`SelfSimilarityParams`].
///
/// Only the core is read: at each shift the reading correlates the samples
/// both windows hold inside the core, so no pixel of the tile around it enters
/// the number, and it does not depend on how wide a tile the caller rendered.
/// A core with a pixel out of frame is read over its samples in frame, as the
/// search scores it there: the frame's edge is not texture of the view's. Only
/// the leading three channels are read, as a patch tile's colour.
///
/// The core lies inside the tile by construction, not by a caller's input:
/// this function is private, and both its callers render the tile `R + 2 ·
/// margin` px wide and read the core at `(margin, margin)`. The assert below
/// states that invariant.
fn member_self_similarity_radius(
    tile: &ContextTile,
    resolution: usize,
    oy: usize,
    ox: usize,
    scratch: &mut Vec<f32>,
) -> f64 {
    assert!(
        oy + resolution <= tile.res && ox + resolution <= tile.res,
        "member_self_similarity_radius: the {resolution}×{resolution} core at ({ox}, {oy}) \
         does not fit in the {}×{} tile",
        tile.res,
        tile.res
    );
    let colour = tile.channels.min(3);
    if colour == 0 {
        return f64::NAN;
    }
    let n = resolution * resolution;
    scratch.clear();
    scratch.resize(colour * n, 0.0);
    for (c, plane) in tile.planes.iter().take(colour).enumerate() {
        for row in 0..resolution {
            let src = &plane[(oy + row) * tile.istride + ox..][..resolution];
            let dst = &mut scratch[c * n + row * resolution..][..resolution];
            for (out, &v) in dst.iter_mut().zip(src) {
                // The planes are centred; add the channel mean back so the
                // reading sees the source values (its flat test is on spread,
                // so this only keeps the numbers recognisable).
                *out = v + tile.means[c];
            }
        }
    }
    let core = PatchTile {
        values: scratch,
        channels: colour,
        width: resolution,
        height: resolution,
    };
    // Which of the core's samples are in frame, where any is not. A core
    // wholly in frame is read with every sample as data, the dense route.
    let in_frame: Option<Vec<bool>> = (!tile.all_valid)
        .then(|| {
            (0..n)
                .map(|p| tile.valid[(oy + p / resolution) * tile.res + ox + p % resolution])
                .collect::<Vec<bool>>()
        })
        .filter(|data| data.iter().any(|&v| !v));
    zncc_self_similarity_radius(
        &core,
        in_frame.as_deref(),
        [0, 0, resolution, resolution],
        &SelfSimilarityParams::default(),
    )
    .expect(
        "the core holds a value per sample of each kept colour plane and a flag per sample, \
         and the template is the whole core",
    )
    .radius
}

/// z-normalize a raw core (`raw[channel * n + k]`) over the kept original
/// channels into `out` (compacted, `out[kept_c * n + k]`), folding `√w` in so a
/// plain dot is a windowed ZNCC. A kept channel that is flat in this core
/// (windowed norm² below [`FLAT_NORM_SQ_EPS`]) is written as zeros (contributes
/// `0` to the ZNCC rather than a misaligned dot), matching view selection.
///
/// The search folds this z-normalization into its correlation maps, and the
/// equivalence test scores against this; the sub-pixel step through a measured
/// surface scores each render it makes with it.
fn znorm_core(raw: &[f32], support: &Support, keep_mask: &[bool], out: &mut [f32]) {
    let n = support.pixels.len();
    let mut kc = 0;
    for (c, &keep) in keep_mask.iter().enumerate() {
        if !keep {
            continue;
        }
        let col = &raw[c * n..][..n];
        let (s1, s2) = weighted_moments_pub(col, &support.weights);
        let mean = (s1 / support.total_weight) as f32;
        let norm_sq = s2 - s1 * (mean as f64);
        let dst = &mut out[kc * n..][..n];
        if norm_sq < FLAT_NORM_SQ_EPS {
            dst.fill(0.0);
        } else {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for (d, (&x, &sw)) in dst.iter_mut().zip(col.iter().zip(&support.sqrt_weights)) {
                *d = sw * (x - mean) * inv;
            }
        }
        kc += 1;
    }
}

/// Per-channel-averaged ZNCC of a z-normalized core against a unit-norm template
/// (both laid out `[c * n + k]`). The search computes the same value by
/// accumulation, which the equivalence test checks against this; the sub-pixel
/// step through a measured surface reads it directly.
fn template_zncc(core: &[f32], tmpl: &[f32], channels: usize, n: usize) -> f64 {
    let mut s = 0.0;
    for c in 0..channels {
        let a = &core[c * n..][..n];
        let b = &tmpl[c * n..][..n];
        s += a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum::<f64>();
    }
    s / channels as f64
}

/// Sub-sample peak offset in `[-1, 1]` from a 3-point parabola (scores at `-1`,
/// `0`, `+1` around an integer maximum).
fn parabolic(mid: f64, left: f64, right: f64) -> f64 {
    let denom = left - 2.0 * mid + right;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    (0.5 * (left - right) / denom).clamp(-1.0, 1.0)
}

/// Sub-pixel offset `(sy, sx)` of a score surface's peak from its integer
/// maximum `(py, px)`, each in `[-1, 1]`.
///
/// `peak` is the score at `(py, px)` and `nb(dy, dx)` the score at another
/// cell, `None` where that cell was not scored. With all eight neighbours
/// scored, the offset is the vertex `−H⁻¹g` of the quadratic through the 3×3
/// neighbourhood, with the gradient `g` and Hessian `H` from central
/// differences. The cross term `H_xy = (f(1,1) − f(1,−1) − f(−1,1) + f(−1,−1))/4`
/// keeps a shift along one axis from showing up on the other on a diagonal
/// texture, which a separate parabola per axis does not. When a neighbour is
/// missing, or `H` is not negative definite (the surface is not a peak to
/// second order), the offset falls back to a 3-point parabola on each axis, and
/// an axis with a missing neighbour stays at the integer cell.
fn subpixel_peak(peak: f64, py: i64, px: i64, nb: impl Fn(i64, i64) -> Option<f64>) -> (f64, f64) {
    let up = nb(py - 1, px);
    let down = nb(py + 1, px);
    let left = nb(py, px - 1);
    let right = nb(py, px + 1);
    if let (Some(u), Some(d), Some(l), Some(r)) = (up, down, left, right) {
        let diag = (
            nb(py - 1, px - 1),
            nb(py - 1, px + 1),
            nb(py + 1, px - 1),
            nb(py + 1, px + 1),
        );
        if let (Some(mm), Some(mp), Some(pm), Some(pp)) = diag {
            let gy = 0.5 * (d - u);
            let gx = 0.5 * (r - l);
            let hyy = u - 2.0 * peak + d;
            let hxx = l - 2.0 * peak + r;
            let hxy = 0.25 * (pp - pm - mp + mm);
            let det = hyy * hxx - hxy * hxy;
            // Negative definite: both diagonal terms negative and `det > 0`.
            if hyy < 0.0 && hxx < 0.0 && det > 1e-12 {
                let sy = -(hxx * gy - hxy * gx) / det;
                let sx = -(hyy * gx - hxy * gy) / det;
                if sy.is_finite() && sx.is_finite() {
                    return (sy.clamp(-1.0, 1.0), sx.clamp(-1.0, 1.0));
                }
            }
        }
    }
    let sy = match (up, down) {
        (Some(l), Some(r)) => parabolic(peak, l, r),
        _ => 0.0,
    };
    let sx = match (left, right) {
        (Some(l), Some(r)) => parabolic(peak, l, r),
        _ => 0.0,
    };
    (sy, sx)
}

/// Localize the keypoints of one oriented patch over its patch views by aligning
/// every view to the point's reference render.
///
/// `views` is one [`ProjectedImage`] per reconstruction image (indexed by image
/// index); `patch_views` lists the views to localize (the output of
/// [view selection](super::view_selection), or a track). `patch_keypoints`,
/// when given, is one **optional** seed per `patch_views` entry (source-image px),
/// parallel to it: `Some([x, y])` starts that view there, `None` starts it at
/// the point's own projection `project_i(X_p)`, and so does `None` for the
/// whole slice. `reference` is the position in `patch_views` of the point's
/// reference observation, whose render at its starting keypoint is the template
/// and whose keypoint is not moved; `None`, or a reference the grazing
/// pre-filter turns away, has the reference-view rule pick one from the renders
/// at the starting keypoints. Returns the kept views, their keypoints and their
/// scores against the template; see [`KeypointLocalization`] and
/// `specs/core/patch/patch-keypoint-localization.md`.
///
/// The views' photographs are read through `pool`, the region pool the caller
/// made for this call, with one
/// [`ViewRegions`] per view, which every
/// read of that view shares.
///
/// `surface` gives, for the view at a position in `patch_views`, the patch's
/// measured surface as that observation sees it
/// ([`BitmapSurface::of_observation`] for a stored point), or `None` for the
/// flat square. The integer search reads the flat square whatever it gives.
/// For a view with a surface, or any view of a point whose reference has one,
/// the sub-pixel step re-scores the integer peak and its eight neighbours
/// through the surface carried by the view's frame as it slides, over the
/// texels both the view and the reference show, and fits its quadratic to
/// those scores; that view's `zncc` is the score at the integer peak through
/// the surface, and the agreement gates read each view's tile and the
/// reference's bitmap through their surfaces. A view whose surface is not
/// flat gets that step alone, about its starting keypoint, with no integer
/// search: the flat square's search found its keypoint's lock, and the
/// surface refines it. Where the step's answer lies a grid px or more from
/// the start, or a neighbour of the start scores higher than it, the view is
/// moved one grid px on that axis, held there and listed in
/// [`KeypointLocalization::clamped_at_reach`]. Each score's weights follow the
/// renders it reads
/// ([`PatchWindow::for_render`](crate::patch::normal_refine::PatchWindow::for_render)).
/// Where neither the reference nor a view has a surface, the view is
/// localized exactly as on the flat square.
/// See `specs/core/patch/patch-keypoint-localization.md` § "Through a measured
/// patch surface".
///
/// # Errors
///
/// [`LocalizeError::OutOfMemory`] when a search buffer cannot be allocated.
/// The buffers are sized by [`search`](KeypointLocalizeParams::search) and
/// grow as its square, so a caller that takes that radius from a person can
/// ask for a tile no machine can hold, and an allocation the global allocator
/// refused would **abort the process**; this call returns the error instead.
/// [`LocalizeError::Cancelled`] when `progress`, which is polled between
/// views, was cancelled, rather than running the whole set out.
/// [`LocalizeError::Photograph`] when a read of a photograph through `pool`
/// failed. Before reading anything, [`LocalizeError::Input`] when an image of
/// `patch_views` is past `views`, `patch_keypoints` is given and not
/// parallel to `patch_views`, or the photographs of the images of
/// `patch_views` differ in channel count, since every view is searched with
/// the reference's render as its template.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::camera::sampler::RegionPool;
/// # use sfmtool_core::patch::keypoint_localize::{
/// #     localize_patch_keypoints, KeypointLocalizeParams,
/// # };
/// # use sfmtool_core::patch::cloud::OrientedPatch;
/// # use sfmtool_core::patch::normal_refine::ProjectedImage;
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     patch: &OrientedPatch,
/// #     views: &[ProjectedImage<'_>],
/// #     patch_views: &[u32],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// // The first view of the set is the point's reference observation. It is
/// // the reference reported unless the grazing pre-filter turns it away or its
/// // tile cannot be rendered at its keypoint.
/// let localized = localize_patch_keypoints(
///     patch,
///     views,
///     &RegionPool::for_kernel_call(),
///     patch_views,
///     None,
///     Some(0),
///     |_| None, // the flat square: no measured surface
///     &KeypointLocalizeParams::default(),
///     &Progress::none(),
/// )?;
/// if let Some(reference) = localized.reference {
///     let k = localized.views.iter().position(|&v| v == reference).unwrap();
///     assert_eq!(localized.zncc[k], 1.0);
/// }
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)]
pub fn localize_patch_keypoints<'s>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_views: &[u32],
    patch_keypoints: Option<&[Option<[f64; 2]>]>,
    reference: Option<usize>,
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<KeypointLocalization, LocalizeError> {
    super::check_patch_views(
        views.len(),
        patch_views,
        patch_keypoints.map(<[_]>::len),
        "patch_views",
        "patch_keypoints",
        None,
    )?;
    PatchInputError::check_channels(views, patch_views, || "patch_views".into())?;
    prof::TOTAL.time(|| {
        align::align_to_reference(
            patch,
            views,
            pool,
            patch_views,
            patch_keypoints,
            reference,
            &surface,
            params,
            progress,
        )
    })
}

/// Batch [`localize_patch_keypoints`] over a [`PatchCloud`], parallel across
/// patches (rayon). `patch_views[i]` lists, for patch `i`, the views to localize.
/// `patch_keypoints`, when given, is parallel to `patch_views` in both
/// dimensions (one **optional** seed per view); `None` seeds every view at the
/// point's projection, and so does an **empty** per-patch entry -- the batch
/// form has no per-patch `Option`, so it says "this patch is unseeded" with an
/// empty list -- and so does a `None` for one view inside a seeded patch's list.
/// `references`, when given, is parallel to the cloud: per patch, the position
/// in its patch views of its reference observation, or `None` to have the
/// reference-view rule pick one. `surfaces`, when given, is called once per
/// patch, with the patch's position in the cloud, as that patch is localized,
/// and gives one entry per patch view: the patch's measured surface as that
/// observation sees it, or `None` for the flat square, as
/// [`localize_patch_keypoints`] reads it. A view past the end of the list
/// it gives is read on the flat square. Results are returned in cloud order.
///
/// The photographs are read through `pool`, the region pool the caller made
/// for this call, with one
/// [`ViewRegions`] per view of the patch
/// being localized, dropped when the patch is done.
///
/// `progress` receives a `patches` count about every
/// hundredth of the way through, is polled for cancellation before each patch
/// and between a patch's views, and, when detailed, times the renders of each
/// sampler in its own detail phase.
///
/// # Errors
///
/// [`LocalizeError::Cancelled`] when `progress` was cancelled before every
/// patch was localized, [`LocalizeError::OutOfMemory`] when a search buffer
/// cannot be allocated, as [`localize_patch_keypoints`] returns it, and
/// otherwise [`LocalizeError::Photograph`] for a read of a photograph that
/// failed. Before reading anything, [`LocalizeError::Input`] when
/// `patch_views`, or `patch_keypoints` or `references` where given, is not
/// parallel to the cloud, a patch's non-empty `patch_keypoints` entry is not
/// parallel to its `patch_views` entry, an image of `patch_views` is past
/// `views`, or the photographs of a patch's `patch_views` entry differ in
/// channel count.
#[allow(clippy::too_many_arguments)]
pub fn localize_patch_cloud_keypoints(
    cloud: &PatchCloud,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_views: &[Vec<u32>],
    patch_keypoints: Option<&[Vec<Option<[f64; 2]>>]>,
    references: Option<&[Option<usize>]>,
    surfaces: Option<&(dyn Fn(usize) -> Vec<Option<BitmapSurface>> + Sync)>,
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<Vec<KeypointLocalization>, LocalizeError> {
    let cloud_len = || "the cloud's patches".to_string();
    PatchInputError::check_length(
        patch_views.len(),
        cloud.len(),
        || "patch_views".into(),
        cloud_len,
    )?;
    if let Some(seeds) = patch_keypoints {
        PatchInputError::check_length(
            seeds.len(),
            cloud.len(),
            || "patch_keypoints".into(),
            cloud_len,
        )?;
    }
    if let Some(refs) = references {
        PatchInputError::check_length(refs.len(), cloud.len(), || "references".into(), cloud_len)?;
    }
    for (i, pv) in patch_views.iter().enumerate() {
        // An empty seed list is a patch with no seeds, not one with no views.
        let seeds = patch_keypoints.map(|s| s[i].len()).filter(|&len| len != 0);
        super::check_patch_views(
            views.len(),
            pv,
            seeds,
            "patch_views",
            "patch_keypoints",
            Some(i),
        )?;
        PatchInputError::check_channels(views, pv, || format!("patch_views[{i}]"))?;
    }
    if prof::enabled() {
        prof::reset();
    }
    let wall_start = std::time::Instant::now();
    let counter = PatchCounter::new(cloud.len(), "patches", progress);
    let out: Vec<Option<Result<KeypointLocalization, LocalizeError>>> = cloud
        .patches
        .par_iter()
        .enumerate()
        .map(|(i, patch)| {
            if progress.is_cancelled() {
                return None;
            }
            let seeds = patch_keypoints
                .map(|s| s[i].as_slice())
                .filter(|s| !s.is_empty());
            let reference = references.and_then(|r| r[i]);
            let patch_surfaces = surfaces.map(|surfaces| surfaces(i)).unwrap_or_default();
            let out = localize_patch_keypoints(
                patch,
                views,
                pool,
                &patch_views[i],
                seeds,
                reference,
                |k| patch_surfaces.get(k).and_then(Option::as_ref),
                params,
                progress,
            );
            if matches!(out, Err(LocalizeError::Cancelled)) {
                // A cancellation mid-patch: the check below returns it.
                return None;
            }
            counter.finished();
            Some(out)
        })
        .collect();
    if prof::enabled() {
        prof::report(cloud.len(), wall_start.elapsed().as_secs_f64());
    }
    progress.check_cancel()?;
    out.into_iter()
        .map(|o| o.expect("every patch ran when nothing was cancelled"))
        .collect()
}

/// Reference (pre-optimization) translation search: score each candidate by
/// extract → z-normalize → template dot. Kept as the oracle the accumulation
/// [`search_shift`] is checked against in [`tests`]; not used in production.
///
/// A candidate partly out of frame is scored the same way over its in-frame
/// support pixels alone: the core over them, and the template with `√w` taken
/// out, each z-normalized again over them, then ranked by
/// `tanh(atanh(z) · √ρ)` as the search ranks it, with the quadratic fitted to
/// the plain scores; one under
/// [`MIN_WINDOW_COVERAGE`] of the window's weight is not scored.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn search_shift_ref(
    tile: &ContextTile,
    tmpl: &[f32],
    support: &Support,
    keep_mask: &[bool],
    channels: usize,
    resolution: usize,
    margin: i64,
    base_y: usize,
    base_x: usize,
) -> Option<ShiftResult> {
    let n = support.pixels.len();
    let mut raw = vec![0f32; tile.channels * n];
    let mut core = vec![0f32; channels * n];
    let span = (2 * margin + 1) as usize;
    let mut grid = vec![f64::NEG_INFINITY; span * span];
    let mut plain = vec![f64::NAN; span * span];
    let at =
        |dy: i64, dx: i64| -> usize { ((dy + margin) as usize) * span + (dx + margin) as usize };
    let ess = |weights: &[f64]| {
        let (s, q) = weights
            .iter()
            .fold((0.0, 0.0), |(s, q), &w| (s + w, q + w * w));
        s * s / q
    };
    let mut best = (f64::NEG_INFINITY, 0i64, 0i64);
    for dy in -margin..=margin {
        for dx in -margin..=margin {
            // The shift `(dy, dx)` window's top-left support pixel sits at the base
            // offset plus the shift — matching `search_shift`'s grid (whose `gy =
            // margin` row is `dy = 0`, reading at `win_oy + margin = base_y`).
            let oy = (base_y as i64 + dy) as usize;
            let ox = (base_x as i64 + dx) as usize;
            let (z, ranked) = if extract_core(tile, support, resolution, oy, ox, &mut raw) {
                znorm_core(&raw, support, keep_mask, &mut core);
                let z = template_zncc(&core, tmpl, channels, n);
                (z, z)
            } else {
                let (part, positions) = support
                    .subset(|p| tile.valid[(oy + p / resolution) * tile.res + ox + p % resolution]);
                if part.pixels.is_empty()
                    || part.total_weight < MIN_WINDOW_COVERAGE * support.total_weight
                {
                    continue;
                }
                let m = part.pixels.len();
                let mut part_raw = vec![0f32; tile.channels * m];
                let mut part_tmpl = vec![0f32; channels * m];
                for (k, &q) in positions.iter().enumerate() {
                    let p = support.pixels[q];
                    let cp = (oy + p / resolution) * tile.istride + ox + p % resolution;
                    for c in 0..tile.channels {
                        part_raw[c * m + k] = tile.planes[c][cp] + tile.means[c];
                    }
                    for c in 0..channels {
                        part_tmpl[c * m + k] = tmpl[c * n + q] / support.sqrt_weights[q];
                    }
                }
                let mut part_core = vec![0f32; channels * m];
                znorm_core(&part_raw, &part, keep_mask, &mut part_core);
                let every = vec![true; channels];
                let mut part_unit = vec![0f32; channels * m];
                znorm_core(&part_tmpl, &part, &every, &mut part_unit);
                let z = template_zncc(&part_core, &part_unit, channels, m);
                let rho = (ess(&part.weights) / ess(&support.weights)).min(1.0);
                let bound = 1.0 - 1e-12;
                (z, (z.clamp(-bound, bound).atanh() * rho.sqrt()).tanh())
            };
            grid[at(dy, dx)] = ranked;
            plain[at(dy, dx)] = z;
            // An exact tie goes to the cell nearer the start, as in
            // `search_shift`.
            let nearer = dy.abs() + dx.abs() < best.1.abs() + best.2.abs();
            if ranked > best.0 || (ranked == best.0 && nearer) {
                best = (ranked, dy, dx);
            }
        }
    }
    if !best.0.is_finite() {
        return None;
    }
    // Ranked to pick the peak, plain for the quadratic, as the search does.
    let (_, py, px) = best;
    let peak = plain[at(py, px)];
    let nb = |dy: i64, dx: i64| -> Option<f64> {
        if dy.abs() <= margin && dx.abs() <= margin {
            let g = plain[at(dy, dx)];
            g.is_finite().then_some(g)
        } else {
            None
        }
    };
    let (sy, sx) = subpixel_peak(peak, py, px, nb);
    Some(ShiftResult {
        dx: px as f64 + sx,
        dy: py as f64 + sy,
        ix: px,
        iy: py,
        peak,
    })
}

#[cfg(test)]
mod reference_surface_tests;
#[cfg(test)]
mod surface_tests;
#[cfg(test)]
mod tests;
