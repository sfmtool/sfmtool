// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tunables, strategy config, and result types for patch-keypoint localization.
//!
//! Split out of the localization orchestration ([`super`]); the render/window
//! knobs on [`KeypointLocalizeParams`] take the same defaults as view
//! selection's [`ViewSelectParams`](crate::patch::view_selection::ViewSelectParams).

use crate::patch::normal_refine::{PatchWindow, SamplerChoice};

/// How each view's shift grid is traversed when it is aligned to the template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, sfmtool_params::Params)]
pub enum SearchStrategy {
    /// Score every cell of the `(2·margin+1) × (2·margin+1)` shift grid via
    /// the hand-rolled SIMD SAXPY accumulator (`compute_channel_grids`), then
    /// take the argmax and the 3×3 quadratic sub-pixel fit around it: the
    /// highest correlation peak in the window.
    ///
    /// **The default.** On the seoul_bull and kerry_park ground truths, with
    /// every view (the reference included) started 0 to 3 px from the truth,
    /// the median re-triangulated residual of its keypoints is level with or
    /// below that of the congealing it replaced at every displacement, and
    /// below the "+"-descent's from 2 px on, where the descent stops at a
    /// nearer, lower peak; see `specs/core/patch/patch-keypoint-localization.md`,
    /// "How the alignment was measured".
    #[default]
    Exhaustive,
    /// "+"-descent on the integer shift grid: starts at the view's starting
    /// keypoint, evaluates the 4 axis neighbours per step, moves to the best
    /// improver, and stops when no neighbour beats the current cell. Each cell
    /// is scored at most once via a per-cell ZNCC kernel
    /// (`score_cell_one_channel`, AVX2-gather when available, scalar
    /// otherwise); the visited cache stores the combined ZNCC per cell. The
    /// final cell's sub-pixel fit is a quadratic over its 3×3 neighbourhood,
    /// which reuses the 4 cardinal neighbours already in the cache and scores
    /// the 4 diagonal ones.
    ///
    /// It stops at the correlation peak nearest the starting keypoint, so it
    /// scores fewer cells than [`Exhaustive`](Self::Exhaustive), but from a
    /// start 2 px or more off that peak is often a side peak.
    PlusDescent,
}

/// Tunables for [`localize_patch_keypoints`](super::localize_patch_keypoints).
///
/// The render/window knobs take the same defaults as view selection's
/// [`ViewSelectParams`](crate::patch::view_selection::ViewSelectParams), so the
/// template is built on the same conventions as selection's reference.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct KeypointLocalizeParams {
    /// The reach of each view's search around its starting keypoint, in
    /// patch-grid px: the context tile is rendered this much larger than the
    /// scored core on every side, and the shift is searched over `±search`.
    /// The search made again at a found keypoint past 1 grid px (rendered
    /// through the patch slid onto it, over `±2` grid px) takes its peak only
    /// within the same `±search` of the start, so no view reaches further.
    /// 0 to 64: the tile and the shift grid grow with its square.
    #[param(range = 0.0..=64.0, unit = "px")]
    pub search: f64,
    /// Drop a view whose keypoint sits more than this many *source-image*
    /// pixels from the point's projection `project_i(X_p)` (an absolute
    /// distance, not the move from the starting keypoint). Never applied to the
    /// reference observation, which is not moved.
    #[param(unit = "px")]
    pub max_shift_px: f64,
    /// Drop a view whose blur-matched score against the template falls below
    /// this fraction of the median over the point's other views (the reference
    /// left out), so a uniformly low-texture patch is not over-dropped. The
    /// score is read at the keypoint the alignment placed the view at
    /// ([`KeypointLocalization::blur_matched_zncc`]). `0.0` (or a non-finite
    /// value) disables it exactly.
    #[param(allow_non_finite)]
    pub min_relative_zncc: f64,
    /// Drop a view whose blur-matched score against the template
    /// ([`KeypointLocalization::blur_matched_zncc`]) is finite and **below
    /// this absolute floor**, however many views remain. `0.0` (or a
    /// non-finite value) disables it exactly.
    #[param(allow_non_finite)]
    pub min_absolute_zncc: f64,
    /// Drop a view whose **own** rendered core tile does not pin a 2D position:
    /// its [ZNCC self-similarity radius](crate::patch::self_similarity), how far
    /// the core can slide over itself and still match itself as well as a true
    /// match between two views would, is above this bar, in patch-grid px. A
    /// flat or edge-only view matches itself along the edge or everywhere, so
    /// its ZNCC to anything cannot place it. Read once per view, before its
    /// search, on the `R×R` core of the tile already rendered for that view at
    /// its starting keypoint, the overlap way: no pixel of the tile around the
    /// core enters it. Not applied to the reference observation, which is not
    /// moved.
    ///
    /// A view passes when its radius is at or below the bar; a `NaN` radius
    /// fails. The radius reads at most the default
    /// [`SelfSimilarityParams::max_radius`](crate::patch::self_similarity::SelfSimilarityParams::max_radius)
    /// (`3`), which stands for "that far or further", so a bar at or above it
    /// turns nothing out. `0.0` (or a non-finite value) disables the gate
    /// exactly. See [`Self::admits_member_zncc_self_similarity_radius`].
    #[param(allow_non_finite, unit = "px")]
    pub max_member_zncc_self_similarity_radius: f64,
    /// Grazing cutoff: drop a view whose viewing ray is near-parallel to the
    /// patch plane (`|d̂ · n̂|` below this), where the in-plane anchor is
    /// ill-conditioned.
    pub min_grazing_cos: f64,
    /// The `R×R` patch grid the template and the per-view ZNCC are scored on,
    /// 2 to 1024 samples a side.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// Per-pixel scoring weight / support.
    pub window: PatchWindow,
    /// Which sampler renders each view's tiles: the sampler rule by default
    /// ([`SamplerChoice::per_view`]). Under the rule each view's sampler is
    /// chosen once, at its starting keypoint, from the patch re-anchored there
    /// at the patch resolution ([`SamplerChoice::for_observation`]), and every
    /// tile of the view, the wider context tile included, is rendered with it.
    pub sampler: SamplerChoice,
    /// How each view's shift grid is traversed; see [`SearchStrategy`].
    pub search_strategy: SearchStrategy,
}

/// The default [`KeypointLocalizeParams::max_member_zncc_self_similarity_radius`]:
/// `2.5` grid px, the same bar as the bench's
/// [`BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS`](crate::bench::BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS).
///
/// The user chose `2.5` from a sweep on seoul_bull and kerry_park (see
/// `specs/core/patch/patch-keypoint-localization.md`, "The member gate's
/// default", which gives the sweep's figures). The bar sits under the largest
/// radius read (`3`), so it rejects flat and edge-only views, which read `3`.
pub const DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS: f64 = 2.5;

/// The least share of the window's weight a view's core must have on the
/// photograph for the localizer's search and the sub-pixel refiner to score
/// it over the pixels it has there: the **window coverage** floor.
///
/// A core partly off the photograph is read over the support pixels on it
/// alone. The window is symmetric about the patch centre, so a straight frame
/// edge leaves at least half its weight on the photograph exactly when the
/// centre, the view's keypoint, is on it; a keypoint off the photograph is
/// not an observation the view can make. Half is that bound, from the
/// window's shape and nothing measured, and a corner of the frame can only
/// raise what it asks.
pub(in crate::patch) const MIN_WINDOW_COVERAGE: f64 = 0.5;

impl KeypointLocalizeParams {
    /// Whether [`Self::max_member_zncc_self_similarity_radius`] is on: finite
    /// and above `0`.
    pub fn member_self_similarity_gate_is_on(&self) -> bool {
        let bar = self.max_member_zncc_self_similarity_radius;
        bar.is_finite() && bar > 0.0
    }

    /// Whether a view whose own core reads `radius` passes the member gate:
    /// always when the gate is off, otherwise when `radius` is at or below
    /// [`Self::max_member_zncc_self_similarity_radius`]. A `NaN` radius fails
    /// an active gate.
    pub fn admits_member_zncc_self_similarity_radius(&self, radius: f64) -> bool {
        !self.member_self_similarity_gate_is_on()
            || radius <= self.max_member_zncc_self_similarity_radius
    }
}

impl Default for KeypointLocalizeParams {
    fn default() -> Self {
        Self {
            search: 6.0,
            max_shift_px: 3.0,
            min_relative_zncc: 0.7,
            min_absolute_zncc: 0.5,
            max_member_zncc_self_similarity_radius: DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS,
            min_grazing_cos: 0.1,
            resolution: 24,
            window: PatchWindow::GaussianDisk { sigma: 0.6 },
            sampler: SamplerChoice::per_view(),

            search_strategy: SearchStrategy::Exhaustive,
        }
    }
}

/// The localized keypoints for one point -- parallel arrays over the **kept**
/// views (a subset of the input patch views, in the input's order; grazing,
/// out-of-frame, unlocalizable, large-shift and low-agreement views are
/// dropped).
///
/// The reference observation is always kept when its tile renders, at the
/// keypoint it was given. Every other view can be dropped, so the kept set can
/// be a single view, for the caller's `min_views` cull to remove.
///
/// Where there is nothing to align to (the reference's tile leaves the frame,
/// is flat or the slide refuses its keypoint, or there is no
/// reference and the reference-view rule finds no eligible view),
/// [`reference`](Self::reference) is
/// `None` and no view is searched: every view, the given reference included, is
/// kept at its starting keypoint, exactly as given (the projection where it was
/// given none or the slide refuses it), with a `NaN` ZNCC, and
/// still faces the `max_shift_px` gate.
#[derive(Debug, Clone, Default)]
pub struct KeypointLocalization {
    /// The kept image indices (into the `views` slice), a subset of the input
    /// patch views preserving their order.
    pub views: Vec<u32>,
    /// The keypoint per kept view, in source-image pixels (`[x, y]`), parallel
    /// to [`views`](Self::views). The reference's is its starting keypoint.
    pub keypoints: Vec<[f64; 2]>,
    /// Per kept view, the keypoint's offset from the point's projection
    /// `project_i(X_p)` in source-image pixels, parallel to
    /// [`views`](Self::views).
    pub offsets_px: Vec<f64>,
    /// Per kept view, its plain ZNCC against the template at the search's
    /// integer peak, parallel to [`views`](Self::views): `1.0` for the
    /// reference observation, whose render the template is, and `NaN` for a
    /// view that was not searched because there was no template. For a view
    /// whose sub-pixel step reads a measured surface, the score there through
    /// the surface, over the texels both it and the reference show. No gate
    /// reads it; the agreement gates read [`Self::blur_matched_zncc`].
    pub zncc: Vec<f64>,
    /// Per kept view, its blur-matched score against the template at its
    /// final keypoint, parallel to [`views`](Self::views): the view's tile
    /// rendered there as a stored bitmap's tiles are, through its measured
    /// surface where it has one, read against the template as a stored
    /// bitmap, through the reference's surface where it has one, with the
    /// template blurred to the tile's sharpness where blur matching selects it
    /// ([`BitmapScorer`](crate::patch::stored_bitmap::BitmapScorer)). The
    /// reading [`KeypointLocalizeParams::min_absolute_zncc`] and
    /// [`KeypointLocalizeParams::min_relative_zncc`] judge. `1.0` for the
    /// reference observation; `NaN` for a view that was not searched, and for
    /// every view when both gates are off, since nothing then reads it.
    pub blur_matched_zncc: Vec<f64>,
    /// The image index of the reference observation the views were aligned
    /// to. `None` where there was none to align to: the reference-view rule
    /// found no eligible view, or nothing rendered to align to (see above).
    pub reference: Option<u32>,
    /// The image indices of the kept views of a point whose measured surface
    /// is not flat that the step through the surface, the only step such a
    /// view gets, held at its reach: its answer lay one grid px or more from
    /// where the view started on some axis, or a neighbour of the start
    /// scored higher than the start, and the keypoint was moved one grid px
    /// on that axis and no further. Such a view's surface may no longer be
    /// near the lock its keypoint was found at, as after a change of pose. A
    /// subset of [`views`](Self::views), in its order.
    pub clamped_at_reach: Vec<u32>,
}
