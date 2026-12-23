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
    /// Score every whole-pixel shift in the search window, then fit a
    /// quadratic to the 3 × 3 shifts around the best for the sub-pixel
    /// position: the highest correlation peak in the window.
    ///
    /// On the `seoul_bull` and `kerry_park` ground truths, with every view
    /// (the reference included) started 0 to 3 px from the truth, the median
    /// re-triangulated residual of its keypoints is level with or below that
    /// of the method it replaced at every displacement, and below that of
    /// `plus_descent` from 2 px on, where the descent stops at a nearer, lower
    /// peak.
    // The grid is `(2·margin+1) × (2·margin+1)` shifts, scored with the SIMD SAXPY
    // accumulator (`compute_channel_grids`). The method it replaced is congealing;
    // see `specs/core/patch/patch-keypoint-localization.md`, "How the alignment
    // was measured".
    #[default]
    Exhaustive,
    /// Start at the view's starting keypoint, score the four neighbouring
    /// whole-pixel shifts, move to the best of them, and stop when none beats
    /// the current one. Each shift is scored at most once. The sub-pixel
    /// position is a quadratic fitted to the 3 × 3 shifts around the last one.
    ///
    /// It stops at the correlation peak nearest the starting keypoint, so it
    /// scores fewer shifts than `exhaustive`, but from a start 2 px or more
    /// off that peak is often a side peak.
    // Each cell is scored by a per-cell ZNCC kernel (`score_cell_one_channel`,
    // AVX2 gather when available, scalar otherwise), and the visited cache stores
    // the combined ZNCC per cell. The final fit reuses the 4 cardinal neighbours
    // already in the cache and scores the 4 diagonal ones.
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
    /// patch-grid pixels: the view's tile is rendered this much larger than
    /// the scored part on every side, and shifts up to this far each way are
    /// searched. Where the search finds a keypoint more than 1 pixel away, the
    /// patch is rendered again there and searched over 2 pixels each way, and
    /// that search too takes a peak only within this reach of the start, so no
    /// view reaches further. The tile and the count of shifts grow with its
    /// square.
    #[param(label = "Search reach", range = 0.0..=64.0, unit = "px")]
    pub search: f64,
    /// Drop a view whose keypoint sits more than this many photograph pixels
    /// from the point's projection, an absolute distance and not the move from
    /// the starting keypoint. Never applied to the reference observation,
    /// which is not moved.
    #[param(label = "Max shift", unit = "px")]
    pub max_shift_px: f64,
    /// Drop a view whose blur-matched score against the template falls below
    /// this fraction of the median over the point's other views (the reference
    /// left out), so views of a patch with little texture throughout are not
    /// dropped for it. The score is read at the keypoint the alignment placed
    /// the view at. 0, or a value that is not finite, turns it off.
    // The score is `KeypointLocalization::blur_matched_zncc`.
    #[param(label = "Min relative ZNCC", allow_non_finite)]
    pub min_relative_zncc: f64,
    /// Drop a view whose blur-matched score against the template is finite and
    /// below this, however many views remain. 0, or a value that is not
    /// finite, turns it off.
    // The score is `KeypointLocalization::blur_matched_zncc`.
    #[param(label = "Min absolute ZNCC", allow_non_finite)]
    pub min_absolute_zncc: f64,
    /// Drop a view whose own rendered patch does not pin a position: its ZNCC
    /// self-similarity radius, how far the patch can slide over itself and
    /// still match itself as well as a true match between two views would, is
    /// above this, in patch-grid pixels. A flat view matches itself everywhere
    /// and a view of only an edge matches itself along the edge, so its ZNCC
    /// to anything cannot place it. The radius is read once per view, before
    /// its search, on the scored part of the tile at its starting keypoint; no
    /// pixel around that part enters it. Not applied to the reference
    /// observation, which is not moved.
    ///
    /// A view passes when its radius is at or below this, and one with no
    /// radius fails. The radius reads at most 3, which stands for "that far or
    /// further", so 3 or more drops nothing. 0, or a value that is not finite,
    /// turns the check off.
    // The radius is read the overlap way, `crate::patch::self_similarity`, with
    // the default `SelfSimilarityParams::max_radius`. See
    // `Self::admits_member_zncc_self_similarity_radius`.
    #[param(label = "Max self-similarity radius", allow_non_finite, unit = "px")]
    pub max_member_zncc_self_similarity_radius: f64,
    /// Drop a view that sees the patch almost edge on: the absolute cosine
    /// between its viewing ray and the patch normal is below this, so the view
    /// hardly pins a position in the patch's plane.
    #[param(label = "Min grazing cosine")]
    pub min_grazing_cos: f64,
    /// Samples along one side of the patch grid that the template is built on
    /// and each view's ZNCC is scored on.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// The weight of each sample in the score.
    pub window: PatchWindow,
    /// Which sampler renders each view's tiles. Under the `per_view` rule each
    /// view's sampler is chosen once, at its starting keypoint, from the patch
    /// placed there at the patch resolution, and every tile of the view, the
    /// larger search tile included, is rendered with it.
    // The rule is `SamplerChoice::for_observation`.
    pub sampler: SamplerChoice,
    /// How the shifts of each view's search are gone through.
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
