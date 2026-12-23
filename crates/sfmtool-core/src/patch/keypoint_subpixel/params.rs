// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tunables and result types for subpixel keypoint refinement, split out of the Gauss–Newton
//! orchestration ([`super`]).
//!
//! The render/window knobs on [`KeypointSubpixelParams`] mirror
//! [`KeypointLocalizeParams`](crate::patch::keypoint_localize::KeypointLocalizeParams).

use crate::patch::normal_refine::{PatchWindow, SamplerChoice};
use crate::patch::reference_view::ReferenceViewOptions;

/// Tunables for [`refine_patch_keypoints`](super::refine_patch_keypoints).
///
/// The render/window knobs mirror
/// [`KeypointLocalizeParams`](crate::patch::keypoint_localize::KeypointLocalizeParams)
/// so the template is built on the same conventions as the discrete search that
/// typically seeds this refiner.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct KeypointSubpixelParams {
    /// The `R×R` patch grid the template and per-view ECC are scored on, 2 to
    /// 1024 samples a side.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// Per-pixel scoring weight / support.
    pub window: PatchWindow,
    /// Which sampler renders each view's tiles: the sampler rule by default
    /// ([`SamplerChoice::per_view`]). Under the rule each view's sampler is
    /// chosen once, at its seed keypoint, from the patch re-anchored there at
    /// the patch resolution ([`SamplerChoice::for_observation`]), and every
    /// render of the view as the refiner moves it uses that sampler. The GN inner
    /// step uses the **value+gradient** variant of the chosen sampler — one render
    /// returns `(value, ∂I/∂x, ∂I/∂y)` per support pixel and channel — composed
    /// per-pixel with the warp Jacobian `J = WarpMap::get_jacobian(col, row)` to
    /// give the analytic `∂I/∂δ` the GN normal equations need. The
    /// `Sampler::Anisotropic` and `Sampler::BilinearMip` gradients are
    /// computed at the same LOD(s) / footprint as the value (per-level bilinear
    /// gradient **divided** by the level's `2^level` to convert from level-pixel
    /// to level-0 source-pixel coords; the anisotropic path additionally blends
    /// with the same `frac` the value uses), so value and gradient stay
    /// LOD-consistent.
    pub sampler: SamplerChoice,
    /// Maximum forward-additive Gauss–Newton steps per view.
    #[param(range = ..=1000)]
    pub max_gn_steps: u32,
    /// Stop a view's GN solve once the accepted step magnitude falls below this
    /// many patch-grid px.
    #[param(unit = "px")]
    pub convergence_px: f64,
    /// Maximum total per-view drift from the seed, in patch-grid px. A step that
    /// would carry `|δ − δ_seed|` past this is rejected (keeps the local-refiner
    /// contract; the seed must already be in the basin). 0 to 64: each view's
    /// tile is rendered this much wider than the patch grid on every side.
    #[param(range = 0.0..=64.0, unit = "px")]
    pub max_offset_px: f64,
    /// Backtracking line-search shrink factor (`0 < γ < 1`) and attempt cap: a
    /// rejected step is retried at `γ·step`, up to [`line_search_max`](Self::line_search_max).
    pub line_search_shrink: f64,
    /// Maximum backtracking attempts before a GN step is abandoned (the seed/δ is
    /// kept for that step).
    #[param(range = ..=64)]
    pub line_search_max: u32,
    /// The grazing pre-filter of the reference resolution the localizer shares:
    /// with no reference given, the reference-view rule never picks a view
    /// whose absolute cosine between viewing direction and patch normal is
    /// below this. A given reference is used as given. It moves no view in or
    /// out of the refinement. Set it to the localizer's
    /// [`min_grazing_cos`](crate::patch::keypoint_localize::KeypointLocalizeParams::min_grazing_cos)
    /// so the two resolve the same reference.
    pub min_grazing_cos: f64,
    /// Also render each point's **stored bitmap** (see
    /// [`KeypointRefinement::representative`]): the reference observation's
    /// `R×R` tile at its keypoint, which the refinement does not move, the one
    /// [`KeypointRefinement::reference`] names whether this is set or not
    /// ([`crate::patch::stored_bitmap`]). Where there is no reference
    /// observation, no bitmap is rendered. Points at infinity go through the
    /// same path (`w = 0` rendering is first-class here). Off by default.
    pub render_bitmaps: bool,
    /// The reference-view rule's options, where the stored bitmap's render
    /// runs the rule
    /// ([`render_patch_bitmap`](crate::patch::stored_bitmap::render_patch_bitmap)).
    pub reference_view: ReferenceViewOptions,
}

impl Default for KeypointSubpixelParams {
    fn default() -> Self {
        Self {
            resolution: 24,
            window: PatchWindow::GaussianDisk { sigma: 0.6 },
            sampler: SamplerChoice::per_view(),
            max_gn_steps: 10,
            convergence_px: 0.01,
            max_offset_px: 2.0,
            line_search_shrink: 0.5,
            line_search_max: 8,
            min_grazing_cos: 0.1,
            render_bitmaps: false,
            reference_view: ReferenceViewOptions::default(),
        }
    }
}

/// The refined keypoints for one point — parallel arrays over the views, in the
/// **input order**. The one membership change is the projection gate: a view in
/// which the patch centre fails to project (behind the camera or outside the
/// frame) has no projection-anchored offset to report, so it is dropped from the
/// returned set (matching the sibling localizer). Otherwise the set is preserved
/// — a view whose GN solve fails the guard stays at its seed.
#[derive(Debug, Clone, Default)]
pub struct KeypointRefinement {
    /// The image indices, in the input `patch_views` order (deduplicated; a repeated
    /// image is refined once).
    pub views: Vec<u32>,
    /// The refined keypoint `project_i(X_p) + δ_v` per view, in source-image
    /// pixels (`[x, y]`), parallel to [`views`](Self::views).
    pub keypoints: Vec<[f64; 2]>,
    /// Per view, the keypoint's offset from the point's projection
    /// `project_i(X_p)` in source-image pixels, parallel to [`views`](Self::views).
    pub offsets_px: Vec<f64>,
    /// Per view, the final ECC score (channel-averaged windowed ZNCC of the
    /// refined core against the template): `1.0` for the reference
    /// observation, whose render the template is. `NaN` when the view could not
    /// be scored (fewer than two views, or no template rendered).
    pub scores: Vec<f64>,
    /// The point's stored bitmap (`R·R·4` RGBA, row-major), only when
    /// [`KeypointSubpixelParams::render_bitmaps`] is set: the tile of the
    /// reference observation [`Self::reference`] names, at its keypoint.
    /// `None` wherever [`Self::reference`] is -- the uniform "culled point"
    /// signal, for finite and infinity points alike.
    pub representative: Option<Vec<u8>>,
    /// The reference observation the views were aligned to, as an index into
    /// [`Self::views`], reported whether or not
    /// [`KeypointSubpixelParams::render_bitmaps`] is set: the view whose tile
    /// [`Self::representative`] is. `None` where there was none (fewer than
    /// two views, no view the reference-view rule finds eligible, or the
    /// reference's core is out of frame at its keypoint or the slide refuses
    /// that keypoint), in which case no view moves.
    pub reference: Option<usize>,
}
