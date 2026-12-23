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
    /// Samples along one side of the patch grid that the template is built on
    /// and each view is scored on.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// The weight of each sample in the score.
    pub window: PatchWindow,
    /// Which sampler renders each view's tiles. Under the `per_view` rule each
    /// view's sampler is chosen once, at its starting keypoint, from the patch
    /// placed there at the patch resolution, and every render of the view as
    /// the step moves it uses that sampler.
    // The rule is `SamplerChoice::for_observation`. The GN inner step uses the
    // value+gradient variant of the chosen sampler: one render returns
    // `(value, ∂I/∂x, ∂I/∂y)` per support pixel and channel, composed per pixel
    // with the warp Jacobian `J = WarpMap::get_jacobian(col, row)` to give the
    // analytic `∂I/∂δ` the GN normal equations need. The gradients of
    // `Sampler::Anisotropic` and `Sampler::BilinearMip` are computed at the same
    // LODs and footprint as the value: the per-level bilinear gradient is divided
    // by the level's `2^level` to convert from level pixels to level-0 pixels, and
    // the anisotropic path also blends with the same `frac` the value uses, so
    // value and gradient stay consistent.
    pub sampler: SamplerChoice,
    /// The most Gauss–Newton steps per view.
    #[param(label = "Max Gauss–Newton steps", range = ..=1000)]
    pub max_gn_steps: u32,
    /// A view is done once its accepted step is shorter than this, in
    /// patch-grid pixels.
    #[param(label = "Convergence step", unit = "px")]
    pub convergence_px: f64,
    /// The most a view's keypoint may move from where it starts, in patch-grid
    /// pixels. A step that would carry it further is refused, since the step
    /// only refines a start that is already near the answer. Each view's tile
    /// is rendered this much wider than the patch grid on every side.
    #[param(label = "Max offset", range = 0.0..=64.0, unit = "px")]
    pub max_offset_px: f64,
    /// How much a refused step is shortened before it is tried again, above 0
    /// and below 1. It is tried up to `line_search_max` times.
    pub line_search_shrink: f64,
    /// How many times a refused step is shortened and tried again before it is
    /// given up, which leaves the keypoint where it was for that step.
    #[param(label = "Line search attempts", range = ..=64)]
    pub line_search_max: u32,
    /// A view is never picked as the reference when the absolute cosine
    /// between its viewing direction and the patch normal is below this. A
    /// reference that is given is used as given, and no view is moved in or
    /// out of the refinement. Set it to the localizer's `min_grazing_cos` so
    /// the two pick the same reference.
    #[param(label = "Min grazing cosine")]
    pub min_grazing_cos: f64,
    /// Also render each point's stored bitmap: the tile of the reference
    /// observation at its keypoint, which this step does not move. Where there
    /// is no reference observation, no bitmap is rendered. Points at infinity
    /// are rendered in the same way.
    // `KeypointRefinement::representative` holds the bitmap, and
    // `KeypointRefinement::reference` names the observation whether this is set
    // or not (`crate::patch::stored_bitmap`).
    pub render_bitmaps: bool,
    /// How the reference view is picked where the stored bitmap's render has
    /// to pick one.
    // `render_patch_bitmap` in `crate::patch::stored_bitmap`.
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
