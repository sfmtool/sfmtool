// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What each surfel's instance holds of its point's view-direction term, for
//! the HUD's *View Direction* box. See `specs/gui/patch-rendering.md` §
//! "View Direction".
//!
//! The values depend on the reconstruction and not on the 3D camera, so they
//! are computed once, where an atlas's instances are built. The gain is
//! computed from them each frame in the shader (`view_direction_gain` in
//! `patch.wgsl`).

use rayon::prelude::*;
use sfmtool_core::reconstruction::{view_direction_term_bounds, view_direction_term_values};
use sfmtool_core::{PointSet, SfmrReconstruction};

/// One surfel's view-direction term as its instance holds it, in stops. All
/// zero, the default, for a patch whose gain is 1 from every direction.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct InstanceTerm {
    /// The coefficients along the patch's unit `u`, unit `v` and outward
    /// normal, then the term at the reference observation's direction.
    pub(super) coefficients_and_reference: [f32; 4],
    /// The lowest and the highest value the term is held between.
    pub(super) bounds: [f32; 2],
}

/// The [`InstanceTerm`] of each point of `packed`, in its order: points of
/// `point_set`, whose observations name images of `recon`.
///
/// A point has the default where it has no term or is at infinity
/// ([`view_direction_term_values`] gives no values), and where its bitmap is
/// not the render of one of its observations, or that observation's image
/// gives no direction ([`view_direction_term_bounds`]).
pub(super) fn instance_terms(
    recon: &SfmrReconstruction,
    point_set: &PointSet,
    packed: &[u32],
) -> Vec<InstanceTerm> {
    if !point_set.has_view_direction_terms() {
        return vec![InstanceTerm::default(); packed.len()];
    }
    let intrinsics = recon.image_set.all_image_intrinsics();
    let term = |point: u32| {
        let reference = *(point_set.reference_observations.as_ref()?).get(point as usize)?;
        let view = point_set.point_view(point as usize)?;
        let [u, v, n] = view.view_direction_term()?;
        let values = view_direction_term_values(&recon.image_set, &intrinsics, &view)?;
        let bounds = view_direction_term_bounds(&values, reference)?;
        Some(InstanceTerm {
            coefficients_and_reference: [u, v, n, bounds.reference_stops],
            bounds: [bounds.lowest_stops, bounds.highest_stops],
        })
    };
    packed
        .par_iter()
        .map(|&point| term(point).unwrap_or_default())
        .collect()
}
