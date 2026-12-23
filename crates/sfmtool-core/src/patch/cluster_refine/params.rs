// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Configuration and result types for cluster-patch refinement: the per-image
//! [`FeatureGeometry`] views, the [`ClusterRefineParams`] bundle, the
//! per-member [`MemberStatus`], and the member-parallel
//! [`ClusterRefineResult`].

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use sfmtool_matches_format::{ClusterMemberStatus, CLUSTER_REFERENCE_UNREFINABLE};

use crate::camera::sampler::MAX_ANISOTROPY;
use crate::patch::keypoint_localize::DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS;
use crate::patch::normal_refine::PatchWindow;

use super::piecewise::{CellRefinement, PiecewiseParams};

/// Per-member refinement status.
///
/// The discriminants are those of [`ClusterMemberStatus`], one for one (the
/// `const` assertion after this enum checks it), so the PyO3 binding passes the
/// `u8` array straight into the `cluster_patches/` section without translation.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemberStatus {
    /// The cluster's reference member (identity affine, ZNCC 1.0).
    Reference = 0,
    /// Refined and vetted successfully.
    Kept = 1,
    /// Rejected: achieved ZNCC below [`ClusterRefineParams::min_zncc`].
    RejectedLowZncc = 2,
    /// Rejected: the refined translation from the SIFT seed is more than
    /// [`ClusterRefineParams::max_shift_scales`] times the member's refined
    /// scale ([`ClusterRefineParams::admits_shift`]).
    RejectedShift = 3,
    /// Outscored by another kept member in the same image, or shares the
    /// reference's image.
    DuplicateImage = 4,
    /// Not evaluated: degenerate shape, an affine shape elongated past
    /// [`MAX_PATCH_ELONGATION`], template/seed support out of frame, or the
    /// cluster itself was unrefinable.
    NotEvaluated = 5,
    /// Rejected: the member's own patch does not pin a position, its ZNCC
    /// self-similarity radius is above
    /// [`ClusterRefineParams::max_member_zncc_self_similarity_radius`]
    /// (excluded before reference selection and refinement).
    RejectedUnlocalizable = 6,
    /// Rejected: the member passed the ZNCC and shift gates, but its own patch
    /// read at the shape and position the cascade returned does not pin a
    /// position: its ZNCC self-similarity radius
    /// there is above
    /// [`ClusterRefineParams::max_member_zncc_self_similarity_radius`]. Only
    /// with [`ClusterRefineParams::regate_at_refined_shape`].
    RejectedUnlocalizableRefined = 7,
    /// Rejected: the member passed the ZNCC and shift gates, but more of the
    /// nine cells of its own patch at its refined shape and position read the
    /// largest ZNCC self-similarity radius than
    /// [`ClusterRefineParams::max_capped_cells`] allows.
    RejectedUnlocalizableCells = 8,
}

impl MemberStatus {
    /// Whether the refinement fitted the member, so that its position and
    /// shape are the refinement's answer rather than the detection: the
    /// reference (whose answer is its detection), a kept member, and every
    /// status that rejects a member after its fit. A `.matches` writer stores
    /// these members' refined geometry and the detection for the rest.
    pub fn is_measured(self) -> bool {
        ClusterMemberStatus::from_u8(self as u8).is_some_and(|status| status.is_measured())
    }
}

const _: () = {
    use ClusterMemberStatus as F;
    assert!(MemberStatus::Reference as u8 == F::Reference as u8);
    assert!(MemberStatus::Kept as u8 == F::Kept as u8);
    assert!(MemberStatus::RejectedLowZncc as u8 == F::RejectedLowZncc as u8);
    assert!(MemberStatus::RejectedShift as u8 == F::RejectedShift as u8);
    assert!(MemberStatus::DuplicateImage as u8 == F::DuplicateImage as u8);
    assert!(MemberStatus::NotEvaluated as u8 == F::NotEvaluated as u8);
    assert!(MemberStatus::RejectedUnlocalizable as u8 == F::RejectedUnlocalizable as u8);
    assert!(
        MemberStatus::RejectedUnlocalizableRefined as u8 == F::RejectedUnlocalizableRefined as u8
    );
    assert!(MemberStatus::RejectedUnlocalizableCells as u8 == F::RejectedUnlocalizableCells as u8);
    assert!(F::ALL.len() == 9);
};

/// The number of cells in the three-by-three split of a member's patch that
/// [`ClusterRefineParams::max_capped_cells`] counts over; a bar of this many or
/// more turns nothing out.
pub const CELL_COUNT: u8 = 9;

/// The default of [`ClusterRefineParams::regate_at_refined_shape`].
pub const DEFAULT_REGATE_AT_REFINED_SHAPE: bool = true;

/// The default of [`ClusterRefineParams::max_capped_cells`].
pub const DEFAULT_MAX_CAPPED_CELLS: u8 = 8;

/// The default of [`ClusterRefineParams::max_shift_scales`].
pub const DEFAULT_MAX_SHIFT_SCALES: f64 = 2.0;

/// The default of [`ClusterRefineParams::rotation_starts`].
pub const DEFAULT_ROTATION_STARTS: u32 = 12;

/// The largest elongation of a member's affine shape, and of the map of any
/// evaluation of the cascade, that the refinement reads: the ratio of the
/// shape's larger singular value to its smaller.
///
/// A member whose detected shape is elongated past it is
/// [`MemberStatus::NotEvaluated`] and takes no part in the member gate, the
/// choice of reference or the cascade; an evaluation whose map is elongated
/// past it scores as a support out of frame does, before any pixel is read,
/// so the simplex retreats from it. A shape stretched that far is rarely a
/// correct photometric match, and the limit bounds how much of a photograph
/// one evaluation reads. It is the anisotropic sampler's [`MAX_ANISOTROPY`],
/// the most samples it takes along a footprint's major axis, so the tree has
/// one number for how stretched a footprint it reads. A constant rather than
/// a setting, because that bound rests on it.
pub const MAX_PATCH_ELONGATION: f64 = MAX_ANISOTROPY as f64;

/// Sentinel in [`ClusterRefineResult::reference_members`] for a cluster with
/// no usable reference; the same value as [`CLUSTER_REFERENCE_UNREFINABLE`].
pub const REFERENCE_UNREFINABLE: u32 = CLUSTER_REFERENCE_UNREFINABLE;

/// Tunables for [`refine_cluster_patches`](super::refine_cluster_patches).
#[derive(Clone, Debug, PartialEq, sfmtool_params::Params)]
pub struct ClusterRefineParams {
    /// The template's half-width, in units of the keypoint's own scale: the
    /// reference's SIFT affine shape maps one unit to photograph pixels.
    pub radius: f64,
    /// Samples along one side of the template.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// The weight of each sample of the template in the score. A Gaussian whose
    /// sigma is half of `radius` has a `sigma` of 0.5 here.
    pub window: PatchWindow,
    /// A member is accepted when the windowed ZNCC it reaches is at least
    /// this.
    #[param(label = "Min ZNCC")]
    pub min_zncc: f64,
    /// The most the refined position may have moved from the SIFT keypoint, in
    /// units of the member's refined scale. The scale is that of the refined
    /// affine shape, in photograph pixels per keypoint unit: the square root
    /// of the absolute value of its determinant. The limit is in units of the
    /// scale because the share of wrong members follows the shift over the
    /// member's scale, while across a limit in pixels it barely changes.
    // See `Self::admits_shift`, and `DEFAULT_MAX_SHIFT_SCALES`.
    pub max_shift_scales: f64,
    /// Exclude a member, before the reference is chosen and the refinement
    /// runs, when its own patch does not pin a position: its ZNCC
    /// self-similarity radius, how far the patch can slide over itself and
    /// still match itself as well as a true match between two views would, is
    /// above this, in template-grid pixels. The patch is the member's template
    /// grid at its SIFT keypoint, and no pixel outside the grid enters the
    /// reading. A flat member matches itself everywhere and one of only an
    /// edge matches itself along the edge, so its ZNCC to the reference cannot
    /// place it.
    ///
    /// A member passes when its radius is at or below this, and one with no
    /// radius fails. The radius reads at most 3, which stands for "that far or
    /// further", so 3 or more excludes nothing. 0, or a value that is not
    /// finite, turns the check off.
    // The grid is `sample_member_grid`'s, read the overlap way with the default
    // `SelfSimilarityParams` (`member_zncc_self_similarity_radius`); see
    // `Self::admits_member_zncc_self_similarity_radius`. The default is the
    // keypoint localizer's `DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS`, so the
    // two member gates start from the same bar.
    #[param(label = "Max self-similarity radius", allow_non_finite, unit = "px")]
    pub max_member_zncc_self_similarity_radius: f64,
    /// Read the self-similarity radius again at the member's refined shape and
    /// position, for every member that passes `min_zncc` and
    /// `max_shift_scales`, and refuse a member whose radius is above
    /// `max_member_zncc_self_similarity_radius`. Where the piecewise stage
    /// moves a kept member, it is read again at the moved shape, and a moved
    /// shape above the limit is put back to the one before instead of refused.
    /// The check before the refinement reads the SIFT keypoint's shape, which
    /// can cover a different part of the photograph than the shape the member
    /// is matched at. Off when that limit itself is off.
    // A refused member is `MemberStatus::RejectedUnlocalizableRefined`. See
    // `Self::refined_shape_verdict`.
    #[param(label = "Check again at refined shape")]
    pub regate_at_refined_shape: bool,
    /// The most cells of the three-by-three split of a member's own grid, at
    /// the refined shape and position, that may be capped: a cell is capped
    /// when its self-similarity radius reads 3, the largest, which stands for
    /// "that far or further", or when it has no reading. A member with more
    /// capped cells is refused: a patch whose texture sits in a few cells can
    /// pin a position as a whole while most of it matches anything. 9 or more
    /// refuses nothing.
    // Refused as `MemberStatus::RejectedUnlocalizableCells`; 9 is `CELL_COUNT`.
    // See `Self::admits_capped_cells`.
    pub max_capped_cells: u8,
    /// How many rotations of the SIFT keypoint the refinement may start from.
    /// The reference template is first scored against the member at this many
    /// rotations, evenly spaced over a full turn, with the keypoint's own
    /// rotation first. Each turns the member's samples about the centre of its
    /// tile, keeps the position, scale and skew, and costs one render and one
    /// ZNCC, with no optimisation. The refinement then runs once, from the
    /// start with the best score, the earliest of equal ones. A start that
    /// leaves the photograph is skipped, and a member that leaves it at every
    /// start is not evaluated.
    ///
    /// The two SIFT orientations a start is built from can disagree across a
    /// change of scale, because each is read from a window sized by its own
    /// feature, and the refinement's small steps cannot leave a wrong
    /// rotation. 1 starts only from the SIFT keypoint, and 0 reads as 1. At
    /// most 360, one start per degree.
    // A member out of frame at every start is `MemberStatus::NotEvaluated`. The
    // default is `DEFAULT_ROTATION_STARTS`.
    #[param(range = ..=360)]
    pub rotation_starts: u32,
    /// Nelder–Mead iterations per stage of the refinement.
    #[param(label = "Max iterations", range = ..=10000)]
    pub max_iters: u32,
    /// The affine stage, whose result is the one stored, stops once the values
    /// of its simplex are within this of each other.
    pub convergence: f64,
    /// The shift and similarity stages stop once the values of their simplex
    /// are within this of each other. They only give the next stage its start,
    /// so it can be looser than `convergence`.
    // dino_dog_toy: 30% fewer evaluations in the intermediate stages for a change
    // of the kept set under 0.1%.
    pub intermediate_convergence: f64,
    /// Every stage stops when its best value has not improved by more than
    /// `stall_tol` for this many iterations in a row. That ends a stage whose
    /// score stopped changing long before `max_iters`, without cutting short
    /// members that are still improving.
    #[param(label = "Stall iterations")]
    pub stall_iters: u32,
    /// The least improvement of the best value, in units of ZNCC, that counts
    /// as progress for `stall_iters`.
    #[param(label = "Stall tolerance")]
    pub stall_tol: f64,
    /// The piecewise refinement that follows for every kept member: the nine
    /// cells of the template are registered separately at the member's refined
    /// shape, and what each cell reads is reported. With `move_shape` on, as
    /// by default, the cells' shifts refine the member's shape and position
    /// where the ZNCC of the whole member does not fall; off, the shape and
    /// position stay as they were. When unset, the stage does not run.
    // `ClusterRefineResult::cells` carries what each cell read. `sfm
    // cluster-patches --piecewise` turns the stage on and stores the cells as the
    // `.matches` per-cell entries (`member_cell_data`). Whether it becomes the
    // default is decided once a consumer reads the cells. See
    // `specs/core/patch/cluster-patch-refinement.md`.
    pub piecewise: Option<PiecewiseParams>,
}

impl Default for ClusterRefineParams {
    fn default() -> Self {
        Self {
            radius: 6.0,
            resolution: 25,
            // The prototype's window: a Gaussian of sigma = radius/2 in
            // keypoint-frame units = 0.5 in the normalized [-1, 1] patch
            // coordinate `PatchWindow` uses (= resolution/4 in grid px),
            // confined to the inscribed disk per the house default.
            window: PatchWindow::GaussianDisk { sigma: 0.5 },
            min_zncc: 0.85,
            max_shift_scales: DEFAULT_MAX_SHIFT_SCALES,
            max_member_zncc_self_similarity_radius: DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS,
            regate_at_refined_shape: DEFAULT_REGATE_AT_REFINED_SHAPE,
            max_capped_cells: DEFAULT_MAX_CAPPED_CELLS,
            rotation_starts: DEFAULT_ROTATION_STARTS,
            max_iters: 120,
            convergence: 1e-5,
            // Tuned on dino_dog_toy (85 images, 105K clusters): together
            // these cut objective evaluations ~19% (265 → 213 per member)
            // for a +0.03% kept-set delta and a slightly better
            // warp-consistency profile, and they keep the synthetic
            // warp-recovery suite green. See
            // specs/core/patch/cluster-patch-refinement.md ("Measured cost").
            intermediate_convergence: 1e-4,
            stall_iters: 20,
            stall_tol: 1e-4,
            piecewise: None,
        }
    }
}

impl ClusterRefineParams {
    /// Whether a member refined to the absolute affine shape `shape`, at a
    /// translation of `shift_px` source pixels from its SIFT seed, passes the
    /// shift gate: `shift_px / √|det shape|` at or below
    /// [`Self::max_shift_scales`]. A `NaN` shift, and a shape whose
    /// determinant is zero or not finite, fail.
    pub fn admits_shift(&self, shift_px: f64, shape: &[[f64; 2]; 2]) -> bool {
        let scale = (shape[0][0] * shape[1][1] - shape[0][1] * shape[1][0])
            .abs()
            .sqrt();
        scale > 0.0 && scale.is_finite() && shift_px / scale <= self.max_shift_scales
    }

    /// Whether [`Self::max_member_zncc_self_similarity_radius`] is on: finite
    /// and above `0`.
    pub fn member_self_similarity_gate_is_on(&self) -> bool {
        let bar = self.max_member_zncc_self_similarity_radius;
        bar.is_finite() && bar > 0.0
    }

    /// Whether a member whose own patch reads `radius` passes the member
    /// gate: always when the gate is off, otherwise when `radius` is at or
    /// below [`Self::max_member_zncc_self_similarity_radius`]. A `NaN` radius
    /// fails an active gate.
    pub fn admits_member_zncc_self_similarity_radius(&self, radius: f64) -> bool {
        !self.member_self_similarity_gate_is_on()
            || radius <= self.max_member_zncc_self_similarity_radius
    }

    /// Whether [`Self::regate_at_refined_shape`] is on: it is set and the
    /// member gate's bar is on.
    pub fn refined_shape_gate_is_on(&self) -> bool {
        self.regate_at_refined_shape && self.member_self_similarity_gate_is_on()
    }

    /// Whether [`Self::max_capped_cells`] is on: below [`CELL_COUNT`].
    pub fn capped_cell_gate_is_on(&self) -> bool {
        self.max_capped_cells < CELL_COUNT
    }

    /// Whether either gate at the refined shape is on, so that the member's
    /// own grid is read there.
    pub fn reads_refined_shape(&self) -> bool {
        self.refined_shape_gate_is_on() || self.capped_cell_gate_is_on()
    }

    /// Whether a member with `capped` capped cells passes the capped-cell
    /// gate: always when it is off, otherwise when `capped` is at most
    /// [`Self::max_capped_cells`].
    pub fn admits_capped_cells(&self, capped: usize) -> bool {
        capped <= self.max_capped_cells as usize
    }

    /// What the two gates at the refined shape make of a member whose own
    /// grid there reads `radius` as a whole and `cells` per cell: `None` when
    /// it passes both, or both are off, and otherwise the status of the first
    /// it fails, the whole grid's gate before the cells'.
    pub fn refined_shape_verdict(
        &self,
        radius: f64,
        cells: &[[f64; 3]; 3],
    ) -> Option<MemberStatus> {
        if self.refined_shape_gate_is_on()
            && !self.admits_member_zncc_self_similarity_radius(radius)
        {
            return Some(MemberStatus::RejectedUnlocalizableRefined);
        }
        if self.capped_cell_gate_is_on() && !self.admits_capped_cells(capped_cell_count(cells)) {
            return Some(MemberStatus::RejectedUnlocalizableCells);
        }
        None
    }
}

/// How many of a reading's nine cell radii are capped: at or above the default
/// [`SelfSimilarityParams`](crate::patch::self_similarity::SelfSimilarityParams)'
/// `max_radius`, the largest radius the reading reports, which reads "that
/// far or further", or `NaN`, no reading.
pub fn capped_cell_count(cells: &[[f64; 3]; 3]) -> usize {
    let cap = crate::patch::self_similarity::SelfSimilarityParams::default().max_radius as f64;
    cells
        .iter()
        .flatten()
        .filter(|&&r| r.is_nan() || r >= cap)
        .count()
}

/// One image's SIFT feature geometry (borrowed views of the `.sift` arrays).
pub struct FeatureGeometry<'a> {
    /// `(N, 2)` keypoint positions in source-image pixels (COLMAP pixel
    /// convention, centers at `+0.5`).
    pub positions_xy: ArrayView2<'a, f32>,
    /// `(N, 2, 2)` SIFT affine shapes: keypoint-frame → pixel offsets.
    pub affine_shapes: ArrayView3<'a, f32>,
}

/// Member-parallel result of
/// [`refine_cluster_patches`](super::refine_cluster_patches).
///
/// The geometry arrays are the refinement's answer for the members it
/// measured — the reference, every kept member, and the ZNCC/shift-rejected
/// ones, which keep their measurement so a consumer can re-gate. A member the
/// cascade never fitted (`NotEvaluated`, `RejectedUnlocalizable`, and a
/// `DuplicateImage` that shared the reference's image) has an all-zero row:
/// [`Self::member_status`] is what says which, and a caller writing a
/// `.matches` file leaves those members' detections in place rather than
/// storing a zero.
///
/// Beside the member-parallel arrays it counts what the members' elongation
/// limit, [`MAX_PATCH_ELONGATION`], turned away.
pub struct ClusterRefineResult {
    /// `(C,)` global member index of each cluster's reference, or
    /// [`REFERENCE_UNREFINABLE`].
    pub reference_members: Vec<u32>,
    /// `(M,)` per-member statuses.
    pub member_status: Vec<MemberStatus>,
    /// `(M, 2)` the member's refined absolute keypoint position `p` in source
    /// image pixels. All-zeros where the member was never fitted; the
    /// reference's own row is its detected position.
    pub member_positions: Array2<f64>,
    /// `(M, 2, 2)` the member's absolute affine SHAPE `S = W·S_ref` — the map
    /// from the detector's canonical unit frame onto that member's image
    /// pixels, so its column norms are the member's image-space extent. The
    /// reference→member warp is `W = S·S_ref⁻¹` and then reads
    /// `x_member = W·(x − x_ref) + p`, with the reference's own row holding
    /// `S_ref` (its detected shape). All-zeros where never fitted.
    pub member_affine_shapes: Array3<f64>,
    /// `(M,)` achieved windowed ZNCC vs the reference (`NaN` if not
    /// evaluated).
    pub member_zncc: Vec<f32>,
    /// `(M,)` the middle ZNCC beside [`Self::member_zncc`]: the member's
    /// samples at the same final map against the reference's, read over only
    /// the middle square of the grid, the rows and columns `R/4 .. R - R/4`.
    /// A whole-patch agreement the middle does not share is carried by the
    /// parts of the patch away from its centre. `NaN` if not evaluated, or
    /// where the reference's middle is flat.
    pub member_zncc_middle: Vec<f32>,
    /// `(M,)` the ZNCC grid beside [`Self::member_zncc`]: the member's samples
    /// at the same final map against the reference's, read over each cell of
    /// a three-by-three split of the grid (rows and columns cut at `R/3` and
    /// `R - R/3`) with every pixel weighted equally, `grid[row][col]` from the
    /// top-left cell. All `NaN` if not evaluated; one cell is `NaN` where the
    /// reference is flat over it.
    pub member_zncc_grid: Vec<[[f32; 3]; 3]>,
    /// `(M,)` translation drift from the SIFT seed, source-image pixels
    /// (`NaN` if not evaluated).
    pub member_shift_px: Vec<f32>,
    /// `(M,)` the piecewise refinement's cells, one entry per member, indexed
    /// like every other per-member array: `Some` for a member whose status is
    /// [`MemberStatus::Kept`] when the stage ran, `None` for every other
    /// member, and `None` throughout when [`ClusterRefineParams::piecewise`]
    /// is `None`.
    ///
    /// Where the stage moved a kept member, which it does only with
    /// [`PiecewiseParams::move_shape`], that member's shape and position
    /// are the stage's, and its ZNCC, middle ZNCC, ZNCC grid, shift and
    /// readings at the refined shape are read again at that shape and
    /// position. A move whose shape fails a gate the cascade's shape passed is
    /// not stored: the member keeps the cascade's shape and readings and its
    /// cells are all [`CellStatus::NotAttempted`](super::CellStatus::NotAttempted). The
    /// stage never changes a member's status.
    pub cells: Vec<Option<CellRefinement>>,
    /// `(M,)` the ZNCC self-similarity radius of the member's own grid at its
    /// refined shape and position, the reading
    /// [`ClusterRefineParams::regate_at_refined_shape`] judges, template-grid
    /// px. Read for every member that passed the ZNCC and shift gates when
    /// either gate at the refined shape is on
    /// ([`ClusterRefineParams::reads_refined_shape`]), whether or not it
    /// refuses the member; where the piecewise stage moved the member it is
    /// read at the moved shape. `NaN` for every other member, and throughout
    /// when both gates are off.
    pub refined_zncc_self_similarity_radius: Vec<f32>,
    /// `(M,)` the same reading's nine cell radii, `[row][col]` from the
    /// top-left cell, which [`ClusterRefineParams::max_capped_cells`] counts
    /// ([`capped_cell_count`]); `NaN` where
    /// [`Self::refined_zncc_self_similarity_radius`] is.
    pub refined_zncc_self_similarity_radius_grid: Vec<[[f32; 3]; 3]>,
    /// How many members were refused at validation because their detected
    /// affine shape is elongated past [`MAX_PATCH_ELONGATION`], or its
    /// elongation is not finite. Each is [`MemberStatus::NotEvaluated`].
    pub elongated_members: usize,
    /// How many evaluations, over every member, the rotation starts, the
    /// cascade and the readings after it, read a map elongated past
    /// [`MAX_PATCH_ELONGATION`] and so scored as a support out of frame.
    pub elongated_evaluations: u64,
}
