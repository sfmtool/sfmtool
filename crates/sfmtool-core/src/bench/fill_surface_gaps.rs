// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill surface gaps: where two neighbouring measured patches look like one
//! surface and overlap little or not at all, add a patch between them that
//! overlaps both, measured from the photographs with the bench's own steps.
//!
//! `specs/core/bench/fill-surface-gaps.md` is the design. A run has three
//! parts. The site search (`sites`) reads the stored patch frames, height
//! fields and tracks and finds the pairs a patch goes between. Each site's
//! fill-in is then built as an editable track of pixel seeds and measured
//! with [`set_stage`], [`evaluate`], [`search_geometry`],
//! [`masked_plane_normal`] and [`fit`], taking from its neighbours only its
//! starting position, its size and its list of images. A fill-in that passes
//! the acceptance tests is written as a commit writes a new track, and its
//! agreement with each neighbour's surface (`agreement`) goes in the report.

use std::sync::Arc;

use nalgebra::Vector3;
use rayon::prelude::*;
use sfmtool_params::{Params, Values};

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::numeric::median;
use crate::patch::cloud::mean_viewing_normal;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::data::SfmrReconstruction;
use crate::reconstruction::edited::{BaseColourTestError, EditedReconstruction, PointRecord};
use crate::reconstruction::PatchSurfaceHeights;
use crate::{progress_info, progress_note};

use super::commit::{point_record, CommitError};
use super::evaluate::{evaluate, EvaluateError};
use super::fit::{fit, FitError, FitOptions};
use super::geometry_search::{search_geometry, GeometrySearchError, GeometrySearchOptions};
use super::normal::{
    masked_plane_normal, MaskedPlaneColourTest, MaskedPlaneNormalOptions, NormalError,
};
use super::read_failure::ReadFailure;
use super::refit_points::{check_edited_value, check_preconditions, RefitPointsError};
use super::stage::{set_stage, StageError};
use super::steps::{
    add_observation, create_cluster, set_verdict, unpin_verdicts, ClusterSeed, ObservationSeed,
};
use super::track::{EditableTrack, Provenance, StageKind, Verdict};
use super::Bench;

mod agreement;
mod sites;
#[cfg(test)]
mod tests;

use agreement::{surface_agreement, Surface};
use sites::{covers, find_sites, observing_images, shared, Site, SurfacePatch};

/// How a run of [`fill_surface_gaps`] finds its sites, measures its fill-ins
/// and accepts them.
///
/// Lengths between patches are in half-extents, a patch's half-extent being
/// `sqrt(|u × v|)` of its frame's two half-extent vectors; a pair is measured
/// against the mean of its two patches' half-extents.
///
/// The settings of the run itself are params ([`Params`]). The two groups of
/// the steps that measure a fill-in are not, and only a typed caller sets them.
/// `specs/core/bench/fill-surface-gaps.md` § "Parameters" says where each
/// default comes from.
#[derive(Debug, Clone, Params)]
pub struct FillSurfaceGapsOptions {
    /// Standard deviation of a keypoint's localization, per axis, in
    /// source-image pixels: the noise of the photographs and of the localizer,
    /// with the camera poses taken as exact. The bar that decides whether two
    /// surfaces meet, and each agreement's z, are stated in it. It has to be
    /// above 0.
    // The upper end of the 0.05-0.10 px measured on the converged ground truths
    // (`specs/core/bench/fill-surface-gaps-measurements.md`). A
    // reconstruction's own reprojection residual is not this number: it also
    // holds the solve's pose error, so a bar taken from it loosens as the solve
    // gets worse. A caller that has measured the image set's keypoint noise on a
    // converged reconstruction of it states that value here.
    #[param(label = "Keypoint sigma", range = 0.0.., unit = "px")]
    pub keypoint_sigma_px: f64,
    /// How many standard deviations two readings may differ by before they
    /// disagree: the bar for a depth edge and for a crease, and the bar of the
    /// count of fill-ins that agree with both neighbours. It has to be above 0.
    #[param(label = "Noise bar", range = 0.0.., unit = "sigma")]
    pub noise_bar_sigmas: f64,
    /// Largest ratio of the two neighbours' half-extents.
    #[param(range = 1.0..)]
    pub max_size_ratio: f64,
    /// Smallest distance between the neighbours' centres across the pair's
    /// normal, in their mean half-extents. At 1.5 two patches overlap by a
    /// quarter of their width; a closer pair overlaps enough to be compared
    /// directly. It has to be above 0.
    #[param(range = 0.0.., unit = "half-extents")]
    pub min_separation: f64,
    /// Largest distance between the neighbours' centres, in their mean
    /// half-extents. At 3 a patch at the midpoint overlaps each neighbour by a
    /// quarter of its width. It has to be at least the smallest distance.
    #[param(range = 0.0.., unit = "half-extents")]
    pub max_separation: f64,
    /// Share of the images of the neighbour with fewer of them that must
    /// observe both. Two shared images are needed whatever the share. It has to
    /// be above 0.
    #[param(range = 0.0..=1.0)]
    pub min_shared_share: f64,
    /// Largest bend between the two surfaces where they meet that is not a
    /// crease, in half-extents of height per half-extent of length. 0.39 is a
    /// bend of 21 degrees; under it the pair is taken as one curved surface,
    /// which the fill-in's own surface describes.
    #[param(range = 0.0..)]
    pub max_slope_difference: f64,
    /// Observations a fill-in needs to be written, or as many as its site has
    /// shared images where those are fewer.
    #[param(range = 2..)]
    pub min_views: usize,
    /// Share of its texels a fill-in's measured surface must include. A fill-in
    /// overlaps both neighbours only where its surface reaches both halves of
    /// its square.
    #[param(range = 0.0..=1.0)]
    pub min_included_share: f64,
    /// How far one fit may move a fill-in's centre for it to count as settled,
    /// in half-extents. It has to be above 0.
    // Under the 0.083 half-extents one texel of a 24-texel patch is wide.
    #[param(label = "Settled move", range = 0.0.., unit = "half-extents")]
    pub settled_half_extents: f64,
    /// Most fits of a fill-in after its normal is measured, while its centre
    /// still moves.
    // A fit places a view of a measured surface that is not flat by the step
    // through the surface alone, which moves it at most one grid px, so a fill-in
    // whose views must move further takes several fits to settle. On the dino
    // ground truth 3 fits leave 28 fill-ins of 992 sites unsettled and 8 leave 3
    // (`specs/core/bench/fill-surface-gaps-measurements.md`).
    #[param(range = 1..)]
    pub max_fits: u32,
    /// The masked-plane normal each fill-in is measured with. Every other step
    /// of the measurement fits and evaluates at [`FitOptions`]' defaults and
    /// its `resolution`. Its `warm_start` is not read: a fill-in starts with no per-cell
    /// state.
    #[param(skip)]
    pub masked_plane: MaskedPlaneNormalOptions,
    /// The geometry search that looks for more images of each fill-in.
    #[param(skip)]
    pub geometry_search: GeometrySearchOptions,
}

impl Default for FillSurfaceGapsOptions {
    fn default() -> Self {
        Self {
            keypoint_sigma_px: 0.1,
            noise_bar_sigmas: 3.0,
            max_size_ratio: 1.5,
            min_separation: 1.5,
            max_separation: 3.0,
            min_shared_share: 0.5,
            max_slope_difference: 0.39,
            min_views: 3,
            min_included_share: 0.5,
            settled_half_extents: 0.05,
            max_fits: 8,
            masked_plane: MaskedPlaneNormalOptions::default(),
            geometry_search: GeometrySearchOptions::default(),
        }
    }
}

impl FillSurfaceGapsOptions {
    /// Whether every setting is one the run takes.
    ///
    /// # Errors
    ///
    /// [`FillSurfaceGapsError::BadOption`] naming the first setting that is
    /// not, or [`FillSurfaceGapsError::BadMaskedPlaneOption`] with the
    /// masked-plane normal's own refusal.
    pub fn check(&self) -> Result<(), FillSurfaceGapsError> {
        let bad = |name, value: f64, expected| {
            Err(FillSurfaceGapsError::BadOption {
                name,
                value,
                expected,
            })
        };
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.keypoint_sigma_px) {
            return bad(
                "keypoint_sigma_px",
                self.keypoint_sigma_px,
                "a positive number",
            );
        }
        if !positive(self.noise_bar_sigmas) {
            return bad(
                "noise_bar_sigmas",
                self.noise_bar_sigmas,
                "a positive number",
            );
        }
        if !(self.max_size_ratio.is_finite() && self.max_size_ratio >= 1.0) {
            return bad("max_size_ratio", self.max_size_ratio, "1 or more");
        }
        if !positive(self.min_separation) {
            return bad("min_separation", self.min_separation, "a positive number");
        }
        if !(self.max_separation.is_finite() && self.max_separation >= self.min_separation) {
            return bad(
                "max_separation",
                self.max_separation,
                "min_separation or more",
            );
        }
        if !(self.min_shared_share > 0.0 && self.min_shared_share <= 1.0) {
            return bad(
                "min_shared_share",
                self.min_shared_share,
                "above 0 and at most 1",
            );
        }
        if !(self.max_slope_difference.is_finite() && self.max_slope_difference >= 0.0) {
            return bad(
                "max_slope_difference",
                self.max_slope_difference,
                "0 or more",
            );
        }
        if self.min_views < 2 {
            return bad("min_views", self.min_views as f64, "2 or more");
        }
        if !(0.0..=1.0).contains(&self.min_included_share) {
            return bad("min_included_share", self.min_included_share, "from 0 to 1");
        }
        if !positive(self.settled_half_extents) {
            return bad(
                "settled_half_extents",
                self.settled_half_extents,
                "a positive number",
            );
        }
        if self.max_fits == 0 {
            return bad("max_fits", 0.0, "1 or more");
        }
        self.masked_plane
            .check()
            .map_err(FillSurfaceGapsError::BadMaskedPlaneOption)
    }
}

/// How many candidate pairs the site search refused, by reason. A pair is
/// counted under the first test it fails. The tests run in the order of the
/// fields, with two exceptions: two patches that face away from each other
/// are counted as a crease before the separation is read, and a midpoint that
/// fewer than two of the shared images see is counted under
/// `too_few_shared_images` after the edge texels are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Values)]
pub struct SiteRefusals {
    /// The half-extents' ratio is over
    /// [`FillSurfaceGapsOptions::max_size_ratio`].
    pub dissimilar_size: usize,
    /// The centres are closer than
    /// [`FillSurfaceGapsOptions::min_separation`] across the pair's normal,
    /// so the two patches overlap enough already.
    pub too_close: usize,
    /// Fewer than two posed images, or under
    /// [`FillSurfaceGapsOptions::min_shared_share`] of the smaller track,
    /// observe both patches, or fewer than two of them see the midpoint.
    pub too_few_shared_images: usize,
    /// A patch's surface has too few included texels on the side facing the
    /// other for a plane to be fitted there.
    pub too_few_edge_texels: usize,
    /// A depth edge: the two surfaces, extended to the midpoint, are further
    /// apart there than the noise bar.
    pub depth_edge: usize,
    /// A crease: the two surfaces' slopes differ at the midpoint by more than
    /// their fits' noise and by more than
    /// [`FillSurfaceGapsOptions::max_slope_difference`], or the two patches
    /// face away from each other.
    pub crease: usize,
    /// The gap already holds a patch: another point's centre is within one
    /// half-extent of where the fill-in would go, across the pair's normal,
    /// and within two along it.
    pub covered: usize,
    /// The place is within one half-extent of a better-aligned site of the
    /// same run.
    pub next_to_site: usize,
}

impl SiteRefusals {
    /// The pairs refused for any reason.
    pub fn total(&self) -> usize {
        self.named().iter().map(|(_, n)| n).sum()
    }

    /// Each reason's name, which is its field's, with its count, in the order
    /// of the fields.
    pub fn named(&self) -> [(&'static str, usize); 8] {
        // Every field is named, so a reason added to the search does not compile
        // until it is here.
        let SiteRefusals {
            dissimilar_size,
            too_close,
            too_few_shared_images,
            too_few_edge_texels,
            depth_edge,
            crease,
            covered,
            next_to_site,
        } = *self;
        [
            ("dissimilar_size", dissimilar_size),
            ("too_close", too_close),
            ("too_few_shared_images", too_few_shared_images),
            ("too_few_edge_texels", too_few_edge_texels),
            ("depth_edge", depth_edge),
            ("crease", crease),
            ("covered", covered),
            ("next_to_site", next_to_site),
        ]
    }
}

/// How a fill-in's measured surface agrees with one neighbour's where the two
/// overlap.
#[derive(Debug, Clone, Copy, PartialEq, Values)]
pub struct SurfaceAgreement {
    /// The median over the overlapping texels of the fill-in's distance from
    /// the neighbour's surface along the neighbour's normal, as pixels of
    /// parallax between the images that observe both. Positive where the
    /// fill-in lies on the side the neighbour's normal points to.
    #[value(unit = "px")]
    pub parallax_px: f32,
    /// The median of the same distances, each over the noise of its pair of
    /// texels: [`FillSurfaceGapsOptions::keypoint_sigma_px`] for each of the
    /// two patches and the rounding of each height to its stored code.
    pub z: f32,
    /// How many of the fill-in's texels lie on the neighbour's surface.
    pub texels: u32,
}

/// A fill-in the run wrote.
#[derive(Debug, Clone, PartialEq, Values)]
pub struct FillIn {
    /// The index of its point in the returned reconstruction.
    pub point: u32,
    /// How many observations it has.
    pub views: usize,
    /// How many of them are in images the geometry search added to the
    /// site's shared images.
    pub added_by_search: usize,
    /// The share of its texels its measured surface includes.
    pub included_share: f32,
    /// How far its centre ended from where the site placed it, in the site's
    /// half-extents.
    pub moved_half_extents: f32,
    /// Its agreement with each neighbour, in the order of
    /// [`FillSite::neighbours`]; `None` where fewer than eight of its texels
    /// lie on that neighbour's surface or fewer than two images that observe
    /// both see the overlap.
    pub agreement: [Option<SurfaceAgreement>; 2],
}

impl FillIn {
    /// The larger `|z|` of its agreements, or `None` where it has neither: a
    /// list of fill-ins sorted by this, descending, shows the ones that agree
    /// worst with a neighbour first.
    pub fn worst_abs_z(&self) -> Option<f32> {
        self.agreement
            .iter()
            .flatten()
            .map(|a| a.z.abs())
            .max_by(f32::total_cmp)
    }
}

/// Why a site's fill-in was not written.
#[derive(Debug, Clone, PartialEq)]
pub enum FillInDrop {
    /// A bench step refused the fill-in's track, for a reason other than too
    /// few observations.
    Step {
        /// The step: `seed`, `set stage`, `evaluate`, `masked-plane normal`,
        /// `fit` or `commit`.
        step: &'static str,
        /// The step's refusal, as a sentence.
        reason: String,
    },
    /// The fill-in resolved to a direction and not a place, or to no finite
    /// position.
    NoFinitePosition,
    /// The last fit still moved the centre by
    /// [`FillSurfaceGapsOptions::settled_half_extents`] or more.
    NotConverged {
        /// How far it moved it, in half-extents.
        moved_half_extents: f64,
    },
    /// Too few observations are `in`.
    TooFewViews {
        /// How many are.
        views: usize,
        /// How many the site needs.
        needed: usize,
    },
    /// The median ZNCC self-similarity radius of its observations is over the
    /// track's bar, or none has a reading: its content does not say where it
    /// is.
    NotLocalizable {
        /// The median radius, in patch pixels; `NaN` with no reading.
        median_radius_px: f64,
    },
    /// Its measured surface includes under
    /// [`FillSurfaceGapsOptions::min_included_share`] of its texels, or the
    /// masked-plane normal measured none.
    MaskTooSmall {
        /// The share included; `0` with no measured surface.
        included_share: f64,
    },
    /// Its centre ended outside the gap it was placed in: one half-extent or
    /// more from the placed centre across the site's normal, or two or more
    /// along it.
    MovedOffSite {
        /// How far the centre ended from the placed one, in half-extents.
        moved_half_extents: f64,
    },
}

impl FillInDrop {
    /// The reason's name, the field of [`FillInDropCounts`] it is counted in.
    pub fn name(&self) -> &'static str {
        match self {
            FillInDrop::Step { .. } => "step",
            FillInDrop::NoFinitePosition => "no_finite_position",
            FillInDrop::NotConverged { .. } => "not_converged",
            FillInDrop::TooFewViews { .. } => "too_few_views",
            FillInDrop::NotLocalizable { .. } => "not_localizable",
            FillInDrop::MaskTooSmall { .. } => "mask_too_small",
            FillInDrop::MovedOffSite { .. } => "moved_off_site",
        }
    }
}

impl std::fmt::Display for FillInDrop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FillInDrop::Step { step, reason } => write!(f, "the {step} step refused: {reason}"),
            FillInDrop::NoFinitePosition => write!(f, "the fill-in has no finite position"),
            FillInDrop::NotConverged { moved_half_extents } => write!(
                f,
                "the fit did not settle: its last run moved the centre by \
                 {moved_half_extents:.3} half-extents"
            ),
            FillInDrop::TooFewViews { views, needed } => {
                write!(f, "{views} observations are in, and {needed} are needed")
            }
            FillInDrop::NotLocalizable { median_radius_px } => write!(
                f,
                "not localizable: the median self-similarity radius is {median_radius_px:.2} px"
            ),
            FillInDrop::MaskTooSmall { included_share } => write!(
                f,
                "the measured surface includes {:.0}% of the texels",
                100.0 * included_share
            ),
            FillInDrop::MovedOffSite { moved_half_extents } => write!(
                f,
                "the centre ended {moved_half_extents:.2} half-extents from its site"
            ),
        }
    }
}

/// How many sites' fill-ins were not written, by reason ([`FillInDrop`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Values)]
pub struct FillInDropCounts {
    /// A bench step refused the fill-in's track.
    pub step: usize,
    /// The fill-in had no finite position.
    pub no_finite_position: usize,
    /// The last fit still moved the centre.
    pub not_converged: usize,
    /// Too few observations were `in`.
    pub too_few_views: usize,
    /// The fill-in's content does not say where it is.
    pub not_localizable: usize,
    /// The measured surface included too few texels.
    pub mask_too_small: usize,
    /// The centre ended outside the gap.
    pub moved_off_site: usize,
}

impl FillInDropCounts {
    /// Each reason's name, one of [`FillInDrop::name`]'s, with its count, in the
    /// order of the variants.
    pub fn named(&self) -> [(&'static str, usize); 7] {
        let FillInDropCounts {
            step,
            no_finite_position,
            not_converged,
            too_few_views,
            not_localizable,
            mask_too_small,
            moved_off_site,
        } = *self;
        [
            ("step", step),
            ("no_finite_position", no_finite_position),
            ("not_converged", not_converged),
            ("too_few_views", too_few_views),
            ("not_localizable", not_localizable),
            ("mask_too_small", mask_too_small),
            ("moved_off_site", moved_off_site),
        ]
    }

    /// The fill-ins dropped for any reason.
    pub fn total(&self) -> usize {
        self.named().iter().map(|(_, n)| n).sum()
    }

    /// Count one fill-in dropped for `why`.
    fn add(&mut self, why: &FillInDrop) {
        let count = match why {
            FillInDrop::Step { .. } => &mut self.step,
            FillInDrop::NoFinitePosition => &mut self.no_finite_position,
            FillInDrop::NotConverged { .. } => &mut self.not_converged,
            FillInDrop::TooFewViews { .. } => &mut self.too_few_views,
            FillInDrop::NotLocalizable { .. } => &mut self.not_localizable,
            FillInDrop::MaskTooSmall { .. } => &mut self.mask_too_small,
            FillInDrop::MovedOffSite { .. } => &mut self.moved_off_site,
        };
        *count += 1;
    }
}

/// What became of one site's fill-in.
#[derive(Debug, Clone, PartialEq)]
pub enum FillOutcome {
    /// It was measured, accepted and written.
    Accepted(FillIn),
    /// It was not written.
    Dropped(FillInDrop),
}

/// A [`FillOutcome`] as a run's values hold it: a drop by its name and its
/// sentence, rather than by the measurement each reason has.
#[derive(Values)]
enum FillOutcomeValues {
    /// The fill-in was measured, accepted and written.
    Accepted(FillIn),
    /// It was not written.
    Dropped {
        /// The reason's name, a field of the counts of dropped fill-ins.
        drop: &'static str,
        /// The reason as a sentence.
        reason: String,
    },
}

fn outcome_values(outcome: &FillOutcome) -> FillOutcomeValues {
    match outcome {
        FillOutcome::Accepted(fill_in) => FillOutcomeValues::Accepted(fill_in.clone()),
        FillOutcome::Dropped(why) => FillOutcomeValues::Dropped {
            drop: why.name(),
            reason: why.to_string(),
        },
    }
}

/// One site: a pair of patches the run placed a fill-in between, and what
/// became of it.
#[derive(Debug, Clone, PartialEq, Values)]
pub struct FillSite {
    /// The two patches, by point index, the lower first. The indexes are the
    /// same in the reconstruction the run was handed and in the one it
    /// returned.
    pub neighbours: [u32; 2],
    /// Where the fill-in's centre was placed.
    pub centre: [f64; 3],
    /// The half-extent it was placed with, the mean of the neighbours'.
    pub half_extent: f64,
    /// How far apart the neighbours' surfaces are where they meet, as pixels
    /// of parallax.
    #[value(unit = "px")]
    pub gap_px: f32,
    /// What became of the fill-in.
    #[value(with = outcome_values)]
    pub outcome: FillOutcome,
}

/// What one run of [`fill_surface_gaps`] did.
///
/// The counts add up: [`Self::candidate_pairs`] is
/// [`SiteRefusals::total`] plus the number of [`Self::sites`], and every site
/// is accepted or dropped. [`Self::of_sites`] reads the counts of the sites off
/// the list of them.
#[derive(Debug, Clone, PartialEq, Default, Values)]
pub struct FillSurfaceGapsReport {
    /// Points at infinity, which are skipped: a direction is no patch on a
    /// surface, so it is neither a neighbour nor in the way of a fill-in.
    pub points_at_infinity: usize,
    /// Finite points with no measured patch surface, which are no neighbour
    /// of a site. One with a patch frame still covers the gap it is in.
    pub unmeasured_points: usize,
    /// The pairs of measured patches examined: those whose centres are within
    /// [`FillSurfaceGapsOptions::max_separation`] mean half-extents.
    pub candidate_pairs: usize,
    /// The pairs refused, by reason.
    pub refusals: SiteRefusals,
    /// How many fill-ins were written.
    pub accepted: usize,
    /// How many fill-ins have an agreement with both neighbours, each within
    /// [`Self::noise_bar_sigmas`] (`|z|` at most that).
    pub agreeing_with_both: usize,
    /// The run's [`FillSurfaceGapsOptions::noise_bar_sigmas`].
    pub noise_bar_sigmas: f64,
    /// How many sites' fill-ins were dropped.
    pub dropped: usize,
    /// The sites' fill-ins dropped, by reason.
    pub drops: FillInDropCounts,
    /// The sites, in the order their fill-ins were written: by
    /// [`FillSite::gap_px`] ascending, then by neighbours. A site belongs to no
    /// one point, so this is a plain list, and `advanced`, for a surface to give
    /// on request: there are as many as the reconstruction has gaps.
    #[value(advanced)]
    pub sites: Vec<FillSite>,
    /// Whether the value's colour test decided the visibility bits of the
    /// fill-ins' surfaces; `None` only in a report no run made.
    /// [`MaskedPlaneColourTest::PhotographsMissing`] says every fill-in's
    /// bits were decided by cell shift because the views lacked the
    /// photograph of an image some point observes.
    pub colour_test: Option<MaskedPlaneColourTest>,
}

impl FillSurfaceGapsReport {
    /// The fill-ins written, each with its site, in the order of their
    /// points.
    pub fn fill_ins(&self) -> impl Iterator<Item = (&FillSite, &FillIn)> {
        self.sites.iter().filter_map(|site| match &site.outcome {
            FillOutcome::Accepted(fill_in) => Some((site, fill_in)),
            FillOutcome::Dropped(_) => None,
        })
    }

    /// The report of `sites`, with their counts read off them at the bar
    /// `noise_bar_sigmas`, and nothing else found.
    pub fn of_sites(sites: Vec<FillSite>, noise_bar_sigmas: f64) -> Self {
        let mut report = FillSurfaceGapsReport {
            noise_bar_sigmas,
            ..Default::default()
        };
        let agrees =
            |a: &Option<SurfaceAgreement>| a.is_some_and(|a| a.z.abs() <= noise_bar_sigmas as f32);
        for site in &sites {
            match &site.outcome {
                FillOutcome::Accepted(fill_in) => {
                    report.accepted += 1;
                    report.agreeing_with_both += usize::from(fill_in.agreement.iter().all(agrees));
                }
                FillOutcome::Dropped(why) => report.drops.add(why),
            }
        }
        report.dropped = report.drops.total();
        report.sites = sites;
        report
    }

    /// The fill-ins, the one that agrees worst with a neighbour first: by
    /// [`FillIn::worst_abs_z`], descending, then by point index. A fill-in with
    /// no agreement on either side has nothing to be judged by and comes after
    /// every one that has.
    pub fn worst_first(&self) -> Vec<(&FillSite, &FillIn)> {
        let mut fill_ins: Vec<_> = self.fill_ins().collect();
        let key = |f: &FillIn| f.worst_abs_z().unwrap_or(f32::NEG_INFINITY);
        fill_ins.sort_by(|a, b| (key(b.1).total_cmp(&key(a.1))).then(a.1.point.cmp(&b.1.point)));
        fill_ins
    }
}

/// Why a run produced nothing. Each refusal is read before anything is
/// measured, and a cancelled run writes nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum FillSurfaceGapsError {
    /// The value's observations are `.sift` feature indexes, and a fill-in's
    /// keypoint is not a feature, so the run needs an `embedded_patches`
    /// value.
    NoKeypoints,
    /// The points carry no patch frame.
    NoPatchFrames,
    /// The value holds no patch surface, so no patch is measured and there
    /// is no surface to extend.
    NoPatchSurfaces,
    /// The value's patch surface breaks a rule of the format, with the rule,
    /// which only Rust code that writes `point_set.patch_surface` directly
    /// can hand in.
    BadPatchSurface(String),
    /// No image of the value carries a pose.
    NoPosedImage,
    /// Fewer decoded views were supplied than the value has images.
    ViewsMissing {
        /// How many were supplied.
        got: usize,
        /// How many the value holds.
        expected: usize,
    },
    /// An observation names an image the value does not hold, which only
    /// Rust code that writes `point_set.tracks` directly can hand in.
    ImageOutOfRange {
        /// The point whose track names it.
        point: u32,
        /// The index named.
        image: u32,
        /// How many images the value holds.
        image_count: usize,
    },
    /// A setting of [`FillSurfaceGapsOptions`] is outside what the run takes.
    BadOption {
        /// The field.
        name: &'static str,
        /// Its value.
        value: f64,
        /// What the run takes.
        expected: &'static str,
    },
    /// A setting of [`FillSurfaceGapsOptions::masked_plane`] is outside what
    /// the masked-plane normal takes.
    BadMaskedPlaneOption(NormalError),
    /// A photograph could not be read, so nothing was written.
    Photograph(PhotographReadError),
    /// The caller asked the run to stop, so nothing was written.
    Cancelled,
}

impl std::fmt::Display for FillSurfaceGapsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FillSurfaceGapsError::NoKeypoints => write!(
                f,
                "filling surface gaps needs an embedded_patches reconstruction; this one's \
                 observations are .sift features, so convert it to embedded patches first"
            ),
            FillSurfaceGapsError::NoPatchFrames => {
                write!(
                    f,
                    "the points carry no patch frame, so there is no patch to fill between"
                )
            }
            FillSurfaceGapsError::NoPatchSurfaces => write!(
                f,
                "the reconstruction holds no patch surface; convert it to patch surfaces and \
                 refine its normals with the masked-plane normal first"
            ),
            FillSurfaceGapsError::BadPatchSurface(rule) => {
                write!(f, "the reconstruction's patch surface is not valid: {rule}")
            }
            FillSurfaceGapsError::NoPosedImage => {
                write!(f, "no image of this reconstruction carries a pose")
            }
            FillSurfaceGapsError::ViewsMissing { got, expected } => write!(
                f,
                "{got} decoded views were supplied and the reconstruction has {expected} images"
            ),
            FillSurfaceGapsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "point {point}'s track names image {image}, and the reconstruction has \
                 {image_count} images"
            ),
            FillSurfaceGapsError::BadOption {
                name,
                value,
                expected,
            } => write!(
                f,
                "{name} is {}, and it must be {expected}",
                crate::readable::Readable(*value)
            ),
            FillSurfaceGapsError::BadMaskedPlaneOption(e) => write!(f, "{e}"),
            FillSurfaceGapsError::Photograph(e) => write!(
                f,
                "a photograph could not be read, so nothing was written: {e}"
            ),
            FillSurfaceGapsError::Cancelled => write!(
                f,
                "filling surface gaps was asked to stop before it had an answer, so nothing \
                 was written"
            ),
        }
    }
}

impl std::error::Error for FillSurfaceGapsError {}

impl From<Cancelled> for FillSurfaceGapsError {
    fn from(_: Cancelled) -> Self {
        FillSurfaceGapsError::Cancelled
    }
}

/// A cancelled read is the run's own [`FillSurfaceGapsError::Cancelled`].
impl From<PhotographReadError> for FillSurfaceGapsError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => FillSurfaceGapsError::Cancelled,
            e => FillSurfaceGapsError::Photograph(e),
        }
    }
}

/// The whole-run refusals this run shares with the refit, from the refit's
/// check, in this run's own type.
impl From<RefitPointsError> for FillSurfaceGapsError {
    fn from(e: RefitPointsError) -> Self {
        match e {
            RefitPointsError::NoKeypoints => FillSurfaceGapsError::NoKeypoints,
            RefitPointsError::NoPatchFrames => FillSurfaceGapsError::NoPatchFrames,
            RefitPointsError::NoPosedImage => FillSurfaceGapsError::NoPosedImage,
            RefitPointsError::ViewsMissing { got, expected } => {
                FillSurfaceGapsError::ViewsMissing { got, expected }
            }
            RefitPointsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => FillSurfaceGapsError::ImageOutOfRange {
                point,
                image,
                image_count,
            },
            RefitPointsError::Photograph(e) => FillSurfaceGapsError::Photograph(e),
            RefitPointsError::Cancelled => FillSurfaceGapsError::Cancelled,
            // The refit's check reads no noise level.
            RefitPointsError::NoNoiseLevel(why) => {
                unreachable!("the precondition check measures no noise level: {why}")
            }
        }
    }
}

/// Whether [`fill_surface_gaps`] can run on `edited`, its pending point edits
/// included, judged on the value alone: the refusals that need no photograph,
/// for a caller that would decode the photographs first to refuse in front of
/// that work. The settings have a check of their own
/// ([`FillSurfaceGapsOptions::check`]).
///
/// It does not hold the patch surfaces to the rules of the format, which would
/// read every height; the run does ([`FillSurfaceGapsError::BadPatchSurface`]).
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::fill_surface_gaps_preconditions;
/// # fn run(edited: &sfmtool_core::EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// fill_surface_gaps_preconditions(edited)?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// The [`FillSurfaceGapsError`] the run would return, a point named by its
/// index in `edited`.
pub fn fill_surface_gaps_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), FillSurfaceGapsError> {
    check_edited_value(edited)?;
    if !edited.has_patch_surface() {
        return Err(FillSurfaceGapsError::NoPatchSurfaces);
    }
    Ok(())
}

/// Add a patch between each pair of neighbouring measured patches of `recon`
/// that look like one surface and overlap little or not at all, and hand back
/// a copy of `recon` that holds the added points after its own.
///
/// **Sites.** A pair of finite points with measured patch surfaces is a site
/// when the two patches are of similar size, their centres are between
/// [`FillSurfaceGapsOptions::min_separation`] and
/// [`FillSurfaceGapsOptions::max_separation`] mean half-extents apart, enough
/// of their images observe both, their measured surfaces, each extended
/// toward the other, meet at the midpoint within the noise bar and without a
/// crease, and no other patch is already in the gap. Every other pair within
/// the largest separation is counted in [`FillSurfaceGapsReport::refusals`]
/// under the first test it fails.
///
/// **Measurement.** A site's fill-in takes three things from its neighbours:
/// the place where their surfaces meet, their mean half-extent, and the
/// images that observe both. It starts as one pixel seed per image at the
/// projection of that place, its reference the image whose line of sight is
/// nearest the mean viewing direction of those images, is triangulated and
/// framed at that mean viewing direction ([`set_stage`]), and is then
/// measured from the photographs as a track made on the bench by hand: the
/// fit that step runs, the bars judging every observation, the geometry
/// search for more images
/// ([`search_geometry`]), the masked-plane normal, which measures its patch
/// surface ([`masked_plane_normal`]), and the fit again until the centre
/// settles ([`fit`]). Nothing of a neighbour's frame, normal, surface,
/// keypoints or bitmap is read by those steps.
///
/// **Acceptance.** A fill-in is written when its fit settled, enough of its
/// observations are `in`, it is localizable, its measured surface includes
/// enough of its texels, and its centre is still in the gap it was placed in.
/// Every other site's [`FillSite::outcome`] says why its fill-in was dropped.
///
/// **A fill-in is an ordinary point.** It is written with the record a commit
/// of its track writes ([`commit`](super::commit())), free, with no mark
/// that says where it came from, and the points of `recon` keep every column
/// and their indexes. The fill-ins follow them in the order of
/// [`FillSurfaceGapsReport::sites`].
///
/// **Points at infinity are skipped**
/// ([`FillSurfaceGapsReport::points_at_infinity`]): a direction is no patch
/// on a surface. Nothing here divides by `w`.
///
/// **A second run fills no gap twice.** An accepted fill-in's centre is in
/// the gap of its own site, so on a later run that pair is refused as
/// covered. A later run can still find sites at other places: between a
/// fill-in and a patch beside it, between two fill-ins, or where a fill-in
/// was dropped.
///
/// **The answer is the same for any thread count.** The pairs are judged and
/// the fill-ins measured in parallel, each against `recon` as it was handed
/// in and none reading another's answer, and the sites are chosen and the
/// points written in one order: by the gap between the neighbours' surfaces,
/// ascending, then by the neighbours' indexes. The fill-ins are measured in
/// the bulk kernels' point order of each site's lower-index neighbour
/// (`BulkPointOrder`: by reference image, then by the reference keypoint's
/// row and column), so the sites measured together read nearby tiles of the
/// same photographs, and each answer is put back at its site.
///
/// `images` is one [`ProjectedImage`] per image of `recon`, indexed by image
/// index, as [`fit`] takes them. Reading the photographs is the caller's.
/// `progress` names the stages `find sites`, which counts the pairs, `measure
/// fill-ins`, which counts the sites, and `write back`, and is how the run is
/// asked to stop.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::bench::{fill_surface_gaps, FillSurfaceGapsOptions};
/// use sfmtool_core::progress::Progress;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (filled, report) = fill_surface_gaps(
///     recon,
///     views,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &FillSurfaceGapsOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{} sites, {} fill-ins written, {} agree with both neighbours",
///     report.sites.len(),
///     report.accepted,
///     report.agreeing_with_both,
/// );
/// assert_eq!(filled.point_count(), recon.point_count() + report.accepted);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`FillSurfaceGapsError`] states which precondition of the whole run did
/// not hold, which setting it does not take, that a photograph could not be
/// read, or that the run was cancelled.
pub fn fill_surface_gaps(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FillSurfaceGapsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, FillSurfaceGapsReport), FillSurfaceGapsError> {
    fill_surface_gaps_in(recon, images, pool, options, None, progress)
}

/// [`fill_surface_gaps`] measuring the fill-ins in `order`, whose positions
/// index the sites in the order of [`FillSurfaceGapsReport::sites`], or, for
/// `None`, in the bulk kernels' point order of each site's lower-index
/// neighbour; a test passes the order of the sites, which is the order the
/// run took before it took the bulk kernels'.
pub(super) fn fill_surface_gaps_in(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FillSurfaceGapsOptions,
    order: Option<&BulkPointOrder>,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, FillSurfaceGapsReport), FillSurfaceGapsError> {
    progress.check_cancel()?;
    check_preconditions(recon, images)?;
    let surface = recon
        .point_set
        .patch_surface()
        .ok_or(FillSurfaceGapsError::NoPatchSurfaces)?;
    // The search indexes the surface's rows by point and by observation.
    recon
        .point_set
        .validate_patch_surface()
        .map_err(FillSurfaceGapsError::BadPatchSurface)?;
    options.check()?;
    let [p_sites, mut p_measure, p_write] = progress.split([0.05, 0.9, 0.05]);

    let found = find_sites(recon, surface, images, options, &p_sites)?;
    progress.check_cancel()?;

    // Every fill-in is measured against the value the run was handed.
    let edited = EditedReconstruction::new(Arc::new(recon.clone_for_edit()));
    // The masked-plane normal judges a calibrated image's views by colour.
    // The colour test is the value's, read here once before the sites, which
    // then all find it read.
    let colour_test = {
        // The stage is opened only where the call reads the photographs.
        let p_colour = if edited.base_colour_test_is_unread() {
            let [p_colour, p_rest] = p_measure.split([0.03, 0.97]);
            p_measure = p_rest;
            Some(p_colour)
        } else {
            None
        };
        let phase = p_colour.as_ref().map(|p| p.phase("colour test"));
        match edited.base_colour_test(images, pool, phase.as_deref().unwrap_or(progress)) {
            Ok(answer) => MaskedPlaneColourTest::of_answer(&answer),
            Err(BaseColourTestError::Cancelled) => return Err(FillSurfaceGapsError::Cancelled),
            Err(BaseColourTestError::Photograph(e)) => return Err(e.into()),
            Err(BaseColourTestError::ViewsMissing { got, expected }) => {
                return Err(FillSurfaceGapsError::ViewsMissing { got, expected })
            }
        }
    };
    // A fill-in starts with no per-cell state, whatever the options carry.
    let masked_plane = MaskedPlaneNormalOptions {
        warm_start: None,
        ..options.masked_plane.clone()
    };
    let measure = Measure {
        recon,
        edited: &edited,
        images,
        pool,
        options,
        masked_plane: &masked_plane,
        failure: &ReadFailure::default(),
    };
    // A site lies between its neighbours, so the lower-index one's reference
    // keypoint is near where the site is in that image.
    let bulk_order;
    let order = match order {
        Some(order) => order,
        None => {
            let lower: Vec<u32> = found.sites.iter().map(|s| s.neighbours[0]).collect();
            bulk_order = BulkPointOrder::of_points(&recon.point_set, &lower);
            &bulk_order
        }
    };
    let measured: Option<Vec<Result<Measured, FillInDrop>>> = {
        let mut phase = p_measure.phase("measure fill-ins");
        // Each step reads the run's cancel flag, and what it reports is
        // dropped: per-site phases from a parallel loop are not reported.
        let step_progress = p_measure.silenced();
        let counter = PatchCounter::new(found.sites.len(), "sites", &phase);
        let measured: Option<Vec<_>> = order
            .positions()
            .par_iter()
            .map(|&k| {
                let site = &found.sites[k];
                if phase.is_cancelled() {
                    return None;
                }
                let answer = match measure.fill_in(site, &step_progress) {
                    Ok(measured) => Ok(measured),
                    Err(Stop::Drop(drop)) => Err(drop),
                    Err(Stop::Abort) => return None,
                };
                counter.finished();
                Some(answer)
            })
            .collect();
        progress_note!(phase, "{} sites", found.sites.len());
        measured.map(|in_order| order.restore(in_order))
    };
    // A site whose reads failed stops the run as a cancel does, and the
    // failure is the run's answer.
    measure.failure.check()?;
    let measured = measured.ok_or(FillSurfaceGapsError::Cancelled)?;
    progress.check_cancel()?;

    let _phase = p_write.phase("write back");
    let mut next = edited.clone();
    let mut sites = Vec::with_capacity(found.sites.len());
    for (site, measured) in found.sites.iter().zip(measured) {
        // What a commit of a track with no origin writes: its record, added.
        let outcome = match measured {
            Ok(Measured { record, fill_in }) => match next.add_point(*record) {
                Ok(point) => FillOutcome::Accepted(FillIn { point, ..fill_in }),
                Err(e) => FillOutcome::Dropped(FillInDrop::Step {
                    step: "commit",
                    reason: e.to_string(),
                }),
            },
            Err(drop) => FillOutcome::Dropped(drop),
        };
        sites.push(FillSite {
            neighbours: site.neighbours,
            centre: site.centre.into(),
            half_extent: site.half_extent,
            gap_px: site.gap_px as f32,
            outcome,
        });
    }
    // With no deletion and no replacement, materialising keeps every index:
    // the base's points, then the additions in the order they were made.
    let (out, _) = next.materialize();
    let report = FillSurfaceGapsReport {
        points_at_infinity: found.points_at_infinity,
        unmeasured_points: found.unmeasured_points,
        candidate_pairs: found.candidate_pairs,
        refusals: found.refusals,
        colour_test: Some(colour_test),
        ..FillSurfaceGapsReport::of_sites(sites, options.noise_bar_sigmas)
    };
    progress_info!(
        progress,
        "{} fill-ins written at {} sites of {} pairs; {} agree with both neighbours within \
         {} sigma",
        report.accepted,
        report.sites.len(),
        report.candidate_pairs,
        report.agreeing_with_both,
        crate::readable::Readable(options.noise_bar_sigmas)
    );
    Ok((out, report))
}

/// The acceptance test that a fill-in is on its site: how far `centre`, where
/// the fill-in's centre settled, is from where the site placed it, in the
/// site's half-extents, or [`FillInDrop::MovedOffSite`] where it is not in
/// the site's gap (`covers`). The site's normal, the mean of the neighbours',
/// is read here and by the site search only, never by a step that measures
/// the fill-in.
fn on_its_site(centre: &Vector3<f64>, site: &Site) -> Result<f64, FillInDrop> {
    let moved_half_extents = (centre - site.centre).norm() / site.half_extent;
    if !covers(centre, &site.centre, &site.normal, site.half_extent) {
        return Err(FillInDrop::MovedOffSite { moved_half_extents });
    }
    Ok(moved_half_extents)
}

/// A fill-in measured and accepted, before it has an index.
struct Measured {
    /// The record a commit of its track writes.
    record: Box<PointRecord>,
    /// Its report entry, its `point` not yet set.
    fill_in: FillIn,
}

/// Why a site's measurement stopped.
enum Stop {
    /// The run was cancelled, or a photograph could not be read.
    Abort,
    /// The fill-in is dropped.
    Drop(FillInDrop),
}

impl From<FillInDrop> for Stop {
    fn from(drop: FillInDrop) -> Self {
        Stop::Drop(drop)
    }
}

/// What every site's measurement reads.
struct Measure<'a> {
    recon: &'a SfmrReconstruction,
    edited: &'a EditedReconstruction,
    images: &'a [ProjectedImage<'a>],
    pool: &'a RegionPool,
    options: &'a FillSurfaceGapsOptions,
    masked_plane: &'a MaskedPlaneNormalOptions,
    failure: &'a ReadFailure,
}

impl Measure<'_> {
    /// A step's refusal as a stop: a cancel or a failed read aborts the run,
    /// too few observations is its own drop, and any other refusal drops the
    /// fill-in under the step's name.
    fn stop(&self, step: &'static str, refusal: StepRefusal, needed: usize) -> Stop {
        match refusal {
            StepRefusal::Cancelled => Stop::Abort,
            StepRefusal::Photograph(e) => {
                self.failure.keep(e);
                Stop::Abort
            }
            StepRefusal::TooFewObservations(views) => {
                Stop::Drop(FillInDrop::TooFewViews { views, needed })
            }
            StepRefusal::Other(reason) => Stop::Drop(FillInDrop::Step { step, reason }),
        }
    }

    /// The pixel `centre` projects to in `image` where that is inside the
    /// photograph, and the radius in pixels of a patch of `half_extent`
    /// facing the camera there.
    fn seed(&self, image: u32, centre: &Vector3<f64>, half_extent: f64) -> Option<([f64; 2], f64)> {
        let view = self.images.get(image as usize)?;
        let project =
            |x: Vector3<f64>| view.camera.project_homogeneous(view.cam_from_world, x, 1.0);
        let pixel = project(*centre)?;
        let (width, height) = (f64::from(view.camera.width), f64::from(view.camera.height));
        if !(pixel[0] >= 0.0 && pixel[1] >= 0.0 && pixel[0] < width && pixel[1] < height) {
            return None;
        }
        let eye = view.cam_from_world.inverse_translation_origin().coords;
        let ray = (centre - eye).try_normalize(0.0)?;
        let across = ray
            .cross(&Vector3::z())
            .try_normalize(1e-9)
            .unwrap_or_else(Vector3::x);
        let up = ray.cross(&across);
        let mut radius = 0.0;
        for axis in [across, up] {
            let edge = project(centre + axis * half_extent)?;
            let [du, dv] = view.camera.pixel_offset(pixel, edge);
            radius += 0.5 * du.hypot(dv);
        }
        (radius.is_finite() && radius > 0.0).then_some((pixel, radius))
    }

    /// Build, measure and judge the fill-in of `site`.
    fn fill_in(&self, site: &Site, progress: &Progress<'_>) -> Result<Measured, Stop> {
        let options = self.options;
        let fit_options = &FitOptions::default().at_resolution(self.masked_plane.resolution);
        let needed = options.min_views.min(site.images.len());

        // ---- The start: one seed per shared image ----
        let seeds: Vec<(u32, [f64; 2], f64)> = site
            .images
            .iter()
            .filter_map(|&image| {
                let (pixel, radius) = self.seed(image, &site.centre, site.half_extent)?;
                Some((image, pixel, radius))
            })
            .collect();
        if seeds.len() < 2 {
            return Err(FillInDrop::TooFewViews {
                views: seeds.len(),
                needed: needed.max(2),
            }
            .into());
        }
        // The reference is the seed's image whose line of sight is nearest
        // the mean viewing direction of the seeds' images, which is the
        // normal the track is framed with, the lower index of two alike. The
        // neighbours' normals are not read: the site's normal is their mean.
        let eye = |image: u32| {
            self.images[image as usize]
                .cam_from_world
                .inverse_translation_origin()
        };
        let place = nalgebra::Point3::from(site.centre);
        let eyes: Vec<nalgebra::Point3<f64>> =
            seeds.iter().map(|&(image, _, _)| eye(image)).collect();
        let mean_view = mean_viewing_normal(&place, &eyes);
        let frontal = |image: u32| {
            (eye(image) - place)
                .try_normalize(0.0)
                .map_or(f64::NEG_INFINITY, |ray| ray.dot(&mean_view))
        };
        let mut reference = 0;
        for k in 1..seeds.len() {
            if frontal(seeds[k].0) > frontal(seeds[reference].0) {
                reference = k;
            }
        }
        let (image, pixel, radius) = seeds[reference];
        let stem = self.recon.image_set.images[image as usize].name.clone();
        let seeded = |e: &dyn std::fmt::Display| FillInDrop::Step {
            step: "seed",
            reason: e.to_string(),
        };
        let (bench, put) = create_cluster(
            &Bench::new(),
            &ClusterSeed::from_pixel(image, stem, pixel, radius),
        )
        .map_err(|e| seeded(&e))?;
        let mut track: EditableTrack = (**bench
            .track(&put.label)
            .expect("the cluster was just put on"))
        .clone();
        for (k, &(image, pixel, radius)) in seeds.iter().enumerate() {
            if k == reference {
                continue;
            }
            let seed = ObservationSeed {
                image,
                pixel,
                shape: Some(ClusterSeed::shape_from_radius_px(radius)),
                provenance: Provenance::Pixel,
            };
            let (next, added) = add_observation(&track, &seed).map_err(|e| seeded(&e))?;
            let (next, _) =
                set_verdict(&next, added.observation, Verdict::In).map_err(|e| seeded(&e))?;
            track = next;
        }

        // ---- Triangulate, frame at the mean viewing direction, fit ----
        let (mut track, _) = set_stage(
            &track,
            self.edited,
            self.images,
            self.pool,
            StageKind::Track,
            fit_options,
            progress,
        )
        .map_err(|e| self.stop("set stage", e.into(), needed))?;

        // ---- The bars judge every observation ----
        let every: Vec<usize> = (0..track.observations.len()).collect();
        (track, _) = unpin_verdicts(&track, &every).map_err(|e| FillInDrop::Step {
            step: "evaluate",
            reason: e.to_string(),
        })?;
        let judge = |track: &EditableTrack| {
            evaluate(
                track,
                self.edited,
                self.images,
                self.pool,
                &fit_options.evaluate,
                progress,
            )
            .map_err(|e| self.stop("evaluate", e.into(), needed))
        };
        (track, _) = judge(&track)?;

        // ---- More images, from the reference's observation ----
        let seeded_views = track.observations.len();
        let row = track
            .observations
            .iter()
            .position(|o| o.image == image && o.verdict == Verdict::In && o.site().is_some())
            .or_else(|| {
                track
                    .observations
                    .iter()
                    .position(|o| o.verdict == Verdict::In && o.site().is_some())
            });
        if let Some(row) = row {
            match search_geometry(
                &track,
                row,
                self.edited,
                self.images,
                self.pool,
                &options.geometry_search,
                progress,
            ) {
                Ok((next, _)) => (track, _) = judge(&next)?,
                Err(GeometrySearchError::Cancelled) => return Err(Stop::Abort),
                Err(GeometrySearchError::Photograph(e)) => {
                    return Err(self.stop("geometry search", StepRefusal::Photograph(e), needed))
                }
                // A search that cannot run adds no image, and the steps that
                // follow judge the track as it stands.
                Err(_) => {}
            }
        }

        // ---- The normal and the patch surface ----
        let (mut track, _) = masked_plane_normal(
            &track,
            self.edited,
            self.images,
            self.pool,
            self.masked_plane,
            progress,
        )
        .map_err(|e| self.stop("masked-plane normal", e.into(), needed))?;

        // ---- Fit until the centre settles ----
        let position = |track: &EditableTrack| track.track().and_then(|t| t.position);
        let half_extent = |track: &EditableTrack| {
            track
                .track()
                .and_then(|t| t.patch_frame.as_ref())
                .map_or(f64::NAN, |f| (f.half_extent[0] * f.half_extent[1]).sqrt())
        };
        let mut before = position(&track);
        let mut fits = 0;
        let moved = loop {
            (track, _) = fit(
                &track,
                self.edited,
                self.images,
                self.pool,
                fit_options,
                progress,
            )
            .map_err(|e| self.stop("fit", e.into(), needed))?;
            fits += 1;
            let after = position(&track);
            let moved = match (before, after) {
                (Some(a), Some(b)) => (b - a).norm() / half_extent(&track),
                _ => f64::NAN,
            };
            if moved < options.settled_half_extents || fits >= options.max_fits {
                break moved;
            }
            before = after;
        };

        // ---- Acceptance ----
        let payload = track.track().expect("a fitted track is at the track stage");
        let centre = match payload.position {
            Some(p) if !payload.at_infinity && p.coords.iter().all(|c| c.is_finite()) => p.coords,
            _ => return Err(FillInDrop::NoFinitePosition.into()),
        };
        if moved.is_nan() || moved >= options.settled_half_extents {
            return Err(FillInDrop::NotConverged {
                moved_half_extents: moved,
            }
            .into());
        }
        let ins = track.in_observations();
        if ins.len() < needed {
            return Err(FillInDrop::TooFewViews {
                views: ins.len(),
                needed,
            }
            .into());
        }
        let radii: Vec<f64> = ins
            .iter()
            .filter_map(|&i| {
                track.observations[i]
                    .track
                    .as_ref()?
                    .zncc_self_similarity_radius
            })
            .collect();
        let median_radius_px = median(&radii);
        if median_radius_px.is_nan()
            || median_radius_px > track.thresholds.max_zncc_self_similarity_radius
        {
            return Err(FillInDrop::NotLocalizable { median_radius_px }.into());
        }
        let surface = payload
            .patch_surface_in_frame()
            .filter(|surface| surface.status == sfmtool_sfmr_format::PatchSurfaceStatus::Measured);
        let included_share = surface.as_ref().map_or(0.0, |surface| {
            surface.included_texels() as f64 / (surface.resolution * surface.resolution) as f64
        });
        let Some(surface) = surface.filter(|_| included_share >= options.min_included_share) else {
            return Err(FillInDrop::MaskTooSmall { included_share }.into());
        };
        let moved_half_extents = on_its_site(&centre, site)?;
        let record = point_record(self.edited, &track).map_err(|e| match e {
            CommitError::TooFewObservations(views) => {
                Stop::Drop(FillInDrop::TooFewViews { views, needed })
            }
            e => Stop::Drop(FillInDrop::Step {
                step: "commit",
                reason: e.to_string(),
            }),
        })?;

        // ---- Agreement with each neighbour ----
        let fill_patch = SurfacePatch::of(&surface.frame, true);
        let fill_heights =
            PatchSurfaceHeights::from_codes(&surface.height_codes_y_x, surface.resolution);
        let mut fill_images: Vec<u32> = ins.iter().map(|&i| track.observations[i].image).collect();
        fill_images.sort_unstable();
        fill_images.dedup();
        let agreement = site.neighbours.map(|neighbour| {
            let (patch, heights) = (fill_patch.as_ref()?, fill_heights.as_ref()?);
            let neighbour_surface = self.recon.point_set.patch_surface()?;
            let frame = self
                .recon
                .point_set
                .stored_patch_frame(neighbour as usize)?;
            let neighbour_patch = SurfacePatch::of(&frame, true)?;
            let codes: Vec<i8> = neighbour_surface
                .height_codes_y_x
                .index_axis(ndarray::Axis(0), neighbour as usize)
                .iter()
                .copied()
                .collect();
            let neighbour_heights =
                PatchSurfaceHeights::from_codes(&codes, neighbour_surface.resolution)?;
            surface_agreement(
                &Surface { patch, heights },
                &Surface {
                    patch: &neighbour_patch,
                    heights: &neighbour_heights,
                },
                self.images,
                &shared(
                    &fill_images,
                    &observing_images(self.recon, neighbour as usize),
                ),
                options.keypoint_sigma_px,
            )
        });

        Ok(Measured {
            record: Box::new(record),
            fill_in: FillIn {
                // Set when the record is added.
                point: u32::MAX,
                views: ins.len(),
                added_by_search: ins.iter().filter(|&&i| i >= seeded_views).count(),
                included_share: included_share as f32,
                moved_half_extents: moved_half_extents as f32,
                agreement,
            },
        })
    }
}

/// A bench step's refusal, sorted by what the run does about it.
enum StepRefusal {
    Cancelled,
    Photograph(PhotographReadError),
    TooFewObservations(usize),
    Other(String),
}

impl From<FitError> for StepRefusal {
    fn from(e: FitError) -> Self {
        match e {
            FitError::Cancelled => StepRefusal::Cancelled,
            FitError::Photograph(e) => StepRefusal::Photograph(e),
            FitError::TooFewObservations(n) => StepRefusal::TooFewObservations(n),
            e => StepRefusal::Other(e.to_string()),
        }
    }
}

impl From<StageError> for StepRefusal {
    fn from(e: StageError) -> Self {
        match e {
            StageError::Fit(e) => e.into(),
            e => StepRefusal::Other(e.to_string()),
        }
    }
}

impl From<EvaluateError> for StepRefusal {
    fn from(e: EvaluateError) -> Self {
        match e {
            EvaluateError::Cancelled => StepRefusal::Cancelled,
            EvaluateError::Photograph(e) => StepRefusal::Photograph(e),
            e => StepRefusal::Other(e.to_string()),
        }
    }
}

impl From<NormalError> for StepRefusal {
    fn from(e: NormalError) -> Self {
        match e {
            NormalError::Cancelled => StepRefusal::Cancelled,
            NormalError::Photograph(e) => StepRefusal::Photograph(e),
            NormalError::TooFewObservations(n) => StepRefusal::TooFewObservations(n),
            e => StepRefusal::Other(e.to_string()),
        }
    }
}
