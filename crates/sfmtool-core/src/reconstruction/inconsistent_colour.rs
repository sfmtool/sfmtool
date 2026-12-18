// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Clearing inconsistent colour: finding, through the colour model, the
//! texels where one view of a point differs in colour from what the point's
//! other views agree on, clearing that view's visibility bits there, and
//! retiring the observation when too much of its patch is flagged.
//!
//! [`clear_inconsistent_colour`] is the step and
//! [`ClearInconsistentColourReport`] what it did, view by view. It does not
//! say why a texel differs: an occluder, a highlight, sheen and a shadow that
//! moved are one case. It reads the stored keypoints as they are and
//! searches for no position; it runs after the position bars have removed
//! wrong and mislocalized observations.
//!
//! See `specs/core/reconstruction/clear-inconsistent-colour.md` for the
//! design.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;

use sfmtool_sfmr_format::{pack_visibility_bits, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED};

use crate::camera::sampler::{RegionPool, SamplerChoice, ViewRegions};
use crate::camera::{PhotographCache, PhotographReadError, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::observation_reading::{render_and_read_again, sampler_of_options};
use crate::patch::reference_view::{
    source_clipped_samples, view_tile_sample_positions, ReferenceViewOptions,
};
use crate::patch::stored_bitmap::{render_observation_tile, render_reference, BitmapSurface};
use crate::patch::{PatchCloud, PatchCounter};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::colour_model::{
    srgb_encode, tile_in_common_colour, ColourModelError, PhotographColourRecord,
};
use crate::reconstruction::data::stored_surface_seen_texels;
use crate::reconstruction::{ObservationReading, SfmrReconstruction};
use crate::{progress_info, progress_note};

mod rule;
mod statistic;
#[cfg(test)]
mod tests;

use rule::{all_null_views, bars, flag_point, pair_null_views, NullView};
use statistic::{
    fit_noise_floors, fit_rows, ErrorModel, FitRows, View, FALLBACK_NOISE_FLOOR_LEVELS,
    MAX_FIT_ROWS,
};

/// The flagged share of a view's read texels over which the view is retired,
/// for a view of a point with a measured patch surface. A chosen value: the
/// flagged share shows no gap on any capture measured, and the maintainer
/// chose a third from views he judged by eye.
pub const MAX_FLAGGED_SHARE_SURFACE: f32 = 0.33;

/// The flagged share of a view's read texels over which the view is retired,
/// for a view of a flat point, one with no measured patch surface. A chosen
/// value, more lenient than [`MAX_FLAGGED_SHARE_SURFACE`] because the flat
/// render of a surface that is not flat disagrees for reasons a later
/// surface explains.
pub const MAX_FLAGGED_SHARE_FLAT: f32 = 0.5;

/// How far, in texels, a view may be displaced from its consensus before the
/// displacement counts as a colour difference: only the part of a view's
/// value outside the range its consensus takes within this many texels is
/// its difference.
pub const POSITION_TOLERANCE_TEXELS: usize = 1;

/// The most null views the bars are read from. A reconstruction with more
/// near-identical pairs reads an evenly thinned share of its points' pairs.
const MAX_NULL_VIEWS: usize = 50_000;

/// A flagged region whose mean level difference, over its expected error, is
/// past this is brighter or darker; within it the difference is mostly
/// chroma.
const DIRECTION_LEVEL_SIGMAS: f32 = 1.0;

/// The settings of [`clear_inconsistent_colour`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClearInconsistentColourOptions {
    /// The quantile of `q` over the null views' texels the bar is. In
    /// `(0, 1)`.
    pub texel_quantile: f64,
    /// The quantile, over the null views, of the largest region over the
    /// bar that the minimum region is one texel more than. In `(0, 1)`.
    pub view_quantile: f64,
    /// The flagged share over which a view of a point with a measured patch
    /// surface is retired. In `[0, 1]`.
    pub max_flagged_share_surface: f32,
    /// The flagged share over which a view of a flat point is retired. In
    /// `[0, 1]`.
    pub max_flagged_share_flat: f32,
    /// The fewest near-identical pairs the bars are read from. With fewer,
    /// they are read from every view against its consensus.
    pub min_null_pairs: usize,
    /// The widest angle, in degrees, between the viewing directions of a
    /// near-identical pair. In `(0, 180]`.
    pub pair_max_angle_deg: f64,
    /// The largest ratio of the scales of a near-identical pair. At least
    /// `1`.
    pub pair_max_scale_ratio: f64,
    /// The sampler the views are rendered with.
    pub sampler: SamplerChoice,
}

impl Default for ClearInconsistentColourOptions {
    fn default() -> Self {
        Self {
            texel_quantile: 0.9973,
            view_quantile: 0.99,
            max_flagged_share_surface: MAX_FLAGGED_SHARE_SURFACE,
            max_flagged_share_flat: MAX_FLAGGED_SHARE_FLAT,
            min_null_pairs: 100,
            pair_max_angle_deg: 5.0,
            pair_max_scale_ratio: 1.15,
            sampler: SamplerChoice::default(),
        }
    }
}

impl ClearInconsistentColourOptions {
    /// Check every setting against its range.
    ///
    /// # Errors
    ///
    /// [`ClearInconsistentColourError::Options`] naming the first setting
    /// out of its range.
    pub fn validate(&self) -> Result<(), ClearInconsistentColourError> {
        let bad = |what: String| Err(ClearInconsistentColourError::Options(what));
        for (name, q) in [
            ("texel_quantile", self.texel_quantile),
            ("view_quantile", self.view_quantile),
        ] {
            if !(q > 0.0 && q < 1.0) {
                return bad(format!("{name} must be in (0, 1), got {q}"));
            }
        }
        for (name, share) in [
            ("max_flagged_share_surface", self.max_flagged_share_surface),
            ("max_flagged_share_flat", self.max_flagged_share_flat),
        ] {
            if !(0.0..=1.0).contains(&share) {
                return bad(format!("{name} must be in [0, 1], got {share}"));
            }
        }
        if !(self.pair_max_angle_deg > 0.0 && self.pair_max_angle_deg <= 180.0) {
            return bad(format!(
                "pair_max_angle_deg must be in (0, 180], got {}",
                self.pair_max_angle_deg
            ));
        }
        if !(self.pair_max_scale_ratio >= 1.0 && self.pair_max_scale_ratio.is_finite()) {
            return bad(format!(
                "pair_max_scale_ratio must be finite and at least 1, got {}",
                self.pair_max_scale_ratio
            ));
        }
        if let SamplerChoice::PerView {
            anisotropic_threshold,
        } = self.sampler
        {
            if !anisotropic_threshold.is_finite() {
                return bad(format!(
                    "the sampler's anisotropic threshold must be finite, got \
                     {anisotropic_threshold}"
                ));
            }
        }
        Ok(())
    }
}

/// Why [`clear_inconsistent_colour`] could not run.
#[derive(Debug)]
pub enum ClearInconsistentColourError {
    /// A setting is out of its range.
    Options(String),
    /// The reconstruction's colour model has no calibrated image, so no view
    /// can be judged by colour. `sfm xform --calibrate-colour-model`
    /// calibrates it.
    NotCalibrated,
    /// The reconstruction has no inline keypoints to render its views at.
    NoInlineKeypoints,
    /// The reconstruction's patch frames could not be read.
    PatchFrames(String),
    /// `views` does not hold one entry per image.
    ViewCount {
        /// The entries given.
        views: usize,
        /// The reconstruction's images.
        images: usize,
    },
    /// `progress` was cancelled.
    Cancelled,
    /// A read of a photograph failed.
    Photograph(PhotographReadError),
    /// The colour model could not be applied to a tile.
    Model(ColourModelError),
    /// The result could not be assembled.
    Reconstruction(String),
}

impl std::fmt::Display for ClearInconsistentColourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Options(what) => write!(f, "clear inconsistent colour: {what}"),
            Self::NotCalibrated => write!(
                f,
                "clear inconsistent colour: the colour model has no calibrated image; \
                 calibrate the colour model first"
            ),
            Self::NoInlineKeypoints => write!(
                f,
                "clear inconsistent colour: the reconstruction has no inline keypoints"
            ),
            Self::PatchFrames(e) => write!(f, "clear inconsistent colour: {e}"),
            Self::ViewCount { views, images } => write!(
                f,
                "clear inconsistent colour: {views} views were given for {images} images"
            ),
            Self::Cancelled => write!(f, "clear inconsistent colour: cancelled"),
            Self::Photograph(e) => write!(f, "clear inconsistent colour: {e}"),
            Self::Model(e) => write!(f, "clear inconsistent colour: {e}"),
            Self::Reconstruction(e) => write!(f, "clear inconsistent colour: {e}"),
        }
    }
}

impl std::error::Error for ClearInconsistentColourError {}

impl From<Cancelled> for ClearInconsistentColourError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhotographReadError> for ClearInconsistentColourError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// Why a view was not judged. A view that is not judged keeps its
/// observation and its visibility bits, and is never reported as clean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NotJudgedReason {
    /// The view's image is not calibrated in the colour model.
    ImageNotCalibrated,
    /// The view's image has no photograph to hand, or one that is not the
    /// size its camera says.
    NoPhotograph,
    /// The view's point stores no patch frame to render it through.
    NoPatch,
    /// The view's point is held or ranged by a constraint, and its
    /// observations are left as they are, as the prune step leaves them.
    PointConstrained,
    /// The view's point has fewer than two views in calibrated images with
    /// photographs, so there is nothing to compare the view with.
    TooFewCalibratedViews,
    /// No texel of the view was read against another view: its tile carries
    /// no data that is not clipped, or no other view reads a texel it reads.
    NoTexelRead,
}

impl NotJudgedReason {
    /// Every reason, in the order of [`ColourDecisionCounts::not_judged`].
    pub const ALL: [Self; 6] = [
        Self::ImageNotCalibrated,
        Self::NoPhotograph,
        Self::NoPatch,
        Self::PointConstrained,
        Self::TooFewCalibratedViews,
        Self::NoTexelRead,
    ];

    /// The reason's name, in snake case.
    pub fn name(self) -> &'static str {
        match self {
            Self::ImageNotCalibrated => "image_not_calibrated",
            Self::NoPhotograph => "no_photograph",
            Self::NoPatch => "no_patch",
            Self::PointConstrained => "point_constrained",
            Self::TooFewCalibratedViews => "too_few_calibrated_views",
            Self::NoTexelRead => "no_texel_read",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|&r| r == self).unwrap_or(0)
    }
}

/// What the step decided for one view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColourDecision {
    /// Judged, and no texel flagged. A view of a measured point holds the
    /// bits the stored surface's geometry gives it.
    Clean,
    /// A view of a flat point with flagged texels at or under the limit: it
    /// keeps its observation, and a flat point holds no cleared bit.
    KeptWhole,
    /// A view of a measured point with flagged texels at or under the limit:
    /// it keeps its observation and its flagged texels' bits are cleared.
    Cleared,
    /// Flagged over the limit: its observation is removed.
    Retired,
    /// Not judged, for the reason given.
    NotJudged(NotJudgedReason),
}

impl ColourDecision {
    /// The decision's name, in snake case; a view not judged is
    /// `not_judged`, whatever the reason.
    pub fn name(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::KeptWhole => "kept_whole",
            Self::Cleared => "cleared",
            Self::Retired => "retired",
            Self::NotJudged(_) => "not_judged",
        }
    }
}

/// How a view's flagged texels differ from the consensus in level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColourDirection {
    /// Brighter than the consensus.
    Brighter,
    /// Darker than the consensus.
    Darker,
    /// About as bright: the difference is mostly chroma.
    Chroma,
}

impl ColourDirection {
    /// The direction's name, in snake case.
    pub fn name(self) -> &'static str {
        match self {
            Self::Brighter => "brighter",
            Self::Darker => "darker",
            Self::Chroma => "chroma",
        }
    }
}

/// One observation of the input reconstruction as the step judged it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservationColourDecision {
    /// The observation's point, in the input's numbering.
    pub point: u32,
    /// The observation's image.
    pub image: u32,
    /// What was decided.
    pub decision: ColourDecision,
    /// The texels the view was compared on. `0` for a view not judged.
    pub read_texels: u32,
    /// The flagged texels among them.
    pub flagged_texels: u32,
    /// The direction of the flagged texels, where there are any.
    pub direction: Option<ColourDirection>,
}

impl ObservationColourDecision {
    /// The flagged share of the read texels, `0` where none was read.
    pub fn flagged_share(&self) -> f32 {
        if self.read_texels == 0 {
            0.0
        } else {
            self.flagged_texels as f32 / self.read_texels as f32
        }
    }
}

/// Counts of views by decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColourDecisionCounts {
    /// Views judged: clean, kept whole, cleared or retired.
    pub judged: usize,
    /// Views judged with no texel flagged.
    pub clean: usize,
    /// Flagged views of flat points kept whole.
    pub kept_whole: usize,
    /// Flagged views of measured points with their flagged bits cleared.
    pub cleared: usize,
    /// Views retired.
    pub retired: usize,
    /// Views not judged, per reason in the order of
    /// [`NotJudgedReason::ALL`].
    pub not_judged: [usize; 6],
    /// Texels the judged views were compared on.
    pub read_texels: u64,
    /// Texels flagged.
    pub flagged_texels: u64,
    /// Flagged views that are brighter, darker, and mostly chroma.
    pub brighter: usize,
    /// See [`Self::brighter`].
    pub darker: usize,
    /// See [`Self::brighter`].
    pub chroma: usize,
}

impl ColourDecisionCounts {
    /// Views with a flagged texel: kept whole, cleared or retired.
    pub fn flagged(&self) -> usize {
        self.kept_whole + self.cleared + self.retired
    }

    /// Views not judged, over every reason.
    pub fn not_judged_total(&self) -> usize {
        self.not_judged.iter().sum()
    }

    /// The share of the judged views that are flagged, `0` with none judged:
    /// for an image, the figure that says most of its views differ from the
    /// other photographs.
    pub fn flagged_share_of_judged(&self) -> f32 {
        if self.judged == 0 {
            0.0
        } else {
            self.flagged() as f32 / self.judged as f32
        }
    }

    fn add(&mut self, o: &ObservationColourDecision) {
        match o.decision {
            ColourDecision::NotJudged(reason) => {
                self.not_judged[reason.index()] += 1;
                return;
            }
            ColourDecision::Clean => self.clean += 1,
            ColourDecision::KeptWhole => self.kept_whole += 1,
            ColourDecision::Cleared => self.cleared += 1,
            ColourDecision::Retired => self.retired += 1,
        }
        self.judged += 1;
        self.read_texels += u64::from(o.read_texels);
        self.flagged_texels += u64::from(o.flagged_texels);
        match o.direction {
            Some(ColourDirection::Brighter) => self.brighter += 1,
            Some(ColourDirection::Darker) => self.darker += 1,
            Some(ColourDirection::Chroma) => self.chroma += 1,
            None => {}
        }
    }
}

/// What the bars were read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullSource {
    /// The reconstruction's near-identical view pairs.
    NearIdenticalPairs,
    /// Every view against its consensus, because the reconstruction has
    /// fewer near-identical pairs than
    /// [`ClearInconsistentColourOptions::min_null_pairs`]. These bars are
    /// higher, since the views hold what the step looks for, so the step
    /// flags less.
    AllViews,
}

impl NullSource {
    /// The source's name, in snake case.
    pub fn name(self) -> &'static str {
        match self {
            Self::NearIdenticalPairs => "near_identical_pairs",
            Self::AllViews => "all_views",
        }
    }
}

/// One point of the input reconstruction as the step left it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PointColourCounts {
    /// Whether the point has a measured patch surface.
    pub measured: bool,
    /// Its observations before the step.
    pub observations_before: u32,
    /// Its observations after it; `0` for a point dropped.
    pub observations_after: u32,
    /// Its views judged.
    pub judged: u32,
    /// Its views with a flagged texel.
    pub flagged: u32,
    /// Its views retired.
    pub retired: u32,
    /// Whether its reference view had a flagged texel.
    pub reference_flagged: bool,
    /// Whether the point was dropped, being left with fewer than two
    /// observations.
    pub dropped: bool,
}

/// What became of a point's reference view that had a flagged texel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceOutcome {
    /// The reference-view rule chose another view among the point's judged
    /// views with no flagged texel.
    ReplacedByUnflagged,
    /// Every judged view left has a flagged texel, and the least flagged of
    /// them is now the reference.
    ReplacedByLeastFlagged,
    /// Every judged view was retired, and the rule chose among the views
    /// that were not judged.
    ReplacedByNotJudged,
    /// The reference stays: it is the least flagged view left, or the rule
    /// found no eligible view among the candidates.
    Kept,
    /// The point was dropped, or no view is left to be its reference.
    NoReference,
}

/// One point whose reference view had a flagged texel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceChange {
    /// The point, in the input's numbering.
    pub point: u32,
    /// The image of the reference view before the step.
    pub from_image: u32,
    /// The flagged share of that view.
    pub from_flagged_share: f32,
    /// The image of the reference view after it, where the point has one.
    pub to_image: Option<u32>,
    /// What happened.
    pub outcome: ReferenceOutcome,
}

/// How the step left the stored bitmaps and observation readings of the
/// points whose bits or reference it changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemadeBitmaps {
    /// No point's bits or reference changed, or the reconstruction stores
    /// neither bitmaps nor readings.
    NothingToRemake,
    /// Each such point's stored bitmap, colour and observation readings were
    /// rendered and read again, from its reference view, through its
    /// surface and the bits the step wrote.
    RenderedAgain,
    /// Some image had no photograph: the stored bitmap column was dropped,
    /// the reference observations kept, and each such point's readings
    /// cleared to nothing measured.
    Cleared,
}

/// What [`clear_inconsistent_colour`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct ClearInconsistentColourReport {
    /// The bar on `q`: a texel over it is a candidate for a flag. Infinite
    /// where no null view could be read, so that nothing was flagged.
    pub bar: f32,
    /// The fewest texels a flagged region holds.
    pub min_region_texels: usize,
    /// What the bar and the minimum region were read from.
    pub null: NullSource,
    /// The near-identical pairs the reconstruction's judged views form.
    pub null_pair_count: usize,
    /// The null views the bars were read from: the pairs, thinned where
    /// there are very many, or the views read against their consensus.
    pub null_view_count: usize,
    /// Per plane (level, and the two chroma planes), the two noise floors of
    /// the expected error, in stored levels: the one that does not depend on
    /// a view's scale, and the one that falls as the sampler averages
    /// photograph pixels.
    pub noise_floors_levels: [[f32; 2]; 3],
    /// Whether the floors were fitted to the reconstruction's own
    /// differences; `false` where it has too few compared texels, and the
    /// floors are one stored level and zero.
    pub noise_floors_fitted: bool,
    /// One entry per observation of the input, in its track order.
    pub observations: Vec<ObservationColourDecision>,
    /// The counts over every view.
    pub counts: ColourDecisionCounts,
    /// The counts over the views of flat points.
    pub flat: ColourDecisionCounts,
    /// The counts over the views of points with a measured patch surface.
    pub surface: ColourDecisionCounts,
    /// The counts per image.
    pub images: Vec<ColourDecisionCounts>,
    /// One entry per point of the input.
    pub points: Vec<PointColourCounts>,
    /// The points whose reference view had a flagged texel.
    pub reference_changes: Vec<ReferenceChange>,
    /// The points dropped, in the input's numbering, ascending: with the
    /// input's point count this is the map from its points to the result's
    /// ([`RowMap::by_removal`](crate::reconstruction::RowMap::by_removal)).
    pub dropped_points: Vec<u32>,
    /// Visibility rows the step changed.
    pub rows_changed: usize,
    /// How the bitmaps and readings of the changed points were left.
    pub remade: RemadeBitmaps,
    /// Whether the result differs from the input.
    pub changed: bool,
}

/// Clear the inconsistent colour of `recon`, reading its photographs through
/// `photographs`.
///
/// Each image's photograph is `recon`'s workspace directory joined with the
/// image's name, read in a phase `decode photographs`. A photograph that
/// cannot be read, or is not the size its camera says, is left out, and its
/// image's views are not judged. The rest is
/// [`clear_inconsistent_colour_at_views`]; see there for what is judged and
/// written.
///
/// ```no_run
/// use sfmtool_core::camera::sampler::RegionPool;
/// use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::inconsistent_colour::{
///     clear_inconsistent_colour, ClearInconsistentColourOptions,
/// };
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// let photographs = PhotographCache::new(PhotographCacheOptions::default());
/// let (cleared, report) = clear_inconsistent_colour(
///     &recon,
///     &photographs,
///     &RegionPool::for_kernel_call(),
///     &ClearInconsistentColourOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{} of {} judged views flagged, {} retired, {} not judged; {} points left",
///     report.counts.flagged(),
///     report.counts.judged,
///     report.counts.retired,
///     report.counts.not_judged_total(),
///     cleared.point_count()
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`clear_inconsistent_colour_at_views`].
pub fn clear_inconsistent_colour(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    options: &ClearInconsistentColourOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ClearInconsistentColourReport), ClearInconsistentColourError> {
    options.validate()?;
    let [decode, rest] = progress.split([1.0, 9.0]);
    let images = &recon.image_set.images;
    let intrinsics = recon.image_set.all_image_intrinsics();
    let sources: Vec<Option<Arc<TiledPhotograph>>> = {
        let mut phase = decode.phase("decode photographs");
        let paths: Vec<PathBuf> = images
            .iter()
            .map(|image| recon.workspace_dir.join(&image.name))
            .collect();
        let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
        let (found, _) = photographs.get_many(&refs, &phase)?;
        let sources: Vec<Option<Arc<TiledPhotograph>>> = (found.into_iter().zip(&intrinsics))
            .map(|(source, camera)| {
                // A photograph that is not the size its camera says would be
                // sampled at the wrong pixels.
                source.filter(|s| s.layout().level_size(0) == (camera.width, camera.height))
            })
            .collect();
        progress_note!(
            phase,
            "{} of {} read",
            sources.iter().filter(|s| s.is_some()).count(),
            images.len()
        );
        sources
    };
    let poses = image_poses(recon);
    let views: Vec<Option<ProjectedImage<'_>>> = (0..images.len())
        .map(|i| {
            sources[i].as_ref().map(|source| ProjectedImage {
                camera: &intrinsics[i],
                cam_from_world: &poses[i],
                source,
            })
        })
        .collect();
    clear_inconsistent_colour_at_views(recon, &views, pool, options, &rest)
}

/// `Ok` where the step can run on `recon`, and otherwise the error
/// [`clear_inconsistent_colour_at_views`] returns before it renders a view:
/// [`ClearInconsistentColourError::NotCalibrated`] where the colour model has
/// no calibrated image, and
/// [`ClearInconsistentColourError::NoInlineKeypoints`] where the
/// reconstruction has no inline keypoints. That function makes this check
/// itself; a caller that reads photographs for it can make it first.
pub fn can_clear_inconsistent_colour(
    recon: &SfmrReconstruction,
) -> Result<(), ClearInconsistentColourError> {
    let stored = recon.colour_model();
    if !stored
        .model()
        .images()
        .iter()
        .any(|record| record.calibrated)
    {
        return Err(ClearInconsistentColourError::NotCalibrated);
    }
    if recon.keypoints_xy().is_none() {
        return Err(ClearInconsistentColourError::NoInlineKeypoints);
    }
    Ok(())
}

fn image_poses(recon: &SfmrReconstruction) -> Vec<RigidTransform> {
    (recon.image_set.images.iter())
        .map(|image| {
            let (q, t) = (image.quaternion_wxyz, image.translation_xyz);
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect()
}

/// Clear the inconsistent colour of `recon`, given each image's view: its
/// intrinsics, its pose and its photograph, or `None` for an image whose
/// photograph is not to hand. Returns the reconstruction the step leaves
/// (the input is unchanged) and the report of what it did.
///
/// **What is judged.** Every view of a calibrated image with a photograph,
/// of a point that stores a patch frame, is not held or ranged by a
/// constraint, and has at least two such views. Each is rendered at its
/// stored keypoint, at the patch resolution, through the point's measured
/// surface where it has one and on the flat square otherwise, and taken into
/// the common colour space through the reconstruction's colour model
/// ([`tile_in_common_colour`]). A texel is read in a view where its tile
/// carries data, the photograph is not clipped under it, and, for a measured
/// point, the stored surface's geometry lets the camera see it (it projects
/// inside the photograph and the surface does not hide it); the visibility
/// bits the view holds are not read, so every run judges every texel again.
/// A view that is not judged keeps its observation and its bits, and the
/// report gives its reason.
///
/// **What is flagged.** Per texel, `q` is how far the view's colour lies
/// outside the range the consensus of the point's other views takes within
/// [`POSITION_TOLERANCE_TEXELS`] of the texel, over the error expected of
/// that difference. A view's flagged texels are those with `q` over the bar
/// that lie in 4-connected regions of at least the minimum region. The bar
/// and the minimum region are read from the reconstruction's own
/// near-identical view pairs, or from every view where it has fewer than
/// [`min_null_pairs`](ClearInconsistentColourOptions::min_null_pairs) of
/// them, which the report says.
///
/// **What is written.** A view whose flagged share of its read texels is
/// over the limit of its point's state
/// ([`max_flagged_share_surface`](ClearInconsistentColourOptions::max_flagged_share_surface),
/// [`max_flagged_share_flat`](ClearInconsistentColourOptions::max_flagged_share_flat))
/// is retired: its observation is removed, and a point left with fewer than
/// two observations is dropped. Every other judged view of a measured point
/// holds, after the step, the bits its surface's geometry gives it less its
/// flagged texels, whatever it held before. A flat point holds no cleared
/// bit: its flagged views at or under the limit are kept whole. Where a
/// point's reference view has a flagged texel, the reference-view rule
/// chooses again among the point's judged views with none, or the least
/// flagged view is taken where every one has some. The stored bitmap, the
/// colour and the observation readings of each point whose bits or
/// reference changed are rendered and read again where every image has a
/// photograph, and the bitmap column is dropped and those readings cleared
/// otherwise ([`RemadeBitmaps`]). The points that lost an observation have
/// their stored errors measured again.
///
/// `progress` receives the phases `read noise floors`, `read null views` and
/// `judge views`, each counting points, then `choose references` and `write
/// back`.
///
/// # Errors
///
/// [`ClearInconsistentColourError::Options`] for a setting out of its
/// range; [`ClearInconsistentColourError::ViewCount`],
/// [`ClearInconsistentColourError::NotCalibrated`],
/// [`ClearInconsistentColourError::NoInlineKeypoints`] and
/// [`ClearInconsistentColourError::PatchFrames`] for views or a
/// reconstruction the step cannot read;
/// [`ClearInconsistentColourError::Cancelled`] when `progress` was
/// cancelled; [`ClearInconsistentColourError::Photograph`] when a read of a
/// photograph failed.
pub fn clear_inconsistent_colour_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    options: &ClearInconsistentColourOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ClearInconsistentColourReport), ClearInconsistentColourError> {
    options.validate()?;
    progress.check_cancel()?;
    let image_count = recon.image_count();
    if views.len() != image_count {
        return Err(ClearInconsistentColourError::ViewCount {
            views: views.len(),
            images: image_count,
        });
    }
    can_clear_inconsistent_colour(recon)?;
    let stored = recon.colour_model();
    let model = stored.model();
    let Some(keypoints) = recon.keypoints_xy() else {
        return Err(ClearInconsistentColourError::NoInlineKeypoints);
    };
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .map_err(|e| ClearInconsistentColourError::PatchFrames(e.to_string()))?
        .unwrap_or(PatchCloud {
            patches: Vec::new(),
            point_indexes: Vec::new(),
        });
    let set = &recon.point_set;
    let errors = stored.image_record_standard_errors_stops_rgb();
    let mut records: Vec<Option<PhotographColourRecord>> = Vec::with_capacity(image_count);
    for (i, image) in recon.image_set.images.iter().enumerate() {
        let record = match (&views[i], model.images()[i].calibrated) {
            (Some(view), true) => Some(
                model
                    .photograph_record(
                        i,
                        image.camera_index as usize,
                        view.camera.width,
                        view.camera.height,
                    )
                    .map_err(ClearInconsistentColourError::Model)?,
            ),
            _ => None,
        };
        records.push(record);
    }
    let context = Context {
        recon,
        cloud: &cloud,
        views,
        pool,
        records,
        record_variances: (0..image_count)
            .map(|i| {
                errors.get(i).map_or([0.0; 3], |e| {
                    e.map(|e| if e.is_finite() { e * e } else { 0.0 })
                })
            })
            .collect(),
        keypoints,
        resolution: set.default_bitmap_resolution().max(2) as usize,
        sampler: options.sampler,
    };
    let r = context.resolution;
    let leftover = stored.calibration();
    let mut error_model = ErrorModel {
        floors: [[0.0; 2]; 3],
        common_stops: leftover.map_or(0.0, |c| c.held_out_leftover_common_stops),
        chromatic_stops: leftover.map_or(0.0, |c| c.held_out_leftover_chromatic_stops),
    };
    let [p_floors, p_null, p_judge, p_reference, p_write] =
        progress.split([0.25, 0.25, 0.3, 0.05, 0.15]);

    // The views the step can judge, counted without rendering, to set the
    // shares the fit and the null are thinned to.
    let candidate_views = (0..cloud.patches.len())
        .map(|i| context.candidate_rows(i).len())
        .sum::<usize>();

    // ---- The noise floors ----
    let rows = {
        let mut phase = p_floors.phase("read noise floors");
        let share = (MAX_FIT_ROWS as f64 / (candidate_views.max(1) * r * r) as f64).min(1.0);
        let per_point = context.over_points(&phase, |point| {
            fit_rows(point.point, &point.view_refs(), r, &error_model, share)
        })?;
        let mut rows = FitRows::default();
        for point in per_point {
            rows.append(point);
        }
        progress_note!(phase, "{} texel rows", rows.len());
        rows
    };
    let fitted = fit_noise_floors(&rows);
    error_model.floors = fitted.unwrap_or(
        [[
            FALLBACK_NOISE_FLOOR_LEVELS * FALLBACK_NOISE_FLOOR_LEVELS,
            0.0,
        ]; 3],
    );
    drop(rows);
    progress.check_cancel()?;

    // ---- The null, and the bars ----
    let stride = candidate_views.div_ceil(MAX_NULL_VIEWS).max(1);
    let (null, null_pair_count, source) = {
        let mut phase = p_null.phase("read null views");
        let [p_pairs, p_all] = phase.split([0.5, 0.5]);
        let per_point = context.over_points(&p_pairs, |point| {
            let views = point.view_refs();
            let pairs = rule::near_identical_pairs(&views, options).len();
            let null = if (point.point as usize).is_multiple_of(stride) {
                pair_null_views(&views, r, &error_model, options)
            } else {
                Vec::new()
            };
            (pairs, null)
        })?;
        let pairs: usize = per_point.iter().map(|(pairs, _)| pairs).sum();
        let from_pairs: Vec<NullView> = per_point.into_iter().flat_map(|(_, null)| null).collect();
        let (null, source): (Vec<NullView>, NullSource) =
            if from_pairs.len() >= options.min_null_pairs {
                (from_pairs, NullSource::NearIdenticalPairs)
            } else {
                drop(from_pairs);
                let per_point = context.over_points(&p_all, |point| {
                    if (point.point as usize).is_multiple_of(stride) {
                        all_null_views(&point.view_refs(), r, &error_model)
                    } else {
                        Vec::new()
                    }
                })?;
                (
                    per_point.into_iter().flatten().collect(),
                    NullSource::AllViews,
                )
            };
        progress_note!(
            phase,
            "{pairs} near-identical pairs, bars from {}",
            source.name()
        );
        (null, pairs, source)
    };
    let (bar, min_region) = bars(&null, r, options);
    let null_view_count = null.len();
    drop(null);
    progress.check_cancel()?;

    // ---- The rule on every point ----
    let judged = {
        let mut phase = p_judge.phase("judge views");
        let judged = context.over_points(&phase, |point| {
            judge_point(point, r, &error_model, bar, min_region, options)
        })?;
        progress_note!(phase, "bar {bar:.3}, minimum region {min_region} texels");
        judged
    };
    progress.check_cancel()?;

    // ---- The decisions, per observation of the input ----
    let mut observations: Vec<ObservationColourDecision> = (set.tracks.iter())
        .map(|t| ObservationColourDecision {
            point: t.point_index,
            image: t.image_index,
            decision: ColourDecision::NotJudged(NotJudgedReason::NoPatch),
            read_texels: 0,
            flagged_texels: 0,
            direction: None,
        })
        .collect();
    let mut new_bits: Vec<(usize, Vec<bool>)> = Vec::new();
    for point in &judged {
        for (row, reason) in &point.not_judged {
            observations[*row].decision = ColourDecision::NotJudged(*reason);
        }
        for view in &point.views {
            let o = &mut observations[view.row];
            o.decision = view.decision;
            o.read_texels = view.read_texels;
            o.flagged_texels = view.flagged_texels;
            o.direction = view.direction;
        }
    }
    let mut judged = judged;
    for point in &mut judged {
        for view in &mut point.views {
            if let Some(bits) = view.bits.take() {
                new_bits.push((view.row, bits));
            }
        }
    }

    // ---- Write ----
    let Written {
        out,
        points,
        reference_changes,
        dropped_points,
        rows_changed,
        remade,
        changed,
    } = write_back(&context, &observations, new_bits, &p_reference, &p_write)?;
    progress.check_cancel()?;

    let mut counts = ColourDecisionCounts::default();
    let (mut flat, mut surface) = (counts, counts);
    let mut images = vec![counts; image_count];
    for o in &observations {
        counts.add(o);
        if points[o.point as usize].measured {
            surface.add(o);
        } else {
            flat.add(o);
        }
        if let Some(image) = images.get_mut(o.image as usize) {
            image.add(o);
        }
    }
    progress_info!(
        progress,
        "{} of {} judged views flagged: {} cleared, {} kept whole, {} retired; {} not judged; \
         {} points dropped",
        counts.flagged(),
        counts.judged,
        counts.cleared,
        counts.kept_whole,
        counts.retired,
        counts.not_judged_total(),
        dropped_points.len()
    );
    let report = ClearInconsistentColourReport {
        bar,
        min_region_texels: min_region,
        null: source,
        null_pair_count,
        null_view_count,
        noise_floors_levels: error_model.floors.map(|f| f.map(f32::sqrt)),
        noise_floors_fitted: fitted.is_some(),
        observations,
        counts,
        flat,
        surface,
        images,
        points,
        reference_changes,
        dropped_points,
        rows_changed,
        remade,
        changed,
    };
    Ok((if changed { out } else { recon.clone() }, report))
}

/// What [`write_back`] made of the input reconstruction.
struct Written {
    out: SfmrReconstruction,
    points: Vec<PointColourCounts>,
    reference_changes: Vec<ReferenceChange>,
    dropped_points: Vec<u32>,
    rows_changed: usize,
    remade: RemadeBitmaps,
    changed: bool,
}

/// Write the decisions `observations` into a copy of the context's
/// reconstruction: the visibility row `new_bits` gives each observation it
/// names, another reference for each point whose reference view is flagged,
/// the retired observations and the points left with fewer than two taken
/// out, and the bitmaps and readings of the points whose bits or reference
/// changed made again.
fn write_back(
    context: &Context<'_>,
    observations: &[ObservationColourDecision],
    new_bits: Vec<(usize, Vec<bool>)>,
    p_reference: &Progress<'_>,
    p_write: &Progress<'_>,
) -> Result<Written, ClearInconsistentColourError> {
    let (recon, views, pool, r) = (
        context.recon,
        context.views,
        context.pool,
        context.resolution,
    );
    let set = &recon.point_set;
    let mut out = recon.clone_for_edit();
    let mut touched = vec![false; set.points.len()];
    let mut changed_rows: Vec<(usize, Vec<u8>)> = Vec::new();
    if let Some(surface) = out.point_set.patch_surface.as_ref() {
        if surface.resolution * surface.resolution == r * r {
            for (row, bits) in &new_bits {
                let packed = pack_visibility_bits(bits);
                if !(surface.visibility_y_x_bits.row(*row).iter()).eq(packed.iter()) {
                    changed_rows.push((*row, packed));
                }
            }
        }
    }
    if let Some(surface) = out.point_set.patch_surface.as_mut() {
        if !changed_rows.is_empty() {
            let columns = Arc::make_mut(surface);
            for (row, packed) in &changed_rows {
                for (slot, byte) in
                    (columns.visibility_y_x_bits.row_mut(*row).iter_mut()).zip(packed)
                {
                    *slot = *byte;
                }
                touched[set.tracks[*row].point_index as usize] = true;
            }
        }
    }
    let rows_changed = changed_rows.len();
    drop(new_bits);

    // The reference of each point whose reference view was flagged.
    let retired: Vec<bool> = observations
        .iter()
        .map(|o| o.decision == ColourDecision::Retired)
        .collect();
    let reference_changes = {
        let _phase = p_reference.phase("choose references");
        choose_references(context, &out, observations, &retired, p_reference)?
    };
    if let Some(references) = out.point_set.reference_observations.as_mut() {
        for change in &reference_changes {
            let p = change.point as usize;
            let start = set.observation_offsets[p];
            let Some(to) = change.to_image else {
                continue;
            };
            if to == change.from_image {
                continue;
            }
            let Some(local) = (start..set.observation_offsets[p + 1])
                .position(|row| set.tracks[row].image_index == to && !retired[row])
            else {
                continue;
            };
            references[p] = local as i32;
            touched[p] = true;
        }
    }

    // Retire, and drop the points left with fewer than two observations.
    let phase = p_write.phase("write back");
    let mut points: Vec<PointColourCounts> = (0..set.points.len())
        .map(|p| {
            let rows = set.observation_offsets[p]..set.observation_offsets[p + 1];
            let before = rows.len() as u32;
            let gone = rows.clone().filter(|&row| retired[row]).count() as u32;
            let flagged = |o: &ObservationColourDecision| o.flagged_texels > 0;
            PointColourCounts {
                measured: set.patch_surface_is_measured(p),
                observations_before: before,
                observations_after: before - gone,
                judged: rows
                    .clone()
                    .filter(|&row| {
                        !matches!(observations[row].decision, ColourDecision::NotJudged(_))
                    })
                    .count() as u32,
                flagged: rows
                    .clone()
                    .filter(|&row| flagged(&observations[row]))
                    .count() as u32,
                retired: gone,
                reference_flagged: false,
                dropped: gone > 0 && before - gone < 2,
            }
        })
        .collect();
    for change in &reference_changes {
        points[change.point as usize].reference_flagged = true;
    }
    for point in points.iter_mut().filter(|point| point.dropped) {
        point.observations_after = 0;
    }
    let dropped_points: Vec<u32> = (0..points.len())
        .filter(|&p| points[p].dropped)
        .map(|p| p as u32)
        .collect();
    let any_retired = retired.iter().any(|&r| r);
    if any_retired {
        let keep_row: Vec<bool> = retired.iter().map(|&r| !r).collect();
        let keep_point: Vec<bool> = points.iter().map(|point| !point.dropped).collect();
        let (mut selected, lost) = out.select_rows(&keep_row, &keep_point);
        selected.rescore_points_from_inline_keypoints(&lost);
        out = selected;
    }
    // The points to render again, in the result's numbering.
    let mut remake: Vec<u32> = Vec::new();
    let mut next = 0_u32;
    for p in 0..points.len() {
        if points[p].dropped {
            continue;
        }
        if touched[p] {
            remake.push(next);
        }
        next += 1;
    }
    let has_columns = out.point_set.patch_bitmaps_y_x_rgba.is_some()
        || out.point_set.observation_readings.is_some();
    let remade = if remake.is_empty() || !has_columns {
        RemadeBitmaps::NothingToRemake
    } else {
        let dense: Option<Vec<ProjectedImage<'_>>> = views.iter().copied().collect();
        let rendered = match dense {
            Some(dense) => render_and_read_again(
                &mut out,
                remake.clone(),
                &dense,
                pool,
                KeypointSubpixelParams::default().sampler,
                p_write,
            )?,
            None => false,
        };
        if rendered {
            RemadeBitmaps::RenderedAgain
        } else {
            let set = &mut out.point_set;
            set.drop_patch_bitmaps();
            if let Some(readings) = set.observation_readings.as_mut() {
                for &p in &remake {
                    let range = set.observation_offsets[p as usize]
                        ..set.observation_offsets[p as usize + 1];
                    for row in &mut readings.rows[range] {
                        *row = ObservationReading::NOT_MEASURED;
                    }
                }
            }
            RemadeBitmaps::Cleared
        }
    };
    drop(phase);
    Ok(Written {
        changed: rows_changed > 0 || any_retired || !remake.is_empty(),
        out,
        points,
        reference_changes,
        dropped_points,
        rows_changed,
        remade,
    })
}

/// What the passes over the points share.
struct Context<'a> {
    recon: &'a SfmrReconstruction,
    cloud: &'a PatchCloud,
    views: &'a [Option<ProjectedImage<'a>>],
    pool: &'a RegionPool,
    /// Per image, its colour record where it is calibrated and has a view.
    records: Vec<Option<PhotographColourRecord>>,
    /// Per image, the squared standard error of its record per channel.
    record_variances: Vec<[f32; 3]>,
    keypoints: &'a ndarray::Array2<f32>,
    resolution: usize,
    sampler: SamplerChoice,
}

/// One point's views as read from the photographs.
struct PointRead {
    point: u32,
    measured: bool,
    /// The index in `views` of the point's reference view, where it is one
    /// of them.
    reference: Option<usize>,
    views: Vec<View>,
    not_judged: Vec<(usize, NotJudgedReason)>,
}

impl PointRead {
    fn view_refs(&self) -> Vec<&View> {
        self.views.iter().collect()
    }
}

impl Context<'_> {
    /// Whether point `p` is held or ranged by a constraint.
    fn constrained(&self, p: usize) -> bool {
        (self.recon.point_set.point_constraints.as_ref()).is_some_and(|c| {
            (c.point_constraints.get(p)).is_some_and(|&kind| {
                kind == POINT_CONSTRAINT_HELD || kind == POINT_CONSTRAINT_RANGED
            })
        })
    }

    /// The rows of the cloud's point `i` that can be judged: those of
    /// calibrated images with a view, where the point is not constrained and
    /// has at least two of them. Empty otherwise.
    fn candidate_rows(&self, i: usize) -> Vec<usize> {
        let p = self.cloud.point_indexes[i] as usize;
        let set = &self.recon.point_set;
        if p >= set.points.len() || self.constrained(p) {
            return Vec::new();
        }
        let rows: Vec<usize> = (set.observation_offsets[p]..set.observation_offsets[p + 1])
            .filter(|&row| {
                self.records
                    .get(set.tracks[row].image_index as usize)
                    .is_some_and(Option::is_some)
            })
            .collect();
        if rows.len() < 2 {
            Vec::new()
        } else {
            rows
        }
    }

    /// Why each row of the cloud's point `i` that is not a candidate is not
    /// judged.
    fn not_judged_rows(&self, i: usize, candidates: &[usize]) -> Vec<(usize, NotJudgedReason)> {
        let p = self.cloud.point_indexes[i] as usize;
        let set = &self.recon.point_set;
        if p >= set.points.len() {
            return Vec::new();
        }
        let model = self.recon.colour_model().model();
        (set.observation_offsets[p]..set.observation_offsets[p + 1])
            .filter(|row| !candidates.contains(row))
            .map(|row| {
                let image = set.tracks[row].image_index as usize;
                let reason = if self.constrained(p) {
                    NotJudgedReason::PointConstrained
                } else if !model.images().get(image).is_some_and(|r| r.calibrated) {
                    NotJudgedReason::ImageNotCalibrated
                } else if self.views.get(image).is_none_or(Option::is_none) {
                    NotJudgedReason::NoPhotograph
                } else {
                    NotJudgedReason::TooFewCalibratedViews
                };
                (row, reason)
            })
            .collect()
    }

    /// Run `f` on every point of the cloud as read from the photographs, in
    /// parallel, and return its results in the cloud's order. `progress`
    /// counts the points.
    fn over_points<T: Send>(
        &self,
        progress: &Progress<'_>,
        f: impl Fn(&PointRead) -> T + Sync,
    ) -> Result<Vec<T>, ClearInconsistentColourError> {
        let counter = PatchCounter::new(self.cloud.patches.len(), "points", progress);
        let results: Vec<Result<T, ClearInconsistentColourError>> = (0..self.cloud.patches.len())
            .into_par_iter()
            .filter_map(|i| {
                if progress.is_cancelled() {
                    return None;
                }
                let result = self.read_point(i, progress).map(|point| f(&point));
                counter.finished();
                Some(result)
            })
            .collect();
        progress.check_cancel()?;
        results.into_iter().collect()
    }

    /// Render the candidate views of the cloud's point `i` and take them
    /// into the common colour space.
    fn read_point(
        &self,
        i: usize,
        progress: &Progress<'_>,
    ) -> Result<PointRead, ClearInconsistentColourError> {
        let patch = &self.cloud.patches[i];
        let point = self.cloud.point_indexes[i];
        let p = point as usize;
        let set = &self.recon.point_set;
        let rows = self.candidate_rows(i);
        let mut read = PointRead {
            point,
            measured: false,
            reference: None,
            views: Vec::with_capacity(rows.len()),
            not_judged: self.not_judged_rows(i, &rows),
        };
        if rows.is_empty() {
            return Ok(read);
        }
        let reference = set.reference_observation_row(p);
        for &row in &rows {
            let image = set.tracks[row].image_index;
            let (Some(view), Some(record)) = (
                self.views[image as usize].as_ref(),
                self.records[image as usize].as_ref(),
            ) else {
                continue;
            };
            let view = self.read_view(patch, p, row, view, record, progress)?;
            read.measured |= view.base.is_some();
            if reference == Some(row) {
                read.reference = Some(read.views.len());
            }
            read.views.push(view);
        }
        Ok(read)
    }

    fn read_view(
        &self,
        patch: &OrientedPatch,
        p: usize,
        row: usize,
        view: &ProjectedImage<'_>,
        record: &PhotographColourRecord,
        progress: &Progress<'_>,
    ) -> Result<View, ClearInconsistentColourError> {
        let set = &self.recon.point_set;
        let r = self.resolution;
        let image = set.tracks[row].image_index;
        let keypoint = Some([
            f64::from(self.keypoints[[row, 0]]),
            f64::from(self.keypoints[[row, 1]]),
        ]);
        // A measured point's view is read where the surface's geometry lets
        // the camera see it, not where its stored bits say.
        let surface = BitmapSurface::of_observation(set, p, row).map(|mut surface| {
            surface.visible = if patch.w == 0.0 {
                (0..r * r)
                    .map(|k| surface.heights.texel_height(k).is_some())
                    .collect()
            } else {
                stored_surface_seen_texels(
                    patch,
                    &surface.heights,
                    view.camera,
                    view.cam_from_world,
                )
            };
            surface
        });
        let tile = render_observation_tile(
            patch,
            surface.as_ref(),
            view,
            &mut ViewRegions::new(view.source, self.pool),
            keypoint,
            r,
            self.sampler,
            progress,
        )?;
        let positions = view_tile_sample_positions(
            patch,
            surface.as_ref().map(|surface| &surface.heights),
            view.camera,
            view.cam_from_world,
            keypoint,
            r,
        );
        let clipped = source_clipped_samples(view.source, &positions, tile.jacobian, progress)?;
        let common = tile_in_common_colour(&tile, &positions, record)
            .map_err(ClearInconsistentColourError::Model)?;
        let texels = r * r;
        let colour = tile.channels() >= 3;
        let mut read = vec![false; texels];
        let mut encoded = vec![[0.0_f32; 3]; texels];
        let mut slope2 = vec![1.0_f32; texels];
        for k in 0..texels {
            let (Some(position), true) = (positions[k], common.valid[k] && !clipped[k]) else {
                continue;
            };
            let (y, x) = (k / r, k % r);
            read[k] = true;
            encoded[k] = [0, 1, 2].map(|c| srgb_encode(common.linear_rgb[[y, x, c]]));
            // The slope of the encoded common colour against the stored
            // value, by a difference of two stored levels each way.
            let stored = [0, 1, 2].map(|c| tile.samples[[y, x, if colour { c } else { 0 }]]);
            let (hi, lo) = (
                stored.map(|s| s.saturating_add(2)),
                stored.map(|s| s.saturating_sub(2)),
            );
            let (e_hi, e_lo) = (
                record.to_common_linear(hi, position).map(srgb_encode),
                record.to_common_linear(lo, position).map(srgb_encode),
            );
            slope2[k] = (0..3)
                .map(|c| {
                    let span = f32::from(hi[c] - lo[c]).max(1.0);
                    ((e_hi[c] - e_lo[c]) / span).powi(2)
                })
                .sum::<f32>()
                / 3.0;
        }
        let direction = if patch.w == 0.0 {
            patch.normal()
        } else {
            let centre = view
                .cam_from_world
                .rotation
                .camera_center(&view.cam_from_world.translation);
            (centre - tile.patch_frame.center.coords)
                .try_normalize(0.0)
                .unwrap_or_else(|| patch.normal())
        };
        Ok(View {
            row,
            read,
            base: surface.map(|surface| surface.visible),
            encoded,
            slope2,
            scale: tile.jacobian.map_or(f32::NAN, |j| {
                (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs().sqrt() as f32
            }),
            direction: [direction.x, direction.y, direction.z],
            record_variance: self.record_variances[image as usize],
        })
    }
}

/// One judged view of a point.
struct JudgedView {
    row: usize,
    decision: ColourDecision,
    read_texels: u32,
    flagged_texels: u32,
    direction: Option<ColourDirection>,
    /// The visibility row the view holds after the step, for a view of a
    /// measured point that keeps its observation.
    bits: Option<Vec<bool>>,
}

/// One point as judged.
struct JudgedPoint {
    views: Vec<JudgedView>,
    not_judged: Vec<(usize, NotJudgedReason)>,
}

/// Apply the rule to one point and decide each of its views.
fn judge_point(
    point: &PointRead,
    r: usize,
    model: &ErrorModel,
    bar: f32,
    min_region: usize,
    options: &ClearInconsistentColourOptions,
) -> JudgedPoint {
    let mut judged = JudgedPoint {
        views: Vec::with_capacity(point.views.len()),
        not_judged: point.not_judged.clone(),
    };
    if point.views.len() < 2 {
        for view in &point.views {
            judged
                .not_judged
                .push((view.row, NotJudgedReason::TooFewCalibratedViews));
        }
        return judged;
    }
    let views = point.view_refs();
    let mut flagged = flag_point(&views, r, model, bar, min_region);
    if let (2, Some(reference)) = (views.len(), point.reference) {
        // With two views nothing says which one differs. Every flagged
        // texel goes to the view that is not the reference, which leaves
        // the stored bitmap whole.
        let other = 1 - reference;
        for t in 0..r * r {
            if flagged.flag[reference][t] {
                flagged.flag[reference][t] = false;
                flagged.flag[other][t] = true;
                if !flagged.compared[other].ok[t] {
                    // The other view was not compared here in the last
                    // pass, the reference's texel being out of its
                    // consensus: its difference is the reference's,
                    // reversed.
                    flagged.compared[other].ok[t] = true;
                    flagged.compared[other].level[t] = -flagged.compared[reference].level[t];
                }
            }
        }
    }
    let limit = if point.measured {
        options.max_flagged_share_surface
    } else {
        options.max_flagged_share_flat
    };
    for (j, view) in point.views.iter().enumerate() {
        let compared = &flagged.compared[j];
        let read = compared.ok.iter().filter(|&&ok| ok).count();
        if read == 0 {
            judged
                .not_judged
                .push((view.row, NotJudgedReason::NoTexelRead));
            continue;
        }
        let flags = &flagged.flag[j];
        let count = flags.iter().filter(|&&f| f).count();
        let direction = (count > 0).then(|| {
            let mean = (flags.iter().zip(&compared.level))
                .filter(|(&f, _)| f)
                .map(|(_, &z)| z)
                .sum::<f32>()
                / count as f32;
            if mean > DIRECTION_LEVEL_SIGMAS {
                ColourDirection::Brighter
            } else if mean < -DIRECTION_LEVEL_SIGMAS {
                ColourDirection::Darker
            } else {
                ColourDirection::Chroma
            }
        });
        let share = count as f32 / read as f32;
        let decision = if count == 0 {
            ColourDecision::Clean
        } else if share > limit {
            ColourDecision::Retired
        } else if point.measured {
            ColourDecision::Cleared
        } else {
            ColourDecision::KeptWhole
        };
        let bits = match (&view.base, decision) {
            (Some(base), ColourDecision::Clean | ColourDecision::Cleared) => Some(
                (base.iter().zip(flags))
                    .map(|(&base, &flagged)| base && !flagged)
                    .collect(),
            ),
            _ => None,
        };
        judged.views.push(JudgedView {
            row: view.row,
            decision,
            read_texels: read as u32,
            flagged_texels: count as u32,
            direction,
            bits,
        });
    }
    judged
}

/// For each point whose reference view has a flagged texel, the reference it
/// has after the step: the reference-view rule's choice among its judged
/// views that keep their observation and have no flagged texel; the least
/// flagged of them where every one has some; the rule's choice among the
/// views not judged where every judged view was retired. `out` holds the
/// bits the step wrote and still every observation.
fn choose_references(
    context: &Context<'_>,
    out: &SfmrReconstruction,
    observations: &[ObservationColourDecision],
    retired: &[bool],
    progress: &Progress<'_>,
) -> Result<Vec<ReferenceChange>, ClearInconsistentColourError> {
    let set = &out.point_set;
    if set.reference_observations.is_none() {
        return Ok(Vec::new());
    }
    let wanted: Vec<usize> = (0..context.cloud.patches.len())
        .filter(|&i| {
            let p = context.cloud.point_indexes[i] as usize;
            p < set.points.len()
                && set
                    .reference_observation_row(p)
                    .is_some_and(|row| observations[row].flagged_texels > 0)
        })
        .collect();
    let sampler = (set.observation_readings.as_ref())
        .map_or(KeypointSubpixelParams::default().sampler, |readings| {
            sampler_of_options(&readings.options)
        });
    let changes: Vec<Result<ReferenceChange, ClearInconsistentColourError>> = wanted
        .par_iter()
        .map(|&i| {
            progress.check_cancel()?;
            let p = context.cloud.point_indexes[i] as usize;
            let rows = set.observation_offsets[p]..set.observation_offsets[p + 1];
            let reference = set.reference_observation_row(p).ok_or_else(|| {
                ClearInconsistentColourError::Reconstruction("no reference".into())
            })?;
            let mut change = ReferenceChange {
                point: p as u32,
                from_image: set.tracks[reference].image_index,
                from_flagged_share: observations[reference].flagged_share(),
                to_image: None,
                outcome: ReferenceOutcome::NoReference,
            };
            let left: Vec<usize> = rows.clone().filter(|&row| !retired[row]).collect();
            if left.len() < 2 {
                // The point is dropped, or was already under two views.
                if left.len() == rows.len() {
                    change.to_image = Some(change.from_image);
                    change.outcome = ReferenceOutcome::Kept;
                }
                return Ok(change);
            }
            let judged =
                |row: &usize| !matches!(observations[*row].decision, ColourDecision::NotJudged(_));
            let unflagged: Vec<usize> = (left.iter().copied())
                .filter(|row| judged(row) && observations[*row].flagged_texels == 0)
                .collect();
            let any_judged = left.iter().any(judged);
            let (candidates, outcome) = if !unflagged.is_empty() {
                (unflagged, ReferenceOutcome::ReplacedByUnflagged)
            } else if any_judged {
                // Every judged view left is flagged: the least flagged.
                let least = (left.iter().copied().filter(judged))
                    .min_by(|a, b| {
                        (observations[*a].flagged_share())
                            .total_cmp(&observations[*b].flagged_share())
                            .then(a.cmp(b))
                    })
                    .unwrap_or(reference);
                change.to_image = Some(set.tracks[least].image_index);
                change.outcome = if least == reference {
                    ReferenceOutcome::Kept
                } else {
                    ReferenceOutcome::ReplacedByLeastFlagged
                };
                return Ok(change);
            } else {
                (left.clone(), ReferenceOutcome::ReplacedByNotJudged)
            };
            let chosen = if candidates.len() == 1 {
                Some(candidates[0])
            } else {
                context
                    .rule_reference(out, i, &candidates, sampler, progress)?
                    .map(|k| candidates[k])
            };
            match chosen {
                Some(row) => {
                    change.to_image = Some(set.tracks[row].image_index);
                    change.outcome = outcome;
                }
                None if !retired[reference] => {
                    change.to_image = Some(change.from_image);
                    change.outcome = ReferenceOutcome::Kept;
                }
                None => {}
            }
            Ok(change)
        })
        .collect();
    changes.into_iter().collect()
}

impl Context<'_> {
    /// The reference-view rule's choice among the rows `candidates` of the
    /// cloud's point `i`, as an index into them, rendered through the
    /// surfaces and bits `out` holds. `None` where the rule finds no
    /// eligible view, or a candidate's image has no photograph.
    fn rule_reference(
        &self,
        out: &SfmrReconstruction,
        i: usize,
        candidates: &[usize],
        sampler: SamplerChoice,
        progress: &Progress<'_>,
    ) -> Result<Option<usize>, ClearInconsistentColourError> {
        let patch = &self.cloud.patches[i];
        let p = self.cloud.point_indexes[i] as usize;
        let set = &out.point_set;
        let mut views: Vec<ProjectedImage<'_>> = Vec::with_capacity(candidates.len());
        for &row in candidates {
            let Some(view) = self.views[set.tracks[row].image_index as usize] else {
                return Ok(None);
            };
            views.push(view);
        }
        let mut patch_views: Vec<(u32, ViewRegions<'_>)> = (views.iter().enumerate())
            .map(|(k, view)| (k as u32, ViewRegions::new(view.source, self.pool)))
            .collect();
        let keypoints: Vec<Option<[f64; 2]>> = candidates
            .iter()
            .map(|&row| {
                Some([
                    f64::from(self.keypoints[[row, 0]]),
                    f64::from(self.keypoints[[row, 1]]),
                ])
            })
            .collect();
        let surfaces: Vec<Option<BitmapSurface>> = candidates
            .iter()
            .map(|&row| BitmapSurface::of_observation(set, p, row))
            .collect();
        let render = render_reference(
            patch,
            &views,
            &mut patch_views,
            &keypoints,
            |k| surfaces[k].as_ref(),
            self.resolution as u32,
            sampler,
            &ReferenceViewOptions::default(),
            progress,
        )
        .map_err(|e| match e {
            crate::patch::PatchKernelError::Photograph(e) => e.into(),
            e => ClearInconsistentColourError::Reconstruction(e.to_string()),
        })?;
        Ok(render.reading.choice.reference)
    }
}

/// The visibility bits observation `row` of `recon` holds, one flag per
/// texel, where `recon` holds patch surfaces.
#[cfg(test)]
fn stored_bits(recon: &SfmrReconstruction, row: usize) -> Option<Vec<bool>> {
    let surface = recon.point_set.patch_surface()?;
    let texels = surface.resolution * surface.resolution;
    let bits: Vec<u8> = surface.visibility_y_x_bits.row(row).to_vec();
    Some(sfmtool_sfmr_format::unpack_visibility_bits(&bits, texels))
}
