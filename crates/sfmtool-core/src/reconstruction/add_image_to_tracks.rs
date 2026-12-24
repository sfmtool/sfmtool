// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Adding one image's observations to the tracks it can see.
//!
//! After an image has been given a pose it did not have (by *Resect Image*, or
//! by hand), it still observes only the tracks it observed before. This asks,
//! of every point the image does not observe, whether the image sees the point,
//! where, and whether what it sees there agrees with the point's other
//! observations; and it adds the observations that pass. The existing
//! observations are the reference and do not move, and neither does anything
//! else: no point, no frame, no bitmap, no camera. Nothing is re-triangulated or
//! adjusted.
//!
//! The kernels are the localizer's, and like every kernel that places a view
//! they align the image to the point's reference render: the point's stored
//! bitmap, or the render of its reference observation at its keypoint
//! ([`TrackReferences`]). The image is searched once against it, optionally
//! refined to sub-pixel against the same template
//! ([`refine_view_against_reference`]), and scored; the existing observations'
//! scores against the same template set the bars it is judged by. See
//! `specs/core/reconstruction/add-image-to-tracks.md` for the design, and
//! `scripts/add_image_to_tracks/README.md` for the evaluation that chose the
//! default rule.

use std::collections::HashMap;

use nalgebra::Point3;
use ndarray::Array2;
use rayon::prelude::*;

use sfmtool_sfmr_format::ContentHash;

use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::camera::{PhotographReadError, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::numeric::median_in_place;
use crate::patch::cloud::{split_halfvec, OrientedPatch};
use crate::patch::keypoint_localize::{
    project_unclipped, KeypointLocalizeParams, LocalizeError, NoTemplate, TemplateKind,
    TrackReferences,
};
use crate::patch::keypoint_subpixel::{
    refine_view_against_reference, KeypointSubpixelParams, ReferenceTemplate,
};
use crate::patch::normal_refine::{ProjectedImage, TileRender};
use crate::patch::observation_reading::{observation_reading, view_tile_ellipse, zoom_of_jacobian};
use crate::patch::self_similarity::SelfSimilarityEllipse;
use crate::patch::stored_bitmap::{
    bitmap_from_tile, bitmap_planes, render_observation_tile, stored_bitmap_planes, BitmapScorer,
    BitmapSurface,
};
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::progress_info;
use crate::reconstruction::data::{
    observation_confidence_byte, observation_reading_options, ObservationReading,
    ObservationReadingOptions, ObservationReadings, ObservationSource, SfmrReconstruction,
    TrackObservation,
};

/// The scale factor from a median absolute deviation to a normal standard
/// deviation.
const MAD_TO_SIGMA: f64 = 1.4826;

/// Which statistic of a set of references' ZNCCs against the template sets a
/// bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BasisStatistic {
    /// The smallest: the new view must agree at least as well as the worst
    /// existing one.
    Min,
    /// The median minus `k` times the scaled median absolute deviation.
    MedianMinusMad {
        /// How many scaled deviations below the median the bar sits.
        k: f64,
    },
    /// A fraction of the median.
    FractionOfMedian {
        /// The fraction.
        fraction: f64,
    },
}

impl BasisStatistic {
    /// The bar this statistic sets over `values` (`NaN` when empty).
    pub fn bar(&self, values: &[f64]) -> f64 {
        let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return f64::NAN;
        }
        match *self {
            BasisStatistic::Min => v.iter().copied().fold(f64::INFINITY, f64::min),
            BasisStatistic::MedianMinusMad { k } => {
                let med = median_in_place(&mut v);
                let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
                let mad = median_in_place(&mut dev);
                med - k * MAD_TO_SIGMA * mad
            }
            BasisStatistic::FractionOfMedian { fraction } => fraction * median_in_place(&mut v),
        }
    }
}

/// Which of the new view's two pairwise ZNCCs a two-reference track judges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairStatistic {
    /// The smaller: the new view must agree with both references.
    Min,
    /// Their mean.
    Mean,
    /// The larger: the new view must agree with one of them.
    Max,
}

/// The rule for a track with exactly two references: a statistic of the new
/// view's ZNCC against each reference must reach `factor` times the ZNCC
/// between the two references.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairRule {
    /// Which of the new view's two pairwise ZNCCs is judged.
    pub statistic: PairStatistic,
    /// The multiple of the references' own pairwise ZNCC it must reach.
    pub factor: f64,
}

/// How a candidate's photometric agreement is judged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AcceptRule {
    /// Accept at or above [`AddImageToTracksOptions::min_zncc`] and nothing
    /// else.
    FixedZncc,
    /// The point's own references set the bar: with three or more, a statistic
    /// of their ZNCCs against the template, the reference observation's left
    /// out ([`CandidateReport::bar_zncc`]); with two, the pair rule.
    TrackBasis {
        /// The statistic over the references' ZNCCs against the template.
        statistic: BasisStatistic,
        /// The rule for exactly two references.
        pair: PairRule,
    },
    /// One bar for the whole call: the statistic over the ZNCCs against the
    /// template of every reference but the reference observation, of every
    /// candidate point that reached the verdict.
    PooledBasis {
        /// The statistic over the pooled references' ZNCCs.
        statistic: BasisStatistic,
    },
    /// Accept a candidate that reaches either bar: the pooled one, or the one
    /// its own track sets. A track whose references agree less well with each
    /// other than the image's tracks do on the whole sets a lower bar of its
    /// own, and a sighting as good as its references is not refused for being
    /// on a harder surface than the rest.
    PooledOrTrack {
        /// The statistic over the pooled references' ZNCCs.
        pooled: BasisStatistic,
        /// The statistic over three or more references' ZNCCs.
        track: BasisStatistic,
        /// The rule for exactly two references.
        pair: PairRule,
    },
}

/// How far from the point's projection a keypoint may land.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PositionGate {
    /// No positional gate.
    Off,
    /// At most this many source pixels.
    MaxPx(f64),
    /// Derived from the call's own photometrically accepted candidates: at most
    /// their median offset plus `k` scaled median absolute deviations, and
    /// never less than `floor_px`. With fewer than three such candidates no
    /// bound is derived and none is applied.
    ImageMad {
        /// How many scaled deviations above the median the bound sits.
        k: f64,
        /// The smallest bound, in source pixels.
        floor_px: f64,
    },
}

/// What the new view is searched against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateSource {
    /// The bitmap the point would store, rendered from its references at their
    /// keypoints: its reference observation's render (the stored
    /// `reference_observations` entry, or the reference-view rule's pick where
    /// it has none).
    Rendered,
    /// The point's stored patch bitmap, where the value has one for it; the
    /// rendered template where it does not.
    StoredBitmap,
}

/// The rules one call judges each candidate by.
#[derive(Debug, Clone)]
pub struct AddImageToTracksOptions {
    /// The photometric rule.
    pub rule: AcceptRule,
    /// A ZNCC floor every rule applies to the new view's ZNCC against the
    /// template, and the whole of [`AcceptRule::FixedZncc`]. `0` or below
    /// disables it for the other rules.
    pub min_zncc: f64,
    /// The positional gate.
    pub position_gate: PositionGate,
    /// What the new view is searched against.
    pub template: TemplateSource,
    /// Refuse a finite point whose patch plane has the new camera on the other
    /// side from the majority of the cameras that observe it.
    pub require_facing: bool,
    /// Refine the searched keypoint to sub-pixel against the template.
    pub subpixel: bool,
    /// Where the search window's highest peak is on its edge, take the local
    /// maximum an ascent from the projection reaches instead, when that one is
    /// inside the window. See [`TrackReferences::search`].
    pub ascend_on_edge: bool,
    /// Two keypoints in the new image closer than this, in source pixels, are
    /// one place: of two accepted candidates the one with the lower ZNCC is
    /// refused, and a candidate this close to an observation the image already
    /// has is refused. `0` disables it.
    pub min_keypoint_separation_px: f64,
    /// The localizer's grid, window, sampler, search radius (`search`,
    /// patch-grid px), grazing cutoff (`min_grazing_cos`) and member
    /// self-similarity gate (`max_member_zncc_self_similarity_radius`, `0`
    /// disables it). Its per-view drop gates are not read.
    pub localize: KeypointLocalizeParams,
    /// The sub-pixel solve's step and convergence settings; its grid, window
    /// and sampler are taken from [`Self::localize`].
    pub refine: KeypointSubpixelParams,
}

/// The defaults are the rule and gate the leave-one-image-out evaluation chose
/// (see the spec, "Why the default is what it is"): a candidate passes when it
/// reaches either the image's pooled bar (the median minus two scaled
/// deviations of every candidate's references' ZNCCs against the template) or its own
/// track's bar (0.9 of its references' median, or the pair rule at 0.9 for two
/// references); and its keypoint must lie within the median plus three scaled
/// deviations of the accepted keypoints' distances from their projections,
/// never less than one pixel. Every bar is read off the call's own data.
impl Default for AddImageToTracksOptions {
    fn default() -> Self {
        Self {
            rule: AcceptRule::PooledOrTrack {
                pooled: BasisStatistic::MedianMinusMad { k: 2.0 },
                track: BasisStatistic::FractionOfMedian { fraction: 0.9 },
                pair: PairRule {
                    statistic: PairStatistic::Mean,
                    factor: 0.9,
                },
            },
            min_zncc: 0.5,
            position_gate: PositionGate::ImageMad {
                k: 3.0,
                floor_px: 1.0,
            },
            template: TemplateSource::Rendered,
            require_facing: true,
            subpixel: true,
            ascend_on_edge: false,
            min_keypoint_separation_px: 1.0,
            localize: KeypointLocalizeParams::default(),
            refine: KeypointSubpixelParams::default(),
        }
    }
}

/// Why a candidate point was not added.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// The point carries no patch frame.
    NoPatch,
    /// The point projects behind the camera or outside the frame.
    NotInFrame,
    /// The new view's ray is near-parallel to the patch plane.
    Grazing,
    /// The new camera is on the other side of the patch plane from the cameras
    /// that observe the point.
    BackFacing,
    /// Fewer than two existing observations render in frame in a decoded image,
    /// no channel is textured in all of them, or the reference observation's
    /// render is flat.
    TooFewReferences,
    /// The point has no stored bitmap or reference observation to use, and the
    /// reference-view rule finds no eligible view among the existing
    /// observations, so there is no template.
    NoReferenceView,
    /// The new view's own core pins no 2D position: its ZNCC self-similarity
    /// radius is over the localizer's member bar.
    Unlocalizable,
    /// No shift of the search window could be scored in frame.
    NoPeak,
    /// The correlation peak is on the edge of the searched window.
    PeakAtEdge,
    /// The final keypoint's core could not be rendered in frame, or its tile
    /// could not be read against the template (a `NaN` blur-matched score).
    Unscorable,
    /// The ZNCC is below [`AddImageToTracksOptions::min_zncc`].
    BelowFloor,
    /// The rule's bar was not reached.
    BelowBar,
    /// The keypoint is further from the projection than the positional gate
    /// allows.
    TooFar,
    /// Another keypoint of the image is at the same place.
    SharedKeypoint,
}

impl Refusal {
    /// The snake-case name a report and the binding spell it with.
    pub fn name(&self) -> &'static str {
        match self {
            Refusal::NoPatch => "no_patch",
            Refusal::NotInFrame => "not_in_frame",
            Refusal::Grazing => "grazing",
            Refusal::BackFacing => "back_facing",
            Refusal::TooFewReferences => "too_few_references",
            Refusal::NoReferenceView => "no_reference_view",
            Refusal::Unlocalizable => "unlocalizable",
            Refusal::NoPeak => "no_peak",
            Refusal::PeakAtEdge => "peak_at_edge",
            Refusal::Unscorable => "unscorable",
            Refusal::BelowFloor => "below_floor",
            Refusal::BelowBar => "below_bar",
            Refusal::TooFar => "too_far",
            Refusal::SharedKeypoint => "shared_keypoint",
        }
    }
}

/// What happened to one point the image did not observe.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateReport {
    /// The point's index, the same in the value that comes back.
    pub point: u32,
    /// `None` when the observation was added; the reason otherwise.
    pub refusal: Option<Refusal>,
    /// The point's projection into the image, source px.
    pub projection: Option<[f64; 2]>,
    /// The images of the references (the point's existing observations) that
    /// rendered.
    pub references: Vec<u32>,
    /// What the new view was aligned to and scored against. `None` before the
    /// template was settled.
    pub template: Option<TemplateKind>,
    /// The position in [`Self::references`] of the point's reference
    /// observation (see [`TrackReferences::reference`]), whose score no bar
    /// reads.
    pub reference_observation: Option<usize>,
    /// Per reference, its blur-matched score against the template at its own
    /// keypoint, read as the bench reads a row against the stored bitmap;
    /// `1.0` for the reference observation where the template is its render.
    /// The scores the track and pooled bars are set from. Empty for a
    /// candidate refused before its new view was scored, so `reference_zncc`
    /// holds blur-matched scores only; the plain pairwise
    /// [`Self::reference_pair_zncc`] remains.
    pub reference_zncc: Vec<f64>,
    /// The references' pairwise ZNCCs, row-major `n × n`, as the search reads
    /// them (plain): what the pair rule reads.
    pub reference_pair_zncc: Vec<f64>,
    /// The keypoint the search found, before any sub-pixel step.
    pub search_keypoint: Option<[f64; 2]>,
    /// The final keypoint.
    pub keypoint: Option<[f64; 2]>,
    /// The final keypoint's distance from the projection, source px.
    pub offset_px: f64,
    /// The ZNCC self-similarity radius of the new view's core at the
    /// projection, patch-grid px: the number the member gate judges.
    pub zncc_self_similarity_radius: f64,
    /// The ZNCC at the search's integer peak.
    pub peak_zncc: f64,
    /// The new view's blur-matched score against the template at the final
    /// keypoint, read as the bench reads a row against the stored bitmap: the
    /// score the bars and the floor judge, and the one written as the new
    /// observation's `observation_confidence`.
    pub zncc: f64,
    /// The new view's ZNCC against each reference, at the final keypoint, as
    /// the search reads it (plain): what the pair rule reads.
    pub pair_zncc: Vec<f64>,
    /// The number the rule compared with [`Self::bar`]: the ZNCC, or for a
    /// two-reference track under [`AcceptRule::TrackBasis`] the pair
    /// statistic.
    pub judged: f64,
    /// The bar the rule set.
    pub bar: f64,
    /// The new view's readings on its tile at the final keypoint, as an
    /// accepted candidate's observation stores them: the tile rendered on the
    /// stored bitmaps' grid where the value has a bitmap column (else the
    /// localizer's), its self-similarity ellipse, viewing angle, tilt
    /// direction and zoom, and its plain and blur-matched scores against the
    /// point's stored bitmap whichever template the search read, `NaN` where
    /// the point has none. [`ObservationReading::NOT_MEASURED`] until the
    /// score is read.
    pub reading: ObservationReading,
    /// The options [`Self::reading`] was taken under: the resolution the
    /// tile was rendered at, the localizer's sampler and the window its
    /// scores were read over. `None` until the score is read.
    pub reading_options: Option<ObservationReadingOptions>,
}

impl CandidateReport {
    /// A report for `point` with nothing measured yet: no refusal, empty
    /// lists and `NaN` numbers.
    pub fn new(point: u32) -> Self {
        Self {
            point,
            refusal: None,
            projection: None,
            references: Vec::new(),
            template: None,
            reference_observation: None,
            reference_zncc: Vec::new(),
            reference_pair_zncc: Vec::new(),
            search_keypoint: None,
            keypoint: None,
            offset_px: f64::NAN,
            zncc_self_similarity_radius: f64::NAN,
            peak_zncc: f64::NAN,
            zncc: f64::NAN,
            pair_zncc: Vec::new(),
            judged: f64::NAN,
            bar: f64::NAN,
            reading: ObservationReading::NOT_MEASURED,
            reading_options: None,
        }
    }

    /// The references' ZNCCs a bar reads: [`Self::reference_zncc`] without
    /// the reference observation's, which is the template or what it was
    /// rendered from.
    pub fn bar_zncc(&self) -> impl Iterator<Item = f64> + '_ {
        self.reference_zncc
            .iter()
            .enumerate()
            .filter(|&(v, _)| Some(v) != self.reference_observation)
            .map(|(_, &z)| z)
    }
}

/// What one call did.
#[derive(Debug, Clone, PartialEq)]
pub struct AddImageToTracksReport {
    /// The image.
    pub image: usize,
    /// One entry per point the image did not observe, in point order.
    pub candidates: Vec<CandidateReport>,
    /// How many observations were added.
    pub accepted: usize,
    /// Observations before the call.
    pub observations_before: usize,
    /// Observations after it.
    pub observations_after: usize,
    /// The bar [`AcceptRule::PooledBasis`] set, when it was the rule.
    pub pooled_bar: Option<f64>,
    /// The bound [`PositionGate`] applied, in source pixels, when there was
    /// one.
    pub position_bound_px: Option<f64>,
}

impl AddImageToTracksReport {
    /// How many candidates each refusal took, in the order of first
    /// appearance.
    pub fn refusal_counts(&self) -> Vec<(Refusal, usize)> {
        let mut out: Vec<(Refusal, usize)> = Vec::new();
        for c in &self.candidates {
            if let Some(r) = c.refusal {
                match out.iter_mut().find(|(k, _)| *k == r) {
                    Some(slot) => slot.1 += 1,
                    None => out.push((r, 1)),
                }
            }
        }
        out
    }
}

/// Why a call produced nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum AddImageToTracksError {
    /// The image index is not one of the value's images.
    NoSuchImage {
        /// The index asked for.
        image: usize,
        /// How many images the value has.
        image_count: usize,
    },
    /// The image carries no pose.
    Unposed(usize),
    /// Fewer photographs were supplied than the value has images.
    PhotographsMissing {
        /// How many were supplied.
        got: usize,
        /// How many the value has.
        expected: usize,
    },
    /// The image's own photograph was not supplied.
    NoTargetImage(usize),
    /// The value's observations are `.sift` feature indexes, and an added
    /// observation has no feature to name.
    NotEmbeddedPatches,
    /// The value carries no patch frames.
    NoPatchFrames,
    /// The value carries no `keypoints_xy` column, the pixel of each of its
    /// observations, which every `embedded_patches` value must.
    NoKeypoints,
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The caller asked the call to stop.
    Cancelled,
}

impl std::fmt::Display for AddImageToTracksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchImage { image, image_count } => write!(
                f,
                "image {image} is not one of this reconstruction's {image_count} images"
            ),
            Self::Unposed(image) => write!(f, "image {image} has no pose to project into"),
            Self::PhotographsMissing { got, expected } => write!(
                f,
                "{got} images were supplied and the reconstruction has {expected}"
            ),
            Self::NoTargetImage(image) => {
                write!(f, "image {image}'s own photograph was not supplied")
            }
            Self::NotEmbeddedPatches => write!(
                f,
                "this reconstruction's observations are .sift feature indexes, and an added \
                 observation has no feature to name; convert it to embedded patches first"
            ),
            Self::NoPatchFrames => write!(
                f,
                "adding an image to tracks needs a patch frame per point, and this \
                 reconstruction carries none"
            ),
            Self::NoKeypoints => write!(
                f,
                "this embedded_patches reconstruction carries no keypoints_xy column, the \
                 pixel of each of its observations"
            ),
            Self::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            Self::Cancelled => write!(f, "the call was cancelled before it had an answer"),
        }
    }
}

impl std::error::Error for AddImageToTracksError {}

impl From<Cancelled> for AddImageToTracksError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// A cancelled read is the call's own [`AddImageToTracksError::Cancelled`].
impl From<PhotographReadError> for AddImageToTracksError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// Add observations of `image` to the points of `recon` it does not observe,
/// where it sees them and its view agrees with theirs.
///
/// `photographs` holds one entry per image of `recon`: its photograph, or
/// `None` for one not to hand. The target's own must be there. An image
/// without one is left out of every reference set, so a point whose
/// observations are mostly in images not supplied is refused for too few
/// references rather than failing the call. Poses and cameras are read from
/// `recon`.
///
/// Every point the image does not observe is reported, with its outcome and
/// the numbers it was judged on (see [`CandidateReport`]). The accepted
/// observations are written with their keypoint and, where the value has the
/// column, their ZNCC in `observation_confidence` on the bench commit's byte
/// scale, raised to `1` because `0` means unmeasured. A point that gains an
/// observation has its RMS reprojection error computed again over its whole
/// track, the new keypoint included. Nothing else changes: every point keeps
/// its index, position, frame, bitmap, colour and constraint, and every
/// existing observation is untouched.
///
/// The photographs are read through `pool`, the region pool the caller made
/// for this call, with one [`ViewRegions`] per view of the candidate being
/// measured. A read that fails fails the call with
/// [`AddImageToTracksError::Photograph`], the first in candidate order.
///
/// `progress` names the measuring and the write-back and is how the call is
/// asked to stop; a stopped call returns [`AddImageToTracksError::Cancelled`].
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::camera::sampler::RegionPool;
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::add_image_to_tracks::{
///     add_image_to_tracks, AddImageToTracksOptions,
/// };
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     photographs: &[Option<&sfmtool_core::camera::TiledPhotograph>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = add_image_to_tracks(
///     recon,
///     3,
///     photographs,
///     &RegionPool::for_kernel_call(),
///     &AddImageToTracksOptions::default(),
///     &Progress::none(),
/// )?;
/// println!("{} of {} candidates added", report.accepted, report.candidates.len());
/// # let _ = next;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`AddImageToTracksError`] states which precondition did not hold, or that
/// the call was cancelled.
pub fn add_image_to_tracks(
    recon: &SfmrReconstruction,
    image: usize,
    photographs: &[Option<&TiledPhotograph>],
    pool: &RegionPool,
    options: &AddImageToTracksOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, AddImageToTracksReport), AddImageToTracksError> {
    let image_set = &recon.image_set;
    let image_count = image_set.images.len();
    if image >= image_count {
        return Err(AddImageToTracksError::NoSuchImage { image, image_count });
    }
    if photographs.len() < image_count {
        return Err(AddImageToTracksError::PhotographsMissing {
            got: photographs.len(),
            expected: image_count,
        });
    }
    let target = &image_set.images[image];
    if !target.is_posed() {
        return Err(AddImageToTracksError::Unposed(image));
    }
    if photographs[image].is_none() {
        return Err(AddImageToTracksError::NoTargetImage(image));
    }
    if let ObservationSource::SiftFiles { .. } = &recon.point_set.observations {
        return Err(AddImageToTracksError::NotEmbeddedPatches);
    }
    let Some(keypoints) = recon.point_set.keypoints_xy.as_ref() else {
        return Err(AddImageToTracksError::NoKeypoints);
    };
    let (Some(u_col), Some(v_col)) = (
        recon.point_set.patch_u_halfvec_xyz.as_ref(),
        recon.point_set.patch_v_halfvec_xyz.as_ref(),
    ) else {
        return Err(AddImageToTracksError::NoPatchFrames);
    };
    progress.check_cancel()?;

    // One grid for every kernel: the stored bitmaps' where they are the
    // template, so a bitmap row and a rendered core are the same samples.
    let bitmaps = match options.template {
        TemplateSource::StoredBitmap => recon.point_set.patch_bitmaps_y_x_rgba.as_deref(),
        TemplateSource::Rendered => None,
    };
    let mut localize = options.localize.clone();
    if let Some(b) = bitmaps {
        localize.resolution = b.shape()[1] as u32;
    }
    let refine = KeypointSubpixelParams {
        resolution: localize.resolution,
        window: localize.window,
        sampler: localize.sampler,
        min_grazing_cos: localize.min_grazing_cos,
        ..options.refine.clone()
    };

    // Poses and intrinsics from the value, so a view can never disagree with
    // it: each image is read through its camera with its adjustment applied.
    let intrinsics = image_set.all_image_intrinsics();
    let poses: Vec<RigidTransform> = image_set
        .images
        .iter()
        .map(|im| {
            let q = im.quaternion_wxyz;
            let t = im.translation_xyz;
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect();
    let views: Vec<Option<ProjectedImage<'_>>> = (0..image_count)
        .map(|i| {
            let im = &image_set.images[i];
            let source = photographs[i]?;
            im.is_posed().then(|| ProjectedImage {
                camera: &intrinsics[i],
                cam_from_world: &poses[i],
                source,
            })
        })
        .collect();
    let centers: Vec<Point3<f64>> = poses
        .iter()
        .map(|p| p.inverse_translation_origin())
        .collect();

    let set = &recon.point_set;
    let candidates: Vec<u32> = (0..set.points.len() as u32)
        .filter(|&p| {
            !recon
                .observations_for_point(p as usize)
                .expect("p runs over the point set")
                .iter()
                .any(|o| o.image_index as usize == image)
        })
        .collect();

    // ---- Measure every candidate ----
    let measured = {
        let _phase = progress.phase("measure candidates");
        let counter = PatchCounter::new(candidates.len(), "points", progress);
        let ctx = Context {
            recon,
            image,
            keypoints,
            u_col,
            v_col,
            bitmaps,
            views: &views,
            pool,
            centers: &centers,
            localize: &localize,
            refine: &refine,
            options,
        };
        let out: Vec<Result<CandidateReport, PhotographReadError>> = candidates
            .par_iter()
            .map(|&p| {
                if progress.is_cancelled() {
                    return Ok(CandidateReport::new(p));
                }
                let report = ctx.measure(p, progress);
                counter.finished();
                report
            })
            .collect();
        progress.check_cancel()?;
        // The first read that failed, in candidate order, fails the call.
        out.into_iter()
            .collect::<Result<Vec<CandidateReport>, PhotographReadError>>()?
    };
    let mut candidates = measured;

    // ---- Judge ----
    let pooled_bar = match options.rule {
        AcceptRule::PooledBasis { statistic }
        | AcceptRule::PooledOrTrack {
            pooled: statistic, ..
        } => {
            let pool: Vec<f64> = candidates
                .iter()
                .filter(|c| c.refusal.is_none())
                .flat_map(|c| c.bar_zncc())
                .collect();
            Some(statistic.bar(&pool))
        }
        _ => None,
    };
    for c in candidates.iter_mut().filter(|c| c.refusal.is_none()) {
        judge(c, options, pooled_bar);
    }

    // ---- Where the keypoints landed ----
    let position_bound_px = match options.position_gate {
        PositionGate::Off => None,
        PositionGate::MaxPx(px) => Some(px),
        PositionGate::ImageMad { k, floor_px } => {
            let mut offsets: Vec<f64> = candidates
                .iter()
                .filter(|c| c.refusal.is_none())
                .map(|c| c.offset_px)
                .collect();
            (offsets.len() >= 3).then(|| {
                let med = median_in_place(&mut offsets);
                let mut dev: Vec<f64> = offsets.iter().map(|o| (o - med).abs()).collect();
                let mad = median_in_place(&mut dev);
                (med + k * MAD_TO_SIGMA * mad).max(floor_px)
            })
        }
    };
    if let Some(bound) = position_bound_px {
        for c in candidates.iter_mut().filter(|c| c.refusal.is_none()) {
            if c.offset_px.is_nan() || c.offset_px > bound {
                c.refusal = Some(Refusal::TooFar);
            }
        }
    }
    if options.min_keypoint_separation_px > 0.0 {
        separate(recon, image, keypoints, &mut candidates, options);
    }

    // ---- Write ----
    let accepted: Vec<Accepted> = candidates
        .iter()
        .filter(|c| c.refusal.is_none())
        .map(|c| Accepted {
            point: c.point,
            keypoint: c.keypoint.expect("an accepted candidate has a keypoint"),
            zncc: c.zncc,
            reading: c.reading,
            reading_options: c.reading_options,
        })
        .collect();
    let observations_before = set.tracks.len();
    let next = {
        let _phase = progress.phase("write back");
        insert_observations(recon, image as u32, &accepted)
    };
    let report = AddImageToTracksReport {
        image,
        accepted: accepted.len(),
        observations_before,
        observations_after: next.point_set.tracks.len(),
        candidates,
        pooled_bar,
        position_bound_px,
    };
    progress_info!(
        progress,
        "{} of {} candidate points added to image {}",
        report.accepted,
        report.candidates.len(),
        image
    );
    Ok((next, report))
}

/// What measuring one candidate reads.
struct Context<'a, 'v> {
    recon: &'a SfmrReconstruction,
    image: usize,
    keypoints: &'a Array2<f32>,
    u_col: &'a Array2<f32>,
    v_col: &'a Array2<f32>,
    bitmaps: Option<&'a ndarray::Array4<u8>>,
    views: &'a [Option<ProjectedImage<'v>>],
    /// The call's region pool, which every candidate's reads draw on.
    pool: &'a RegionPool,
    centers: &'a [Point3<f64>],
    localize: &'a KeypointLocalizeParams,
    refine: &'a KeypointSubpixelParams,
    options: &'a AddImageToTracksOptions,
}

impl Context<'_, '_> {
    /// Everything up to the verdict for point `p`: the visibility gates, the
    /// references and their template, the search, the sub-pixel step and the score.
    /// Each of the point's views is read through one [`ViewRegions`], which
    /// every read of it shares; a read that fails is returned as its error.
    fn measure(
        &self,
        p: u32,
        progress: &Progress<'_>,
    ) -> Result<CandidateReport, PhotographReadError> {
        let mut out = CandidateReport::new(p);
        let pi = p as usize;
        let point = &self.recon.point_set.points[pi];
        let row = |a: &Array2<f32>| [a[[pi, 0]], a[[pi, 1]], a[[pi, 2]]];
        let (u, hu) = split_halfvec(row(self.u_col));
        let (v, hv) = split_halfvec(row(self.v_col));
        if !(hu > 0.0 && hv > 0.0) {
            out.refusal = Some(Refusal::NoPatch);
            return Ok(out);
        }
        let mut patch = OrientedPatch::new(point.position, u, v, [hu, hv]);
        patch.w = if point.is_at_infinity() { 0.0 } else { 1.0 };

        let target = self.views[self.image].expect("the target's view was checked");
        let in_frame = |(x, y): (f64, f64)| {
            (x >= 0.0
                && y >= 0.0
                && x < f64::from(target.camera.width)
                && y < f64::from(target.camera.height))
            .then_some([x, y])
        };
        let Some(proj) = project_unclipped(&target, &patch.center, patch.w).and_then(in_frame)
        else {
            out.refusal = Some(Refusal::NotInFrame);
            return Ok(out);
        };
        out.projection = Some(proj);

        // Grazing and facing, on the plane through the point.
        let normal = patch.normal();
        let observations = self
            .recon
            .observations_for_point(pi)
            .expect("the point was read above, so its index is in range");
        if patch.w != 0.0 {
            let c_t = self.centers[self.image];
            let d = patch.center - c_t;
            let cos = if d.norm() > 1e-12 {
                (d.dot(&normal) / d.norm()).abs()
            } else {
                0.0
            };
            if cos < self.localize.min_grazing_cos {
                out.refusal = Some(Refusal::Grazing);
                return Ok(out);
            }
            if self.options.require_facing {
                let side = |c: &Point3<f64>| (c - patch.center).dot(&normal).signum();
                let vote: f64 = observations
                    .iter()
                    .map(|o| side(&self.centers[o.image_index as usize]))
                    .sum();
                if vote != 0.0 && side(&c_t) != vote.signum() {
                    out.refusal = Some(Refusal::BackFacing);
                    return Ok(out);
                }
            }
        }

        // The references: every existing observation in a decoded, posed image.
        // Local view 0 is the target; the references follow.
        let set = &self.recon.point_set;
        let start = set.observation_offsets[pi];
        let stored_reference = set
            .reference_observations
            .as_ref()
            .and_then(|r| usize::try_from(r[pi]).ok());
        // A measured point's surface, where the reconstruction holds it at the
        // kernels' grid: each reference's as its observation sees it, and the
        // new view's with the default visibility row a new observation gets.
        let r = self.localize.resolution as usize;
        let mut local: Vec<ProjectedImage<'_>> = vec![target];
        let mut local_images: Vec<u32> = Vec::new();
        let mut ref_keypoints: Vec<[f64; 2]> = Vec::new();
        let mut ref_surfaces: Vec<Option<BitmapSurface>> = Vec::new();
        let mut reference = None;
        for (k, o) in observations.iter().enumerate() {
            if let Some(view) = self.views[o.image_index as usize] {
                if stored_reference == Some(k) {
                    reference = Some(local_images.len());
                }
                local.push(view);
                local_images.push(o.image_index);
                let row = start + k;
                ref_keypoints.push([
                    f64::from(self.keypoints[[row, 0]]),
                    f64::from(self.keypoints[[row, 1]]),
                ]);
                ref_surfaces.push(BitmapSurface::of_point(set, pi, row, r));
            }
        }
        let target_surface = set
            .patch_surface()
            .filter(|s| s.resolution == r)
            .and_then(|_| BitmapSurface::of_new_observation(set, pi));
        let local_refs: Vec<u32> = (1..local.len() as u32).collect();
        // One view's regions per local view, the target first.
        let mut regions: Vec<ViewRegions<'_>> = local
            .iter()
            .map(|view| ViewRegions::new(view.source, self.pool))
            .collect();
        // The stored bitmap's row, where it is the template. A row with no
        // texture (a point the file stores no bitmap for) leaves the rendered
        // template in its place.
        let bitmap_row = self.bitmaps.map(|b| b.index_axis(ndarray::Axis(0), pi));
        let mut reference_views: Vec<(u32, &mut ViewRegions<'_>)> = local_refs
            .iter()
            .copied()
            .zip(regions[1..].iter_mut())
            .collect();
        let references = match TrackReferences::build(
            &patch,
            &local,
            &mut reference_views,
            &ref_keypoints,
            reference,
            bitmap_row.as_ref().and_then(|r| r.as_slice()),
            |k| ref_surfaces[k].as_ref(),
            self.localize,
            progress,
        )
        .map_err(|e| {
            e.expect_photograph(
                "the references are the local views after the target, one keypoint each",
            )
        })? {
            Ok(references) => references,
            Err(NoTemplate::TooFewReferences) => {
                out.refusal = Some(Refusal::TooFewReferences);
                return Ok(out);
            }
            Err(NoTemplate::NoReferenceView) => {
                out.refusal = Some(Refusal::NoReferenceView);
                return Ok(out);
            }
        };
        out.references = references
            .references
            .iter()
            .map(|&l| local_images[l as usize - 1])
            .collect();
        out.template = Some(references.template_kind);
        out.reference_observation = references.reference;
        out.reference_pair_zncc = references.pair_zncc.clone();

        // The search, from the projection.
        let search = match references.search(
            &patch,
            &target,
            &mut regions[0],
            target_surface.as_ref(),
            None,
            self.options.ascend_on_edge,
            self.localize,
            progress,
        ) {
            Ok(s) => s,
            Err(LocalizeError::Photograph(e)) => return Err(e),
            Err(_) => {
                out.refusal = Some(Refusal::NoPeak);
                return Ok(out);
            }
        };
        out.zncc_self_similarity_radius = search.zncc_self_similarity_radius;
        out.peak_zncc = search.peak_zncc;
        out.search_keypoint = search.keypoint;
        if !self
            .localize
            .admits_member_zncc_self_similarity_radius(search.zncc_self_similarity_radius)
        {
            out.refusal = Some(Refusal::Unlocalizable);
            return Ok(out);
        }
        let Some(mut keypoint) = search.keypoint else {
            out.refusal = Some(Refusal::NoPeak);
            return Ok(out);
        };
        if search.at_edge {
            out.refusal = Some(Refusal::PeakAtEdge);
            return Ok(out);
        }
        if self.options.subpixel {
            if let Some((refined, _)) = refine_view_against_reference(
                &patch,
                &local,
                &mut regions[0],
                references.refine_template(),
                0,
                keypoint,
                target_surface.as_ref(),
                self.refine,
                progress,
            )
            .map_err(|e| {
                e.expect_photograph(
                    "the target is local view 0, and the template's image one of the local views",
                )
            })? {
                keypoint = refined;
            }
        }
        out.keypoint = Some(keypoint);
        let [dx, dy] = target.camera.pixel_offset(proj, keypoint);
        out.offset_px = dx.hypot(dy);
        let Some(score) = references.score(
            &patch,
            &target,
            &mut regions[0],
            target_surface.as_ref(),
            keypoint,
            self.localize,
            progress,
        )?
        else {
            out.refusal = Some(Refusal::Unscorable);
            return Ok(out);
        };
        out.pair_zncc = score.pair_zncc;
        let (references_z, z, reading, reading_options) = self.score_against_template(
            pi,
            &patch,
            &local,
            &mut regions,
            &references,
            &ref_keypoints,
            &ref_surfaces,
            target_surface.as_ref(),
            keypoint,
            progress,
        )?;
        settle_score(&mut out, references_z, z);
        out.reading = reading;
        out.reading_options = Some(reading_options);
        Ok(out)
    }

    /// The references' and the new view's blur-matched scores against the
    /// template, read as the bench reads a row against the stored bitmap: each
    /// view's tile rendered at its keypoint, through its surface where it has
    /// one ([`render_observation_tile`]), and scored by [`BitmapScorer`]
    /// against the template as an RGBA bitmap, blurred to the tile's
    /// sharpness where blur matching selects it. The template is the point's
    /// stored bitmap under [`TemplateSource::StoredBitmap`], and otherwise the
    /// bitmap the point would store, its reference observation's render
    /// through its surface where it has one, so a point with no stored bitmap
    /// is scored against the render it would store. The reference observation
    /// reads `1` where the template is its render. `local` is the measured
    /// point's views, the target first; `ref_keypoints` and `ref_surfaces` are
    /// parallel to `local[1..]`, and `target_surface` is the new view's.
    ///
    /// Also returns the new view's row of observation readings and the options
    /// it was read under. Its scores are against `point`'s stored bitmap,
    /// whichever template the search read, and `NaN` where the point has
    /// none. Where the point's patch is measured the row is read on the new
    /// view's tile through its surface, over its included texels (the default
    /// visibility row the new observation gets). `regions` is parallel to
    /// `local`; a read that fails is returned as its error.
    #[allow(clippy::too_many_arguments)]
    fn score_against_template(
        &self,
        point: usize,
        patch: &OrientedPatch,
        local: &[ProjectedImage<'_>],
        regions: &mut [ViewRegions<'_>],
        references: &TrackReferences,
        ref_keypoints: &[[f64; 2]],
        ref_surfaces: &[Option<BitmapSurface>],
        target_surface: Option<&BitmapSurface>,
        keypoint: [f64; 2],
        progress: &Progress<'_>,
    ) -> Result<(Vec<f64>, f64, ObservationReading, ObservationReadingOptions), PhotographReadError>
    {
        let mut render = |l: usize, kp: [f64; 2], r: usize, surface: Option<&BitmapSurface>| {
            render_observation_tile(
                patch,
                surface,
                &local[l],
                &mut regions[l],
                Some(kp),
                r,
                self.localize.sampler,
                &progress.silenced(),
            )
        };
        let (bitmap, r, stored) = match references.refine_template() {
            ReferenceTemplate::Bitmap { bitmap: b, .. } => {
                (b.to_vec(), ((b.len() / 4) as f64).sqrt() as usize, true)
            }
            ReferenceTemplate::Observation {
                image,
                keypoint,
                surface,
            } => {
                let r = self.localize.resolution as usize;
                (
                    bitmap_from_tile(&render(image as usize, keypoint, r, surface)?),
                    r,
                    false,
                )
            }
        };
        let planes = bitmap_planes(&bitmap, r)
            .expect("the template is an R×R RGBA bitmap: a stored row, or a tile's bitmap at `r`");
        // The window follows the render. The template, every reference's
        // tile and the new view's are read under one set of weights, so the
        // mask replaces the window only where each is rendered through the
        // surface. A stored bitmap is its reference's render through the
        // surface where the point is measured.
        let template_render = match references.refine_template() {
            ReferenceTemplate::Bitmap { .. } => {
                self.recon.point_set.patch_surface_is_measured(point)
            }
            ReferenceTemplate::Observation { surface, .. } => surface.is_some(),
        };
        let scored_render = TileRender::all(
            std::iter::once(template_render)
                .chain(
                    references
                        .references
                        .iter()
                        .map(|&l| ref_surfaces[l as usize - 1].is_some()),
                )
                .chain([target_surface.is_some()])
                .map(TileRender::through),
        );
        let mut scorer = BitmapScorer::for_render(&planes, self.localize.window, scored_render);
        let rendered_from = |k: usize| {
            references.template_kind == TemplateKind::ReferenceObservation
                && references.reference == Some(k)
        };
        let mut references_z = Vec::with_capacity(references.references.len());
        for (k, &l) in references.references.iter().enumerate() {
            references_z.push(if rendered_from(k) {
                1.0
            } else {
                let l = l as usize;
                let tile = render(l, ref_keypoints[l - 1], r, ref_surfaces[l - 1].as_ref())?;
                scorer
                    .score_tile(&tile, None)
                    .expect("a reference's tile is rendered at `r`, the template's side")
                    .blur_matched_zncc
            });
        }
        // The new view's tile at the template's grid, read for its score.
        let tile = render(0, keypoint, r, target_surface)?;
        let ellipse = view_tile_ellipse(&tile);
        let score = scorer
            .score_tile(&tile, finite_matrix(&ellipse))
            .expect("the new view's tile is rendered at `r`, the template's side");
        // Its stored row, read as a writer of the column reads one
        // (`read_cloud_observations`): on the tile at the stored bitmaps' grid
        // where the value has a bitmap column, else the localizer's, with its
        // scores against the point's stored bitmap where it has one, whichever
        // template the search read. One grid for every row of a call keeps
        // the rows under one set of options.
        // A measured point's new observation, which has the default
        // visibility row, is read on its tile through the surface, over the
        // included texels, as every observation of a measured point is.
        let column = self.recon.point_set.patch_bitmaps_y_x_rgba.as_deref();
        let reading_r = column.map_or(self.localize.resolution as usize, |b| b.shape()[1]);
        let surface = BitmapSurface::of_new_observation(&self.recon.point_set, point);
        // The tile scored above is the row's tile where it is on the row's
        // grid and through the same surface.
        let same_tile = reading_r == r && surface.is_some() == target_surface.is_some();
        let reread;
        let (reading_tile, reading_ellipse) = if same_tile {
            (&tile, ellipse)
        } else {
            reread = render_observation_tile(
                patch,
                surface.as_ref(),
                &local[0],
                &mut regions[0],
                Some(keypoint),
                reading_r,
                self.localize.sampler,
                &progress.silenced(),
            )?;
            let ellipse = view_tile_ellipse(&reread);
            (&reread, ellipse)
        };
        let scores = if stored && same_tile {
            Some((score.plain_zncc, score.blur_matched_zncc))
        } else {
            column
                .and_then(|b| stored_bitmap_planes(b.index_axis(ndarray::Axis(0), point)))
                .map(|planes| {
                    // The point's stored bitmap and the row's tile, each
                    // through the surface where the point is measured.
                    let row_render = TileRender::through(
                        self.recon.point_set.patch_surface_is_measured(point) && surface.is_some(),
                    );
                    let score = BitmapScorer::for_render(&planes, self.localize.window, row_render)
                        .score_tile(reading_tile, finite_matrix(&reading_ellipse))
                        .expect("the row's tile is rendered at the stored bitmaps' side");
                    (score.plain_zncc, score.blur_matched_zncc)
                })
        };
        let reading = observation_reading(
            Some(&reading_ellipse),
            reading_tile.viewing_angle.map(|a| a.angle_deg),
            reading_tile
                .viewing_angle
                .and_then(|a| a.tilt_direction_deg),
            reading_tile.jacobian.map(zoom_of_jacobian),
            scores,
        );
        let options =
            observation_reading_options(self.localize.sampler, reading_r, self.localize.window);
        Ok((references_z, score.blur_matched_zncc, reading, options))
    }
}

/// `ellipse`'s matrix where its axes are finite, for [`BitmapScorer::score`].
fn finite_matrix(ellipse: &SelfSimilarityEllipse) -> Option<[[f64; 2]; 2]> {
    ellipse
        .axes
        .iter()
        .all(|a| a.is_finite())
        .then_some(ellipse.matrix)
}

/// Write a measured candidate's blur-matched scores into its report. A new
/// view whose tile could not be read against the template (`NaN`) has no
/// score, which is not a score under a bar, so it is refused as
/// [`Refusal::Unscorable`] rather than left for the rule to refuse as below
/// its floor or its bar.
fn settle_score(out: &mut CandidateReport, references_zncc: Vec<f64>, zncc: f64) {
    out.reference_zncc = references_zncc;
    out.zncc = zncc;
    if zncc.is_nan() {
        out.refusal = Some(Refusal::Unscorable);
    }
}

/// Apply the photometric rule to a measured candidate.
fn judge(c: &mut CandidateReport, options: &AddImageToTracksOptions, pooled_bar: Option<f64>) {
    let floor = options.min_zncc;
    let (judged, bar) = match options.rule {
        AcceptRule::FixedZncc => (c.zncc, floor),
        AcceptRule::TrackBasis { statistic, pair } => track_judgement(c, statistic, pair),
        AcceptRule::PooledBasis { .. } => (c.zncc, pooled_bar.unwrap_or(f64::NAN)),
        AcceptRule::PooledOrTrack { track, pair, .. } => {
            let pooled = pooled_bar.unwrap_or(f64::NAN);
            if c.zncc >= pooled {
                (c.zncc, pooled)
            } else {
                track_judgement(c, track, pair)
            }
        }
    };
    c.judged = judged;
    c.bar = bar;
    let floor_applies = floor > 0.0 && !matches!(options.rule, AcceptRule::FixedZncc);
    if floor_applies && (c.zncc.is_nan() || c.zncc < floor) {
        c.refusal = Some(Refusal::BelowFloor);
    } else if judged.is_nan() || bar.is_nan() || judged < bar {
        c.refusal = Some(Refusal::BelowBar);
    }
}

/// The number a track's own references judge and the bar they set: a
/// statistic of their ZNCCs against the template with three or more (the
/// reference observation's left out), the pair rule with two.
fn track_judgement(c: &CandidateReport, statistic: BasisStatistic, pair: PairRule) -> (f64, f64) {
    if c.references.len() >= 3 {
        let values: Vec<f64> = c.bar_zncc().collect();
        return (c.zncc, statistic.bar(&values));
    }
    let values = &c.pair_zncc;
    let judged = match pair.statistic {
        PairStatistic::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        PairStatistic::Mean => values.iter().sum::<f64>() / values.len() as f64,
        PairStatistic::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    };
    let between = c.reference_pair_zncc.get(1).copied().unwrap_or(f64::NAN);
    (judged, pair.factor * between)
}

/// One observation per place in the image: refuse an accepted candidate that
/// lands on an observation the image already has, and of two accepted
/// candidates that land together keep the one with the higher ZNCC.
fn separate(
    recon: &SfmrReconstruction,
    image: usize,
    keypoints: &Array2<f32>,
    candidates: &mut [CandidateReport],
    options: &AddImageToTracksOptions,
) {
    let sep = options.min_keypoint_separation_px;
    let period = recon.image_set.image_intrinsics(image).x_period();
    let cell = |xy: [f64; 2]| ((xy[0] / sep).floor() as i64, (xy[1] / sep).floor() as i64);
    let mut grid: HashMap<(i64, i64), Vec<[f64; 2]>> = HashMap::new();
    for (row, o) in recon.point_set.tracks.iter().enumerate() {
        if o.image_index as usize == image {
            let xy = [
                f64::from(keypoints[[row, 0]]),
                f64::from(keypoints[[row, 1]]),
            ];
            grid.entry(cell(xy)).or_default().push(xy);
        }
    }
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].refusal.is_none())
        .collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .zncc
            .partial_cmp(&candidates[a].zncc)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for i in order {
        let xy = candidates[i]
            .keypoint
            .expect("an accepted candidate has a keypoint");
        // A panorama's left and right edges meet, so a place beside one is also
        // looked for a whole width along, beside the other.
        let taken = std::iter::once(0.0)
            .chain(period.into_iter().flat_map(|p| [p, -p]))
            .any(|along| {
                let xy = [xy[0] + along, xy[1]];
                let (cx, cy) = cell(xy);
                (-1..=1).any(|dx| {
                    (-1..=1).any(|dy| {
                        grid.get(&(cx + dx, cy + dy)).is_some_and(|pts| {
                            pts.iter().any(|q| (q[0] - xy[0]).hypot(q[1] - xy[1]) < sep)
                        })
                    })
                })
            });
        if taken {
            candidates[i].refusal = Some(Refusal::SharedKeypoint);
        } else {
            grid.entry(cell(xy)).or_default().push(xy);
        }
    }
}

/// An accepted candidate as [`insert_observations`] writes it.
struct Accepted {
    point: u32,
    keypoint: [f64; 2],
    zncc: f64,
    reading: ObservationReading,
    reading_options: Option<ObservationReadingOptions>,
}

/// `source` with one observation of `image` added to each point in `accepted`
/// (each point at most once), in image order within its track, with its
/// `observation_confidence` and its readings. The column's options are
/// `source`'s where it has readings, else those of the first new row read;
/// where `source` has none it is created, every existing row not measured. A
/// new row read under other options than the column's (another resolution,
/// sampler or window) is written with nothing measured. Every other column
/// travels verbatim.
fn insert_observations(
    source: &SfmrReconstruction,
    image: u32,
    accepted: &[Accepted],
) -> SfmrReconstruction {
    if accepted.is_empty() {
        return source.clone();
    }
    let set = &source.point_set;
    let column_options = set
        .observation_readings
        .as_ref()
        .map(|r| r.options)
        .or_else(|| accepted.iter().find_map(|a| a.reading_options));
    let mut added: HashMap<u32, ([f64; 2], f64, ObservationReading)> =
        HashMap::with_capacity(accepted.len());
    for a in accepted {
        let reading = if column_options.is_some() && a.reading_options == column_options {
            a.reading
        } else {
            ObservationReading::NOT_MEASURED
        };
        added.insert(a.point, (a.keypoint, a.zncc, reading));
    }
    let mut readings: Vec<ObservationReading> =
        Vec::with_capacity(set.tracks.len() + accepted.len());
    let (ObservationSource::EmbeddedPatches { .. }, Some(keypoints_xy)) =
        (&set.observations, set.keypoints_xy.as_ref())
    else {
        unreachable!("the caller refused a sift_files value and one without keypoints");
    };
    let total = set.tracks.len() + accepted.len();
    let mut tracks: Vec<TrackObservation> = Vec::with_capacity(total);
    let mut kp_flat: Vec<f32> = Vec::with_capacity(2 * total);
    let mut confidence: Option<Vec<u8>> = set
        .observation_confidence
        .as_ref()
        .map(|_| Vec::with_capacity(total));
    let mut counts = set.observation_counts.clone();
    // The observation row of `source` each new row is, `None` for an added
    // one, for the patch surface.
    let mut sources: Vec<Option<usize>> = Vec::with_capacity(total);
    // A point's reference observation moves down one place where the new
    // observation lands before it; the bitmap is not re-rendered.
    let mut references = set.reference_observations.clone();
    for (p, count) in counts.iter_mut().enumerate() {
        let start = set.observation_offsets[p];
        let end = set.observation_offsets[p + 1];
        let mut pending = added.get(&(p as u32)).copied();
        if let (Some(references), Some(_)) = (references.as_mut(), pending) {
            let r = references[p];
            if r >= 0 {
                let landed_before = (start..end)
                    .position(|row| set.tracks[row].image_index > image)
                    .is_some_and(|k| k as i32 <= r);
                if landed_before {
                    references[p] = r + 1;
                }
            }
        }
        let push_new =
            |tracks: &mut Vec<TrackObservation>,
             kp_flat: &mut Vec<f32>,
             confidence: &mut Option<Vec<u8>>,
             readings: &mut Vec<ObservationReading>,
             sources: &mut Vec<Option<usize>>,
             (kp, z, reading): ([f64; 2], f64, ObservationReading)| {
                sources.push(None);
                tracks.push(TrackObservation {
                    image_index: image,
                    point_index: p as u32,
                });
                kp_flat.push(kp[0] as f32);
                kp_flat.push(kp[1] as f32);
                if let Some(c) = confidence.as_mut() {
                    c.push(observation_confidence_byte(z));
                }
                readings.push(reading);
            };
        for row in start..end {
            if let Some(new) = pending {
                if set.tracks[row].image_index > image {
                    push_new(
                        &mut tracks,
                        &mut kp_flat,
                        &mut confidence,
                        &mut readings,
                        &mut sources,
                        new,
                    );
                    pending = None;
                }
            }
            sources.push(Some(row));
            tracks.push(set.tracks[row]);
            kp_flat.push(keypoints_xy[[row, 0]]);
            kp_flat.push(keypoints_xy[[row, 1]]);
            if let (Some(c), Some(old)) = (confidence.as_mut(), set.observation_confidence.as_ref())
            {
                c.push(old[row]);
            }
            readings.push(
                set.observation_readings
                    .as_ref()
                    .map_or(ObservationReading::NOT_MEASURED, |r| r.rows[row]),
            );
        }
        if let Some(new) = pending {
            push_new(
                &mut tracks,
                &mut kp_flat,
                &mut confidence,
                &mut readings,
                &mut sources,
                new,
            );
        }
        if added.contains_key(&(p as u32)) {
            *count += 1;
        }
    }
    let n = tracks.len();
    let mut next = source.clone();
    let out = &mut next.point_set;
    out.tracks = tracks;
    out.observation_counts = counts;
    out.keypoints_xy =
        Some(Array2::from_shape_vec((n, 2), kp_flat).expect("two coordinates per observation"));
    out.observation_confidence = confidence;
    // A column is written where `source` has one, and where a new row was
    // measured.
    if let Some(options) = column_options.filter(|_| {
        set.observation_readings.is_some() || readings.iter().any(ObservationReading::is_measured)
    }) {
        out.observation_readings = Some(ObservationReadings {
            rows: readings,
            options,
        });
    }
    out.reference_observations = references;
    // No patch frame moves: every patch keeps its rows and each existing
    // observation its bits, and a new observation gets the default row.
    // The pass stops only for a cancelled progress, and `Progress::none()`
    // is never cancelled.
    let _ = out.carry_patch_surface(
        set,
        &(0..set.points.len()).map(Some).collect::<Vec<_>>(),
        &sources,
        crate::reconstruction::PatchFrameEdit::Compared,
        &crate::progress::Progress::none(),
    );
    out.rebuild_derived_fields(source.image_count());
    next.metadata.observation_count = n as u32;
    // The hashes on a value describe the file it came from, and this value is
    // not that file.
    next.content_hash = ContentHash::default();
    // A point with a new observation is scored again over its whole track.
    let mut gained = vec![false; next.point_set.points.len()];
    for &p in added.keys() {
        gained[p as usize] = true;
    }
    next.rescore_points_from_inline_keypoints(&gained);
    next
}

#[cfg(test)]
mod tests;
