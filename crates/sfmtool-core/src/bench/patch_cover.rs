// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Build a patch cover: a new reconstruction with the cameras and images of
//! another whose points are a few patches, each as large as the photographs
//! agree on one surface, that together cover what they can of the
//! photographs.
//!
//! `specs/core/bench/patch-cover.md` is the design. A run starts patches from
//! the input's points (`starts`), the ones that would cover most first. Each
//! start's square is grown (`grow`): the masked-plane normal step
//! ([`masked_plane_normal`](super::masked_plane_normal)) measures its surface
//! from some of the photographs, and the others judge it (`matching`,
//! `texels`). A patch that covers enough of the photographs that nothing did
//! (`raster`) becomes a point.

use std::collections::BinaryHeap;
use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use rayon::prelude::*;
use sfmtool_sfmr_format::PatchSurfaceColumns;

use crate::camera::sampler::{RegionPool, SamplerChoice};
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::observation_reading::render_and_read_again;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::data::SfmrReconstruction;
use crate::reconstruction::edited::EditedReconstruction;
use crate::{progress_info, progress_note};

use super::normal::MaskedPlaneNormalOptions;
use super::refit_points::{check_preconditions, RefitPointsError};
use super::track_at_pixel::ViewCamera;

mod grow;
mod matching;
mod raster;
mod starts;
mod texels;

use grow::{Grower, Tried};
use matching::{offset_of, Matcher};
use raster::{Cover, Painting, CELL_PX};
use starts::{Candidates, Photo};

/// Texels a side of a cover patch: the default resolution of the masked-plane
/// normal step and of the bitmaps, and the grid every rule over texels here
/// was measured on.
const RESOLUTION: usize = 24;
/// The cosine between a patch's normal and the direction to a camera past
/// which the photograph is not read: 78 degrees off the normal, where the
/// square is a fifth as wide as from the front.
const MIN_FACING_COSINE: f64 = 0.2;
/// The starts measured at the same time. It is part of the answer, since a
/// start is chosen before the patches of the others in its batch are known, so
/// it does not follow the number of threads.
const BATCH: usize = 16;
/// The starts a batch looks past because the squares already chosen for it
/// would take most of what they cover.
const MAX_PASSED_OVER: usize = 4 * BATCH;
/// The photographs a start's gain is read in; more rank the starts alike.
const RANKING_PHOTOGRAPHS: usize = 10;
/// How close to the next start's gain a start's has to be for it to be taken:
/// the order of two nearly equal starts does not matter.
const NEARLY: f64 = 0.98;

/// What a run of [`build_patch_cover`] starts from, how large its patches
/// grow, which it keeps and when it stops.
///
/// Sizes are stated against the patch or its texels. `specs/core/bench/patch-cover.md`
/// § "Parameters" says where each default comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchCoverOptions {
    /// The fewest photograph pixels a texel of a patch is wide, which sets the
    /// smallest patch: at 1.5, with 24 texels a side, 36 pixels. A start whose
    /// own patch is smaller is enlarged to it before it is measured. Under one
    /// pixel a texel there is less to measure than texels to measure it at. It
    /// has to be above 0.
    pub min_texel_px: f64,
    /// The most photographs one size is measured from. The photographs are
    /// then those most spread in angle. At least 2.
    pub max_measuring_views: usize,
    /// The score, a zero-mean normalised cross-correlation, over which two
    /// photographs agree: of a whole square where a photograph's keypoint is
    /// sought, and of each texel where a surface is judged. Above 0 and under
    /// 1.
    pub min_zncc: f64,
    /// The share of a patch's texels that must be kept, 0 to 1. A patch kept
    /// in less of its square is a smaller patch badly placed.
    pub min_kept_share: f64,
    /// The observations a patch needs. At least 2.
    pub min_observations: usize,
    /// The share of what a patch covers that nothing covered before it, 0 to
    /// 1.
    pub min_new_share: f64,
    /// Whether each patch is moved at the end to where its own keypoints
    /// triangulate. Without it, a patch stays at the distance its start's
    /// photographs gave.
    pub recentre: bool,
    /// The run stops when [`Self::stop_starts`] starts in a row together
    /// cover less than this share of the photographs, 0 to 1. At 0 it goes on
    /// until no start is left.
    pub stop_share: f64,
    /// The starts [`Self::stop_share`] is read over. At least 1.
    pub stop_starts: usize,
}

impl Default for PatchCoverOptions {
    fn default() -> Self {
        Self {
            min_texel_px: 1.5,
            max_measuring_views: 12,
            min_zncc: 0.6,
            min_kept_share: 0.39,
            min_observations: 3,
            min_new_share: 0.3,
            recentre: true,
            stop_share: 0.005,
            stop_starts: 40,
        }
    }
}

impl PatchCoverOptions {
    /// The half-extent at which a texel of a square at `candidate` is
    /// [`Self::min_texel_px`] wide.
    fn least_half(&self, candidate: &starts::Candidate) -> f64 {
        self.min_texel_px * RESOLUTION as f64 * candidate.pixel_half
    }

    /// Whether every setting is one the run takes.
    ///
    /// # Errors
    ///
    /// [`PatchCoverError::BadOption`] names the first that is not.
    pub fn check(&self) -> Result<(), PatchCoverError> {
        let refuse = |name, value, expected| {
            Err(PatchCoverError::BadOption {
                name,
                value,
                expected,
            })
        };
        if !(self.min_texel_px > 0.0 && self.min_texel_px.is_finite()) {
            return refuse("min_texel_px", self.min_texel_px, "a finite number above 0");
        }
        if !(self.min_zncc > 0.0 && self.min_zncc < 1.0) {
            return refuse("min_zncc", self.min_zncc, "above 0 and under 1");
        }
        for (name, value) in [
            ("min_kept_share", self.min_kept_share),
            ("min_new_share", self.min_new_share),
            ("stop_share", self.stop_share),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return refuse(name, value, "from 0 to 1");
            }
        }
        for (name, value, least, expected) in [
            (
                "max_measuring_views",
                self.max_measuring_views,
                2,
                "at least 2",
            ),
            ("min_observations", self.min_observations, 2, "at least 2"),
            ("stop_starts", self.stop_starts, 1, "at least 1"),
        ] {
            if value < least {
                return refuse(name, value as f64, expected);
            }
        }
        Ok(())
    }
}

/// What came of one size of a start's square.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeOutcome {
    /// The photographs kept back agree with the surface measured.
    Passed,
    /// Too few photographs face the square and show it: three are needed.
    FewPhotographs,
    /// The masked-plane normal step measured no surface.
    NothingMeasured,
    /// The photographs kept back do not agree with the surface, or agree
    /// clearly less than at the last size that passed.
    PhotographsDisagree,
}

impl SizeOutcome {
    /// The outcome's name, as a report in another language spells it.
    pub fn name(self) -> &'static str {
        match self {
            SizeOutcome::Passed => "passed",
            SizeOutcome::FewPhotographs => "few_photographs",
            SizeOutcome::NothingMeasured => "nothing_measured",
            SizeOutcome::PhotographsDisagree => "photographs_disagree",
        }
    }
}

/// One size a start's square was tried at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizeTried {
    /// Half the square's side, in world units.
    pub half_extent: f64,
    /// The square's side in its reference photograph were it facing it, in
    /// pixels.
    pub side_px: f64,
    /// What came of it.
    pub outcome: SizeOutcome,
}

/// What came of a start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StartOutcome {
    /// Its patch is a point of the result.
    Kept {
        /// The point's index there.
        point: u32,
    },
    /// The patches before it cover its square at its first size, so it was
    /// not measured.
    Covered,
    /// No size passed.
    NothingMeasured,
    /// Less than [`PatchCoverOptions::min_kept_share`] of its square was kept.
    LittleKept,
    /// Too few photographs show it.
    FewObservations {
        /// How many do.
        observations: usize,
    },
    /// The patches before it cover most of what it covers.
    LittleNew,
}

impl StartOutcome {
    /// Every name [`Self::name`] gives.
    pub const NAMES: [&'static str; 6] = [
        "kept",
        "covered",
        "nothing_measured",
        "little_kept",
        "few_observations",
        "little_new",
    ];

    /// The outcome's name, as a report in another language spells it.
    pub fn name(self) -> &'static str {
        let [kept, covered, nothing_measured, little_kept, few_observations, little_new] =
            Self::NAMES;
        match self {
            StartOutcome::Kept { .. } => kept,
            StartOutcome::Covered => covered,
            StartOutcome::NothingMeasured => nothing_measured,
            StartOutcome::LittleKept => little_kept,
            StartOutcome::FewObservations { .. } => few_observations,
            StartOutcome::LittleNew => little_new,
        }
    }
}

/// One start of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverStart {
    /// The input's point it started from.
    pub source_point: u32,
    /// The sizes its square was tried at, in order; none where it was not
    /// measured.
    pub sizes: Vec<SizeTried>,
    /// The share of the largest square that passed that was kept, `None`
    /// where none passed.
    pub kept_share: Option<f64>,
    /// The share of all the photographs it newly covers; 0 where its patch is
    /// not in the result.
    pub new_cover_share: f64,
    /// What came of it.
    pub outcome: StartOutcome,
}

/// Why a run started no more patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchCoverStop {
    /// Every point was started from, or is covered or near a start that gave
    /// nothing.
    NoStartLeft,
    /// The last [`PatchCoverOptions::stop_starts`] starts added less than
    /// [`PatchCoverOptions::stop_share`].
    LittleAdded,
}

impl PatchCoverStop {
    /// The reason's name, as a report in another language spells it.
    pub fn name(self) -> &'static str {
        match self {
            PatchCoverStop::NoStartLeft => "no_start_left",
            PatchCoverStop::LittleAdded => "little_added",
        }
    }
}

/// What a run of [`build_patch_cover`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchCoverReport {
    /// The input's points at infinity. A direction is no place on a surface,
    /// so none is a start and none is in the result.
    pub points_at_infinity: usize,
    /// The input's finite points that are no start: those with no patch, and
    /// those fewer than two posed images observe.
    pub unusable_points: usize,
    /// The points a patch could start from.
    pub candidates: usize,
    /// The starts, in the order they were taken. A candidate in none of them
    /// was near a start that gave nothing, or came after the run stopped.
    pub starts: Vec<CoverStart>,
    /// The share of the posed photographs' area the patches cover.
    pub cover_share: f64,
    /// Why the run stopped.
    pub stop: PatchCoverStop,
}

impl PatchCoverReport {
    /// The starts whose patch is in the result, in the order of their points.
    pub fn kept(&self) -> impl Iterator<Item = &CoverStart> {
        let kept = |s: &&CoverStart| matches!(s.outcome, StartOutcome::Kept { .. });
        self.starts.iter().filter(kept)
    }

    /// How many starts were measured.
    pub fn measured(&self) -> usize {
        self.starts
            .iter()
            .filter(|s| s.outcome != StartOutcome::Covered)
            .count()
    }

    /// How many starts ended as `name` ([`StartOutcome::name`]).
    pub fn count(&self, name: &str) -> usize {
        let ended = |s: &&CoverStart| s.outcome.name() == name;
        self.starts.iter().filter(ended).count()
    }
}

/// Why a run produced nothing. All but [`Self::Photograph`] and
/// [`Self::Cancelled`] are read before anything is measured.
#[derive(Debug, Clone, PartialEq)]
pub enum PatchCoverError {
    /// The value's observations are `.sift` feature indexes, and a cover
    /// patch's keypoint is not a feature, so the run needs an
    /// `embedded_patches` value.
    NoKeypoints,
    /// The points carry no patch frame, so there is no size to start at.
    NoPatchFrames,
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
    /// The value's tracks and their offsets disagree, with the rule broken,
    /// which only Rust code that writes them directly can hand in.
    BadTracks(String),
    /// A setting of [`PatchCoverOptions`] is outside what the run takes.
    BadOption {
        /// The field.
        name: &'static str,
        /// Its value.
        value: f64,
        /// What the run takes.
        expected: &'static str,
    },
    /// A photograph could not be read, so nothing was built.
    Photograph(PhotographReadError),
    /// The caller asked the run to stop, so nothing was built.
    Cancelled,
}

impl std::fmt::Display for PatchCoverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PatchCoverError::NoKeypoints => write!(
                f,
                "a patch cover needs an embedded_patches reconstruction; this one's \
                 observations are .sift features, so convert it to embedded patches first"
            ),
            PatchCoverError::NoPatchFrames => write!(
                f,
                "the points carry no patch frame, so there is no patch to start a cover from"
            ),
            PatchCoverError::NoPosedImage => {
                write!(f, "no image of this reconstruction carries a pose")
            }
            PatchCoverError::ViewsMissing { got, expected } => write!(
                f,
                "{got} decoded views were supplied and the reconstruction has {expected} images"
            ),
            PatchCoverError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "point {point}'s track names image {image}, and the reconstruction has \
                 {image_count} images"
            ),
            PatchCoverError::BadTracks(rule) => {
                write!(f, "the reconstruction's tracks are not valid: {rule}")
            }
            PatchCoverError::BadOption {
                name,
                value,
                expected,
            } => write!(
                f,
                "{name} is {}, and it must be {expected}",
                crate::readable::Readable(*value)
            ),
            PatchCoverError::Photograph(e) => {
                write!(
                    f,
                    "a photograph could not be read, so nothing was built: {e}"
                )
            }
            PatchCoverError::Cancelled => write!(
                f,
                "building the patch cover was asked to stop before it had an answer, so \
                 nothing was built"
            ),
        }
    }
}

impl std::error::Error for PatchCoverError {}

impl From<Cancelled> for PatchCoverError {
    fn from(_: Cancelled) -> Self {
        PatchCoverError::Cancelled
    }
}

/// A cancelled read is the run's own [`PatchCoverError::Cancelled`].
impl From<PhotographReadError> for PatchCoverError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => PatchCoverError::Cancelled,
            e => PatchCoverError::Photograph(e),
        }
    }
}

/// The whole-run refusals this run shares with the refit, from the refit's
/// check, in this run's own type.
impl From<RefitPointsError> for PatchCoverError {
    fn from(e: RefitPointsError) -> Self {
        match e {
            RefitPointsError::NoKeypoints => PatchCoverError::NoKeypoints,
            RefitPointsError::NoPatchFrames => PatchCoverError::NoPatchFrames,
            RefitPointsError::NoPosedImage => PatchCoverError::NoPosedImage,
            RefitPointsError::ViewsMissing { got, expected } => {
                PatchCoverError::ViewsMissing { got, expected }
            }
            RefitPointsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => PatchCoverError::ImageOutOfRange {
                point,
                image,
                image_count,
            },
            RefitPointsError::Photograph(e) => PatchCoverError::Photograph(e),
            RefitPointsError::Cancelled => PatchCoverError::Cancelled,
            // The refit's check reads no noise level.
            RefitPointsError::NoNoiseLevel(why) => {
                unreachable!("the precondition check measures no noise level: {why}")
            }
        }
    }
}

/// Build a **patch cover** of `recon`: a new reconstruction with the same
/// cameras and images, whose points are a few patches, each as large as the
/// photographs agree on one surface, that together cover what they can of the
/// photographs. None of `recon`'s points is in it.
///
/// **Starts.** A patch starts from a finite point of `recon` that has a patch
/// and that two or more posed images observe. The start whose patch would
/// cover most of the photographs that nothing covers yet is taken first, and
/// one that the patches before it already cover is not measured
/// ([`StartOutcome::Covered`]).
///
/// **Growing.** A start's square lies on the plane of the points around it. At
/// each size the photographs of the tracks it covers are found their keypoint
/// by matching them against the reference photograph; two to four of them are
/// kept back, the masked-plane normal step
/// ([`masked_plane_normal`](super::masked_plane_normal)) measures the square's
/// surface from the others, and the ones kept back judge it. The square is
/// doubled while they agree with it.
///
/// **Keeping.** Of the largest square that passed, the texels on which the
/// photographs kept back agree are the patch; every photograph of the tracks
/// on it that agrees with the reference observes it, with a visibility bit for
/// each texel it shows. The patch is a point of the result when enough of it is
/// kept, enough photographs show it, and enough of what it covers is new.
///
/// **Each patch is one point** with a measured patch surface, a bitmap
/// rendered from its reference photograph, a keypoint in every photograph that
/// observes it, and its height field. The points are in the order of
/// [`PatchCoverReport::kept`]. A patch can lie on two objects that meet: only
/// whether the photographs agree decides how far it reaches.
///
/// **Points at infinity are skipped** and counted
/// ([`PatchCoverReport::points_at_infinity`]).
///
/// **The answer is the same for any thread count.** The starts are measured in
/// parallel in batches of a fixed size, each reading only `recon` and the
/// photographs, and the patches of a batch are taken in the order their starts
/// were chosen, each judged against what the ones before it cover.
///
/// `images` is one [`ProjectedImage`] per image of `recon`, indexed by image
/// index. Reading the photographs is the caller's. `progress` names the stages
/// `read starts`, `measure patches`, which counts the candidates that are
/// decided, and `render patches`, and is how the run is asked to stop.
///
/// A reconstruction with no usable point gives one with no points.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::bench::{build_patch_cover, PatchCoverOptions};
/// use sfmtool_core::progress::Progress;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (cover, report) = build_patch_cover(
///     recon,
///     views,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &PatchCoverOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{} patches cover {:.0}% of the photographs",
///     cover.point_count(),
///     100.0 * report.cover_share,
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`PatchCoverError`] states which precondition of the whole run did not
/// hold, which setting it does not take, that a photograph could not be read,
/// or that the run was cancelled.
pub fn build_patch_cover(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &PatchCoverOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, PatchCoverReport), PatchCoverError> {
    progress.check_cancel()?;
    options.check()?;
    check_preconditions(recon, images)?;
    recon
        .point_set
        .validate_track_points()
        .and_then(|()| recon.point_set.validate_observation_offsets())
        .map_err(PatchCoverError::BadTracks)?;
    let images = &images[..recon.image_count()];
    let [p_starts, p_measure, p_render] = progress.split([0.02, 0.95, 0.03]);

    let photos: Vec<Photo<'_>> = images
        .iter()
        .zip(&recon.image_set.images)
        .map(|(view, image)| Photo {
            view,
            camera: ViewCamera::new(view),
            posed: image.is_posed(),
        })
        .collect();
    let (candidates, mut queue) = {
        let _phase = p_starts.phase("read starts");
        let candidates = Candidates::of(recon, &photos);
        progress.check_cancel()?;
        let queue = Queue::of(&candidates, &photos, options);
        (candidates, queue)
    };
    progress.check_cancel()?;

    let base = Arc::new(without_points(recon));
    let silent = p_measure.silenced();
    let grower = Grower {
        candidates: &candidates,
        base: &base,
        images,
        matcher: Matcher {
            photos: &photos,
            pool,
            progress: &silent,
            min_texel_px: options.min_texel_px,
        },
        options,
        // The step's visibility bits are not read, so its colour test, which
        // decides only those, is left out.
        masked_plane: MaskedPlaneNormalOptions {
            resolution: RESOLUTION as u32,
            colour_reading: false,
            ..Default::default()
        },
    };

    let mut out = EditedReconstruction::new(base.clone());
    let mut cover = Cover::new(&photos);
    let mut starts: Vec<CoverStart> = Vec::new();
    // What each measured start added, in order.
    let mut added: Vec<f64> = Vec::new();
    let mut stop = PatchCoverStop::NoStartLeft;
    {
        let mut phase = p_measure.phase("measure patches");
        let total = candidates.all.len();
        'batches: loop {
            let batch = queue.next_batch(&mut cover, &photos, options, &mut starts);
            phase.count((total - queue.left()) as u64, Some(total as u64), "points");
            phase.check_cancel()?;
            if batch.is_empty() {
                break;
            }
            let tried: Vec<Result<Tried, PhotographReadError>> =
                batch.par_iter().map(|&k| grower.try_start(k)).collect();
            for (&k, tried) in batch.iter().zip(tried) {
                let tried = tried?;
                let start = take(k, tried, &grower, &mut cover, &mut out, &mut queue);
                added.push(start.new_cover_share);
                starts.push(start);
                let recent = added.len().checked_sub(options.stop_starts);
                if recent.is_some_and(|k| added[k..].iter().sum::<f64>() < options.stop_share) {
                    stop = PatchCoverStop::LittleAdded;
                    break 'batches;
                }
            }
        }
        progress_note!(phase, "{} starts measured", added.len());
    }

    let (mut out, _) = out.materialize();
    let count = out.point_count();
    if count > 0 {
        let phase = p_render.phase("render patches");
        let blank = ndarray::Array4::zeros((count, RESOLUTION, RESOLUTION, 4));
        out.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(blank));
        render_and_read_again(
            &mut out,
            (0..count as u32).collect(),
            images,
            pool,
            SamplerChoice::per_view(),
            &phase,
        )?;
    }
    let report = PatchCoverReport {
        points_at_infinity: candidates.at_infinity,
        unusable_points: candidates.unusable,
        candidates: candidates.all.len(),
        starts,
        cover_share: cover.share(),
        stop,
    };
    progress_info!(
        progress,
        "{count} patches from {} starts cover {:.1}% of the photographs",
        report.measured(),
        100.0 * report.cover_share
    );
    Ok((out, report))
}

/// `recon` without its points: what its cover's patches are measured against
/// and added to. It holds patch surfaces at [`RESOLUTION`], and none of the
/// columns a cover patch has nothing to say in.
fn without_points(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let mut out = recon.filter_points_by_mask(&vec![false; recon.point_count()]);
    let set = &mut out.point_set;
    set.has_normals = true;
    set.patch_bitmaps_y_x_rgba = None;
    set.patch_bitmaps_for_display = false;
    set.point_constraints = None;
    set.observation_confidence = None;
    set.observation_readings = None;
    set.reference_observations = Some(Vec::new());
    set.display_only_references = None;
    set.patch_parent_point_indexes = None;
    set.view_direction_terms = None;
    set.patch_surface = PatchSurfaceColumns::default_rows(RESOLUTION, &[], &[]).map(Arc::new);
    out
}

/// The square patch about `centre` with `normal`, `half` to a side, `u_axis`
/// along its `u`.
fn square(
    centre: Vector3<f64>,
    u_axis: Vector3<f64>,
    normal: Vector3<f64>,
    half: f64,
) -> OrientedPatch {
    OrientedPatch::new(
        Point3::from(centre),
        u_axis,
        normal.cross(&u_axis),
        [half, half],
    )
}

/// Judge what the start of candidate `k` gave against what is covered, keep
/// its patch where enough of it is new, and take the candidates it settles out
/// of the queue.
fn take(
    k: usize,
    tried: Tried,
    grower: &Grower<'_>,
    cover: &mut Cover,
    out: &mut EditedReconstruction,
    queue: &mut Queue,
) -> CoverStart {
    let candidate = &grower.candidates.all[k];
    let mut new_cells = 0;
    let outcome = match &tried.result {
        Err(outcome) => *outcome,
        Ok(grown) => {
            let paintings: Vec<Painting> = grown
                .observations
                .iter()
                .filter_map(|shown| {
                    let photo = &grower.matcher.photos[shown.image as usize];
                    let offset = offset_of(&grown.surface, photo, shown.keypoint)?;
                    let patch = &grown.surface.patch;
                    cover.paint(photo, shown.image, patch, offset, Some(&shown.texels))
                })
                .collect();
            let all: usize = paintings.iter().map(|p| p.1.len()).sum();
            let new: usize = paintings.iter().map(|p| cover.uncovered(p)).sum();
            if all == 0 || (new as f64) < grower.options.min_new_share * all as f64 {
                StartOutcome::LittleNew
            } else {
                match out.add_point(grower.record(grown)) {
                    Ok(point) => {
                        new_cells = paintings.iter().map(|p| cover.cover(p)).sum();
                        StartOutcome::Kept { point }
                    }
                    // A record the format refuses, which a square measured
                    // within its rules does not make, is no patch.
                    Err(_) => StartOutcome::NothingMeasured,
                }
            }
        }
    };
    // A start near one that gave nothing would likely give nothing either.
    let settled = match (outcome, tried.passed_half) {
        (StartOutcome::Kept { .. }, _) => 0.0,
        (_, Some(half)) => 0.5 * half,
        (_, None) => 0.5 * candidate.half,
    };
    for j in grower.candidates.within(&candidate.position, settled) {
        queue.settle(j);
    }
    CoverStart {
        source_point: candidate.point,
        sizes: tried.sizes,
        kept_share: tried.kept_share,
        new_cover_share: cover.share_of(new_cells),
        outcome,
    }
}

/// The candidates still to be started from, the one that would cover most
/// first.
struct Queue {
    /// Each candidate with the most raster cells it can still gain; the
    /// lower index first of two alike.
    heap: BinaryHeap<(u64, std::cmp::Reverse<usize>)>,
    live: Vec<bool>,
    left: usize,
    /// Per candidate, its own square at the size its patch is likely to reach.
    guess: Vec<OrientedPatch>,
    /// And about the half-extent it is first measured at.
    first_half: Vec<f64>,
    /// Per candidate, the images its gain is read in, and how many each
    /// stands for.
    ranking: Vec<(Vec<u32>, usize)>,
    points: Vec<u32>,
}

impl Queue {
    fn of(candidates: &Candidates, photos: &[Photo<'_>], options: &PatchCoverOptions) -> Self {
        let images = candidates.neighbourhood_images();
        let guessed = candidates.guessed_halves(photos);
        let count = candidates.all.len();
        let mut heap = BinaryHeap::with_capacity(count);
        for (k, c) in candidates.all.iter().enumerate() {
            // More than the square can cover: its side in cells, squared, with
            // half as much again for photographs nearer than the median one.
            let side = guessed[k] / c.pixel_half / f64::from(CELL_PX);
            let most = (images[k].len() as f64 * side * side * 1.5).ceil();
            heap.push((most as u64, std::cmp::Reverse(k)));
        }
        Self {
            heap,
            live: vec![true; count],
            left: count,
            guess: (candidates.all.iter().zip(&guessed))
                .map(|(c, &half)| square(c.position, c.u_axis, c.normal, half))
                .collect(),
            first_half: (candidates.all.iter())
                .map(|c| c.half.max(options.least_half(c)))
                .collect(),
            ranking: images
                .into_iter()
                .map(|images| {
                    let step = images.len().div_ceil(RANKING_PHOTOGRAPHS).max(1);
                    (images.into_iter().step_by(step).collect(), step)
                })
                .collect(),
            points: candidates.all.iter().map(|c| c.point).collect(),
        }
    }

    /// How many candidates are not decided yet.
    fn left(&self) -> usize {
        self.left
    }

    /// Candidate `k` is decided.
    fn settle(&mut self, k: usize) {
        self.left -= usize::from(self.live[k]);
        self.live[k] = false;
    }

    /// The flat square of candidate `k` at `half` in each of its ranking
    /// photographs.
    fn paintings(&self, k: usize, half: f64, cover: &Cover, photos: &[Photo<'_>]) -> Vec<Painting> {
        let mut patch = self.guess[k].clone();
        patch.half_extent = [half; 2];
        let (images, _) = &self.ranking[k];
        images
            .iter()
            .filter_map(|&i| cover.paint(&photos[i as usize], i, &patch, [0.0; 2], None))
            .collect()
    }

    /// The next starts to measure together, [`BATCH`] or fewer, and in
    /// `starts` the ones passed on the way that are covered.
    ///
    /// A candidate's gain only falls as patches are added, so the one on top
    /// of the heap is the best once its gain, read again, is still above the
    /// next one's. A candidate whose square the ones already in the batch
    /// would mostly cover waits for a later batch, when it is known whether
    /// they do.
    fn next_batch(
        &mut self,
        cover: &mut Cover,
        photos: &[Photo<'_>],
        options: &PatchCoverOptions,
        starts: &mut Vec<CoverStart>,
    ) -> Vec<usize> {
        let mut batch = Vec::with_capacity(BATCH);
        let mut waiting = Vec::new();
        while batch.len() < BATCH && waiting.len() < MAX_PASSED_OVER {
            let Some((_, std::cmp::Reverse(k))) = self.heap.pop() else {
                break;
            };
            if !self.live[k] {
                continue;
            }
            let step = self.ranking[k].1;
            let paintings = self.paintings(k, self.guess[k].half_extent[0], cover, photos);
            let uncovered: usize = paintings.iter().map(|p| cover.uncovered(p)).sum();
            let gain = (uncovered * step) as u64;
            let next = self.heap.peek().map_or(0, |(gain, _)| *gain);
            if gain > 0 && (gain as f64) < NEARLY * next as f64 {
                self.heap.push((gain, std::cmp::Reverse(k)));
                continue;
            }
            // Whether the square is covered is asked of its first size, the
            // least it will cover.
            let first = self.paintings(k, self.first_half[k], cover, photos);
            let needed =
                options.min_new_share * first.iter().map(|p| p.1.len()).sum::<usize>() as f64;
            let new: usize = first.iter().map(|p| cover.uncovered(p)).sum();
            if gain == 0 || (new as f64) < needed {
                self.settle(k);
                starts.push(CoverStart {
                    source_point: self.points[k],
                    sizes: Vec::new(),
                    kept_share: None,
                    new_cover_share: 0.0,
                    outcome: StartOutcome::Covered,
                });
                continue;
            }
            let free = |of: &[Painting]| of.iter().map(|p| cover.unclaimed(p)).sum::<usize>();
            if 2 * free(&paintings) < uncovered || (free(&first) as f64) < needed {
                waiting.push((gain, std::cmp::Reverse(k)));
                continue;
            }
            for painting in &paintings {
                cover.claim(painting);
            }
            self.settle(k);
            batch.push(k);
        }
        cover.release();
        self.heap.extend(waiting);
        batch
    }
}
