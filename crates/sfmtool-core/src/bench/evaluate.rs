// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The evaluation: reading the track as it stands, at whichever stage it is in.
//!
//! `specs/core/bench/editable-track.md` is the design. [`evaluate`] is a pure
//! function from a track, the reconstruction it belongs to and one decoded view
//! per image to the same track with its measurement slots filled. It moves
//! nothing: the position, the patch frame, the bitmap, the keypoints and every
//! verdict come back exactly as they went in, and what changes is the report
//! each observation carries about itself. The step that *changes* the track is
//! [`fit`](super::fit::fit), which ends by calling this so that a fit and a
//! reading of its result can never disagree about a number.
//!
//! **Nothing is dropped.** The kernels are run with their per-view gates off
//! ([`EvaluateOptions::default`]), because
//! a gate is a decision and this step makes none: an observation the pipeline
//! would have thrown away is exactly the one the person is looking at. An
//! observation that genuinely cannot be read comes back with a
//! [`Unmeasured`] reason instead of a blank row.
//!
//! At the **cluster stage** the reading is the `.matches` refinement kernel over
//! an in-memory cluster, whose `member_status` is its own account of every
//! member; at the **track stage** it is one round of
//! [`localize_patch_keypoints`] over the observations where they sit, which
//! aligns each one to the render of the track's reference observation and
//! finds its correlation peak without moving it there. Each row's score, the
//! reading the bars judge, is then its tile at its keypoint against the
//! track's stored patch bitmap, the render of that same reference.

use std::collections::HashMap;

use nalgebra::{Point3, Vector3};
use ndarray::{Array2, Array3};

use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::camera::{PhotographReadError, TiledPhotograph};

use crate::patch::cloud::OrientedPatch;
use crate::patch::cluster_refine::{
    refine_cluster_patches_borrowed, sample_source_member_grid, ClusterRefineParams,
    FeatureGeometry, CELL_COUNT, MAX_PATCH_ELONGATION, REFERENCE_UNREFINABLE,
};
use crate::patch::keypoint_localize::{
    keypoint_grid_offset, localize_patch_keypoints, project_unclipped, view_cache_bytes,
    KeypointLocalizeParams, LocalizeError,
};
use crate::patch::member_coherence::MemberCoherenceParams;
use crate::patch::normal_refine::{ProjectedImage, TileRender};
use crate::patch::reference_view::{
    choose_reference_view, read_track, tile_max_radius, ReferenceReadings, ReferenceViewOptions,
    TileSemiAxes, ViewTile,
};
use crate::patch::self_similarity::{
    zncc_self_similarity_parts, InterleavedTile, SelfSimilarityEllipse, SelfSimilarityEllipseUnits,
    SelfSimilarityParams,
};
use crate::patch::stored_bitmap::{
    bitmap_from_tile, render_observation_tile, stored_bitmap_planes, BitmapScorer, BitmapSurface,
};
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::edited::EditedReconstruction;
use crate::SfmrReconstruction;

use super::patch_surface::{tile_surface, RenderSurface};
use super::steps::apply_thresholds;
use super::track::{
    ClusterPayload, ClusterTemplate, EditableTrack, Observation, RepaintMark, Stage, StageKind,
    TrackPayload, Unmeasured, Verdict,
};

/// The localizer with every per-view gate off: what both an evaluation and a
/// fit run.
///
/// Of the four gates the kernel applies per view,
/// [`min_absolute_zncc`](KeypointLocalizeParams::min_absolute_zncc),
/// [`min_relative_zncc`](KeypointLocalizeParams::min_relative_zncc) and
/// [`max_member_zncc_self_similarity_radius`](KeypointLocalizeParams::max_member_zncc_self_similarity_radius)
/// are off, and [`max_shift_px`](KeypointLocalizeParams::max_shift_px) is a
/// large finite bar so that the infinite shift the kernel reports for a
/// keypoint that left the photograph still lands. The grazing pre-filter
/// stays, and the evaluation states it per row ([`Unmeasured::Grazing`]).
/// Why the bench drops no sighting in the kernel is in
/// `specs/core/bench/editable-track.md` § "Why it is shaped this way".
pub fn open_localizer() -> KeypointLocalizeParams {
    KeypointLocalizeParams {
        // Disabled exactly: each of the three reads "0 or non-finite is off".
        max_member_zncc_self_similarity_radius: 0.0,
        min_absolute_zncc: 0.0,
        min_relative_zncc: 0.0,
        max_shift_px: f64::MAX,
        ..KeypointLocalizeParams::default()
    }
}

/// What the kernels an evaluation runs are allowed to do.
///
/// The track's [`Thresholds`](super::track::Thresholds) are **not** here on
/// purpose: a bar the person moved paints verdicts, and it must not change what
/// the numbers under the painting are.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct EvaluateOptions {
    /// The refinement of a cluster's patches, for a track at the cluster
    /// stage. Its `radius` is not used here: the template's half-width is the
    /// one the track's shapes were written against, since an evaluation at
    /// another radius would measure a different square.
    // That half-width is `ClusterPayload::radius`.
    pub cluster: ClusterRefineParams,
    /// The localizer of a track with a 3D point. By default it aligns each
    /// observation once to the reference render, from where the observation
    /// already sits, and drops none.
    ///
    /// Its `resolution` applies only to a reconstruction that stores no patch
    /// bitmaps. Otherwise the track is read at the reconstruction's own patch
    /// resolution, so every distance it reports in patch-grid pixels is in
    /// pixels of the patch the reconstruction holds.
    // The default is `open_localizer`; `Self::patch_resolution` is the rule.
    pub localize: KeypointLocalizeParams,
    /// How far from the point's projection an observation's starting keypoint
    /// may sit and still be read, in patch-grid pixels. An observation past it
    /// is left out of the round and reported as not measured because its start
    /// is too far.
    // Reported as `Unmeasured::SeedTooFar`. Why the bound exists and why its
    // default is 64 is in `specs/core/bench/editable-track.md` § "Evaluating".
    #[param(label = "Max seed offset", range = 0.0..=256.0, unit = "px")]
    pub max_seed_offset_px: f64,
    /// The most memory one round's rendered tiles, one per view, may take
    /// together. `max_seed_offset_px` bounds one observation and this bounds
    /// the round: a track with enough views at that bound would still need
    /// more memory than the machine has. A round past it is refused, with a
    /// message, before anything is allocated. 256 MiB is a couple of hundred
    /// views at the offset bound and thousands at the default search radius.
    /// The normal steps take at most 4 GiB.
    // The refusal is `EvaluateError::TooLarge`.
    #[param(label = "Max cache size", range = ..=4294967296, unit = "bytes")]
    pub max_cache_bytes: usize,
    /// How the evaluation picks the reference view among the observations that
    /// are in the track.
    pub reference_view: ReferenceViewOptions,
}

/// [`EvaluateOptions::max_seed_offset_px`]'s default: 64 patch-grid px.
pub const DEFAULT_MAX_SEED_OFFSET_PX: f64 = 64.0;

/// [`EvaluateOptions::max_cache_bytes`]'s default: 256 MiB.
pub const DEFAULT_MAX_CACHE_BYTES: usize = 256 << 20;

impl Default for EvaluateOptions {
    fn default() -> Self {
        Self {
            // The bench judges a sighting's tile by its self-similarity radius
            // in its painting (`Thresholds::max_zncc_self_similarity_radius`),
            // so the refinement's own member gates on the same radius are off,
            // the up-front one and the two read at the refined shape: a gate
            // is a decision, and the reading makes none. (The whole-grid gate
            // at the refined shape is off with the bar it shares.)
            cluster: ClusterRefineParams {
                max_member_zncc_self_similarity_radius: 0.0,
                max_capped_cells: CELL_COUNT,
                ..ClusterRefineParams::default()
            },
            localize: open_localizer(),
            max_seed_offset_px: DEFAULT_MAX_SEED_OFFSET_PX,
            max_cache_bytes: DEFAULT_MAX_CACHE_BYTES,
            reference_view: ReferenceViewOptions::default(),
        }
    }
}

impl EvaluateOptions {
    /// The patch-grid resolution `R`, in grid px a side, that a track-stage
    /// reading of a track on `recon` is stated in: the edge of `recon`'s patch
    /// bitmaps where it stores them ([`stored_patch_resolution`]), else
    /// [`Self::localize`]'s resolution.
    ///
    /// Every patch-grid px the track stage reports is one `R`-th of the
    /// patch's side: the shift, the self-similarity radius and its ellipse. A
    /// caller that states a patch's zoom in grid px per photograph pixel uses
    /// the same `R`, so the zoom and the ellipse are in one unit.
    ///
    /// ```no_run
    /// # use sfmtool_core::bench::EvaluateOptions;
    /// # fn run(recon: &sfmtool_core::SfmrReconstruction) {
    /// let r = EvaluateOptions::default().patch_resolution(recon); // 24 unless the file says otherwise
    /// # let _ = r;
    /// # }
    /// ```
    pub fn patch_resolution(&self, recon: &SfmrReconstruction) -> u32 {
        stored_patch_resolution(recon)
            .unwrap_or(self.localize.resolution)
            .max(2)
    }

    /// These options with the track stage's localizer at `resolution`.
    pub(super) fn at_resolution(&self, resolution: u32) -> Self {
        let mut options = self.clone();
        options.localize.resolution = resolution;
        options
    }
}

/// The edge `R` of `recon`'s `(P, R, R, 4)` patch bitmaps, which an `.sfmr`
/// declares as `patch_bitmap_resolution`, or `None` where it stores none.
///
/// A column the viewer rendered for display because the file had none counts
/// as well, as it does for the fit's bitmap render: the bench reads it as it
/// would the file's own.
pub fn stored_patch_resolution(recon: &SfmrReconstruction) -> Option<u32> {
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.as_deref()?;
    u32::try_from(bitmaps.shape()[1]).ok().filter(|&r| r > 0)
}

/// Why an evaluation was refused. Every variant names what did not hold,
/// because the caller is a button that has to say so in one sentence.
///
/// There is no "too few observations" among them: a reading of a track with one
/// sighting in it is a reading that reports one sighting as having nothing to
/// correlate against, which is a measurement and not a refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvaluateError {
    /// Fewer decoded views were supplied than the reconstruction has images.
    ViewsMissing {
        /// How many were supplied.
        got: usize,
        /// How many the reconstruction holds.
        expected: usize,
    },
    /// An observation names an image no decoded, posed view was supplied for.
    NoView {
        /// The image it named.
        image: u32,
    },
    /// The track carries no patch, so there is nothing any view can be read
    /// against.
    NoPatchFrame,
    /// One round's per-view tiles would take more memory than
    /// [`EvaluateOptions::max_cache_bytes`] allows.
    ///
    /// Refused in front of the allocation rather than attempted: the tiles are
    /// sized by the widened search window and an allocation the global
    /// allocator cannot make aborts the process.
    TooLarge {
        /// What the round's tiles would have taken, in bytes.
        bytes: usize,
        /// The budget it passed.
        budget: usize,
    },
    /// A buffer the localizer needed could not be allocated, at a size the
    /// budget admitted.
    OutOfMemory {
        /// What the allocator refused, in bytes.
        bytes: usize,
    },
    /// Two observations name photographs of different channel counts, as a
    /// grey and a colour photograph are, so their renders cannot be compared.
    /// Photographs read from files are decoded to RGB and never differ;
    /// photographs built in memory can.
    ChannelCountsDiffer {
        /// The image of the first observation whose photograph differs from
        /// the first observation's.
        image: u32,
        /// Its photograph's channel count.
        channels: usize,
        /// The image of the track's first observation.
        first_image: u32,
        /// Its photograph's channel count.
        first_channels: usize,
    },
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The caller asked the evaluation to stop.
    Cancelled,
}

impl std::fmt::Display for EvaluateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvaluateError::ViewsMissing { got, expected } => write!(
                f,
                "{got} decoded views were supplied and the reconstruction has {expected} images"
            ),
            EvaluateError::NoView { image } => write!(
                f,
                "image {image} has no decoded view with a pose in this evaluation"
            ),
            EvaluateError::NoPatchFrame => write!(
                f,
                "the track carries no patch to read against, as a point put on \
                 the bench from a sift_files reconstruction has none; convert the \
                 reconstruction to embedded patches and put the point on the bench again"
            ),
            EvaluateError::TooLarge { bytes, budget } => write!(
                f,
                "this round's tiles would take {} and the budget is {}; \
                 narrow the search or turn out the observations furthest from \
                 the projection",
                shown_bytes(*bytes),
                shown_bytes(*budget)
            ),
            EvaluateError::OutOfMemory { bytes } => {
                write!(f, "{bytes} bytes could not be allocated for the reading")
            }
            EvaluateError::ChannelCountsDiffer {
                image,
                channels,
                first_image,
                first_channels,
            } => write!(
                f,
                "{}",
                channel_counts_differ(*image, *channels, *first_image, *first_channels)
            ),
            EvaluateError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            EvaluateError::Cancelled => write!(f, "the reading was cancelled"),
        }
    }
}

impl std::error::Error for EvaluateError {}

/// The sentence [`EvaluateError::ChannelCountsDiffer`] and the fit's refusal
/// of the same name say.
pub(super) fn channel_counts_differ(
    image: u32,
    channels: usize,
    first_image: u32,
    first_channels: usize,
) -> String {
    format!(
        "image {image}'s photograph has {channels} channels and image {first_image}'s has \
         {first_channels}; a track's photographs must have one channel count"
    )
}

/// A byte count as a refusal says it: `"512 MB"`, `"1.5 MB"`, `"96 KB"`.
///
/// Rounded to the unit that leaves a number a person can hold, because the
/// sentence is read on a status line and the exact byte is not the point.
pub(super) fn shown_bytes(bytes: usize) -> String {
    const KB: usize = 1 << 10;
    const MB: usize = 1 << 20;
    const GB: usize = 1 << 30;
    match bytes {
        b if b >= 10 * GB => format!("{} GB", b / GB),
        b if b >= GB => format!("{:.1} GB", b as f64 / GB as f64),
        b if b >= 10 * MB => format!("{} MB", b / MB),
        b if b >= MB => format!("{:.1} MB", b as f64 / MB as f64),
        b if b >= KB => format!("{} KB", b / KB),
        b => format!("{b} bytes"),
    }
}

impl From<Cancelled> for EvaluateError {
    fn from(_: Cancelled) -> Self {
        EvaluateError::Cancelled
    }
}

/// A cancelled read is the evaluation's own [`EvaluateError::Cancelled`].
impl From<PhotographReadError> for EvaluateError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => EvaluateError::Cancelled,
            e => EvaluateError::Photograph(e),
        }
    }
}

/// The localizer's error as an evaluation's. Not a `From` impl, which any
/// caller could reach with a [`LocalizeError::Input`]: an evaluation builds
/// input the localizer cannot refuse.
fn localize_error(e: LocalizeError) -> EvaluateError {
    match e {
        LocalizeError::OutOfMemory { bytes } => EvaluateError::OutOfMemory { bytes },
        LocalizeError::Photograph(e) => EvaluateError::Photograph(e),
        LocalizeError::Cancelled => EvaluateError::Cancelled,
        // Every evaluation checks each observation's image against the
        // views first (`check_observation_views`) and builds the seeds
        // parallel to the views it localizes.
        LocalizeError::Input(e) => panic!("an evaluation localizes only checked views: {e}"),
    }
}

/// What one evaluation read.
///
/// The counts are of every observation of the track, whatever its verdict: an
/// evaluation reads the `out` ones too, so a refusal is shown beside the number
/// it would have been judged on.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub struct EvaluateReport {
    /// The stage it ran at.
    pub stage: StageKind,
    /// How many observations came back with a reading: at the track stage,
    /// the ones the keypoint localizer read (a
    /// [`seed_shift_px`](super::track::TrackMeasurement::seed_shift_px)),
    /// whether or not they have a score against the bitmap.
    pub measured: usize,
    /// How many came back with an [`Unmeasured`] reason instead.
    pub unmeasured: usize,
    /// How many the bars can judge ([`bar_checks`](super::steps::bar_checks)
    /// answers for): at the cluster stage the measured ones, and at the track
    /// stage the ones with a score against the stored bitmap, whether or not
    /// the localizer read them. None on a track with no bitmap to score
    /// against.
    pub scored: usize,
    /// At the cluster stage, the observation the template was cut around. The
    /// kernel picks it -- the largest-scale usable member -- so this is where
    /// it landed, and it is `None` when no member could anchor one.
    pub reference: Option<usize>,
    /// At the cluster stage, how many of the [`Self::unmeasured`]
    /// observations the kernel did not evaluate because their seed's affine
    /// shape is elongated past
    /// [`MAX_PATCH_ELONGATION`],
    /// its larger singular value over its smaller
    /// ([`ClusterRefineResult::elongated_members`](crate::patch::cluster_refine::ClusterRefineResult::elongated_members)).
    /// Zero at the track stage.
    pub elongated: usize,
    /// At the track stage, where the track's point stands: what the reading was
    /// made against, rather than anything this step computed. A unit bearing
    /// direction when [`Self::at_infinity`], and a world point otherwise.
    #[value(with = crate::bench::value_forms::optional_point3)]
    pub position: Option<Point3<f64>>,
    /// At the track stage, whether the track's patch is a bearing (`w == 0`).
    ///
    /// Beside the position because three numbers are not self-describing: the
    /// same triple is a place or a direction depending on this, and printing a
    /// bearing as a position reads as a point one unit from the world origin.
    pub at_infinity: bool,
    /// At the track stage, the condition number of the triangulation the track
    /// carries.
    pub condition_number: Option<f64>,
    /// How many unpinned observations the repaint after the reading turned
    /// `in`. Zero when the track the evaluation read carried a
    /// [`RepaintMark`], because that evaluation does not repaint.
    pub turned_in: usize,
    /// How many it turned `out`.
    pub turned_out: usize,
}

impl std::fmt::Display for EvaluateReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total = self.measured + self.unmeasured;
        match self.stage {
            StageKind::Cluster => {
                write!(f, "measured {} of {total} observations", self.measured)?;
                match self.reference {
                    Some(reference) => write!(f, " against observation {reference}")?,
                    None => write!(f, "; no observation could anchor a template")?,
                }
                if self.elongated > 0 {
                    write!(
                        f,
                        "; {} not evaluated for an affine shape elongated past {}",
                        self.elongated, MAX_PATCH_ELONGATION
                    )?;
                }
                Ok(())
            }
            StageKind::Track => {
                write!(f, "measured {} of {total} observations", self.measured)?;
                if self.scored < self.measured {
                    write!(f, " ({} scored against the bitmap)", self.scored)?;
                }
                match (self.position, self.at_infinity) {
                    (Some(p), false) => write!(f, " at ({:.4}, {:.4}, {:.4})", p.x, p.y, p.z),
                    (Some(p), true) => {
                        write!(f, " along ({:.4}, {:.4}, {:.4}) at infinity", p.x, p.y, p.z)
                    }
                    (None, _) => write!(f, "; the track stands nowhere"),
                }
            }
        }?;
        if self.turned_in + self.turned_out > 0 {
            write!(
                f,
                "; the bars turned {} in and {} out",
                self.turned_in, self.turned_out
            )?;
        }
        Ok(())
    }
}

/// Fill the measurement slots of every observation of `track`, whatever its
/// verdict, at the stage it is in, then let the bars decide the unpinned
/// verdicts from those readings, and change nothing else about it.
///
/// `images` is one [`ProjectedImage`] per image of `edited`, indexed by image
/// index -- the decoded pixels the kernels need, which a reconstruction value
/// does not carry, exactly as every other photometric step of the bench takes
/// them.
///
/// **At the cluster stage** every observation's seed is a member of an
/// in-memory `.matches` cluster, and
/// [`refine_cluster_patches`](crate::patch::cluster_refine::refine_cluster_patches)
/// is run over it: the kernel picks the reference (its largest-scale usable
/// member), cuts the template there, and warps every other seed onto it. What
/// lands in each observation's slot is the refined position and shape, the
/// achieved ZNCC, the drift from the seed, the observation's own tile
/// self-similarity and the kernel's `member_status`, which is that stage's own
/// account of a member it could not fit. The template's half-width is the
/// cluster's own
/// [`ClusterPayload::radius`](super::track::ClusterPayload::radius) rather than
/// the one in `options`, so the square the round registers is the square the
/// seeds were written against. No pose is read.
///
/// **At the track stage** the track's patch is read in every view, at the pixel
/// that view's observation already sits at: one round of the localizer aligns
/// each to the render of the track's reference observation (the reference the
/// track holds where its row is in the round, and otherwise the
/// reference-view rule's pick) and finds the correlation peak within the
/// track's [`max_shift_px`](super::track::Thresholds::max_shift_px) of it.
/// What lands in each slot is how far the peak sits from the observation's
/// own keypoint
/// ([`seed_shift_px`](super::track::TrackMeasurement::seed_shift_px)), how far
/// that keypoint sits from the point's projection, the reprojection error, the
/// ray angle and the tile self-similarity -- and, for an observation no round
/// could read, the [`Unmeasured`] reason instead. Each row's tile follows the
/// track's patch surface where it is measured in the track's frame and the
/// value holds patch surfaces at the tiles' resolution
/// (`specs/core/bench/editable-track.md` § "The patch surface"), and is the
/// flat square's otherwise. Every row's tile is then
/// scored against the stored bitmap the track holds, into
/// [`plain_zncc`](super::track::TrackMeasurement::plain_zncc) and
/// [`blur_matched_zncc`](super::track::TrackMeasurement::blur_matched_zncc), the
/// one the bars judge, with the readings beside them, and so is the tile at
/// the pixel a fit refused to walk a row to, where one is recorded
/// ([`walked_blur_matched_zncc`](super::track::TrackMeasurement::walked_blur_matched_zncc)); a track
/// with no bitmap gets no such score, and its rows say
/// [`Unmeasured::NoBitmap`]. This call does not render the bitmap;
/// [`evaluate_rendering_bitmap`] does. **The keypoint itself is not written**, nor the position, the patch frame or
/// the bitmap: what a reading gives back is the same track with its own account
/// of itself.
///
/// **Then the bars decide every unpinned observation**, in both directions:
/// the readings are painted onto the unpinned rows exactly as
/// [`apply_thresholds`] paints them, best score
/// first and one `in` per image, so an unpinned verdict is always what the bars
/// say about the latest reading. An added observation, which joined `out` with
/// nothing measured, is taken in by the evaluation that first measures it when
/// it clears every bar; a row a step moved past a bar is turned out, and one
/// moved back is turned in. A pinned verdict is never moved.
///
/// **An evaluation that only follows a repaint does not repaint again.** A
/// track-stage reading is scored against the rows that are `in`, so when the
/// repaint changes the `in` set the readings it returns were taken under the
/// old set, and the track returned carries a [`RepaintMark`] saying so. An
/// evaluation of a track that still carries it ([`EditableTrack::repainted`])
/// reads the rows under the new set and leaves every verdict where it is. That
/// bounds the flipping a repaint could otherwise start, a row turned in
/// dropping another below a bar and that one's turn moving the first back,
/// to one extra reading. [`evaluate_rendering_bitmap`] is the exception: it
/// repaints a marked track when the bitmap moves, as its own documentation
/// says. [`EvaluateReport::turned_in`] and
/// [`EvaluateReport::turned_out`] say what the repaint moved.
///
/// The reference-view rule is run over the rows that are `in` when the track
/// is read, and the repaint then runs it again over the rows that are still
/// `in` ([`apply_thresholds`]), so a row the repaint turns `out` is never left
/// named as the reference view. The pair readings it decides on were still
/// taken under the old set, which the [`RepaintMark`] says; the evaluation
/// that follows reads them under the new one.
///
/// `progress` is where the call names its phases, the names the batch kernels
/// carry: `refine` and `self-similarity` at the cluster stage, and `localize`,
/// `self-similarity`, `reference view` and `scores` at the track stage,
/// `reference view` holding member coherence's render detail phases. A
/// detailed `progress` also records a `walked tiles` detail phase between
/// `self-similarity` and `reference view`, holding the renders at the pixels a
/// fit refused to walk rows to. Pass `&Progress::none()` to report nothing.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{evaluate, EvaluateOptions};
/// # use sfmtool_core::progress::Progress;
/// # use sfmtool_core::EditedReconstruction;
/// # fn run(
/// #     track: &sfmtool_core::bench::EditableTrack,
/// #     edited: &EditedReconstruction,
/// #     images: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (read, report) = evaluate(
///     track,
///     edited,
///     images,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &EvaluateOptions::default(),
///     &Progress::none(),
/// )?;
/// println!("{report}");           // "measured 12 of 12 observations at (…)"
/// # let _ = read;
/// # Ok(())
/// # }
/// ```
pub fn evaluate(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError> {
    evaluate_keeping_tiles(track, edited, images, pool, options, progress)
        .map(|(read, report, _)| (read, report))
}

/// The tiles a track-stage evaluation rendered, kept for a bitmap render that
/// follows it ([`evaluate_rendering_bitmap`]).
struct KeptTiles {
    /// Per observation that had a pixel to render at: its row and its tile.
    tiles: Vec<(usize, ViewTile)>,
    /// Per observation a fit refused to walk: its row and its tile at the
    /// pixel the walk would have reached
    /// ([`TrackMeasurement::walked_to`](super::track::TrackMeasurement::walked_to)).
    walked: Vec<(usize, ViewTile)>,
    /// The resolution the tiles were rendered at.
    resolution: usize,
    /// How the tiles were rendered, through the track's measured patch
    /// surface or on the flat square, which decides the weights a score reads
    /// them with
    /// ([`PatchWindow::for_render`](crate::patch::normal_refine::PatchWindow::for_render)).
    render: TileRender,
}

/// [`evaluate`] before its repaint, with the tiles a track-stage reading
/// rendered.
fn read_keeping_tiles(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport, Option<KeptTiles>), EvaluateError> {
    check_views(edited, images)?;
    evaluate_preconditions(track)?;
    match &track.stage {
        Stage::Cluster(payload) => {
            let (read, report) = evaluate_cluster(track, payload, images, pool, options, progress)?;
            Ok((read, report, None))
        }
        Stage::Track(payload) => {
            let options = options.at_resolution(options.patch_resolution(&edited.base));
            let surface = RenderSurface::of_track(
                track,
                &edited.base,
                options.localize.resolution.max(2) as usize,
            );
            let (read, report, kept) = evaluate_track(
                track,
                images,
                pool,
                payload,
                surface.as_ref(),
                &options,
                progress,
            )?;
            Ok((read, report, Some(kept)))
        }
    }
}

/// [`evaluate`]'s repaint of `read`, the reading of `track`: the bars painted
/// onto the unpinned rows ([`apply_thresholds`]), unless the evaluation only
/// follows a repaint of `track`'s, with what it moved counted in `report`.
fn repaint(
    track: &EditableTrack,
    read: EditableTrack,
    report: &mut EvaluateReport,
) -> EditableTrack {
    if track.repainted() {
        return read;
    }
    let (mut painted, repaint) = apply_thresholds(&read);
    report.turned_in = repaint.turned_in;
    report.turned_out = repaint.turned_out;
    if repaint.changed {
        painted.repaint = RepaintMark::of(&painted);
    }
    painted
}

/// [`evaluate`], with the tiles a track-stage reading rendered.
fn evaluate_keeping_tiles(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport, Option<KeptTiles>), EvaluateError> {
    let (read, mut report, kept) =
        read_keeping_tiles(track, edited, images, pool, options, progress)?;
    let painted = repaint(track, read, &mut report);
    report.scored = judged_count(&painted);
    Ok((painted, report, kept))
}

/// [`evaluate`], with the track-stage bitmap rendered again where it needs
/// to be, and the bars judging the scores against the bitmap the track ends
/// with.
///
/// The track is read, and then, in turn:
///
/// 1. **Render.** The bitmap is rendered where the patch stands, moving
///    nothing, when the track has a patch frame and either has no bitmap, or
///    holds a reference observation ([`TrackPayload::reference`]) whose row is
///    not pinned and is not the row the reference-view rule picks. The row
///    rendered from is the reference the track holds
///    ([`EditableTrack::held_reference`]) where it holds one, and otherwise
///    the rule's pick, so the reference and the pick are one row on an
///    unpinned track; where the rule finds no eligible row, nothing is
///    rendered and the bitmap stands. Where the track has no bitmap and that
///    render gives none (fewer than two `in` rows carry a keypoint, a
///    rule the render from the reading's tile and the render of its own
///    share, or no `in` row is eligible), a **bitmap for judging** is
///    rendered instead ([`TrackPayload::bitmap_for_judging`]), from the rule's
///    pick among every row with a keypoint, `in` or `out`, so the bars still
///    have scores to judge and a loosened bar can turn rows back `in`; where
///    no row is eligible there is none, and no row is scored. It stands while
///    fewer than two `in` rows carry a keypoint; once two do, the next pass
///    renders by the usual rule. Every row is scored against
///    the new bitmap ([`score_bitmap`]).
/// 2. **Repaint.** The bars judge those scores ([`apply_thresholds`]).
/// 3. When the repaint moved a verdict, the rule has been run again over the
///    rows still `in`, and when its pick is now another row the bitmap moves
///    to it: back to 1, and the rows are scored and judged against the new
///    bitmap.
///
/// So every verdict the bars set is judged on a score read against the bitmap
/// the track is returned with. The loop stops when a repaint moves nothing,
/// when the bitmap needs no move, or when the pick returns to a row the
/// bitmap was already rendered from since the last step: the rule then
/// alternates between rows, and the bitmap stays where it is, with the pick
/// on another row. That and the wait between an unpin that hands the
/// reference on and the render are the two cases in which an unpinned
/// track's reference and pick differ, and the next step reads it afresh.
///
/// A track carrying the [`RepaintMark`] of an evaluation's repaint is read
/// without repainting, as [`evaluate`] reads it, unless its bitmap moves: a
/// new bitmap means new scores, which the bars judge. The mark records the
/// rows the bitmap has been rendered from since the step, so a chain of such
/// evaluations cannot move it back and forth.
///
/// What a caller runs after a step that dropped the bitmap or unpinned the
/// reference row: SfM Explorer's live evaluation after every step, Track at
/// Pixel's reading after it moves the patch, and the end of every normal step
/// ([`grown_plane_normal`](super::normal::grown_plane_normal) and the others).
/// The render reuses the tile the reading already made of the row rendered
/// from, where it is on the bitmap's grid with the render's sampler, and the
/// scores are read off the reading's tiles; otherwise the render and the
/// scoring run as their own calls.
///
/// A cluster and a track with no patch come back as [`evaluate`] returns them.
/// [`EvaluateReport::turned_in`] and [`EvaluateReport::turned_out`] count the
/// rows whose verdict the call changed, from the track it was given to the
/// one it returns.
///
/// # Errors
///
/// [`evaluate`]'s.
pub fn evaluate_rendering_bitmap(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    fit: &super::fit::FitOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError> {
    let (read, mut report, kept) =
        read_keeping_tiles(track, edited, images, pool, options, progress)?;
    let placed = read.track().is_some_and(|p| p.patch_frame.is_some());
    let Some(kept) = kept.filter(|_| placed) else {
        let painted = repaint(track, read, &mut report);
        report.scored = judged_count(&painted);
        return Ok((painted, report));
    };
    let marked = track.repainted();
    // The rows the bitmap has been rendered from since the last step: carried
    // by the mark of the evaluations that follow it, and empty after a step.
    let rendered_from: Vec<Option<usize>> = if marked {
        track.repaint.rendered_from().to_vec()
    } else {
        Vec::new()
    };
    let settled = settle(
        read,
        rendered_from,
        !marked,
        bitmap_target,
        |current, from| {
            progress.check_cancel()?;
            render_and_score(
                current, from, &kept, edited, images, pool, options, fit, progress,
            )
        },
    )?;
    let mut current = settled.track;
    if settled.repainted {
        current.repaint = RepaintMark::after_renders(&current, settled.rendered_from);
    }
    let (turned_in, turned_out) = verdicts_moved(track, &current);
    report.turned_in = turned_in;
    report.turned_out = turned_out;
    report.scored = judged_count(&current);
    Ok((current, report))
}

/// What [`settle`] ends with.
pub(super) struct Settled {
    /// The track, its bitmap where the loop left it and its verdicts judged
    /// against that bitmap.
    pub(super) track: EditableTrack,
    /// The rows the bitmap has been rendered from since the last step, the
    /// ones the loop was given followed by its own renders.
    pub(super) rendered_from: Vec<Option<usize>>,
    /// Whether a repaint moved a verdict.
    pub(super) repainted: bool,
}

/// [`evaluate_rendering_bitmap`]'s loop over `current`, a reading: render
/// where `target` ([`bitmap_target`]) says, with `render` (`render_and_score`),
/// then repaint, until a repaint moves nothing, the bitmap needs no move, or
/// `target` names a row in `rendered_from` while the track has a bitmap to
/// keep. `judge` says whether the reading's scores are to be judged when no
/// render runs: false for a marked reading, which only re-reads. Kept apart
/// from the render so that the loop's exits can be tested with a render and
/// a target that a test controls.
pub(super) fn settle(
    mut current: EditableTrack,
    mut rendered_from: Vec<Option<usize>>,
    mut judge: bool,
    target: impl Fn(&EditableTrack) -> Option<Option<usize>>,
    mut render: impl FnMut(&EditableTrack, Option<usize>) -> Result<EditableTrack, EvaluateError>,
) -> Result<Settled, EvaluateError> {
    let mut repainted = false;
    // The `in` rows when the loop last rendered a bitmap for judging: such a
    // bitmap counts as one to keep only while they are the same rows, so a
    // repaint that turns rows `in` gets a render by the usual rule.
    let mut judged_with: Option<Vec<usize>> = None;
    // Each pass renders from a row not rendered from before, or stops; the
    // bound only guards a bitmap that each repaint drops again.
    for _ in 0..current.observations.len() + 2 {
        if let Some(from) = target(&current) {
            let has_bitmap = current.track().is_some_and(|p| {
                p.bitmap.is_some()
                    && (!p.bitmap_for_judging
                        || judged_with.as_ref() == Some(&current.in_observations()))
            });
            if has_bitmap && rendered_from.contains(&from) {
                break;
            }
            current = render(&current, from)?;
            rendered_from.push(from);
            judged_with = current
                .track()
                .is_some_and(|p| p.bitmap_for_judging)
                .then(|| current.in_observations());
            judge = true;
        }
        if !judge {
            break;
        }
        let (painted, repaint) = apply_thresholds(&current);
        current = painted;
        judge = false;
        if !repaint.changed {
            break;
        }
        repainted = true;
    }
    Ok(Settled {
        track: current,
        rendered_from,
        repainted,
    })
}

/// The row `track`'s bitmap is to be rendered from, when it is to be
/// rendered: `Some(Some(row))` for that row's tile, `Some(None)` for the
/// render's own rule (its pick, or no bitmap where it finds no eligible row),
/// and `None` when the bitmap stands.
///
/// A track with no patch frame has nothing to render. One with no bitmap is
/// rendered, from the reference it holds or the rule's pick, and so is one
/// whose bitmap is for judging only
/// ([`TrackPayload::bitmap_for_judging`]) once a row is `in`; while none is,
/// that bitmap stands.
///
/// A bitmap that names no row (a fused mean an older file stores, or one
/// stored before the reference was recorded, which a point at `-1` carries)
/// moves to the rule's pick from the rule's last reading, whatever the pins,
/// as every writer renders a point at `-1`; the render then names the pick as
/// the reference. Where the rule picks none, it stands, since no render would
/// replace it. Where the rule has not read the track yet, there is no
/// pick to move to, and where the pick carries no keypoint or fewer than two
/// `in` rows do, no render takes the pick's tile, so it stands there too.
///
/// A bitmap that names a row stands where its pinned row holds the
/// reference, whatever the rule picks, and where the rule has not read the
/// track yet: no row carries a standing to name a pick. Otherwise it moves to
/// the rule's pick when that is another row, and stands where the rule picks
/// none, since no render would replace it.
pub fn bitmap_target(track: &EditableTrack) -> Option<Option<usize>> {
    let payload = track.track()?;
    payload.patch_frame.as_ref()?;
    let held = track.held_reference();
    let stored = track.reference_view_pick();
    if payload.bitmap.is_none() || track.bitmap_pending() {
        return Some(held.or(stored));
    }
    // A bitmap for judging stands while the `in` rows give no bitmap of
    // their own: fewer than two of them carry a keypoint.
    if payload.bitmap_for_judging {
        return (keyed_in_rows(track) >= 2).then_some(held.or(stored));
    }
    let Some(reference) = payload.reference else {
        // A bitmap that names no row moves to the rule's pick (a reading of
        // the rule is implied), where a render can take that row's tile: the
        // row carries a keypoint and two `in` rows do. Otherwise the render
        // would ignore the row and could pick another, at every rendering
        // evaluation.
        let keyed = |row: usize| {
            track.observations[row]
                .track
                .as_ref()
                .is_some_and(|m| m.keypoint.is_some())
        };
        return stored
            .filter(|&row| keyed(row) && keyed_in_rows(track) >= 2)
            .map(Some);
    };
    // A track the rule has not read yet has no pick to move to.
    let read = track
        .observations
        .iter()
        .any(|o| o.track.as_ref().is_some_and(|m| m.reference_view.is_some()));
    if !read {
        return None;
    }
    if held == Some(reference) {
        return None;
    }
    stored.filter(|&pick| pick != reference).map(Some)
}

/// How many of `track`'s `in` rows carry a keypoint: the rows a render of
/// the bitmap reads, which makes none from fewer than two.
fn keyed_in_rows(track: &EditableTrack) -> usize {
    track
        .observations
        .iter()
        .filter(|o| {
            o.verdict == Verdict::In && o.track.as_ref().is_some_and(|m| m.keypoint.is_some())
        })
        .count()
}

/// `track` with its bitmap rendered from `from` ([`bitmap_target`]) and every
/// row scored against it.
///
/// Where `from` names a row and the reading `kept` holds its tile on the
/// bitmap's grid with the render's sampler, the bitmap is that tile and the
/// scores are read off the reading's tiles. Otherwise the render
/// ([`render_bitmap_in_place_from`](super::fit::render_bitmap_in_place_from))
/// and the scoring ([`score_bitmap`]) run as their own calls, after the old
/// scores are cleared, so a bitmap the scoring cannot read leaves the rows
/// unscored rather than scored against the bitmap it replaced.
#[allow(clippy::too_many_arguments)]
fn render_and_score(
    track: &EditableTrack,
    from: Option<usize>,
    kept: &KeptTiles,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    fit: &super::fit::FitOptions,
    progress: &Progress<'_>,
) -> Result<EditableTrack, EvaluateError> {
    let from_tile =
        from.and_then(|row| bitmap_from_tile_of(track, edited, options, fit, kept, row, progress));
    if let Some(next) = from_tile {
        return Ok(next);
    }
    let mut cleared = track.clone();
    clear_row_scores(&mut cleared, Unmeasured::NoBitmap);
    // A bitmap for judging, or one pending this render, is not kept where
    // the render gives none: the rows are then judged against a new bitmap
    // for judging rather than the one this render was to replace.
    let pending = cleared.bitmap_pending();
    if let Stage::Track(payload) = &mut cleared.stage {
        if payload.bitmap_for_judging || pending {
            payload.drop_bitmap();
        }
    }
    let mut rendered = super::fit::render_bitmap_in_place_from(
        &cleared, edited, images, pool, fit, from, progress,
    )?;
    // No `in` row could hold the reference: the bars judge against a bitmap
    // rendered from every row with a keypoint, so a row can come back `in`.
    if rendered.track().is_some_and(|p| p.bitmap.is_none()) {
        rendered =
            super::fit::render_bitmap_for_judging(&rendered, edited, images, pool, fit, progress)?;
    }
    score_bitmap(&rendered, edited, images, pool, options, progress)
}

/// `track` with row `row`'s tile from the reading `kept` installed as its
/// bitmap and every row scored against it, or `None` where that tile is not
/// the one the render would make: fewer than two `in` rows carry a keypoint
/// (where the render makes no bitmap from the `in` rows), the row is not
/// `in`, has no keypoint or no tile, or the tiles are on another grid or were
/// rendered with another sampler.
fn bitmap_from_tile_of(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    options: &EvaluateOptions,
    fit: &super::fit::FitOptions,
    kept: &KeptTiles,
    row: usize,
    progress: &Progress<'_>,
) -> Option<EditableTrack> {
    let (resolution, channels) = super::fit::bitmap_layout(edited, fit);
    let observation = track.observations.get(row)?;
    let keyed = observation
        .track
        .as_ref()
        .is_some_and(|m| m.keypoint.is_some());
    if !keyed
        || observation.verdict != Verdict::In
        || keyed_in_rows(track) < 2
        || resolution != kept.resolution
        || fit.refine.sampler != options.localize.sampler
    {
        return None;
    }
    let tile = &kept.tiles.iter().find(|(i, _)| *i == row)?.1;
    let (bitmap, color) = super::fit::column_bitmap(&bitmap_from_tile(tile), resolution, channels);
    let mut next = track.clone();
    super::fit::install_bitmap(&mut next, bitmap, Some(row), color);
    score_against_bitmap(&mut next, &kept.tiles, &kept.walked, kept.render, progress);
    Some(next)
}

/// Clear every row's scores against the stored bitmap, as a track whose
/// bitmap is about to be replaced holds them, so the bars leave each row
/// alone until it is scored against the new one
/// ([`bar_checks`](super::steps::bar_checks)). The score of a refused walk's
/// pixel goes with them. A row the localizer read says
/// `reason`: [`Unmeasured::NoBitmap`] where the bitmap was dropped,
/// [`Unmeasured::BitmapPending`] where it is kept until the render.
pub(super) fn clear_row_scores(track: &mut EditableTrack, reason: Unmeasured) {
    for observation in &mut track.observations {
        if let Some(m) = observation.track.as_mut() {
            m.plain_zncc = None;
            m.plain_zncc_middle = None;
            m.plain_zncc_grid = None;
            m.blur_matched_zncc = None;
            m.blur_matched_zncc_middle = None;
            m.blur_matched_zncc_grid = None;
            m.bitmap_blur_sigma = None;
            m.sharper_than_bitmap = None;
            m.clear_walked_scores();
            if m.seed_shift_px.is_some() {
                m.reason = Some(reason);
            }
        }
    }
}

/// How many rows `after` has turned `in` and `out` against `before`, the same
/// rows in the same order.
fn verdicts_moved(before: &EditableTrack, after: &EditableTrack) -> (usize, usize) {
    let mut turned = (0, 0);
    for (b, a) in before.observations.iter().zip(&after.observations) {
        match (b.verdict, a.verdict) {
            (Verdict::Out, Verdict::In) => turned.0 += 1,
            (Verdict::In, Verdict::Out) => turned.1 += 1,
            _ => {}
        }
    }
    turned
}

/// How many of `track`'s rows the bars can judge, the ones
/// [`bar_checks`](super::steps::bar_checks) answers for: at the track stage,
/// those with a score against the stored bitmap.
fn judged_count(track: &EditableTrack) -> usize {
    let stage = track.stage_kind();
    track
        .observations
        .iter()
        .filter(|o| super::steps::bar_checks(o, stage, &track.thresholds).is_some())
        .count()
}

/// Whether `track` can be read at the stage it stands in, judged on the track
/// alone.
///
/// The half of [`evaluate`]'s validation that reads no photograph: whether the
/// track stage has a patch to read against. A caller that runs the evaluation
/// somewhere expensive -- on a worker, after decoding a dozen images -- asks
/// this first and refuses in front of the decode, which is a refusal the person
/// who asked for it sees immediately rather than a task that fails a second
/// later.
///
/// There is no minimum `in` count here, because a reading has no minimum: a
/// track with one sighting is read as one sighting with nothing to correlate
/// against, and that is the answer rather than a refusal. A **fit** does have
/// one, and states it in [`fit_preconditions`](super::fit::fit_preconditions).
///
/// [`evaluate`] calls this before anything else it does with the track, so the
/// two cannot come to disagree about what is refused; what is left to
/// [`evaluate`] is everything that needs the views.
///
/// The cluster stage has no such condition: it registers each seed against a
/// template cut from the photographs, so what it can do is a question about the
/// pixels and not about the track.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{evaluate_preconditions, EditableTrack};
/// # fn run(track: &EditableTrack) -> Result<(), Box<dyn std::error::Error>> {
/// evaluate_preconditions(track)?;   // refuse here, before a photograph is read
/// # Ok(())
/// # }
/// ```
pub fn evaluate_preconditions(track: &EditableTrack) -> Result<(), EvaluateError> {
    match &track.stage {
        Stage::Cluster(_) => Ok(()),
        Stage::Track(payload) if payload.patch_frame.is_none() => Err(EvaluateError::NoPatchFrame),
        Stage::Track(_) => Ok(()),
    }
}

/// Every image of `edited` has a decoded view, and there are at least as many
/// views as images: the kernels index `images` by image index.
pub(super) fn check_views(
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
) -> Result<(), EvaluateError> {
    let expected = edited.image_count();
    if images.len() < expected {
        return Err(EvaluateError::ViewsMissing {
            got: images.len(),
            expected,
        });
    }
    Ok(())
}

/// Every observation, in index order. An `out` observation is read like an
/// `in` one, so the person sees the number the refusal stands beside; only the
/// `in` set decides anything.
pub(super) fn evaluated(track: &EditableTrack) -> Vec<usize> {
    (0..track.observations.len()).collect()
}

/// Every observation names one of `image_count` images.
pub(super) fn check_observation_images(
    track: &EditableTrack,
    image_count: usize,
) -> Result<(), EvaluateError> {
    let mut images = track.observations.iter().map(|o| o.image);
    match images.find(|&image| image as usize >= image_count) {
        Some(image) => Err(EvaluateError::NoView { image }),
        None => Ok(()),
    }
}

/// Every observation names an image the view slice holds, and the
/// photographs they name have one channel count: the kernels compare the
/// views' renders with each other and with one bitmap.
pub(super) fn check_observation_views(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
) -> Result<(), EvaluateError> {
    check_observation_images(track, images.len())?;
    let channels = |image: u32| images[image as usize].source.channels() as usize;
    let Some(first) = track.observations.first() else {
        return Ok(());
    };
    let first_channels = channels(first.image);
    match track
        .observations
        .iter()
        .find(|o| channels(o.image) != first_channels)
    {
        Some(differs) => Err(EvaluateError::ChannelCountsDiffer {
            image: differs.image,
            channels: channels(differs.image),
            first_image: first.image,
            first_channels,
        }),
        None => Ok(()),
    }
}

/// Where an observation currently is, in its image's pixels: the keypoint a
/// track-stage measurement carries, else the cluster stage's refined position
/// or its seed, else nothing.
pub(super) fn seed_of(observation: &Observation) -> Option<[f64; 2]> {
    if let Some(keypoint) = observation.track.as_ref().and_then(|m| m.keypoint) {
        return Some([f64::from(keypoint[0]), f64::from(keypoint[1])]);
    }
    observation.cluster.as_ref().map(|m| m.best_position())
}

// ---- The cluster stage -----------------------------------------------------

/// One seed as the kernel's per-image feature tables hold it: a position and
/// the affine shape at it, in that image's pixels.
type SeedRow = ([f64; 2], [[f64; 2]; 2]);

/// Refine the in-memory cluster every observation's seed makes, and write the
/// kernel's answer into their cluster slots.
///
/// Shared by [`evaluate`] and by [`fit`](super::fit::fit): at the cluster stage
/// the refinement **is** both. There is no geometry to fit -- a cluster is a
/// set of patches registering onto one template, with no point behind them --
/// so the one kernel that reads them writes what it read into the measurement
/// slots and nothing else moves.
pub(super) fn evaluate_cluster(
    track: &EditableTrack,
    payload: &ClusterPayload,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport), EvaluateError> {
    // The cluster's own radius, not the options': the seeds were written
    // against it, so it is what says which square is being registered.
    let params = ClusterRefineParams {
        radius: payload.radius,
        ..options.cluster.clone()
    };
    let mut next = track.clone();
    let mut members: Vec<usize> = Vec::new();
    // The per-image feature tables the kernel reads its seeds out of. The bench
    // holds no `.sift`, so the cluster's own seeds are the detections as far as
    // the kernel is concerned, and a member's "feature index" is its place in
    // its image's list.
    let mut per_image: Vec<Vec<SeedRow>> = vec![Vec::new(); images.len()];
    let mut member_images: Vec<u32> = Vec::new();
    let mut member_features: Vec<u32> = Vec::new();
    for &i in &evaluated(track) {
        let observation = &track.observations[i];
        let image = observation.image as usize;
        if image >= images.len() {
            return Err(EvaluateError::NoView {
                image: observation.image,
            });
        }
        let Some(measurement) = &observation.cluster else {
            // Nothing said where this observation sits in its image, so there
            // is no seed to warp a template onto.
            continue;
        };
        member_images.push(observation.image);
        member_features.push(per_image[image].len() as u32);
        per_image[image].push((measurement.seed_position, measurement.seed_shape));
        members.push(i);
    }

    let positions: Vec<Array2<f32>> = per_image
        .iter()
        .map(|rows| Array2::from_shape_fn((rows.len(), 2), |(k, c)| rows[k].0[c] as f32))
        .collect();
    let shapes: Vec<Array3<f32>> = per_image
        .iter()
        .map(|rows| Array3::from_shape_fn((rows.len(), 2, 2), |(k, r, c)| rows[k].1[r][c] as f32))
        .collect();
    let features: Vec<FeatureGeometry<'_>> = positions
        .iter()
        .zip(&shapes)
        .map(|(p, s)| FeatureGeometry {
            positions_xy: p.view(),
            affine_shapes: s.view(),
        })
        .collect();
    let sources: Vec<&TiledPhotograph> = images.iter().map(|v| v.source).collect();

    let result = {
        let mut phase = progress.phase("refine");
        let result = refine_cluster_patches_borrowed(
            &sources,
            pool,
            &features,
            &[0, members.len() as u32],
            &member_images,
            &member_features,
            &params,
            progress,
        )?;
        progress_note!(phase, "{} observations", members.len());
        result
    };

    let mut measured = 0;
    for (k, &i) in members.iter().enumerate() {
        let status = result.member_status[k];
        let fitted = status.is_measured();
        let measurement = next.observations[i]
            .cluster
            .as_mut()
            .expect("every member carries the seed it was built from");
        measurement.position = fitted.then(|| {
            [
                result.member_positions[[k, 0]],
                result.member_positions[[k, 1]],
            ]
        });
        measurement.shape = fitted.then(|| {
            [
                [
                    result.member_affine_shapes[[k, 0, 0]],
                    result.member_affine_shapes[[k, 0, 1]],
                ],
                [
                    result.member_affine_shapes[[k, 1, 0]],
                    result.member_affine_shapes[[k, 1, 1]],
                ],
            ]
        });
        measurement.zncc = finite(f64::from(result.member_zncc[k]));
        measurement.zncc_middle = finite(f64::from(result.member_zncc_middle[k]));
        measurement.zncc_grid = measurement
            .zncc
            .map(|_| result.member_zncc_grid[k].map(|row| row.map(f64::from)));
        // The drift in grid px, the unit of the bar: the refined position's
        // offset from the seed in the seed's keypoint frame, scaled to the
        // template grid.
        measurement.shift_px = measurement
            .position
            .and_then(|position| {
                grid_drift(
                    measurement.seed_position,
                    measurement.seed_shape,
                    position,
                    &params,
                )
            })
            .and_then(finite);
        measurement.status = Some(status);
        if fitted {
            measured += 1;
        }
    }

    // The tile self-similarity, at each member's **seed** geometry, where the
    // kernel cuts the tile it registers.
    // One view's kept regions per image the members are in: the reference
    // member's template below reads the grid its self-similarity read.
    let mut regions: Vec<Option<ViewRegions<'_>>> = images.iter().map(|_| None).collect();
    {
        let mut phase = progress.phase("self-similarity");
        for &i in &members {
            let observation = &track.observations[i];
            let measurement = observation
                .cluster
                .as_ref()
                .expect("every member carries the seed it was built from");
            let next_measurement = next.observations[i]
                .cluster
                .as_mut()
                .expect("the same member");
            let similarity = tile_self_similarity(
                regions[observation.image as usize].get_or_insert_with(|| {
                    ViewRegions::new(images[observation.image as usize].source, pool)
                }),
                measurement.seed_position,
                measurement.seed_shape,
                &params,
                progress,
            )?;
            next_measurement.zncc_self_similarity_radius = similarity.radius;
            next_measurement.zncc_self_similarity_radius_middle = similarity.middle;
            next_measurement.zncc_self_similarity_radius_grid = similarity.grid;
            next_measurement.zncc_self_similarity_ellipse = similarity.ellipse;
            next_measurement.zncc_self_similarity_ellipse_middle = similarity.ellipse_middle;
            next_measurement.zncc_self_similarity_ellipse_grid = similarity.ellipse_grid;
            next_measurement.zncc_self_similarity_surface = similarity.surface;
            next_measurement.zncc_self_similarity_tolerance = similarity.tolerance;
        }
        progress_note!(phase, "{} observations", members.len());
    }

    // Where the kernel cut the template, and the tile it cut.
    let reference = (result.reference_members[0] != REFERENCE_UNREFINABLE)
        .then(|| members[result.reference_members[0] as usize]);
    let template = match reference {
        Some(i) => {
            let observation = &track.observations[i];
            match observation.cluster.as_ref() {
                Some(measurement) => sample_source_member_grid(
                    regions[observation.image as usize].get_or_insert_with(|| {
                        ViewRegions::new(images[observation.image as usize].source, pool)
                    }),
                    measurement.seed_position,
                    measurement.seed_shape,
                    &params,
                    progress,
                )?,
                None => None,
            }
        }
        None => None,
    };
    let template = template.map(|grid| {
        let resolution = params.resolution.max(2) as usize;
        let channels = grid.len() / (resolution * resolution);
        ClusterTemplate {
            samples: Array3::from_shape_vec((resolution, resolution, channels), grid)
                .expect("the sampler fills every grid cell of every channel"),
        }
    });
    next.stage = Stage::Cluster(ClusterPayload {
        reference: reference.unwrap_or(payload.reference),
        radius: payload.radius,
        template,
    });

    Ok((
        next,
        EvaluateReport {
            stage: StageKind::Cluster,
            measured,
            unmeasured: evaluated(track).len() - measured,
            reference,
            elongated: result.elongated_members,
            position: None,
            at_infinity: false,
            condition_number: None,
            scored: 0,
            turned_in: 0,
            turned_out: 0,
        },
    ))
}

/// One tile's ZNCC self-similarity readings: the radius over the whole core,
/// its middle and each cell of the grid's split, in grid px, their ellipses,
/// and the whole core's ZNCC surface.
#[derive(Default)]
struct TileSelfSimilarity {
    radius: Option<f64>,
    middle: Option<f64>,
    grid: Option<[[f64; 3]; 3]>,
    /// The whole core's ellipse, in grid px, image px and along the patch's
    /// axes, as far as each can be computed.
    ellipse: Option<SelfSimilarityEllipseUnits>,
    /// The same for the middle square.
    ellipse_middle: Option<SelfSimilarityEllipseUnits>,
    /// Each cell's ellipse, in grid px.
    ellipse_grid: Option<[[SelfSimilarityEllipse; 3]; 3]>,
    surface: Option<Vec<f64>>,
    tolerance: Option<f64>,
}

/// What a tile's grid is, for converting its self-similarity readings out of
/// grid px: the image px per grid px at the tile's centre, and the patch frame
/// the `R×R` tile was rendered through, where there is one.
struct TileGeometry<'a> {
    jacobian: Option<[[f64; 2]; 2]>,
    patch_frame: Option<&'a OrientedPatch>,
}

/// Read an interleaved `R × R × C` tile's self-similarity the overlap way,
/// with the default parameters, and measure the whole tile's and the middle's
/// ellipses through `geometry`.
///
/// The tile is read with no pixels from outside it: at each shift only the
/// samples both windows hold, and that carry data, are correlated, as the
/// culls read a stored bitmap. The channels are read by
/// [`InterleavedTile`]'s rule, a second or fourth channel as alpha. `data`
/// flags the samples that carry data, one per sample, row-major, alpha 0
/// taking a sample out as well; `None` means every sample does. A tile of a
/// shape that rule refuses has no reading.
fn score_self_similarity(
    samples: &[f32],
    channels: usize,
    resolution: usize,
    data: Option<&[bool]>,
    geometry: &TileGeometry<'_>,
) -> TileSelfSimilarity {
    if resolution < 3 {
        return TileSelfSimilarity::default();
    }
    let Ok(tile) = InterleavedTile::new(samples, resolution, resolution, channels, data) else {
        return TileSelfSimilarity::default();
    };
    let parts =
        zncc_self_similarity_parts(&tile.tile(), tile.data(), &SelfSimilarityParams::default())
            .expect("an InterleavedTile is well formed, and this one is square and at least 3 x 3");
    let units = |reading| {
        SelfSimilarityEllipseUnits::read(
            reading,
            geometry.jacobian,
            geometry.patch_frame,
            resolution,
        )
    };
    TileSelfSimilarity {
        ellipse: units(&parts.whole),
        ellipse_middle: units(&parts.middle),
        radius: Some(parts.whole.radius),
        middle: Some(parts.middle.radius),
        grid: Some(
            parts
                .grid
                .each_ref()
                .map(|row| row.each_ref().map(|cell| cell.radius)),
        ),
        ellipse_grid: Some(
            parts
                .grid
                .each_ref()
                .map(|row| row.each_ref().map(|cell| cell.ellipse)),
        ),
        tolerance: finite(parts.whole.tolerance),
        surface: Some(parts.whole.surface),
    }
}

/// One observation's own tile self-similarity, at its seed geometry: the
/// member's `R×R` grid read through `view`
/// ([`sample_source_member_grid`]), which cluster refinement's member gate
/// reads, so the whole radius here is the number that gate judges. All `None`
/// when the geometry is degenerate or the tile leaves the photograph.
fn tile_self_similarity(
    view: &mut ViewRegions<'_>,
    position: [f64; 2],
    shape: [[f64; 2]; 2],
    params: &ClusterRefineParams,
    progress: &Progress<'_>,
) -> Result<TileSelfSimilarity, PhotographReadError> {
    let Some(tile) = sample_source_member_grid(view, position, shape, params, progress)? else {
        return Ok(TileSelfSimilarity::default());
    };
    let resolution = params.resolution.max(2) as usize;
    let channels = tile.len() / (resolution * resolution);
    // The grid is the seed shape's affine map: one grid px is
    // `2 · radius / R` keypoint-frame units, which the shape carries to image
    // px, columns along the shape's first column.
    let step = 2.0 * params.radius / resolution as f64;
    let geometry = TileGeometry {
        jacobian: Some(shape.map(|row| row.map(|v| v * step))),
        patch_frame: None,
    };
    Ok(score_self_similarity(
        &tile, channels, resolution, None, &geometry,
    ))
}

// ---- The track stage -------------------------------------------------------

/// The rounds one pass over a track's observations takes, and the observations
/// that are in none of them.
///
/// **One round holds one observation per image**, because the localizer
/// registers a *point's* sighting in a view and two sightings in one view are
/// two hypotheses about that view. So the first round is the `in` observations
/// plus every other observation in an image none of them holds, which is the
/// shape the localizer is meant to run over; an
/// observation in an image that is already spoken for gets a round of its own,
/// with the `in` observations minus the one whose image it wants, which is
/// the same question asked about the other hypothesis. Where the one left out
/// is the reference row, that round's reference is the rule's pick among the
/// rest.
pub(super) struct Rounds {
    /// The first round, `in` observations first.
    pub first: Vec<usize>,
    /// The observations that each get a round of their own.
    pub contested: Vec<usize>,
    /// The observations in no round at all, each with the reason, which is a
    /// property of the observation and the geometry rather than of any
    /// correlation.
    pub excluded: Vec<(usize, Unmeasured)>,
}

impl Rounds {
    /// The round one contested observation is read in: the first round's `in`
    /// observations minus the one whose image it wants, plus itself.
    pub(super) fn contested_round(&self, track: &EditableTrack, i: usize) -> Vec<usize> {
        let image = track.observations[i].image;
        let mut round: Vec<usize> = self
            .first
            .iter()
            .copied()
            .filter(|&j| {
                track.observations[j].verdict == Verdict::In && track.observations[j].image != image
            })
            .collect();
        round.push(i);
        round
    }
}

/// Plan the rounds of one pass over `track` against `patch_frame`, and name what each
/// excluded observation was excluded for.
///
/// The five exclusions are the localizer's own up-front refusals, decided here
/// so that the row carries the reason rather than simply going missing from the
/// kernel's answer: no seed at all, a seed off the sensor, a point that does not
/// project into the view, a ray that grazes the patch plane, and a seed further
/// from the projection than `max_seed_offset_px` patch-grid px.
///
/// **The offset bound is a memory bound.** A round's search window is widened to
/// reach its furthest seed and each view's tile is `resolution + 4 · window` on
/// a side, so one far-out observation sizes every tile of its round and the cost
/// is that offset squared per view. Deciding it here means the tile is never
/// asked for: the row is left out of the round carrying
/// [`Unmeasured::SeedTooFar`], and the observations that can be read are read.
pub(super) fn plan_rounds(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    patch_frame: &OrientedPatch,
    localize: &KeypointLocalizeParams,
    max_seed_offset_px: f64,
) -> Rounds {
    let min_grazing_cos = localize.min_grazing_cos;
    let normal = patch_frame.normal();
    let mut excluded: Vec<(usize, Unmeasured)> = Vec::new();
    let readable = |i: usize| -> Result<(), Unmeasured> {
        let observation = &track.observations[i];
        let view = &images[observation.image as usize];
        let Some(seed) = seed_of(observation) else {
            return Err(Unmeasured::NoSeed);
        };
        if !(seed[0] >= 0.0
            && seed[1] >= 0.0
            && seed[0] < f64::from(view.camera.width)
            && seed[1] < f64::from(view.camera.height))
        {
            return Err(Unmeasured::OffSensor);
        }
        // The viewing direction is camera-to-point for a finite point, and the
        // direction itself for one at infinity, exactly as the localizer reads
        // it.
        let d = if patch_frame.w == 0.0 {
            patch_frame.center.coords
        } else {
            patch_frame.center - view.cam_from_world.inverse_translation_origin()
        };
        let norm = d.norm();
        let cosine = if norm > 1e-12 {
            (d.dot(&normal) / norm).abs()
        } else {
            0.0
        };
        if norm <= 1e-12 || cosine < min_grazing_cos {
            return Err(Unmeasured::Grazing { cosine });
        }
        if project_unclipped(view, &patch_frame.center, patch_frame.w).is_none() {
            return Err(Unmeasured::NoProjection);
        }
        // How far the window would have to be widened to reach this seed, and
        // whether that is a widening worth making. A seed the kernel cannot
        // measure an offset for at all -- the same refusals the seeding itself
        // makes -- is left to the round, which seeds it at the projection.
        if let Some(off) = keypoint_grid_offset(patch_frame, view, seed, localize) {
            let offset_px = off[0].hypot(off[1]);
            if offset_px.is_finite() && offset_px > max_seed_offset_px {
                return Err(Unmeasured::SeedTooFar {
                    offset_px,
                    bound_px: max_seed_offset_px,
                });
            }
        }
        Ok(())
    };

    let mut first: Vec<usize> = Vec::new();
    let mut taken: Vec<u32> = Vec::new();
    for &i in &track.in_observations() {
        match readable(i) {
            Ok(()) => {
                taken.push(track.observations[i].image);
                first.push(i);
            }
            Err(why) => excluded.push((i, why)),
        }
    }
    let mut contested: Vec<usize> = Vec::new();
    for i in evaluated(track) {
        if track.observations[i].verdict == Verdict::In {
            continue;
        }
        if let Err(why) = readable(i) {
            excluded.push((i, why));
            continue;
        }
        let image = track.observations[i].image;
        if taken.contains(&image) {
            contested.push(i);
        } else {
            taken.push(image);
            first.push(i);
        }
    }
    Rounds {
        first,
        contested,
        excluded,
    }
}

/// What one round's localizer said about one observation, read at the pixel the
/// observation already sits at.
struct Reading {
    /// How far the correlation peak against the reference render sits from
    /// the observation's own keypoint, in patch-grid px; `NaN` where the
    /// localizer had no reference render to align the observation to or
    /// could not score its tile.
    seed_shift_px: f64,
}

/// Read every observation of `track` against the patch it carries, and write
/// what each one says about itself into its track-stage slot.
///
/// Each observation's tile, and the reference view's pair readings over the
/// `in` ones, read through one [`ViewRegions`] per observation made from
/// `pool`; the localizer's rounds and the tiles at walked pixels read through
/// their own.
fn evaluate_track(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    payload: &TrackPayload,
    surface: Option<&RenderSurface>,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, EvaluateReport, KeptTiles), EvaluateError> {
    // Every tile is read through the frame as the reconstruction stores it,
    // so a tile installed as the bitmap is the one a render of the stored
    // frame makes (`specs/core/patch/reference-view.md` § "The stored
    // bitmap").
    let patch_frame = payload
        .patch_frame
        .as_ref()
        .map(OrientedPatch::at_stored_precision)
        .ok_or(EvaluateError::NoPatchFrame)?;
    check_observation_views(track, images)?;

    let plan = plan_rounds(
        track,
        images,
        &patch_frame,
        &options.localize,
        options.max_seed_offset_px,
    );
    let mut readings: HashMap<usize, Reading> = HashMap::new();
    let mut reasons: HashMap<usize, Unmeasured> = plan.excluded.iter().copied().collect();
    {
        let mut phase = progress.phase("localize");
        let mut rounds = 0;
        read_round(
            track,
            images,
            pool,
            &patch_frame,
            surface,
            &plan.first,
            options,
            &phase,
            &mut readings,
            &mut reasons,
        )?;
        rounds += 1;
        for &i in &plan.contested {
            phase.check_cancel()?;
            let round = plan.contested_round(track, i);
            read_round(
                track,
                images,
                pool,
                &patch_frame,
                surface,
                &round,
                options,
                &phase,
                &mut readings,
                &mut reasons,
            )?;
            rounds += 1;
        }
        progress_note!(phase, "{rounds} rounds, {} observations", readings.len());
    }

    // Per observation: what the correlation said, and what the geometry says
    // about where it sits. The second half is computed for every row that has a
    // pixel at all, read or not -- an observation the localizer could not score
    // still has a distance from the projection, and that distance is often the
    // thing that explains the row.
    let resolution = options.localize.resolution.max(2) as usize;
    let mut next = track.clone();
    let (mut measured, mut unmeasured) = (0, 0);
    // Every rendered observation's tile, kept for the reference view's
    // readings, which correlate the `in` ones in pairs, and for the scores
    // against the stored bitmap, which every observation has. One view's
    // regions per observation, which its tile and its pair readings share.
    let mut kept_tiles: Vec<(usize, ViewTile)> = Vec::new();
    let mut regions: Vec<ViewRegions<'_>> = track
        .observations
        .iter()
        .map(|observation| ViewRegions::new(images[observation.image as usize].source, pool))
        .collect();
    {
        let mut phase = progress.phase("self-similarity");
        for i in evaluated(track) {
            phase.check_cancel()?;
            let observation = &track.observations[i];
            let view = &images[observation.image as usize];
            let mut measurement = observation.track.clone().unwrap_or_default();
            let reading = readings.get(&i);
            measurement.seed_shift_px = reading.and_then(|r| finite(r.seed_shift_px));
            // The localizer's refusal. Where the localizer read the row, the
            // reason is settled with its score against the bitmap
            // (`score_against_bitmap`).
            measurement.reason = match measurement.seed_shift_px {
                Some(_) => None,
                None => Some(reasons.get(&i).copied().unwrap_or(Unmeasured::Unscorable)),
            };
            measurement.plain_zncc = None;
            measurement.plain_zncc_middle = None;
            measurement.plain_zncc_grid = None;
            measurement.clear_walked_scores();
            measurement.projection_offset_px = None;
            measurement.reprojection_error = None;
            measurement.ray_angle_deg = None;
            measurement.zncc_self_similarity_radius = None;
            measurement.zncc_self_similarity_radius_middle = None;
            measurement.zncc_self_similarity_radius_grid = None;
            measurement.zncc_self_similarity_ellipse = None;
            measurement.zncc_self_similarity_ellipse_middle = None;
            measurement.zncc_self_similarity_ellipse_grid = None;
            measurement.zncc_self_similarity_surface = None;
            measurement.zncc_self_similarity_tolerance = None;
            measurement.viewing_angle_deg = None;
            measurement.tilt_direction_deg = None;
            measurement.zoom = None;
            measurement.reading_options = None;
            measurement.coverage = None;
            measurement.clipped_share = None;
            measurement.pair_zncc = None;
            measurement.pair_zncc_grid = None;
            measurement.cell_deficit = None;
            measurement.blur_matched_zncc = None;
            measurement.blur_matched_zncc_middle = None;
            measurement.blur_matched_zncc_grid = None;
            measurement.bitmap_blur_sigma = None;
            measurement.sharper_than_bitmap = None;
            measurement.reference_view = None;
            measurement.colour_residual = None;
            if let Some(pixel) = seed_of(observation) {
                // The offset is measured from the **patch's** projection,
                // because that is the anchor the localizer renders its tile
                // about and the point the seed offset above was clipped
                // against; the reprojection error below is against the
                // triangulated position, which is the residual a commit
                // stores. For a fitted track the two are one point.
                if let Some((u, v)) = project_unclipped(view, &patch_frame.center, patch_frame.w) {
                    let [du, dv] = view.camera.pixel_offset(pixel, [u, v]);
                    measurement.projection_offset_px = finite(du.hypot(dv));
                }
                if let Some(position) = payload.position {
                    let (error, angle) = observation_metrics(view, &position, patch_frame.w, pixel);
                    measurement.reprojection_error = finite(error);
                    measurement.ray_angle_deg = finite(angle);
                }
                // A keypoint off the photograph names no place on it, so there
                // is no tile to read there and the row keeps its `OffSensor`
                // reason. (Where the slide refuses such a keypoint the tile
                // would be the patch as it stands, which is not where the row
                // points.)
                let on_sensor = pixel[0] >= 0.0
                    && pixel[1] >= 0.0
                    && pixel[0] < f64::from(view.camera.width)
                    && pixel[1] < f64::from(view.camera.height);
                if on_sensor {
                    let tile = render_observation_tile(
                        &patch_frame,
                        tile_surface(surface, observation.image).as_ref(),
                        view,
                        &mut regions[i],
                        Some(pixel),
                        resolution,
                        options.localize.sampler,
                        &phase,
                    )?;
                    let similarity = view_tile_self_similarity(&tile);
                    measurement.zncc_self_similarity_radius = similarity.radius;
                    measurement.zncc_self_similarity_radius_middle = similarity.middle;
                    measurement.zncc_self_similarity_radius_grid = similarity.grid;
                    measurement.zncc_self_similarity_ellipse = similarity.ellipse;
                    measurement.zncc_self_similarity_ellipse_middle = similarity.ellipse_middle;
                    measurement.zncc_self_similarity_ellipse_grid = similarity.ellipse_grid;
                    measurement.zncc_self_similarity_surface = similarity.surface;
                    measurement.zncc_self_similarity_tolerance = similarity.tolerance;
                    measurement.viewing_angle_deg = tile.viewing_angle.map(|a| a.angle_deg);
                    measurement.tilt_direction_deg =
                        tile.viewing_angle.and_then(|a| a.tilt_direction_deg);
                    measurement.zoom = tile
                        .jacobian
                        .map(crate::patch::observation_reading::zoom_of_jacobian);
                    measurement.reading_options =
                        Some(crate::reconstruction::observation_reading_options(
                            options.localize.sampler,
                            resolution,
                            MemberCoherenceParams::default().window,
                        ));
                    measurement.coverage = Some(tile.coverage);
                    measurement.clipped_share = tile.clipped_share;
                    kept_tiles.push((i, tile));
                }
            }
            if measurement.seed_shift_px.is_some() {
                measured += 1;
            } else {
                unmeasured += 1;
            }
            next.observations[i].track = Some(measurement);
        }
        progress_note!(phase, "{} observations", track.observations.len());
    }
    progress.check_cancel()?;
    let walked = walked_tiles(
        track,
        images,
        pool,
        &patch_frame,
        surface,
        options,
        progress,
    )?;
    let in_tiles: Vec<(usize, &ViewTile)> = kept_tiles
        .iter()
        .filter(|(i, _)| next.observations[*i].verdict == Verdict::In)
        .map(|(i, tile)| (*i, tile))
        .collect();
    // The `in` tiles' regions, in the tiles' order: `kept_tiles` runs in
    // observation order.
    let mut in_regions: Vec<&mut ViewRegions<'_>> = regions
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| in_tiles.iter().any(|(t, _)| t == i))
        .map(|(_, r)| r)
        .collect();
    read_reference_view(
        &mut next,
        images,
        &patch_frame,
        surface,
        &in_tiles,
        &mut in_regions,
        options,
        progress,
    )?;
    // Every tile, and the bitmap installed from one, follows the surface
    // where the track carries one (`tile_surface`).
    let render = TileRender::through(surface.is_some());
    score_against_bitmap(&mut next, &kept_tiles, &walked, render, progress);
    let kept = KeptTiles {
        tiles: kept_tiles,
        walked,
        resolution,
        render,
    };

    Ok((
        next,
        EvaluateReport {
            stage: StageKind::Track,
            measured,
            unmeasured,
            reference: None,
            elongated: 0,
            position: payload.position,
            // The payload's flag, not the patch frame's `w`: the two agree wherever a
            // patch frame exists, and the flag is the one a track without a patch frame also
            // carries.
            at_infinity: payload.at_infinity,
            condition_number: payload.condition_number,
            scored: 0,
            turned_in: 0,
            turned_out: 0,
        },
        kept,
    ))
}

/// Align one round's observations to the reference render, where they sit.
///
/// One round of the localizer: the reference is the one [`track_reference`]
/// names, or the reference-view rule's pick from the renders at the round's
/// keypoints, its render at its own keypoint is the template, and the peak of
/// each other observation's shift search against it is where the correlation
/// says that observation would rather be. Nothing is written back to the track
/// here -- the peak is reported as a distance, not taken. The localizer reads
/// through `pool`, and its sub-pixel step reads each view through `surface`,
/// the track's measured patch surface, where it is given.
#[allow(clippy::too_many_arguments)]
fn read_round(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_frame: &OrientedPatch,
    surface: Option<&RenderSurface>,
    round: &[usize],
    options: &EvaluateOptions,
    progress: &Progress<'_>,
    readings: &mut HashMap<usize, Reading>,
    reasons: &mut HashMap<usize, Unmeasured>,
) -> Result<(), EvaluateError> {
    if round.len() < 2 {
        for &i in round {
            reasons.entry(i).or_insert(Unmeasured::NoReference);
        }
        return Ok(());
    }
    let patch_views: Vec<u32> = round.iter().map(|&i| track.observations[i].image).collect();
    let seeds: Vec<Option<[f64; 2]>> = round
        .iter()
        .map(|&i| seed_of(&track.observations[i]))
        .collect();
    let of_image: HashMap<u32, usize> = patch_views
        .iter()
        .copied()
        .zip(round.iter().copied())
        .collect();
    let at_image: HashMap<u32, usize> = patch_views.iter().copied().zip(0..round.len()).collect();

    let params = KeypointLocalizeParams {
        search: search_radius(track, images, patch_frame, round, options),
        ..options.localize.clone()
    };
    // What this round would cost, before a byte of it is asked for: the tile
    // each view renders at the widened window, summed. A round past the budget
    // is refused rather than attempted, because the allocation that would fail
    // is the one that aborts the process.
    let bytes = round_cache_bytes(track, images, round, &params);
    if bytes > options.max_cache_bytes {
        return Err(EvaluateError::TooLarge {
            bytes,
            budget: options.max_cache_bytes,
        });
    }
    let surfaces: Vec<Option<BitmapSurface>> = patch_views
        .iter()
        .map(|&image| tile_surface(surface, image))
        .collect();
    let localized = localize_patch_keypoints(
        patch_frame,
        images,
        pool,
        &patch_views,
        Some(&seeds),
        track_reference(track, round),
        |k| surfaces[k].as_ref(),
        &params,
        progress,
    )
    .map_err(localize_error)?;

    for (slot, &image) in localized.views.iter().enumerate() {
        let (Some(&i), Some(&at)) = (of_image.get(&image), at_image.get(&image)) else {
            continue;
        };
        // The first round's numbers are the ones a row keeps: a contested round
        // re-reads the `in` observations with one of them left out, which
        // answers a question about the *other* hypothesis.
        if readings.contains_key(&i) {
            continue;
        }
        let peak = localized.keypoints[slot];
        // The shift is read between the patch slid onto each end, in grid px,
        // the unit of the bar and of the self-similarity radius: both ends
        // through the same slide the localizer seeds from.
        let view = &images[image as usize];
        let shift = match seeds[at] {
            Some(seed) => grid_distance(patch_frame, view, seed, peak, &params),
            None => f64::NAN,
        };
        let seed_shift_px = if localized.zncc[slot].is_finite() {
            shift
        } else {
            // The kernel gave the view back without scoring it, which is what
            // it does when there is no reference render to align it to. The
            // row keeps its other distances and says that, rather than reading
            // as an unexplained blank.
            reasons.entry(i).or_insert(Unmeasured::NoReference);
            f64::NAN
        };
        readings.insert(i, Reading { seed_shift_px });
    }
    for &i in round {
        if !readings.contains_key(&i) {
            reasons.entry(i).or_insert(Unmeasured::Unscorable);
        }
    }
    Ok(())
}

/// The position in `round` of the reference the localizer and the sub-pixel
/// refiner align the round's views to, or `None` for the reference-view rule
/// to pick one from the renders at the round's keypoints.
///
/// It is the reference the track holds ([`TrackPayload::reference`]) where
/// that row is in the round, `in` and carries a keypoint, and the track's
/// bitmap is not waiting for the render that hands the reference to the rule
/// ([`EditableTrack::bitmap_pending`]). So a pinned reference row is the
/// anchor of every fit and reading, an unpinned one stays the anchor while
/// the rule's renders keep it, and a reference the person moves with
/// [`set_reference`](super::steps::set_reference) is the anchor from the next
/// fit on. A bitmap for judging names no reference
/// ([`TrackPayload::bitmap_for_judging`]), and neither does this.
pub(super) fn track_reference(track: &EditableTrack, round: &[usize]) -> Option<usize> {
    let r = track.track()?.reference?;
    if track.bitmap_pending() {
        return None;
    }
    let row = track.observations.get(r)?;
    let keyed = row.track.as_ref().is_some_and(|m| m.keypoint.is_some());
    if row.verdict != Verdict::In || !keyed {
        return None;
    }
    round.iter().position(|&i| i == r)
}

/// What one round's per-view tiles cost together, in bytes.
///
/// One [`view_cache_bytes`] per observation of the round, at that round's own
/// widened window and its own photograph's channel count. This is the number
/// [`EvaluateOptions::max_cache_bytes`] is a budget on, and it is computed from
/// the parameters alone -- nothing is rendered to find it out.
pub(super) fn round_cache_bytes(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    round: &[usize],
    params: &KeypointLocalizeParams,
) -> usize {
    round
        .iter()
        .map(|&i| {
            let view = &images[track.observations[i].image as usize];
            let channels = view.source.channels() as usize;
            view_cache_bytes(params, channels)
        })
        .fold(0usize, |total, bytes| total.saturating_add(bytes))
}

/// The distance from `from` to `to`, two pixels of `view`, in patch-grid px:
/// between the centres of `patch_frame` slid onto each, which lie in the plane
/// through the centre facing the camera ([`keypoint_grid_offset`]), or `NaN`
/// where the slide refuses either.
pub(super) fn grid_distance(
    patch_frame: &OrientedPatch,
    view: &ProjectedImage<'_>,
    from: [f64; 2],
    to: [f64; 2],
    params: &KeypointLocalizeParams,
) -> f64 {
    match (
        keypoint_grid_offset(patch_frame, view, from, params),
        keypoint_grid_offset(patch_frame, view, to, params),
    ) {
        (Some(a), Some(b)) => (b[0] - a[0]).hypot(b[1] - a[1]),
        _ => f64::NAN,
    }
}

/// The cluster stage's drift from `seed` to `position`, both in source-image
/// px, in patch-grid px: through the inverse of the seed's shape (keypoint-frame
/// units to pixels), then `resolution` grid px across `2 · radius` units.
/// `None` for a singular shape.
fn grid_drift(
    seed: [f64; 2],
    shape: [[f64; 2]; 2],
    position: [f64; 2],
    params: &ClusterRefineParams,
) -> Option<f64> {
    let det = shape[0][0] * shape[1][1] - shape[0][1] * shape[1][0];
    if det == 0.0 || !det.is_finite() || params.radius <= 0.0 {
        return None;
    }
    let d = [position[0] - seed[0], position[1] - seed[1]];
    let u = (shape[1][1] * d[0] - shape[0][1] * d[1]) / det;
    let v = (-shape[1][0] * d[0] + shape[0][0] * d[1]) / det;
    Some(u.hypot(v) * f64::from(params.resolution) / (2.0 * params.radius))
}

/// The search radius one round runs at, in patch-grid px: the track's
/// [`max_shift_px`](super::track::Thresholds::max_shift_px) plus the furthest
/// seed's own offset from the point's projection.
///
/// The bar is the radius because it is the same question: how far from where a
/// sighting sits the correlation may put it. A peak the bar would refuse is
/// one this window can still find, at its edge or past it.
///
/// The kernel anchors its window at that projection and clips a seed beyond
/// `search` back onto the bound, so a window sized for the search radius alone
/// would start a far-out observation short of where it sits and report the
/// correlation of a place the sighting is not. Widening by the furthest offset
/// is what lets every observation be read where it actually is; in return, an
/// observation in a round that holds a far-out seed may report a peak further
/// than the bar from itself, which is the honest reading of a window that had
/// to be that wide.
///
/// The widening is bounded, and the bound is applied a step earlier: a seed past
/// [`EvaluateOptions::max_seed_offset_px`] is not in the round at all
/// ([`plan_rounds`]), so the widest offset this can find is that bound.
fn search_radius(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    patch_frame: &OrientedPatch,
    round: &[usize],
    options: &EvaluateOptions,
) -> f64 {
    let mut widest: f64 = 0.0;
    for &i in round {
        let observation = &track.observations[i];
        let Some(seed) = seed_of(observation) else {
            continue;
        };
        let view = &images[observation.image as usize];
        if let Some(off) = keypoint_grid_offset(patch_frame, view, seed, &options.localize) {
            let distance = off[0].hypot(off[1]);
            if distance.is_finite() {
                widest = widest.max(distance);
            }
        }
    }
    track.thresholds.max_shift_px.max(0.0) + widest
}

/// One observation's reprojection error in px and the angle its ray makes with
/// the direction to `position`, in degrees -- the two numbers the viewer's
/// Track View tabulates for a committed track, over this track's own position
/// and the pixel this observation sits at rather than the stored ones.
///
/// `w` says which `position` is. At `w == 1` the angle is between the sighting's
/// ray and the camera-to-point direction; at `w == 0` `position` is a world
/// bearing and the angle is between the sighting's ray and that bearing, which
/// is the only thing either of them states.
pub(super) fn observation_metrics(
    view: &ProjectedImage<'_>,
    position: &Point3<f64>,
    w: f64,
    keypoint: [f64; 2],
) -> (f64, f64) {
    let Some((u, v)) = project_unclipped(view, position, w) else {
        return (f64::NAN, f64::NAN);
    };
    let [du, dv] = view.camera.pixel_offset(keypoint, [u, v]);
    let error = du.hypot(dv);
    // A keypoint the lens maps no ray to has no angle to measure.
    let Some(ray) = view.camera.pixel_to_ray(keypoint[0], keypoint[1]) else {
        return (error, f64::NAN);
    };
    let ray = Vector3::new(ray[0], ray[1], ray[2]);
    // Homogeneous, because `w` is the whole difference between a place and a
    // direction: the camera-frame vector toward a finite point carries the
    // pose's translation, and the one toward a bearing does not. Applying the
    // translation to a unit direction would measure the angle to a phantom point
    // one unit from the world origin, which is the one thing a bearing is not.
    let towards = view
        .cam_from_world
        .transform_point_homogeneous(position.coords, w);
    let (ray_norm, towards_norm) = (ray.norm(), towards.norm());
    if !(ray_norm > 0.0 && towards_norm > 0.0) {
        return (error, f64::NAN);
    }
    let cos = (ray.dot(&towards) / (ray_norm * towards_norm)).clamp(-1.0, 1.0);
    (error, cos.acos().to_degrees())
}

/// The self-similarity of what one view shows of the patch at its keypoint.
///
/// It reads the view's `R×R` tile
/// ([`render_observation_tile`], the grid every stored patch bitmap is
/// rendered on, through the track's measured surface where it carries one),
/// the overlap way, with no pixels from outside it and only its samples with
/// image data as data, so a sample the warp could not place or the view does
/// not see, black in the tile, is not read as texture. The
/// ellipses are measured through the patch frame the tile was
/// rendered through at resolution `R`: the image px per grid px at its centre
/// and its half-extents.
fn view_tile_self_similarity(tile: &ViewTile) -> TileSelfSimilarity {
    let samples: Vec<f32> = tile.samples.iter().map(|&v| f32::from(v)).collect();
    let geometry = TileGeometry {
        jacobian: tile.jacobian,
        patch_frame: Some(&tile.patch_frame),
    };
    score_self_similarity(
        &samples,
        tile.channels(),
        tile.resolution(),
        Some(&tile.valid),
        &geometry,
    )
}

/// The self-similarity semi-axes, in grid px, an observation's track-stage
/// slot carries for its tile, whole and per cell; a cell is `NaN` where the
/// slot has no cell readings.
fn slot_semi_axes(measurement: Option<&super::track::TrackMeasurement>) -> Option<TileSemiAxes> {
    let m = measurement?;
    Some(TileSemiAxes {
        whole: m.zncc_self_similarity_ellipse?.grid_px.axes,
        grid: m
            .zncc_self_similarity_ellipse_grid
            .map_or([[[f64::NAN; 2]; 3]; 3], |grid| {
                grid.map(|row| row.map(|cell| cell.axes))
            }),
    })
}

/// Read what the reference-view rule needs across the `in` observations whose
/// tiles are in `tiles`, run the rule, and write each one's pair ZNCC, pair ZNCC
/// grid, cell deficit and standing into its track-stage slot.
///
/// The readings are [`read_track`]'s: the pair ZNCC is the median of the
/// observation's row of member coherence's matrix, rendered over the
/// observations' common support with member coherence's window at the
/// evaluation's resolution and sampler, anchored at each observation's
/// keypoint and through the surface its tile follows (`surface`, the track's
/// [`RenderSurface`], where it has one), and the cell readings are taken on
/// the tiles already rendered.
/// The rule ranks by the self-similarity ellipse each slot carries. Timed as
/// the `reference view` phase of `progress`, whose detail phases time member
/// coherence's renders. `regions` is parallel to `tiles`, each reading its
/// observation's photograph.
#[allow(clippy::too_many_arguments)]
fn read_reference_view(
    next: &mut EditableTrack,
    images: &[ProjectedImage<'_>],
    patch_frame: &OrientedPatch,
    surface: Option<&RenderSurface>,
    tiles: &[(usize, &ViewTile)],
    regions: &mut [&mut ViewRegions<'_>],
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<(), EvaluateError> {
    if tiles.is_empty() {
        return Ok(());
    }
    let mut phase = progress.phase("reference view");
    let mut members: Vec<(u32, &mut ViewRegions<'_>)> = tiles
        .iter()
        .map(|(i, _)| next.observations[*i].image)
        .zip(regions.iter_mut().map(|r| &mut **r))
        .collect();
    let keypoints: Vec<Option<[f64; 2]>> = tiles
        .iter()
        .map(|(i, _)| seed_of(&next.observations[*i]))
        .collect();
    let semi_axes: Vec<Option<TileSemiAxes>> = tiles
        .iter()
        .map(|(i, _)| slot_semi_axes(next.observations[*i].track.as_ref()))
        .collect();
    let refs: Vec<&ViewTile> = tiles.iter().map(|(_, tile)| *tile).collect();
    let surfaces: Vec<Option<BitmapSurface>> = tiles
        .iter()
        .map(|(i, _)| tile_surface(surface, next.observations[*i].image))
        .collect();
    let reading = read_track(
        patch_frame,
        images,
        &mut members,
        &keypoints,
        &refs,
        &semi_axes,
        |k| surfaces[k].as_ref(),
        options.localize.sampler,
        &options.reference_view,
        &phase,
    )
    .map_err(|e| {
        e.expect_photograph(
            "an evaluation checks every observation's image and its channel count \
             before reading it, and builds its keypoints, semi-axes and regions \
             parallel to its tiles",
        )
    })?;
    for (k, (i, _)) in tiles.iter().enumerate() {
        if let Some(measurement) = next.observations[*i].track.as_mut() {
            measurement.pair_zncc = reading.pair_zncc[k];
            measurement.pair_zncc_grid = Some(reading.cells.pair_zncc_grid[k]);
            measurement.cell_deficit = finite(reading.cells.deficit[k]);
            measurement.reference_view = reading.choice.standing(k);
        }
    }
    match reading.choice.reference {
        Some(k) => progress_note!(
            phase,
            "{} views, observation {} picked",
            tiles.len(),
            tiles[k].0
        ),
        None => progress_note!(phase, "{} views, none picked", tiles.len()),
    }
    Ok(())
}

/// Score every observation whose tile is in `tiles` against the track's
/// stored bitmap, and write its scores into its track-stage slot: the plain
/// whole-tile, middle and grid scores (`plain_zncc`, `plain_zncc_middle`,
/// `plain_zncc_grid`), and the blur-matched ones beside them
/// (`blur_matched_zncc`, `_middle`, `_grid`), read against the one blurred
/// bitmap, which the bars judge.
///
/// The scores are [`BitmapScorer`]'s, plain and blur-matched, blurring only
/// the bitmap, over member coherence's default window; the observation the
/// bitmap is the render of ([`TrackPayload::reference`]) scores `1` and is not
/// computed. A track with no bitmap, or one whose bitmap is not on the tiles'
/// grid, scores nothing. Every row in `tiles` then has its reason settled
/// ([`settle_reason`]). `walked` holds the tiles at the pixels a fit refused
/// to walk rows to ([`walked_tiles`]), scored the same way into each row's
/// `walked_plain_zncc` and `walked_blur_matched_zncc` with their middle and
/// grid readings. Timed as the
/// `scores` phase of `progress`, with a note of how many observations
/// had the bitmap blurred and how many are sharper than it.
fn score_against_bitmap(
    next: &mut EditableTrack,
    tiles: &[(usize, ViewTile)],
    walked: &[(usize, ViewTile)],
    render: TileRender,
    progress: &Progress<'_>,
) {
    let Stage::Track(payload) = &next.stage else {
        return;
    };
    let Some(first) = tiles.first() else {
        return;
    };
    let resolution = first.1.resolution();
    let planes = payload
        .bitmap
        .as_ref()
        .and_then(|bitmap| stored_bitmap_planes(bitmap.view()))
        .filter(|planes| planes.side == resolution);
    let reference = payload.reference;
    // A bitmap the next render replaces is scored against by no row.
    let pending = next.bitmap_pending();
    let (Some(planes), false) = (planes, pending) else {
        let missing = if pending {
            Unmeasured::BitmapPending
        } else {
            Unmeasured::NoBitmap
        };
        for (i, _) in tiles {
            if let Some(measurement) = next.observations[*i].track.as_mut() {
                settle_reason(measurement, Some(missing));
            }
        }
        return;
    };
    let mut phase = progress.phase("scores");
    let window = MemberCoherenceParams::default().window;
    let mut scorer = BitmapScorer::for_render(&planes, window, render);
    let (mut blurred, mut sharper) = (0usize, 0usize);
    for (i, tile) in tiles {
        let Some(measurement) = next.observations[*i].track.as_mut() else {
            continue;
        };
        if Some(*i) == reference {
            measurement.plain_zncc = Some(1.0);
            measurement.plain_zncc_middle = Some(1.0);
            measurement.plain_zncc_grid = Some([[1.0; 3]; 3]);
            measurement.blur_matched_zncc = Some(1.0);
            measurement.blur_matched_zncc_middle = Some(1.0);
            measurement.blur_matched_zncc_grid = Some([[1.0; 3]; 3]);
            measurement.bitmap_blur_sigma = Some(0.0);
            measurement.sharper_than_bitmap = None;
            settle_reason(measurement, None);
            continue;
        }
        let ellipse = measurement
            .zncc_self_similarity_ellipse
            .map(|e| e.grid_px)
            .filter(|e| e.axes.iter().all(|a| a.is_finite()))
            .map(|e| e.matrix);
        let score = scorer
            .score_tile(tile, ellipse)
            .expect("every tile is rendered at the resolution of the first, the bitmap's side");
        let plain = finite(score.plain_zncc);
        measurement.plain_zncc = plain;
        measurement.plain_zncc_middle = plain.and(finite(score.plain_zncc_middle));
        measurement.plain_zncc_grid = plain.map(|_| score.plain_zncc_grid);
        measurement.blur_matched_zncc = plain.and(finite(score.blur_matched_zncc));
        measurement.blur_matched_zncc_middle = measurement
            .plain_zncc_middle
            .and(finite(score.blur_matched_zncc_middle));
        measurement.blur_matched_zncc_grid = plain.map(|_| score.blur_matched_zncc_grid);
        measurement.bitmap_blur_sigma = plain.map(|_| score.blur_sigma);
        measurement.sharper_than_bitmap = plain.map(|_| score.sharper_than_bitmap);
        settle_reason(measurement, None);
        blurred += usize::from(score.blur_sigma > 0.0);
        sharper += usize::from(score.sharper_than_bitmap);
    }
    for (i, tile) in walked {
        let Some(measurement) = next.observations[*i].track.as_mut() else {
            continue;
        };
        let score = scorer.score_tile(tile, None).expect(
            "a walked tile is rendered at the resolution of the row tiles, the bitmap's side",
        );
        let plain = finite(score.plain_zncc);
        measurement.walked_plain_zncc = plain;
        measurement.walked_plain_zncc_middle = plain.and(finite(score.plain_zncc_middle));
        measurement.walked_plain_zncc_grid = plain.map(|_| score.plain_zncc_grid);
        measurement.walked_blur_matched_zncc = plain.and(finite(score.blur_matched_zncc));
        measurement.walked_blur_matched_zncc_middle = measurement
            .walked_plain_zncc_middle
            .and(finite(score.blur_matched_zncc_middle));
        measurement.walked_blur_matched_zncc_grid = plain.map(|_| score.blur_matched_zncc_grid);
    }
    progress_note!(
        phase,
        "{} observations, bitmap blurred for {blurred}, {sharper} sharper than it",
        tiles.len()
    );
}

/// Settle why a row lacks a reading, once its score against the bitmap has
/// been read: the localizer's own refusal where the localizer could not read
/// it, whether or not the row has a score; otherwise no reason where it has a
/// score, `missing` where the row was not scored for want of a bitmap to
/// score against ([`Unmeasured::NoBitmap`] where the track had none on the
/// tile's grid, [`Unmeasured::BitmapPending`] where the one it holds waits
/// for the next render), and [`Unmeasured::Unscorable`] where it had one.
fn settle_reason(measurement: &mut super::track::TrackMeasurement, missing: Option<Unmeasured>) {
    measurement.reason = if measurement.seed_shift_px.is_none() {
        measurement.reason.or(Some(Unmeasured::Unscorable))
    } else if measurement.plain_zncc.is_some() {
        None
    } else {
        Some(missing.unwrap_or(Unmeasured::Unscorable))
    };
}

/// Score `track`'s observations against the stored bitmap it holds, rendering
/// each observation's tile at its keypoint over the track's patch frame, and
/// return the track with those scores written into its rows.
///
/// [`evaluate`] scores against the bitmap a track holds when it is read. A
/// caller that renders the bitmap after the evaluation, as Track at Pixel does
/// after its member's evaluation
/// ([`render_bitmap_in_place`](super::fit::render_bitmap_in_place)), calls
/// this so that every row carries its score against the bitmap that stands;
/// [`evaluate_rendering_bitmap`] does both after an evaluation. The scores are
/// the ones [`evaluate`] writes, at the same resolution
/// ([`EvaluateOptions::patch_resolution`]) and sampler; nothing else in the
/// rows changes. A track that is not at the track stage, or has no patch frame
/// or no bitmap, comes back unchanged, and so does every row of one whose
/// bitmap is on another grid than that resolution -- a bitmap rendered under
/// a [`FitOptions`](super::fit::FitOptions) whose resolution differs from the
/// evaluation's, on a reconstruction that stores no bitmaps, is not scored.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{render_bitmap_in_place, score_bitmap, EditableTrack,
/// #     EvaluateOptions, FitOptions};
/// # use sfmtool_core::camera::sampler::RegionPool;
/// # use sfmtool_core::EditedReconstruction;
/// # use sfmtool_core::patch::normal_refine::ProjectedImage;
/// # use sfmtool_core::progress::Progress;
/// # fn run(track: &EditableTrack, edited: &EditedReconstruction, views: &[ProjectedImage<'_>])
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let pool = RegionPool::for_kernel_call();
/// let rendered = render_bitmap_in_place(
///     track,
///     edited,
///     views,
///     &pool,
///     &FitOptions::default(),
///     &Progress::none(),
/// )?;
/// let scored = score_bitmap(
///     &rendered,
///     edited,
///     views,
///     &pool,
///     &EvaluateOptions::default(),
///     &Progress::none(),
/// )?;
/// # let _ = scored;
/// # Ok(())
/// # }
/// ```
///
/// The photographs are read through `pool`, the region pool the caller made
/// for this call, with one [`ViewRegions`] for each tile.
///
/// # Errors
///
/// [`EvaluateError::Cancelled`] when `progress` was cancelled,
/// [`EvaluateError::NoView`] when an observation names an image `images`
/// does not hold, and [`EvaluateError::Photograph`] when a read of a
/// photograph failed.
pub fn score_bitmap(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<EditableTrack, EvaluateError> {
    // A clone drops the repaint mark; the scores change nothing a verdict
    // depends on, so the mark carries across.
    let mut next = track.clone();
    next.repaint = track.repaint.carried();
    let Stage::Track(payload) = &track.stage else {
        return Ok(next);
    };
    let (Some(patch_frame), Some(_)) = (payload.patch_frame.as_ref(), payload.bitmap.as_ref())
    else {
        return Ok(next);
    };
    // Through the frame as stored, as every render of the track is.
    let patch_frame = &patch_frame.at_stored_precision();
    check_observation_views(track, images)?;
    let options = options.at_resolution(options.patch_resolution(&edited.base));
    let resolution = options.localize.resolution.max(2) as usize;
    let surface = RenderSurface::of_track(track, &edited.base, resolution);
    let mut tiles: Vec<(usize, ViewTile)> = Vec::new();
    {
        let phase = progress.phase("render tiles");
        for i in evaluated(track) {
            progress.check_cancel()?;
            let observation = &track.observations[i];
            if observation.track.is_none() {
                continue;
            }
            let Some(pixel) = seed_of(observation) else {
                continue;
            };
            let view = &images[observation.image as usize];
            let tile = render_observation_tile(
                patch_frame,
                tile_surface(surface.as_ref(), observation.image).as_ref(),
                view,
                &mut ViewRegions::new(view.source, pool),
                Some(pixel),
                resolution,
                options.localize.sampler,
                &phase,
            )?;
            tiles.push((i, tile));
        }
    }
    let walked = walked_tiles(
        track,
        images,
        pool,
        patch_frame,
        surface.as_ref(),
        &options,
        progress,
    )?;
    score_against_bitmap(
        &mut next,
        &tiles,
        &walked,
        TileRender::through(surface.is_some()),
        progress,
    );
    Ok(next)
}

/// Render the tile at the pixel a fit refused to walk each row to
/// ([`TrackMeasurement::walked_to`](super::track::TrackMeasurement::walked_to)),
/// on the grid and with the sampler a reading renders each row's own tile
/// with, so the two are scored against the bitmap alike. Rows a fit did not
/// refuse have none; the list is usually empty. The renders run inside a
/// `walked tiles` detail phase of `progress`, each reading through a
/// [`ViewRegions`] of its own made from `pool`.
fn walked_tiles(
    track: &EditableTrack,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_frame: &OrientedPatch,
    surface: Option<&RenderSurface>,
    options: &EvaluateOptions,
    progress: &Progress<'_>,
) -> Result<Vec<(usize, ViewTile)>, EvaluateError> {
    let resolution = options.localize.resolution.max(2) as usize;
    let mut phase = progress.detail_phase("walked tiles");
    let mut walked = Vec::new();
    for i in evaluated(track) {
        let observation = &track.observations[i];
        let Some(to) = observation.track.as_ref().and_then(|m| m.walked_to) else {
            continue;
        };
        phase.check_cancel()?;
        let view = &images[observation.image as usize];
        let tile = render_observation_tile(
            patch_frame,
            tile_surface(surface, observation.image).as_ref(),
            view,
            &mut ViewRegions::new(view.source, pool),
            Some(to),
            resolution,
            options.localize.sampler,
            &phase,
        )?;
        walked.push((i, tile));
    }
    progress_note!(phase, "{} observations", walked.len());
    Ok(walked)
}

/// Bring the reference-view readings into line with verdicts that a step has
/// just moved, without reading any photograph.
///
/// The pair readings and the rule's decision are taken over the rows that are
/// `in` when the track is read, so a verdict moved afterwards
/// ([`apply_thresholds`], [`set_verdict`](super::steps::set_verdict)) leaves
/// them describing the old `in` set. Here an `out` row loses its pair ZNCC,
/// pair ZNCC grid, cell deficit and its standing, which an `out` row never
/// carries, and the rule runs again over the rows that are still `in` and that
/// it decided on last time, from the readings they carry, with the default
/// [`ReferenceViewOptions`] at the resolution their tiles were read at. Those
/// readings were taken under the old set; the next evaluation reads them
/// under the new one.
/// A row turned `in` since the reading has no pair readings and no standing
/// until then, because the rule has not read it. So the reference view is
/// always an `in` row, and there is at most one. The scores stay: they
/// are read against the bitmap, which a verdict does not change -- except
/// where the observation the bitmap is the render of turned `out`, when the
/// bitmap is dropped with its reference ([`TrackPayload::reference`]), every
/// row's score against it is cleared, and the next evaluation renders one from
/// the rows that are `in` (or, where fewer than two `in` rows carry a
/// keypoint, a bitmap for judging,
/// [`TrackPayload::bitmap_for_judging`], which this leaves in place).
pub(super) fn restate_reference_view(track: &mut EditableTrack) {
    let mut dropped = false;
    if let Stage::Track(payload) = &mut track.stage {
        let had = payload.bitmap.is_some();
        payload.drop_bitmap_unless_in(&track.observations);
        dropped = had && payload.bitmap.is_none();
    }
    if dropped {
        clear_row_scores(track, Unmeasured::NoBitmap);
    }
    let mut rows = Vec::new();
    for (i, observation) in track.observations.iter_mut().enumerate() {
        let Some(measurement) = observation.track.as_mut() else {
            continue;
        };
        if observation.verdict == Verdict::Out {
            measurement.pair_zncc = None;
            measurement.pair_zncc_grid = None;
            measurement.cell_deficit = None;
            measurement.reference_view = None;
        } else if measurement.reference_view.is_some() {
            rows.push(i);
        }
    }
    if rows.is_empty() {
        return;
    }
    let readings: Vec<ReferenceReadings> = rows
        .iter()
        .map(|&i| {
            let m = track.observations[i].track.as_ref();
            let axes = slot_semi_axes(m).map(|a| a.whole);
            ReferenceReadings {
                coverage: m.and_then(|m| m.coverage),
                clipped_share: m.and_then(|m| m.clipped_share),
                viewing_angle_deg: m.and_then(|m| m.viewing_angle_deg),
                cell_deficit: m.and_then(|m| m.cell_deficit),
                pair_zncc: m.and_then(|m| m.pair_zncc),
                semi_major: axes.map(|a| a[0]),
                semi_minor: axes.map(|a| a[1]),
                max_radius: axes.map(|_| tile_max_radius()),
            }
        })
        .collect();
    let choice = choose_reference_view(&readings, &ReferenceViewOptions::default());
    for (k, &i) in rows.iter().enumerate() {
        if let Some(measurement) = track.observations[i].track.as_mut() {
            measurement.reference_view = choice.standing(k);
        }
    }
}

/// `Some(value)` when it is a number, `None` when the kernel reported nothing.
///
/// A `NaN` out of a kernel means "this was not scored", and the slots say that
/// with `None`; a `NaN` left in a slot would read as a measured failure to the
/// painting, which is a different thing entirely.
pub(super) fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}
