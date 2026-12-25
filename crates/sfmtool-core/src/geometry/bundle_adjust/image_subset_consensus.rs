// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus of several image subset adjustments: one run of
//! [`bundle_adjust_image_subset`] from the same start for each of several
//! seeds, the runs brought into one frame by a similarity, each image given
//! the per-axis median of the poses the runs placed it at, the images the runs
//! disagree on flagged, and every point triangulated once from the images a
//! majority of them placed. The design is
//! `specs/core/geometry/image-subset-consensus.md`.
//!
//! Nothing here is a second implementation of a step: each run is
//! [`bundle_adjust_image_subset`], the scale and offset between runs
//! [`estimate_alignment_at_rotation`], the triangulation [`retriangulate_points_at`] and
//! the final residuals [`residual_norms_at`]. What this module adds is the
//! choice of the reference run, the mean rotation between two runs, the
//! consensus pose, the spread and its flag, and the report.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};

use super::{
    bundle_adjust_image_subset, check_inputs, residual_norms_at, retriangulate_points_at,
    BaCameras, ImageClass, ImageSubset, ImageSubsetAdjustment, ImageSubsetAdjustmentEnd,
    ImageSubsetAdjustmentError, ImageSubsetAdjustmentOptions, ImageSubsetPoint, Inclusion,
};
use crate::analysis::alignment::{estimate_alignment_at_rotation, AlignmentParams};
use crate::geometry::rotation::{orthonormalized, rotation_angle};
use crate::geometry::Se3Transform;
use crate::numeric::median_in_place;
use crate::progress::Progress;

/// The flag's default bound, in units of the runs' σ: an image whose runs
/// place its observations a median of more than 30 σ apart is flagged. The
/// measurements in `specs/core/geometry/image-subset-consensus-measurements.md`
/// chose it.
pub const DEFAULT_FLAG_SPREAD_SIGMAS: f64 = 30.0;

/// The rotation between two runs, and then the scale and offset, are each
/// fitted in as many rounds, over as large a share of the images after the
/// first, as the camera mode of `align_reconstructions` fits a similarity in.
const ALIGN_PARAMS: AlignmentParams = AlignmentParams {
    rounds: 3,
    keep_fraction: 0.8,
    estimate_scale: true,
};

/// The fewest images two runs must both place for one to be brought into the
/// other's frame: with two, the scale would rest on the one distance between
/// their centres.
const MIN_COMMON_IMAGES: usize = 3;

/// The settings of [`bundle_adjust_image_subset_consensus`].
#[derive(Clone, Debug)]
pub struct ImageSubsetConsensusOptions {
    /// The settings of every run, read as [`bundle_adjust_image_subset`]
    /// reads them. Its `refinement.inlier_sigmas` is also the bound of the
    /// report's [`ImageSubsetConsensus::inliers`], and its
    /// `passes.tracks.min_track` and `free_points.cross` are read by the
    /// triangulation from the consensus poses as the run reads them.
    pub run: ImageSubsetAdjustmentOptions,
    /// The seeds, one run each, in the order they run. At least two, each
    /// once. `[0, 1, 2]` by default.
    pub seeds: Vec<u64>,
    /// The flag's bound in units of the runs' σ, the median of the noise
    /// levels the aligned runs' subsets ended at: an image whose spread is
    /// over `flag_spread_sigmas · σ` pixels is flagged
    /// [`ConsensusFlag::Spread`]. [`DEFAULT_FLAG_SPREAD_SIGMAS`] by default.
    /// Positive; `+∞` flags no image for its spread.
    pub flag_spread_sigmas: f64,
}

impl Default for ImageSubsetConsensusOptions {
    fn default() -> Self {
        Self {
            run: ImageSubsetAdjustmentOptions::default(),
            seeds: vec![0, 1, 2],
            flag_spread_sigmas: DEFAULT_FLAG_SPREAD_SIGMAS,
        }
    }
}

/// Why an image's consensus pose is not one the runs agree on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsensusFlag {
    /// No aligned run placed the image. It keeps the pose it was given.
    Unplaced,
    /// Fewer than two aligned runs placed it, or no more than half of them:
    /// its pose is theirs, with no majority to check it against.
    TooFewRuns,
    /// The runs that placed it, a majority, disagree on it: its spread is over
    /// `flag_spread_sigmas` times the runs' σ.
    Spread,
}

/// How the runs placed one image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConsensusImage {
    /// The aligned runs that placed it: the image is in the run's subset and
    /// the passes classed it fitting, or its refinement ended fitting.
    pub runs: usize,
    /// The median, over those runs, of how far each run's pose moves the
    /// image's observations from where the consensus pose puts them, px:
    /// `f · (θ + ‖Δc‖ / d)`, with `θ` the angle between the run's rotation and
    /// the consensus rotation, `Δc` the offset between the centres, `d` the
    /// median distance from the image to the points it observes and `f` its
    /// focal length. `None` where fewer than two runs placed it.
    pub spread_px: Option<f64>,
    /// `None` where the runs agree on it; otherwise why not.
    pub flag: Option<ConsensusFlag>,
}

impl ConsensusImage {
    /// Whether the image has a consensus pose: some aligned run placed it.
    pub fn placed(&self) -> bool {
        self.runs > 0
    }

    /// Whether the runs agree on its pose: placed, by a majority, within the
    /// flag's bound.
    pub fn agreed(&self) -> bool {
        self.flag.is_none()
    }

    /// Whether a majority of the aligned runs placed it: agreed, or flagged
    /// [`ConsensusFlag::Spread`]. The points are triangulated from these
    /// images.
    pub fn by_majority(&self) -> bool {
        matches!(self.flag, None | Some(ConsensusFlag::Spread))
    }
}

/// One seed's run, as [`bundle_adjust_image_subset`] returned it.
#[derive(Clone, Debug)]
pub struct ImageSubsetConsensusRun {
    /// The seed its subset was chosen from.
    pub seed: u64,
    /// Its report: the subset, the passes, σ, each other image's refinement,
    /// each point's end.
    pub adjustment: ImageSubsetAdjustment,
    /// The poses it ended at, in its own frame.
    pub quats: Vec<UnitQuaternion<f64>>,
    /// The translations it ended at, in its own frame.
    pub trans: Vec<Vector3<f64>>,
    /// The similarity taking its frame onto the consensus frame, the
    /// reference run's: the identity for the reference run itself, `None`
    /// where the run was not aligned (it did not end placed, it and the
    /// reference run both placed fewer than three images, or their centres
    /// give no positive scale).
    pub to_consensus: Option<Se3Transform>,
}

/// How [`bundle_adjust_image_subset_consensus`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSubsetConsensusEnd {
    /// Every run ran, at least one ended placed, and the points were
    /// triangulated from the images a majority of the runs placed. How far
    /// that placed the capture is in the report: an early solve can end here
    /// with most images flagged.
    Placed,
    /// No run ended placed: every subset was degenerate. Nothing is written.
    NoRun,
    /// The call was cancelled. Nothing is written.
    Cancelled,
}

/// What [`bundle_adjust_image_subset_consensus`] did. Indexes are those of the
/// arrays the call was given.
#[derive(Clone, Debug)]
pub struct ImageSubsetConsensus {
    /// One per seed, in the order of `options.seeds`.
    pub runs: Vec<ImageSubsetConsensusRun>,
    /// The position in `runs` of the reference run, whose frame the
    /// consensus is in: the run that placed the most images, the smallest
    /// seed among those that placed as many. `None` where no run ended
    /// placed.
    pub reference_run: Option<usize>,
    /// The runs' σ, px: the median of the per-axis noise levels the aligned
    /// runs' subsets ended at, which the flag's bound is in units of. `None`
    /// where no run ended placed.
    pub sigma_px: Option<f64>,
    /// One per image.
    pub images: Vec<ConsensusImage>,
    /// One per point: [`ImageSubsetPoint::Triangulated`] from the images a
    /// majority of the runs placed, or [`ImageSubsetPoint::Kept`], its row and
    /// representation as given. No point is `Adjusted`.
    pub points: Vec<ImageSubsetPoint>,
    /// One per point: `true` where its returned row is a direction.
    pub point_at_infinity: Vec<bool>,
    /// Every observation's reprojection residual norm at the state returned,
    /// px, `+∞` where it has none; empty where nothing was written.
    pub residual_norms: Vec<f64>,
    /// The observations within `run.refinement.inlier_sigmas · sigma_px` at
    /// the state returned, over every observation; 0 where nothing was
    /// written.
    pub inliers: usize,
    /// How the call ended.
    pub end: ImageSubsetConsensusEnd,
}

impl ImageSubsetConsensus {
    /// The images whose flag is `flag`.
    pub fn flagged(&self, flag: ConsensusFlag) -> usize {
        self.images.iter().filter(|i| i.flag == Some(flag)).count()
    }

    /// The images the runs agree on.
    pub fn agreed(&self) -> usize {
        self.images.iter().filter(|i| i.agreed()).count()
    }

    /// The runs brought into the consensus frame, the reference run included.
    pub fn aligned_runs(&self) -> usize {
        self.runs
            .iter()
            .filter(|r| r.to_consensus.is_some())
            .count()
    }
}

/// The refusals of [`bundle_adjust_image_subset_consensus`]. Nothing is
/// written on an error.
#[derive(Clone, Debug, PartialEq)]
pub enum ImageSubsetConsensusError {
    /// What [`bundle_adjust_image_subset`] refuses of the arrays, the subset
    /// size or `options.run`.
    Run(ImageSubsetAdjustmentError),
    /// Fewer than two seeds: one run has nothing to agree with.
    TooFewSeeds {
        /// The seeds given.
        count: usize,
    },
    /// A seed given twice, which would run the same subset twice.
    SeedRepeated {
        /// The seed.
        seed: u64,
    },
    /// `flag_spread_sigmas` is not positive, or is `NaN`.
    FlagSpread {
        /// The value given.
        value: f64,
    },
}

impl std::fmt::Display for ImageSubsetConsensusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Run(e) => e.fmt(f),
            Self::TooFewSeeds { count } => write!(
                f,
                "{count} seed(s) given; the consensus needs at least 2 runs to compare"
            ),
            Self::SeedRepeated { seed } => write!(f, "seed {seed} is given twice"),
            Self::FlagSpread { value } => write!(
                f,
                "flag_spread_sigmas is {value}; it must be positive (+inf flags no spread)"
            ),
        }
    }
}

impl std::error::Error for ImageSubsetConsensusError {}

impl From<ImageSubsetAdjustmentError> for ImageSubsetConsensusError {
    fn from(e: ImageSubsetAdjustmentError) -> Self {
        Self::Run(e)
    }
}

/// Runs [`bundle_adjust_image_subset`] from the same start for each seed,
/// takes the consensus of the runs and flags the images they disagree on:
/// the first part of step 4 of the subset pipeline of
/// `specs/drafts/bundle-adjustment-scaling.md`.
///
/// 1. **The runs.** One run per entry of `options.seeds`, each from the
///    arrays as given with a random subset of `size` images, or rig frames
///    with `image_frame`, at `options.run`. They run in turn; each is
///    parallel inside.
/// 2. **One frame.** Of the runs that ended placed, the one that placed the
///    most images, the smallest seed on a tie, is the reference. Each other
///    run is brought into its frame by a similarity fitted from the images
///    both runs placed: the rotation from the cameras' orientations alone,
///    the chordal mean of their rotation differences, and then the scale and
///    offset from their centres, each trimmed as the camera mode of
///    `align_reconstructions` trims. A run that shares fewer than three
///    placed images with the reference, or whose centres give no positive
///    scale, is not aligned and takes no part.
/// 3. **The consensus pose** of an image some aligned run placed is the
///    per-axis median of those runs' centres and the per-component median of
///    their rotations as unit quaternions, each on the hemisphere of the
///    smallest seed's, normalized. Its spread is the median over those runs
///    of how far each moves its observations from where the consensus pose
///    puts them ([`ConsensusImage::spread_px`]).
/// 4. **The flag.** An image no aligned run placed is
///    [`ConsensusFlag::Unplaced`] and keeps its pose; one placed by fewer than
///    two aligned runs, or by no more than half of them, is
///    [`ConsensusFlag::TooFewRuns`]; one whose spread is over
///    `options.flag_spread_sigmas` times the runs' σ is
///    [`ConsensusFlag::Spread`].
/// 5. **The points.** Every point is triangulated from its observations in
///    the images a majority of the aligned runs placed (agreed, or flagged
///    for their spread), at their consensus poses, by the re-triangulation
///    the single run uses, each starting unplaced; a point with fewer than two
///    usable observations there keeps its row.
///
/// The consensus poses (and the start pose of every unplaced image), the
/// points and their representations are written where the call ends
/// [`ImageSubsetConsensusEnd::Placed`]; on any other end nothing is written.
///
/// **Order and threads.** Each run's result does not depend on the thread
/// count, the reference is chosen by placed images and seed rather than by
/// the order the runs ran, and the medians do not depend on the order of
/// their values, so neither does the call's result.
///
/// `progress` carries a phase per run, "run one seed's image subset
/// adjustment", inside which the run reports its own, and one for the
/// points, "triangulate from the consensus poses". A cancel is read before
/// each run, by each run, and before the triangulation; a cancelled call ends
/// [`ImageSubsetConsensusEnd::Cancelled`].
///
/// # Errors
///
/// [`ImageSubsetConsensusError::Run`] for what [`bundle_adjust_image_subset`]
/// refuses of the arrays, the size or `options.run`;
/// [`ImageSubsetConsensusError::TooFewSeeds`] and
/// [`ImageSubsetConsensusError::SeedRepeated`] for `options.seeds`; and
/// [`ImageSubsetConsensusError::FlagSpread`] for a bound that is not
/// positive. Nothing is written on an error.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_image_subset_consensus(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>,
    size: usize,
    options: &ImageSubsetConsensusOptions,
    progress: &Progress<'_>,
) -> Result<ImageSubsetConsensus, ImageSubsetConsensusError> {
    let seeds = &options.seeds;
    if seeds.len() < 2 {
        return Err(ImageSubsetConsensusError::TooFewSeeds { count: seeds.len() });
    }
    for (k, &seed) in seeds.iter().enumerate() {
        if seeds[..k].contains(&seed) {
            return Err(ImageSubsetConsensusError::SeedRepeated { seed });
        }
    }
    if options.flag_spread_sigmas.is_nan() || options.flag_spread_sigmas <= 0.0 {
        return Err(ImageSubsetConsensusError::FlagSpread {
            value: options.flag_spread_sigmas,
        });
    }
    let (n_img, n_pt) = (quats.len(), points.len());
    let (_, is_dir_in) = check_inputs(
        cameras,
        n_img,
        trans.len(),
        n_pt,
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        None,
        None,
        false,
    )
    .map_err(ImageSubsetAdjustmentError::Input)?;

    // 1. The runs, in turn, each from the arrays as given.
    let mut weights = vec![0.9 / seeds.len() as f32; seeds.len()];
    weights.push(0.1);
    let parts = progress.split_weights(&weights);
    let mut runs = Vec::with_capacity(seeds.len());
    let mut cancelled = false;
    for (&seed, part) in seeds.iter().zip(&parts) {
        if progress.is_cancelled() {
            cancelled = true;
            break;
        }
        let mut q = quats.to_vec();
        let mut t = trans.to_vec();
        let mut rows = points.to_vec();
        let phase = part.phase("run one seed's image subset adjustment");
        let adjustment = bundle_adjust_image_subset(
            cameras,
            &mut q,
            &mut t,
            &mut rows,
            uv,
            obs_img,
            obs_pt,
            Some(&is_dir_in),
            image_frame,
            &ImageSubset::Random { size, seed },
            &options.run,
            &phase,
        )?;
        drop(phase);
        if adjustment.end == ImageSubsetAdjustmentEnd::Cancelled {
            cancelled = true;
        }
        runs.push(RunState {
            seed,
            adjustment,
            quats: q,
            trans: t,
            points: rows,
        });
        if cancelled {
            break;
        }
    }
    let unplaced = vec![
        ConsensusImage {
            runs: 0,
            spread_px: None,
            flag: Some(ConsensusFlag::Unplaced),
        };
        n_img
    ];
    if cancelled {
        let none = vec![None; runs.len()];
        return Ok(assemble(
            runs,
            none,
            None,
            None,
            unplaced,
            &is_dir_in,
            ImageSubsetConsensusEnd::Cancelled,
        ));
    }

    // 2. The reference run, and every other run brought into its frame.
    let placed: Vec<Vec<bool>> = runs.iter().map(|r| placed_images(r, n_img)).collect();
    let reference = (0..runs.len())
        .filter(|&k| runs[k].adjustment.end == ImageSubsetAdjustmentEnd::Placed)
        .max_by(|&a, &b| {
            let count = |k: usize| placed[k].iter().filter(|&&p| p).count();
            count(a)
                .cmp(&count(b))
                .then(runs[b].seed.cmp(&runs[a].seed))
        });
    let Some(reference) = reference else {
        let none = vec![None; runs.len()];
        return Ok(assemble(
            runs,
            none,
            None,
            None,
            unplaced,
            &is_dir_in,
            ImageSubsetConsensusEnd::NoRun,
        ));
    };
    let aligned: Vec<Option<Se3Transform>> = (0..runs.len())
        .map(|k| {
            if k == reference {
                Some(Se3Transform::identity())
            } else if runs[k].adjustment.end != ImageSubsetAdjustmentEnd::Placed {
                None
            } else {
                align_runs(&runs[k], &runs[reference], &placed[k], &placed[reference])
            }
        })
        .collect();

    // Each aligned run's poses in the consensus frame, and its distance from
    // each image to the points it observes, in that frame's units.
    let members: Vec<Member> = (0..runs.len())
        .filter_map(|k| {
            aligned[k]
                .as_ref()
                .map(|tf| Member::new(k, &runs[k], tf, &placed[k], obs_img, obs_pt))
        })
        .collect();
    let mut sigmas: Vec<f64> = members
        .iter()
        .filter_map(|m| runs[m.run].adjustment.sigma_px)
        .collect();
    let sigma = median_in_place(&mut sigmas);
    let n_aligned = members.len();

    // 3 and 4. Each image's consensus pose, its spread and its flag.
    let mut q_out = quats.to_vec();
    let mut t_out = trans.to_vec();
    let mut images = Vec::with_capacity(n_img);
    for i in 0..n_img {
        let by: Vec<PlacedPose> = members
            .iter()
            .filter(|m| m.placed[i])
            .map(|m| PlacedPose {
                seed: runs[m.run].seed,
                rotation: m.rotation[i],
                centre: m.centre[i],
                distance: m.distance[i],
            })
            .collect();
        let Some(pose) = consensus_pose(&by) else {
            images.push(unplaced[i]);
            continue;
        };
        q_out[i] = pose.rotation;
        t_out[i] = -(pose.rotation * pose.centre);
        let spread_px = pose.spread.map(|s| focal_px(cameras, i) * s);
        let flag = if by.len() < 2 || 2 * by.len() <= n_aligned {
            Some(ConsensusFlag::TooFewRuns)
        } else if spread_px.is_some_and(|s| s > options.flag_spread_sigmas * sigma) {
            Some(ConsensusFlag::Spread)
        } else {
            None
        };
        images.push(ConsensusImage {
            runs: by.len(),
            spread_px,
            flag,
        });
    }

    // 5. Every point, from the images a majority placed.
    if progress.is_cancelled() {
        return Ok(assemble(
            runs,
            aligned,
            Some(reference),
            Some(sigma),
            images,
            &is_dir_in,
            ImageSubsetConsensusEnd::Cancelled,
        ));
    }
    let phase = parts[seeds.len()].phase("triangulate from the consensus poses");
    let mut inclusion = Inclusion::everything(obs_img.len(), n_pt, n_img);
    for (class, image) in inclusion.images.iter_mut().zip(&images) {
        *class = if image.by_majority() {
            ImageClass::Fitting
        } else {
            ImageClass::Unconstrained
        };
    }
    let targets = vec![true; n_pt];
    let mut placed_rows = vec![[f64::NAN; 3]; n_pt];
    let mut placed_dir = is_dir_in.clone();
    retriangulate_points_at(
        cameras,
        &q_out,
        &t_out,
        &mut placed_rows,
        &mut placed_dir,
        uv,
        obs_img,
        obs_pt,
        None,
        &inclusion,
        &targets,
        options.run.free_points.cross,
        options.run.passes.tracks.min_track,
        &phase,
    )
    .map_err(ImageSubsetAdjustmentError::Passes)?;
    drop(phase);
    let mut rows = points.to_vec();
    let mut is_dir = is_dir_in.clone();
    let mut point_ends = vec![ImageSubsetPoint::Kept; n_pt];
    for p in 0..n_pt {
        if placed_rows[p].iter().all(|c| c.is_finite()) {
            rows[p] = placed_rows[p];
            is_dir[p] = placed_dir[p];
            point_ends[p] = ImageSubsetPoint::Triangulated;
        }
    }
    let residual_norms = residual_norms_at(
        cameras,
        &q_out,
        &t_out,
        &rows,
        uv,
        obs_img,
        obs_pt,
        Some(&is_dir),
        None,
    )
    .map_err(ImageSubsetAdjustmentError::Input)?;
    let bound = options.run.refinement.inlier_sigmas * sigma;
    let inliers = residual_norms.iter().filter(|&&r| r <= bound).count();
    quats.copy_from_slice(&q_out);
    trans.copy_from_slice(&t_out);
    points.copy_from_slice(&rows);
    let mut out = assemble(
        runs,
        aligned,
        Some(reference),
        Some(sigma),
        images,
        &is_dir,
        ImageSubsetConsensusEnd::Placed,
    );
    out.points = point_ends;
    out.residual_norms = residual_norms;
    out.inliers = inliers;
    Ok(out)
}

/// The report, with every point kept and no residuals: what is returned where
/// nothing is written, and what the placed end fills in.
fn assemble(
    runs: Vec<RunState>,
    aligned: Vec<Option<Se3Transform>>,
    reference_run: Option<usize>,
    sigma_px: Option<f64>,
    images: Vec<ConsensusImage>,
    point_at_infinity: &[bool],
    end: ImageSubsetConsensusEnd,
) -> ImageSubsetConsensus {
    ImageSubsetConsensus {
        runs: runs
            .into_iter()
            .zip(aligned)
            .map(|(r, to_consensus)| ImageSubsetConsensusRun {
                seed: r.seed,
                adjustment: r.adjustment,
                quats: r.quats,
                trans: r.trans,
                to_consensus,
            })
            .collect(),
        reference_run,
        sigma_px,
        images,
        points: vec![ImageSubsetPoint::Kept; point_at_infinity.len()],
        point_at_infinity: point_at_infinity.to_vec(),
        residual_norms: Vec::new(),
        inliers: 0,
        end,
    }
}

/// The focal length of image `i` through its intrinsics, px: the geometric
/// mean of its two.
fn focal_px(cameras: &BaCameras<'_>, i: usize) -> f64 {
    let (fx, fy) = cameras.image_intrinsics(i).focal_lengths();
    (fx * fy).abs().sqrt()
}

/// One run's state as it returned.
struct RunState {
    seed: u64,
    adjustment: ImageSubsetAdjustment,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
}

/// The images a run placed: its subset's images the passes classed fitting
/// and the others whose refinement ended fitting; none where it did not end
/// placed.
fn placed_images(run: &RunState, n_img: usize) -> Vec<bool> {
    let mut placed = vec![false; n_img];
    let a = &run.adjustment;
    if a.end != ImageSubsetAdjustmentEnd::Placed {
        return placed;
    }
    for (&i, &class) in a.subset.iter().zip(&a.subset_classes) {
        placed[i] = class == ImageClass::Fitting;
    }
    for r in &a.refined {
        placed[r.image] = r.fits();
    }
    placed
}

fn centre_of(q: &UnitQuaternion<f64>, t: &Vector3<f64>) -> Vector3<f64> {
    -(q.inverse() * t)
}

/// The similarity taking `run`'s frame onto `reference`'s, fitted from the
/// images both placed: the rotation is the trimmed chordal mean of the
/// differences between each camera's rotations in the two runs, and the scale
/// and offset then map the centres at that rotation. The centres take no part
/// in the rotation, since an error in a centre is not an error in where its
/// camera looks and would turn the whole run. `None` where they share fewer
/// than [`MIN_COMMON_IMAGES`], or no positive scale maps the centres.
fn align_runs(
    run: &RunState,
    reference: &RunState,
    placed: &[bool],
    placed_reference: &[bool],
) -> Option<Se3Transform> {
    let common: Vec<usize> = (0..placed.len())
        .filter(|&i| placed[i] && placed_reference[i])
        .collect();
    let n = common.len();
    if n < MIN_COMMON_IMAGES {
        return None;
    }
    let keep = ((ALIGN_PARAMS.keep_fraction * n as f64).round() as usize).max(MIN_COMMON_IMAGES);
    // Per image, the rotation from the run's world to the reference's.
    let between: Vec<Matrix3<f64>> = common
        .iter()
        .map(|&i| {
            (reference.quats[i].inverse() * run.quats[i])
                .to_rotation_matrix()
                .into_inner()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    let mut kept = n;
    let mut rotation = Matrix3::identity();
    for _ in 0..ALIGN_PARAMS.rounds {
        rotation = orthonormalized(&order[..kept].iter().map(|&k| between[k]).sum());
        let off: Vec<f64> = between
            .iter()
            .map(|r| rotation_angle(&(rotation.transpose() * r)))
            .collect();
        order.sort_unstable_by(|&a, &b| off[a].total_cmp(&off[b]).then(a.cmp(&b)));
        kept = keep;
    }
    let centres = |r: &RunState| -> Vec<f64> {
        common
            .iter()
            .flat_map(|&i| <[f64; 3]>::from(centre_of(&r.quats[i], &r.trans[i])))
            .collect()
    };
    let fit = estimate_alignment_at_rotation(
        &centres(run),
        &centres(reference),
        n,
        &rotation,
        AlignmentParams {
            keep_fraction: keep as f64 / n as f64,
            ..ALIGN_PARAMS
        },
    )
    .ok()?;
    (fit.scale.is_finite() && fit.scale > 0.0).then_some(fit)
}

/// One aligned run's pose of one image, in the consensus frame.
struct PlacedPose {
    seed: u64,
    rotation: UnitQuaternion<f64>,
    centre: Vector3<f64>,
    /// The median distance to the points it observes, `+∞` for none.
    distance: f64,
}

/// An image's consensus pose.
struct ConsensusPose {
    rotation: UnitQuaternion<f64>,
    centre: Vector3<f64>,
    /// The median over the runs of `θ + ‖Δc‖ / d`, in radians: `None` for one
    /// run.
    spread: Option<f64>,
}

/// The per-axis median centre and per-component median rotation of `by`, and
/// how far its poses spread from them; `None` where `by` is empty. The result
/// does not depend on the order of `by`, nor on which of `q` and `-q` each
/// rotation is given as, but for the sign the smallest seed's has.
fn consensus_pose(by: &[PlacedPose]) -> Option<ConsensusPose> {
    let first = by.iter().min_by_key(|p| p.seed)?.rotation.coords;
    let mut parts: [Vec<f64>; 7] = Default::default();
    for p in by {
        let mut c = p.rotation.coords;
        if c.dot(&first) < 0.0 {
            c = -c;
        }
        // nalgebra stores (i, j, k, w).
        for a in 0..4 {
            parts[a].push(c[a]);
        }
        for a in 0..3 {
            parts[4 + a].push(p.centre[a]);
        }
    }
    let [i, j, k, w, x, y, z] = parts.map(|mut v| median_in_place(&mut v));
    let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, i, j, k));
    let centre = Vector3::new(x, y, z);
    let spread = (by.len() >= 2).then(|| {
        let mut distances: Vec<f64> = by.iter().map(|p| p.distance).collect();
        let d = median_in_place(&mut distances);
        let mut moved: Vec<f64> = by
            .iter()
            .map(|p| {
                let along = (p.centre - centre).norm() / d;
                p.rotation.angle_to(&rotation) + if along.is_finite() { along } else { 0.0 }
            })
            .collect();
        median_in_place(&mut moved)
    });
    Some(ConsensusPose {
        rotation,
        centre,
        spread,
    })
}

/// An aligned run, its poses in the consensus frame.
struct Member {
    run: usize,
    placed: Vec<bool>,
    /// World-to-camera rotations in the consensus frame.
    rotation: Vec<UnitQuaternion<f64>>,
    /// Centres in the consensus frame.
    centre: Vec<Vector3<f64>>,
    /// Per image, the median distance from its centre to the finite points
    /// the run placed that it observes, in the consensus frame's units; `+∞`
    /// where there is none.
    distance: Vec<f64>,
}

impl Member {
    fn new(
        k: usize,
        run: &RunState,
        to_consensus: &Se3Transform,
        placed: &[bool],
        obs_img: &[u32],
        obs_pt: &[u32],
    ) -> Member {
        let n_img = run.quats.len();
        let world = to_consensus.rotation.to_rotation_matrix();
        let world_q =
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(world));
        let centre: Vec<Vector3<f64>> = (0..n_img)
            .map(|i| {
                to_consensus.scale * (world * centre_of(&run.quats[i], &run.trans[i]))
                    + to_consensus.translation
            })
            .collect();
        let rotation: Vec<UnitQuaternion<f64>> =
            run.quats.iter().map(|q| q * world_q.inverse()).collect();
        let a = &run.adjustment;
        let mut by_image: Vec<Vec<f64>> = vec![Vec::new(); n_img];
        for (&i, &p) in obs_img.iter().zip(obs_pt) {
            let (i, p) = (i as usize, p as usize);
            if a.points[p] != ImageSubsetPoint::Kept && !a.point_at_infinity[p] {
                let x = Vector3::from(run.points[p]);
                let d = (x - centre_of(&run.quats[i], &run.trans[i])).norm();
                if d.is_finite() {
                    by_image[i].push(d);
                }
            }
        }
        let distance = by_image
            .iter_mut()
            .map(|v| {
                if v.is_empty() {
                    f64::INFINITY
                } else {
                    to_consensus.scale * median_in_place(v)
                }
            })
            .collect();
        Member {
            run: k,
            placed: placed.to_vec(),
            rotation,
            centre,
            distance,
        }
    }
}

#[cfg(test)]
mod tests;
