// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Choosing a subset of a reconstruction's points and observations: at most a
//! number of points, at most a number of observations in each image, and at
//! least a number in each image where the image has them, taken in an order the
//! caller chooses.
//!
//! [`SfmrReconstruction::select_point_subset`] decides and returns two masks;
//! [`SfmrReconstruction::filter_observations_by_mask`] builds the value those
//! masks describe. The split exists because one caller, a bundle adjustment
//! choosing its working set, wants the masks and not a new value.
//!
//! See `specs/core/reconstruction/point-subset.md` for the design.

use crate::numeric::{quantile, splitmix64};
use crate::progress::{Cancelled, Progress};
use crate::progress_info;
use crate::reconstruction::data::{ReconstructionError, SfmrReconstruction};

/// The order a selection takes points in. A point earlier in the order is
/// taken before a later one, both by the cap on the number of points and by
/// the cap on each image's observations.
#[derive(Debug, Clone, PartialEq)]
pub enum PointOrder {
    /// One number per point, lower first, ties by point index. This is the
    /// order for a working set that should hold the best points, such as a
    /// quality rank a solver computed.
    Rank(Vec<f64>),
    /// A random order fixed by `seed`. Every point is equally likely at every
    /// place, so a subset taken from its front has, in expectation, the same
    /// distribution of every per-point quantity as the whole.
    Random {
        /// The seed. The same seed gives the same order on every run and
        /// platform.
        seed: u64,
    },
    /// An order whose every prefix is spread over the space the points occupy:
    /// one point from each occupied cell of a coarse grid first, then one from
    /// each cell of a grid twice as fine that has none yet, and so on, the
    /// points of one grid in random order and the point taken from a cell
    /// chosen at random. Points at infinity are spread over their directions
    /// in the same way and interleaved with the finite points in proportion to
    /// their counts.
    Spread {
        /// The seed of the random choices. The same seed gives the same order
        /// on every run and platform.
        seed: u64,
    },
}

/// The caps and floors of one selection.
#[derive(Debug, Clone, PartialEq)]
pub struct PointSubsetOptions {
    /// The most points the selection takes in its main pass, or `None` for
    /// no cap. The coverage pass can add points beyond it (see
    /// [`Self::min_observations_per_image`]).
    pub max_points: Option<usize>,
    /// The most observations kept in one image, or `None` for no cap. An
    /// image keeps the observations of the points earliest in the order.
    pub max_observations_per_image: Option<usize>,
    /// The fewest observations an image is left with where it has that many
    /// to give. After the main pass, each image below it takes further points
    /// that it observes, in the order, until it reaches it or runs out, even
    /// when that takes the point count past [`Self::max_points`]. An image
    /// that ends below it is listed in
    /// [`PointSubsetReport::images_below_minimum`].
    pub min_observations_per_image: usize,
    /// The fewest observations a point keeps. A point that cannot keep this
    /// many, within the images and the per-image cap, is not taken.
    pub min_track_length: usize,
    /// The images the selection works in, one flag per image, or `None` for
    /// every image. An observation in another image is never kept, and a point
    /// is eligible only on its observations in these images.
    pub images: Option<Vec<bool>>,
}

impl Default for PointSubsetOptions {
    fn default() -> Self {
        Self {
            max_points: None,
            max_observations_per_image: None,
            min_observations_per_image: DEFAULT_MIN_OBSERVATIONS_PER_IMAGE,
            min_track_length: 2,
            images: None,
        }
    }
}

/// The default of [`PointSubsetOptions::min_observations_per_image`]. A pose
/// has six degrees of freedom and each observation gives two equations, so
/// three points fix it with no redundancy; twenty leave a pose held by many
/// times its minimum, so one or two bad observations among them do not decide
/// it.
pub const DEFAULT_MIN_OBSERVATIONS_PER_IMAGE: usize = 20;

/// What a selection kept.
#[derive(Debug, Clone, PartialEq)]
pub struct PointSubset {
    /// One flag per point: true for a point the subset keeps.
    pub keep_point: Vec<bool>,
    /// One flag per row of the track arrays: true for an observation the
    /// subset keeps. Every kept observation belongs to a kept point, and every
    /// kept point keeps at least [`PointSubsetOptions::min_track_length`].
    pub keep_observation: Vec<bool>,
    /// The counts.
    pub report: PointSubsetReport,
}

/// The counts of one selection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PointSubsetReport {
    /// Points with at least `min_track_length` observations in the selected
    /// images: the points the selection chose from.
    pub points_eligible: usize,
    /// Of those, the points at infinity.
    pub infinity_points_eligible: usize,
    /// Points kept, by both passes.
    pub points_kept: usize,
    /// Of those, the points at infinity.
    pub infinity_points_kept: usize,
    /// Points the coverage pass added beyond the main pass.
    pub points_kept_for_coverage: usize,
    /// Observations kept.
    pub observations_kept: usize,
    /// Selected images left with fewer than `min_observations_per_image`
    /// kept observations, in index order: the images that do not have that
    /// many observations of eligible points to give.
    pub images_below_minimum: Vec<u32>,
}

/// Why a selection, or the filter that builds its value, gave nothing.
#[derive(Debug)]
pub enum PointSubsetError {
    /// A [`PointOrder::Rank`] has a length other than the point count.
    RankLength {
        /// The point count.
        expected: usize,
        /// The rank's length.
        got: usize,
    },
    /// A [`PointOrder::Rank`] entry is NaN, which has no place in an order.
    RankNotANumber {
        /// The point whose rank is NaN.
        point: usize,
    },
    /// [`PointSubsetOptions::images`] has a length other than the image count.
    ImagesLength {
        /// The image count.
        expected: usize,
        /// The flags' length.
        got: usize,
    },
    /// A cap is zero, which would keep nothing.
    ZeroCap(&'static str),
    /// [`PointSubsetOptions::min_track_length`] is zero; a point needs at
    /// least one observation.
    ZeroMinTrackLength,
    /// The per-image floor is above the per-image cap, so no image could meet
    /// both.
    MinimumAboveCap {
        /// The floor.
        min: usize,
        /// The cap.
        max: usize,
    },
    /// A mask handed to [`SfmrReconstruction::filter_observations_by_mask`]
    /// has the wrong length.
    MaskLength {
        /// Which mask.
        mask: &'static str,
        /// The length it needs.
        expected: usize,
        /// Its length.
        got: usize,
    },
    /// [`SfmrReconstruction::filter_observations_by_mask`] was asked to keep
    /// a point and none of its observations, which a reconstruction cannot
    /// hold.
    PointWithoutObservations {
        /// The point, by its index in the input.
        point: usize,
    },
    /// Scoring the kept points again failed.
    Reconstruction(ReconstructionError),
    /// The caller asked the call to stop, and it did.
    Cancelled,
}

impl std::fmt::Display for PointSubsetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RankLength { expected, got } => write!(
                f,
                "the rank has {got} entries and the reconstruction has {expected} points"
            ),
            Self::RankNotANumber { point } => {
                write!(
                    f,
                    "the rank of point {point} is NaN, which has no place in an order"
                )
            }
            Self::ImagesLength { expected, got } => write!(
                f,
                "the image flags have {got} entries and the reconstruction has {expected} images"
            ),
            Self::ZeroCap(which) => write!(f, "{which} is zero, which would keep nothing"),
            Self::ZeroMinTrackLength => {
                write!(
                    f,
                    "the minimum track length is zero; a point needs at least one observation"
                )
            }
            Self::MinimumAboveCap { min, max } => write!(
                f,
                "the minimum of {min} observations per image is above the cap of {max}"
            ),
            Self::MaskLength {
                mask,
                expected,
                got,
            } => write!(f, "{mask} has {got} entries and needs {expected}"),
            Self::PointWithoutObservations { point } => write!(
                f,
                "point {point} is kept with none of its observations, and a reconstruction holds \
                 no point without an observation"
            ),
            Self::Reconstruction(e) => write!(f, "{e}"),
            Self::Cancelled => write!(
                f,
                "the selection was asked to stop before it had an answer, so nothing was produced"
            ),
        }
    }
}

impl std::error::Error for PointSubsetError {}

impl From<Cancelled> for PointSubsetError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<ReconstructionError> for PointSubsetError {
    fn from(e: ReconstructionError) -> Self {
        match e {
            ReconstructionError::Cancelled => Self::Cancelled,
            other => Self::Reconstruction(other),
        }
    }
}

/// How many points a loop handles between two cancellation checks.
const CHECK_EVERY: usize = 1 << 14;

/// Bits of a Morton code per axis: three axes fill 63 of a `u64`'s bits.
const MORTON_BITS: u32 = 21;

/// The fraction cut from each end of each axis before the spread grid is laid
/// over the finite points, so a few far outliers do not stretch its cells
/// until the rest of the cloud sits in one of them. A point outside the cut
/// box sits in the box's outermost cells.
const SPREAD_BOX_TAIL: f64 = 0.01;

impl SfmrReconstruction {
    /// Choose a subset of this reconstruction's points and observations.
    ///
    /// The selection works in the images [`PointSubsetOptions::images`]
    /// names. A point is eligible when it has at least `min_track_length`
    /// observations there, and only eligible points are ordered: restricting
    /// to the images comes before truncating to the cap, so a cap never
    /// leaves the selected images with nothing because their points ranked
    /// low across the whole reconstruction.
    ///
    /// The **main pass** walks the eligible points in `order`. A point is
    /// taken when at least `min_track_length` of its observations are in
    /// selected images that are under `max_observations_per_image`; it keeps
    /// those observations, and its observations in full images are dropped. A
    /// point that cannot keep that many is passed over and costs no image
    /// anything. The pass stops once `max_points` points are taken.
    ///
    /// The **coverage pass** then visits each selected image, in index order,
    /// that is below `min_observations_per_image`, and takes the points not
    /// yet taken that it observes, in `order`, under the same rule, until it
    /// reaches the floor or runs out. A point taken for one image also adds
    /// its observations in other images that have room.
    ///
    /// Every point is handled alike whatever its `w`: a point at infinity is
    /// eligible, ordered and taken like a finite one, and the report counts
    /// how many of each were eligible and kept. Only [`PointOrder::Spread`]
    /// reads positions, and it spreads points at infinity over their
    /// directions.
    ///
    /// The result is a pure function of the reconstruction's tracks and
    /// positions, `order` and `options`: no clock, no thread count and no
    /// unordered container decides it.
    ///
    /// `progress` reports the passes and is how the call is asked to stop.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sfmtool_core::progress::Progress;
    /// use sfmtool_core::reconstruction::point_subset::{PointOrder, PointSubsetOptions};
    /// use sfmtool_core::SfmrReconstruction;
    /// # fn run(recon: &SfmrReconstruction) -> Result<(), Box<dyn std::error::Error>> {
    /// let options = PointSubsetOptions {
    ///     max_points: Some(5000),
    ///     max_observations_per_image: Some(250),
    ///     ..PointSubsetOptions::default()
    /// };
    /// let subset = recon.select_point_subset(
    ///     &PointOrder::Random { seed: 0 },
    ///     &options,
    ///     &Progress::none(),
    /// )?;
    /// let smaller = recon.filter_observations_by_mask(
    ///     &subset.keep_point,
    ///     &subset.keep_observation,
    ///     &Progress::none(),
    /// )?;
    /// # let _ = smaller;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// A [`PointSubsetError`] naming the option or rank entry that is not
    /// usable, or [`PointSubsetError::Cancelled`].
    pub fn select_point_subset(
        &self,
        order: &PointOrder,
        options: &PointSubsetOptions,
        progress: &Progress<'_>,
    ) -> Result<PointSubset, PointSubsetError> {
        let set = &self.point_set;
        let point_count = set.points.len();
        let image_count = self.image_count();
        validate(order, options, point_count, image_count)?;
        let in_window = |image: usize| options.images.as_ref().is_none_or(|flags| flags[image]);

        // Restrict first: a point is eligible on its observations in the
        // selected images alone.
        let eligible: Vec<u32> = {
            let _phase = progress.phase("Find eligible points");
            let mut eligible = Vec::new();
            for point in 0..point_count {
                if point % CHECK_EVERY == 0 {
                    progress.check_cancel()?;
                }
                let in_images = self
                    .observations_for_point(point)
                    .iter()
                    .filter(|observation| in_window(observation.image_index as usize))
                    .count();
                if in_images >= options.min_track_length {
                    eligible.push(point as u32);
                }
            }
            eligible
        };

        let ordered = {
            let _phase = progress.phase("Order points");
            order_points(self, order, &eligible, progress)?
        };

        let _phase = progress.phase("Select points");
        let cap = options.max_observations_per_image.unwrap_or(usize::MAX);
        let mut selection = Selection {
            recon: self,
            in_window: &in_window,
            cap,
            min_track_length: options.min_track_length,
            per_image: vec![0; image_count],
            keep_point: vec![false; point_count],
            keep_observation: vec![false; set.tracks.len()],
            rows: Vec::new(),
        };

        let max_points = options.max_points.unwrap_or(usize::MAX);
        let mut kept = 0usize;
        for (i, &point) in ordered.iter().enumerate() {
            if kept >= max_points {
                break;
            }
            if i % CHECK_EVERY == 0 {
                progress.check_cancel()?;
                progress.count(i as u64, Some(ordered.len() as u64), "points");
            }
            if selection.take(point as usize) {
                kept += 1;
            }
        }

        // The coverage pass: each selected image under the floor takes the
        // points it observes that are not yet taken, in the order.
        let floor = options.min_observations_per_image;
        let mut for_coverage = 0usize;
        if (0..image_count).any(|image| in_window(image) && selection.per_image[image] < floor) {
            let mut place = vec![u32::MAX; point_count];
            for (i, &point) in ordered.iter().enumerate() {
                place[point as usize] = i as u32;
            }
            // Each image's candidate points, by their place in the order.
            let mut candidates: Vec<Vec<u32>> = vec![Vec::new(); image_count];
            for observation in &set.tracks {
                let image = observation.image_index as usize;
                let at = place[observation.point_index as usize];
                if at != u32::MAX
                    && in_window(image)
                    && selection.per_image[image] < floor
                    && !selection.keep_point[observation.point_index as usize]
                {
                    candidates[image].push(at);
                }
            }
            for (image, list) in candidates.iter_mut().enumerate() {
                if image % CHECK_EVERY == 0 {
                    progress.check_cancel()?;
                }
                list.sort_unstable();
                list.dedup();
                for &at in list.iter() {
                    if selection.per_image[image] >= floor {
                        break;
                    }
                    let point = ordered[at as usize] as usize;
                    if !selection.keep_point[point] && selection.take(point) {
                        for_coverage += 1;
                    }
                }
            }
        }

        let Selection {
            per_image,
            keep_point,
            keep_observation,
            ..
        } = selection;
        let infinity = |point: &u32| set.points[*point as usize].is_at_infinity();
        let report = PointSubsetReport {
            points_eligible: eligible.len(),
            infinity_points_eligible: eligible.iter().filter(|p| infinity(p)).count(),
            points_kept: kept + for_coverage,
            infinity_points_kept: (0..point_count)
                .filter(|&p| keep_point[p] && set.points[p].is_at_infinity())
                .count(),
            points_kept_for_coverage: for_coverage,
            observations_kept: keep_observation.iter().filter(|&&k| k).count(),
            images_below_minimum: (0..image_count)
                .filter(|&image| in_window(image) && per_image[image] < floor)
                .map(|image| image as u32)
                .collect(),
        };
        progress_info!(
            progress,
            "kept {} of {} eligible points ({} for coverage) and {} observations",
            report.points_kept,
            report.points_eligible,
            report.points_kept_for_coverage,
            report.observations_kept
        );
        Ok(PointSubset {
            keep_point,
            keep_observation,
            report,
        })
    }

    /// This reconstruction with only the points `keep_point` marks and the
    /// observations `keep_observation` marks: the value a
    /// [`PointSubset`]'s masks describe.
    ///
    /// `keep_point` has one entry per point and `keep_observation` one per
    /// row of the track arrays. An observation of a point that is not kept
    /// goes with its point. The kept points are renumbered in their order.
    /// Every per-point column travels with its point and every
    /// per-observation column with its observation; the image set is
    /// unchanged. A point that lost an observation has its RMS reprojection
    /// error scored again over the observations it keeps, from the inline
    /// keypoints or, without them, from the `.sift` files of the images it is
    /// seen in. The depth statistics are computed again over the kept
    /// observations.
    ///
    /// Every kept point must keep at least one observation: a `.sfmr` holds
    /// no point without one, so masks that keep a point and drop all its
    /// observations are refused, naming the point, rather than the point
    /// being dropped behind the caller's back, which would renumber the
    /// points differently from what the caller's `keep_point` says. The
    /// masks [`Self::select_point_subset`] returns never do this. Masks that
    /// keep no point at all give a value with no points, which saves.
    ///
    /// # Errors
    ///
    /// [`PointSubsetError::MaskLength`] for a mask of the wrong length,
    /// [`PointSubsetError::PointWithoutObservations`] for a kept point whose
    /// observations are all dropped,
    /// [`PointSubsetError::Reconstruction`] when a `.sift` file cannot be
    /// read, and [`PointSubsetError::Cancelled`].
    pub fn filter_observations_by_mask(
        &self,
        keep_point: &[bool],
        keep_observation: &[bool],
        progress: &Progress<'_>,
    ) -> Result<SfmrReconstruction, PointSubsetError> {
        let set = &self.point_set;
        if keep_point.len() != set.points.len() {
            return Err(PointSubsetError::MaskLength {
                mask: "keep_point",
                expected: set.points.len(),
                got: keep_point.len(),
            });
        }
        if keep_observation.len() != set.tracks.len() {
            return Err(PointSubsetError::MaskLength {
                mask: "keep_observation",
                expected: set.tracks.len(),
                got: keep_observation.len(),
            });
        }
        let mut kept_rows = vec![0usize; set.points.len()];
        for (row, observation) in set.tracks.iter().enumerate() {
            if keep_observation[row] {
                kept_rows[observation.point_index as usize] += 1;
            }
        }
        if let Some(point) = (0..set.points.len()).find(|&p| keep_point[p] && kept_rows[p] == 0) {
            return Err(PointSubsetError::PointWithoutObservations { point });
        }
        progress.check_cancel()?;
        let (mut out, lost) = {
            let _phase = progress.phase("Take out rows");
            self.select_rows(keep_observation, keep_point)
        };
        progress.check_cancel()?;
        {
            let _phase = progress.phase("Score points again");
            out.rescore_points(&lost)?;
        }
        progress.check_cancel()?;
        // The histograms count one entry per observation. The derivation also
        // fills each missing normal with the point's mean viewing normal when
        // the value carries normals, and this call does not mean to touch any
        // normal, so it runs with them switched off.
        let has_normals = std::mem::replace(&mut out.point_set.has_normals, false);
        let derived = out.recompute_depth_statistics();
        out.point_set.has_normals = has_normals;
        derived.map_err(|e| ReconstructionError::Unsupported(e.to_string()))?;
        Ok(out)
    }
}

/// Check every option and the rank against the reconstruction's counts.
fn validate(
    order: &PointOrder,
    options: &PointSubsetOptions,
    point_count: usize,
    image_count: usize,
) -> Result<(), PointSubsetError> {
    if let PointOrder::Rank(rank) = order {
        if rank.len() != point_count {
            return Err(PointSubsetError::RankLength {
                expected: point_count,
                got: rank.len(),
            });
        }
        if let Some(point) = rank.iter().position(|r| r.is_nan()) {
            return Err(PointSubsetError::RankNotANumber { point });
        }
    }
    if let Some(flags) = &options.images {
        if flags.len() != image_count {
            return Err(PointSubsetError::ImagesLength {
                expected: image_count,
                got: flags.len(),
            });
        }
    }
    if options.max_points == Some(0) {
        return Err(PointSubsetError::ZeroCap("the point cap"));
    }
    if options.max_observations_per_image == Some(0) {
        return Err(PointSubsetError::ZeroCap("the per-image observation cap"));
    }
    if options.min_track_length == 0 {
        return Err(PointSubsetError::ZeroMinTrackLength);
    }
    if let Some(max) = options.max_observations_per_image {
        if options.min_observations_per_image > max {
            return Err(PointSubsetError::MinimumAboveCap {
                min: options.min_observations_per_image,
                max,
            });
        }
    }
    Ok(())
}

/// The running state of one selection: the observations each image has kept
/// and the masks so far.
struct Selection<'a, F: Fn(usize) -> bool> {
    recon: &'a SfmrReconstruction,
    in_window: &'a F,
    cap: usize,
    min_track_length: usize,
    per_image: Vec<usize>,
    keep_point: Vec<bool>,
    keep_observation: Vec<bool>,
    /// Scratch: the rows one point would keep.
    rows: Vec<usize>,
}

impl<F: Fn(usize) -> bool> Selection<'_, F> {
    /// Take `point` if it can keep `min_track_length` observations in
    /// selected images with room, and say whether it was taken.
    fn take(&mut self, point: usize) -> bool {
        let start = self.recon.point_set.observation_offsets[point];
        self.rows.clear();
        for (k, observation) in self.recon.observations_for_point(point).iter().enumerate() {
            let image = observation.image_index as usize;
            if !(self.in_window)(image) {
                continue;
            }
            // Rows this point already claims in the same image count against
            // the room, so two observations in one image need two places.
            let claimed = self
                .rows
                .iter()
                .filter(|&&row| self.recon.point_set.tracks[row].image_index as usize == image)
                .count();
            if self.per_image[image] + claimed < self.cap {
                self.rows.push(start + k);
            }
        }
        if self.rows.len() < self.min_track_length {
            return false;
        }
        for &row in &self.rows {
            self.keep_observation[row] = true;
            self.per_image[self.recon.point_set.tracks[row].image_index as usize] += 1;
        }
        self.keep_point[point] = true;
        true
    }
}

/// The random key of `point` under `seed`: the `point + 1`-th output of the
/// SplitMix64 stream started at `seed`. The mix is a bijection, so distinct
/// points get distinct keys, and a point's key does not depend on which other
/// points are present.
fn random_key(seed: u64, point: u32) -> u64 {
    let mut state = seed.wrapping_add((point as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    splitmix64(&mut state)
}

/// The eligible points in `order`.
fn order_points(
    recon: &SfmrReconstruction,
    order: &PointOrder,
    eligible: &[u32],
    progress: &Progress<'_>,
) -> Result<Vec<u32>, PointSubsetError> {
    progress.check_cancel()?;
    let mut ordered = eligible.to_vec();
    match order {
        PointOrder::Rank(rank) => {
            ordered.sort_unstable_by(|&a, &b| {
                rank[a as usize]
                    .total_cmp(&rank[b as usize])
                    .then(a.cmp(&b))
            });
        }
        PointOrder::Random { seed } => {
            ordered.sort_unstable_by_key(|&p| (random_key(*seed, p), p));
        }
        PointOrder::Spread { seed } => {
            ordered = spread_order(recon, eligible, *seed, progress)?;
        }
    }
    Ok(ordered)
}

/// The [`PointOrder::Spread`] order of `eligible`.
fn spread_order(
    recon: &SfmrReconstruction,
    eligible: &[u32],
    seed: u64,
    progress: &Progress<'_>,
) -> Result<Vec<u32>, PointSubsetError> {
    let points = &recon.point_set.points;
    let (finite, infinite): (Vec<u32>, Vec<u32>) = eligible
        .iter()
        .partition(|&&p| !points[p as usize].is_at_infinity());

    // The finite points' grid is a cube over the box that holds all but the
    // outermost SPREAD_BOX_TAIL of each axis, so cells are cubes. A point at
    // infinity is a unit direction, so its grid is the cube [-1, 1]^3.
    let mut low = [0.0f64; 3];
    let mut side = 0.0f64;
    for (axis, low) in low.iter_mut().enumerate() {
        let values: Vec<f64> = finite
            .iter()
            .map(|&p| points[p as usize].position[axis])
            .collect();
        let lo = quantile(&values, SPREAD_BOX_TAIL);
        let hi = quantile(&values, 1.0 - SPREAD_BOX_TAIL);
        *low = if lo.is_finite() { lo } else { 0.0 };
        if (hi - lo).is_finite() {
            side = side.max(hi - lo);
        }
    }
    if side <= 0.0 {
        // Every finite point at one place: one cell, so the order is random.
        side = 1.0;
    }
    progress.check_cancel()?;
    let finite_order = progressive_order(
        finite
            .iter()
            .map(|&p| {
                let x = &points[p as usize].position;
                let code = morton(std::array::from_fn(|axis| {
                    cell_coordinate((x[axis] - low[axis]) / side)
                }));
                (code, random_key(seed, p), p)
            })
            .collect(),
    );
    progress.check_cancel()?;
    let infinite_order = progressive_order(
        infinite
            .iter()
            .map(|&p| {
                let d = &points[p as usize].position;
                let code = morton(std::array::from_fn(|axis| {
                    cell_coordinate((d[axis] + 1.0) / 2.0)
                }));
                (code, random_key(seed, p), p)
            })
            .collect(),
    );
    Ok(interleave(&finite_order, &infinite_order))
}

/// A coordinate in `[0, 1]` as a cell index of the finest grid, clamped into
/// it; a NaN lands in cell 0.
fn cell_coordinate(t: f64) -> u32 {
    let top = ((1u32 << MORTON_BITS) - 1) as f64;
    (t.clamp(0.0, 1.0) * top).round() as u32
}

/// The Morton code of a cell: the bits of the three coordinates interleaved,
/// so the cells of every coarser grid are contiguous runs of codes.
fn morton(cell: [u32; 3]) -> u64 {
    let mut code = 0u64;
    for bit in 0..MORTON_BITS {
        for (axis, &c) in cell.iter().enumerate() {
            code |= (((c >> bit) & 1) as u64) << (3 * bit + axis as u32);
        }
    }
    code
}

/// Order `(code, key, point)` items coarse to fine: at each grid level, from
/// one cell covering everything down to the finest, every occupied cell that
/// holds no point taken yet gives the point of lowest key, and the points one
/// level gives are taken in key order. What is left after the finest level,
/// points sharing a finest cell with a taken one, follows in key order.
fn progressive_order(mut items: Vec<(u64, u64, u32)>) -> Vec<u32> {
    items.sort_unstable();
    let n = items.len();
    let mut taken = vec![false; n];
    let mut out = Vec::with_capacity(n);
    for level in 0..=MORTON_BITS {
        if out.len() == n {
            break;
        }
        let shift = 3 * (MORTON_BITS - level);
        let mut picks: Vec<usize> = Vec::new();
        let mut start = 0;
        while start < n {
            let cell = items[start].0 >> shift;
            let mut end = start;
            let mut occupied = false;
            let mut best: Option<usize> = None;
            while end < n && items[end].0 >> shift == cell {
                if taken[end] {
                    occupied = true;
                } else if best
                    .is_none_or(|b| (items[end].1, items[end].2) < (items[b].1, items[b].2))
                {
                    best = Some(end);
                }
                end += 1;
            }
            if let (false, Some(best)) = (occupied, best) {
                picks.push(best);
            }
            start = end;
        }
        picks.sort_unstable_by_key(|&i| (items[i].1, items[i].2));
        for i in picks {
            taken[i] = true;
            out.push(items[i].2);
        }
    }
    let mut rest: Vec<(u64, u32)> = (0..n)
        .filter(|&i| !taken[i])
        .map(|i| (items[i].1, items[i].2))
        .collect();
    rest.sort_unstable();
    out.extend(rest.into_iter().map(|(_, p)| p));
    out
}

/// Merge two orders so that every prefix holds the two in proportion to
/// their lengths: item `i` of `a` sits at `(i + 1/2) / a.len()` of the way
/// through, and likewise for `b`, with `a` first on a tie.
fn interleave(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (na, nb) = (a.len() as u128, b.len() as u128);
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() || j < b.len() {
        let take_a =
            j == b.len() || (i < a.len() && (2 * i as u128 + 1) * nb <= (2 * j as u128 + 1) * na);
        if take_a {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests;
