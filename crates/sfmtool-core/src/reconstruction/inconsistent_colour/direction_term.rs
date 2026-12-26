// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction term of a point: three coefficients that say how the
//! brightness of its patch varies with the direction it is viewed from.
//!
//! `specs/core/reconstruction/clear-inconsistent-colour.md` § "The
//! view-direction term" is the design. With `d` the unit direction from the
//! patch centre to the camera in the patch's frame, a view's brightness in
//! stops is modelled as a level common to the point's views plus `β · d`,
//! `β` the point's coefficients. How widely the coefficients spread between a
//! reconstruction's points, and how much of the views' brightness spread they
//! leave, are figures a calibration of the colour model reads
//! ([`DirectionTermModel::fit`]) and stores, and the step takes from there
//! ([`DirectionTermModel::of_figures`]).
//! [`DirectionTermModel::take_terms`] fits the coefficients of one point,
//! once per view without that view, and gives each view the fit it is
//! compared through (`statistic::compare`).
//!
//! The fits are computed in `f64`: they are a few sums over tens of views
//! and 3 × 3 solves, whose cost is nothing beside one tile's, and the
//! centred sums subtract nearly equal numbers where the views of a point lie
//! close together.

use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use rayon::prelude::*;
use sfmtool_sfmr_format::ViewDirectionTermFigures;

use super::statistic::View;
use super::tile_gain::{read_gains, GainReading, MEDIAN_CHI2_1};
use crate::numeric::{median, median_in_place};
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Cancelled, Progress};

/// The fewest views with a gain a point needs for its coefficients to be
/// fitted. A point with fewer has no term.
///
/// A view's fit leaves the view out, so at four views it reads the level and
/// the three coefficients from three gains. The system has a solution all the
/// same: the shrinkage adds `1 / coefficient_variance` to each diagonal
/// element of the coefficients' information, and what the views do not
/// determine stays near zero with the spread of the coefficients as its
/// error.
pub(in crate::reconstruction) const MIN_TERM_VIEWS: usize = 4;

/// The fewest views with a gain a point needs for the figures of the terms
/// (the spread of the coefficients, the leftover and the median view's noise)
/// to be read from it, more than [`MIN_TERM_VIEWS`]. The figures are read
/// from the error of each view against the fit to the point's others and from
/// coefficients fitted with no shrinkage, so they need points whose other
/// views, five here, are more than the four numbers fitted to them.
pub(in crate::reconstruction) const MIN_FIGURE_VIEWS: usize = 6;

/// The fewest points the spread of the coefficients and the leftover are
/// read from. Each point gives three coefficients, and the variance read
/// from the median square of `n` normal values is off by `√(5.44 / n)` of
/// itself: 0.3 of it for the 60 of twenty points.
pub(super) const MIN_FIT_POINTS: usize = 20;

/// The directions of a point's views whose mean squared distance from their
/// mean is at most this are one direction: `1e-5` of a radian apart, a
/// hundred times the rounding of the `f32` directions. Such a point has no
/// term.
const ONE_DIRECTION_SPREAD2: f64 = 1e-10;

/// The residual, in standard deviations, from which a view has no weight in
/// a fit: Tukey's biweight at the constant that keeps 95% of the efficiency
/// of least squares on normal residuals.
const BIWEIGHT_CUT: f64 = 4.685;

/// The most reweighting rounds of one fit, and the change of the level and
/// of each coefficient, in stops, under which it ends: a hundredth of a
/// stored level.
const FIT_ROUNDS: usize = 30;
const FIT_TOLERANCE_STOPS: f64 = 1e-4;

/// Two fits whose levels and coefficients are all within this of each other,
/// in stops, are one minimum of the cost.
const SAME_FIT_STOPS: f64 = 1e-2;

/// The most rounds in which the leftover and the spread of the coefficients
/// are read, each from the fits at the other's last value, and the relative
/// change under which they end.
const MODEL_ROUNDS: usize = 40;
const MODEL_TOLERANCE: f64 = 1e-3;

/// The least variance of a view's brightness, in stops²: a thousandth of a
/// stop, under any reading's noise, so that views that agree exactly still
/// have a finite weight.
const MIN_LEFTOVER_VARIANCE: f64 = 1e-6;

/// What one view of a point is compared through: the coefficients fitted to
/// the point's other views.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DirectionTerm {
    /// The coefficients along the patch's `u` axis, its `v` axis and its
    /// normal, in stops: a view from the unit direction `d` is `β · d` stops
    /// brighter than the level.
    pub coefficients: [f32; 3],
    /// The covariance of their error, in stops², with what one of the views
    /// they are fitted to can change them by.
    pub covariance: [[f32; 3]; 3],
    /// The share of the variance of the common leftover that the term
    /// leaves.
    pub leftover_share: f32,
}

impl DirectionTerm {
    /// How many stops brighter the term says the patch is from `to` than
    /// from `from`.
    pub(super) fn stops_between(&self, from: [f32; 3], to: [f32; 3]) -> f32 {
        (0..3)
            .map(|a| self.coefficients[a] * (to[a] - from[a]))
            .sum()
    }

    /// The variance of the error of [`Self::stops_between`], in stops².
    pub(super) fn variance_between(&self, from: [f32; 3], to: [f32; 3]) -> f32 {
        let d = [0, 1, 2].map(|a| to[a] - from[a]);
        (0..3)
            .map(|a| d[a] * (0..3).map(|b| self.covariance[a][b] * d[b]).sum::<f32>())
            .sum::<f32>()
            .max(0.0)
    }
}

/// One view of a point as the fits read it.
#[derive(Debug, Clone, Copy)]
pub(in crate::reconstruction) struct DirectionReading {
    /// The unit direction to the camera in the patch's frame.
    pub direction: Vector3<f64>,
    /// The view's gain against its point's views, in stops.
    pub gain: f64,
    /// The variance of that gain from its own texels' noise, in stops².
    pub noise2: f64,
    /// The variance of the error of the exposure offset of the view's image,
    /// which is part of the gain, in stops².
    pub record2: f64,
}

impl DirectionReading {
    /// The reading of `view` with the gain `gain`, for a gain whose noise is
    /// `noise_factor` times its texels' squared spread over their count.
    pub(super) fn of(view: &View, gain: &GainReading, noise_factor: f32) -> Self {
        Self {
            direction: Vector3::from(view.direction_in_patch.map(f64::from)),
            gain: f64::from(gain.gain),
            noise2: f64::from(gain.noise2(noise_factor)),
            record2: f64::from(view.record_variance.exposure),
        }
    }

    /// The variance of the gain about its point's level and term, given that
    /// of the view's own brightness, `leftover_variance`.
    ///
    /// The error of the image's record is a term of its own, so that the
    /// leftover fitted beside it holds none of it: the expected error of a
    /// comparison adds that error to the leftover
    /// (`statistic::expected_variance`).
    fn variance(&self, leftover_variance: f64) -> f64 {
        leftover_variance + self.noise2 + self.record2
    }
}

/// The spread of the coefficients between a reconstruction's points and the
/// leftover beside them, which set how far a point's coefficients are drawn
/// toward zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::reconstruction) struct DirectionTermModel {
    /// The variance of each coefficient between points, about zero, stops².
    pub coefficient_variance: f64,
    /// The variance of a view's brightness about its point's level and
    /// term, beyond the noise of its reading and the error of its image's
    /// record, stops².
    pub leftover_variance: f64,
    /// `leftover_variance` over the same variance read with no term.
    pub leftover_share: f64,
    /// The variance of a gain over its texels' squared spread over their
    /// count ([`gain_noise_factor`](super::tile_gain::gain_noise_factor)).
    pub noise_factor: f32,
    /// The fewest views with a gain a point has a term with.
    pub min_views: usize,
}

/// Weighted sums of the views of one fit: of the weights, the directions,
/// their outer products, the gains and the gains times the directions.
#[derive(Clone, Copy)]
struct Sums {
    weight: f64,
    direction: Vector3<f64>,
    outer: Matrix3<f64>,
    gain: f64,
    product: Vector3<f64>,
}

impl Sums {
    fn zero() -> Self {
        Self {
            weight: 0.0,
            direction: Vector3::zeros(),
            outer: Matrix3::zeros(),
            gain: 0.0,
            product: Vector3::zeros(),
        }
    }

    fn add(&mut self, view: &DirectionReading, weight: f64) {
        self.weight += weight;
        self.direction += view.direction * weight;
        self.outer += view.direction * view.direction.transpose() * weight;
        self.gain += view.gain * weight;
        self.product += view.direction * (view.gain * weight);
    }

    /// The information the views hold on the coefficients once the level is
    /// fitted, and that information times the coefficients they give.
    fn centred(&self) -> (Matrix3<f64>, Vector3<f64>) {
        let mean = self.direction / self.weight;
        (
            self.outer - self.direction * mean.transpose(),
            self.product - mean * self.gain,
        )
    }

    /// The level and the coefficients of least cost, the squared residuals
    /// times their weights plus `|β|²` over `coefficient_variance`. `None`
    /// where no view has weight.
    fn solve(&self, coefficient_variance: f64) -> Option<(f64, Vector3<f64>)> {
        if self.weight <= 0.0 {
            return None;
        }
        let coefficients = if coefficient_variance > 0.0 {
            let (information, product) = self.centred();
            (information + Matrix3::identity() / coefficient_variance)
                .cholesky()?
                .solve(&product)
        } else {
            Vector3::zeros()
        };
        let level = (self.gain - self.direction.dot(&coefficients)) / self.weight;
        Some((level, coefficients))
    }
}

/// One minimum of a point's cost: a level and coefficients.
struct Fit {
    /// The minimum's share of the likelihood of all the minima found,
    /// `exp(−cost / 2)`.
    share: f64,
    cost: f64,
    level: f64,
    coefficients: Vector3<f64>,
    /// The sums at the weights the fit ended with.
    sums: Sums,
}

impl Fit {
    /// The covariance of the coefficients' error.
    fn covariance(&self, coefficient_variance: f64) -> Matrix3<f64> {
        if coefficient_variance <= 0.0 {
            return Matrix3::zeros();
        }
        (self.sums.centred().0 + Matrix3::identity() / coefficient_variance)
            .cholesky()
            .map_or(Matrix3::identity() * coefficient_variance, |c| c.inverse())
    }

    /// The gain predicted for a view from `direction`, and the variance of
    /// that prediction's error.
    fn predict(&self, direction: &Vector3<f64>, coefficient_variance: f64) -> (f64, f64) {
        let from_mean = direction - self.sums.direction / self.sums.weight;
        let variance = 1.0 / self.sums.weight
            + from_mean.dot(&(self.covariance(coefficient_variance) * from_mean));
        (
            self.level + self.coefficients.dot(direction),
            variance.max(0.0),
        )
    }
}

/// Tukey's biweight cost of a residual whose square over its variance is
/// `z2`, on the scale of `z2` for a small one, and its weight.
fn biweight(z2: f64) -> (f64, f64) {
    let cut2 = BIWEIGHT_CUT * BIWEIGHT_CUT;
    let inside = (1.0 - z2 / cut2).max(0.0);
    (cut2 / 3.0 * (1.0 - inside.powi(3)), inside * inside)
}

/// The fits of a point's level and coefficients, one per minimum of its cost,
/// the least first.
struct Fits(Vec<Fit>);

impl Fits {
    /// The coefficients, the mean of the minima's by their shares, and the
    /// covariance of their error: the mean of the minima's and the spread of
    /// the minima about that mean.
    fn coefficients(&self, coefficient_variance: f64) -> (Vector3<f64>, Matrix3<f64>) {
        let mean: Vector3<f64> = self.0.iter().map(|f| f.coefficients * f.share).sum();
        let covariance = (self.0.iter())
            .map(|f| {
                let off = f.coefficients - mean;
                (f.covariance(coefficient_variance) + off * off.transpose()) * f.share
            })
            .sum();
        (mean, covariance)
    }

    /// The gain predicted for a view from `direction`, and the variance of
    /// that prediction's error, over the minima as [`Self::coefficients`].
    fn predict(&self, direction: &Vector3<f64>, coefficient_variance: f64) -> (f64, f64) {
        let each: Vec<(f64, f64, f64)> = (self.0.iter())
            .map(|f| {
                let (gain, variance) = f.predict(direction, coefficient_variance);
                (f.share, gain, variance)
            })
            .collect();
        let mean: f64 = each.iter().map(|(share, gain, _)| share * gain).sum();
        let variance = (each.iter())
            .map(|(share, gain, variance)| share * (variance + (gain - mean).powi(2)))
            .sum();
        (mean, variance)
    }

    /// The largest change that leaving one more view out makes to the
    /// brightness the coefficients give `direction` against the mean
    /// direction of the views fitted, as the change of the coefficients. The
    /// views are those of `views` but `skip`, where there is one, and the
    /// arguments the ones the fits were found with.
    ///
    /// Each minimum is solved again without the view, at the weights it ended
    /// with for the others.
    fn change_without_one_view(
        &self,
        direction: &Vector3<f64>,
        views: &[DirectionReading],
        skip: Option<usize>,
        leftover_variance: f64,
        coefficient_variance: f64,
    ) -> Vector3<f64> {
        let used = || {
            (views.iter().enumerate())
                .filter(|&(k, _)| Some(k) != skip)
                .map(|(_, view)| view)
        };
        let count = used().count().max(1) as f64;
        let mean = used().map(|view| view.direction).sum::<Vector3<f64>>() / count;
        let from_mean = direction - mean;
        let mut largest = Vector3::zeros();
        for view in used() {
            let weight = fit_weight(view, leftover_variance);
            let change: Vector3<f64> = (self.0.iter())
                .map(|fit| {
                    let residual = view.gain - fit.level - fit.coefficients.dot(&view.direction);
                    let (_, kept) = biweight(residual * residual * weight);
                    let mut rest = fit.sums;
                    rest.add(view, -weight * kept);
                    let without = (rest.solve(coefficient_variance))
                        .map_or(Vector3::zeros(), |(_, coefficients)| coefficients);
                    (without - fit.coefficients) * fit.share
                })
                .sum();
            if change.dot(&from_mean).abs() > largest.dot(&from_mean).abs() {
                largest = change;
            }
        }
        largest
    }
}

/// The weight of a view in a fit before the biweight's: one over the variance
/// of its gain about the point's level and term.
fn fit_weight(view: &DirectionReading, leftover_variance: f64) -> f64 {
    1.0 / view.variance(leftover_variance).max(MIN_LEFTOVER_VARIANCE)
}

/// The level and coefficients of a point from `views`, without the view
/// `skip`: the minima of the biweight costs of the residuals plus `|β|²` over
/// `coefficient_variance`, each residual over the square root of
/// `leftover_variance` plus its view's noise and record error. `None` with no
/// view.
///
/// The cost has several minima where a view differs from the rest, and the
/// reweighting finds the one its start leads to. It is run from every view,
/// from every view but one, for each view, and from the views' median level
/// with no term, so a single view that differs, whichever it is, is left out
/// of one of the starts. With few views the minimum that leaves out the view
/// that differs can cost about as much as one that leaves out another and
/// bends the term to it. Which is right is then not known, so all are kept,
/// each with its share of the likelihood, and what they disagree by is in the
/// variance of the prediction.
fn fit_views(
    views: &[DirectionReading],
    skip: Option<usize>,
    leftover_variance: f64,
    coefficient_variance: f64,
) -> Option<Fits> {
    let used: Vec<(&DirectionReading, f64)> = (views.iter().enumerate())
        .filter(|&(k, _)| Some(k) != skip)
        .map(|(_, view)| (view, fit_weight(view, leftover_variance)))
        .collect();
    let mut gains: Vec<f64> = used.iter().map(|(view, _)| view.gain).collect();
    if gains.is_empty() {
        return None;
    }
    let mut all = Sums::zero();
    for (view, weight) in &used {
        all.add(view, *weight);
    }
    let mut starts = vec![(median_in_place(&mut gains), Vector3::zeros())];
    starts.extend(all.solve(coefficient_variance));
    if used.len() > 1 {
        starts.extend(used.iter().filter_map(|(view, weight)| {
            let mut rest = all;
            rest.add(view, -weight);
            rest.solve(coefficient_variance)
        }));
    }
    // The sums at the biweight's weights at a level and coefficients, and the
    // cost there.
    let at = |(level, coefficients): &(f64, Vector3<f64>)| {
        let mut sums = Sums::zero();
        let mut cost = if coefficient_variance > 0.0 {
            coefficients.norm_squared() / coefficient_variance
        } else {
            0.0
        };
        for (view, weight) in &used {
            let residual = view.gain - level - coefficients.dot(&view.direction);
            let (view_cost, kept) = biweight(residual * residual * weight);
            cost += view_cost;
            sums.add(view, weight * kept);
        }
        (sums, cost)
    };
    let apart = |a: &(f64, Vector3<f64>), b: &(f64, Vector3<f64>)| {
        (a.1 - b.1).amax().max((a.0 - b.0).abs())
    };
    let mut found: Vec<Fit> = Vec::new();
    'starts: for mut fit in starts {
        for _ in 0..FIT_ROUNDS {
            // A start on its way to a minimum already found adds nothing.
            if (found.iter()).any(|f| apart(&fit, &(f.level, f.coefficients)) < SAME_FIT_STOPS) {
                continue 'starts;
            }
            let Some(next) = at(&fit).0.solve(coefficient_variance) else {
                // Every view is an outlier to this start.
                continue 'starts;
            };
            let change = apart(&next, &fit);
            fit = next;
            if change < FIT_TOLERANCE_STOPS {
                break;
            }
        }
        let (sums, cost) = at(&fit);
        if sums.weight > 0.0 {
            found.push(Fit {
                share: 0.0,
                cost,
                level: fit.0,
                coefficients: fit.1,
                sums,
            });
        }
    }
    found.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let least = found.first()?.cost;
    for fit in &mut found {
        fit.share = (-0.5 * (fit.cost - least)).exp();
    }
    let total: f64 = found.iter().map(|fit| fit.share).sum();
    for fit in &mut found {
        fit.share /= total;
    }
    Some(Fits(found))
}

/// Whether a point read as `views` has a term with at least `min_views`
/// views ([`directions_give_term`]).
fn has_term(views: &[DirectionReading], min_views: usize) -> bool {
    directions_give_term(views.iter().map(|v| v.direction), min_views)
}

/// Whether a point seen from `directions` has a term: at least `min_views`
/// views, not all from one direction.
pub(in crate::reconstruction) fn directions_give_term(
    directions: impl Iterator<Item = Vector3<f64>> + Clone,
    min_views: usize,
) -> bool {
    let count = directions.clone().count();
    if count < min_views.max(1) {
        return false;
    }
    let n = count as f64;
    let mean = directions.clone().sum::<Vector3<f64>>() / n;
    let spread2 = directions.map(|d| (d - mean).norm_squared()).sum::<f64>() / n;
    spread2 > ONE_DIRECTION_SPREAD2
}

/// The unit direction from `centre`, in the world, to the camera of `view`,
/// for the patch `patch`: its normal for a patch at infinity, all of whose
/// views share one direction, and for a camera at the centre.
pub(in crate::reconstruction) fn direction_to_camera(
    patch: &OrientedPatch,
    centre: Vector3<f64>,
    view: &ProjectedImage<'_>,
) -> Vector3<f64> {
    if patch.w == 0.0 {
        return patch.normal();
    }
    let camera = view
        .cam_from_world
        .rotation
        .camera_center(&view.cam_from_world.translation);
    (camera - centre)
        .try_normalize(0.0)
        .unwrap_or_else(|| patch.normal())
}

/// The world direction `direction` in the frame of `patch`: along its `u`
/// axis, its `v` axis and its normal.
pub(in crate::reconstruction) fn in_patch_frame(
    patch: &OrientedPatch,
    direction: &Vector3<f64>,
) -> [f64; 3] {
    [patch.u_axis, patch.v_axis, patch.normal()].map(|axis| axis.dot(direction))
}

/// The error of view `j` of a point against the fit to the point's other
/// views, over the standard deviation expected of that error. `None` where
/// there is no other view.
fn left_out_error(
    views: &[DirectionReading],
    j: usize,
    leftover_variance: f64,
    coefficient_variance: f64,
) -> Option<f64> {
    let fit = fit_views(views, Some(j), leftover_variance, coefficient_variance)?;
    let (gain, variance) = fit.predict(&views[j].direction, coefficient_variance);
    let expected = views[j].variance(leftover_variance) + variance;
    Some((views[j].gain - gain) / expected.sqrt())
}

/// Every view of `points` against the fit to its point's other views, as the
/// square of its [`left_out_error`].
fn left_out_errors(
    points: &[&[DirectionReading]],
    leftover_variance: f64,
    coefficient_variance: f64,
) -> Vec<f64> {
    let per_point: Vec<Vec<f64>> = points
        .par_iter()
        .map(|views| {
            (0..views.len())
                .filter_map(|j| left_out_error(views, j, leftover_variance, coefficient_variance))
                .map(|error| error * error)
                .collect()
        })
        .collect();
    per_point.into_iter().flatten().collect()
}

/// The better determined half of the coefficients of `points`, each fitted
/// with no shrinkage along one of the principal axes of its point's
/// directions, as its square and the variance of its error.
fn determined_coefficients(
    points: &[&[DirectionReading]],
    leftover_variance: f64,
    coefficient_variance: f64,
) -> Vec<(f64, f64)> {
    let per_point: Vec<Vec<(f64, f64)>> = points
        .par_iter()
        .map(|views| {
            let fits = fit_views(views, None, leftover_variance, coefficient_variance);
            let Some(fits) = fits else {
                return Vec::new();
            };
            let (information, product) = fits.0[0].sums.centred();
            let axes = SymmetricEigen::new(information);
            (0..3)
                .filter(|&a| axes.eigenvalues[a] > 0.0)
                .map(|a| {
                    let held = axes.eigenvalues[a];
                    let coefficient = axes.eigenvectors.column(a).dot(&product) / held;
                    (coefficient * coefficient, 1.0 / held)
                })
                .collect()
        })
        .collect();
    let mut found: Vec<(f64, f64)> = per_point.into_iter().flatten().collect();
    let variances: Vec<f64> = found.iter().map(|&(_, variance)| variance).collect();
    let middle = median(&variances);
    found.retain(|&(_, variance)| variance <= middle);
    found
}

/// The variance `v` at which the median of `square / (v + variance)` over
/// `coefficients` is that of a χ² of one degree of freedom, as it is where
/// each coefficient is normal about zero with the variance `v` and read with
/// the error `variance`; `0` where the errors alone account for the squares.
fn spread_of(coefficients: &[(f64, f64)]) -> f64 {
    let over = |v: f64| {
        let mut ratios: Vec<f64> = (coefficients.iter())
            .map(|&(square, variance)| square / (v + variance))
            .collect();
        median_in_place(&mut ratios) > MEDIAN_CHI2_1
    };
    if !over(0.0) {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    while over(hi) && hi < 1e6 {
        hi *= 2.0;
    }
    for _ in 0..50 {
        let middle = 0.5 * (lo + hi);
        if over(middle) {
            lo = middle;
        } else {
            hi = middle;
        }
    }
    hi
}

impl DirectionTermModel {
    /// The model of a reconstruction from its points' `readings`, whose
    /// gains' noise has the factor `noise_factor`. `None`, and no point has
    /// a term, where fewer than [`MIN_FIT_POINTS`] points have the
    /// [`MIN_FIGURE_VIEWS`] views, not all from one direction, that the
    /// figures are read from, where the coefficients spread no more than the errors of their reading, or
    /// where the term predicts a view left out no better than the level
    /// alone does.
    ///
    /// Two variances are read, each at the other's last value. The
    /// **leftover** is the variance at which the squared error of each view
    /// against the fit to its point's other views, over the variance
    /// expected of that error (the leftover, the noise of the view's gain,
    /// its image's record error and the prediction's own), has the median of
    /// a χ² of one degree of freedom. The **spread of the coefficients** is
    /// the variance at which the squares of the points' coefficients, fitted
    /// with no shrinkage, over that variance plus each one's error's, have
    /// that median. Both medians leave the points and views that differ from
    /// the rest without effect. The leftover is read once more with no term,
    /// and the ratio of the two is the share of the common leftover's
    /// variance the term leaves.
    pub(in crate::reconstruction) fn fit(
        readings: &[Vec<DirectionReading>],
        noise_factor: f32,
        progress: &Progress<'_>,
    ) -> Result<Option<Self>, Cancelled> {
        let points: Vec<&[DirectionReading]> = (readings.iter())
            .map(Vec::as_slice)
            .filter(|views| has_term(views, MIN_FIGURE_VIEWS))
            .collect();
        if points.len() < MIN_FIT_POINTS {
            return Ok(None);
        }
        let settle = |mut leftover: f64, mut spread: f64, with_term: bool| {
            for _ in 0..MODEL_ROUNDS {
                progress.check_cancel()?;
                let was = (leftover, spread);
                if with_term {
                    spread = spread_of(&determined_coefficients(&points, leftover, spread));
                }
                let mut errors = left_out_errors(&points, leftover, spread);
                leftover = (leftover * median_in_place(&mut errors) / MEDIAN_CHI2_1)
                    .max(MIN_LEFTOVER_VARIANCE);
                let settled = |now: f64, was: f64| (now - was).abs() <= MODEL_TOLERANCE * was;
                if settled(leftover, was.0) && settled(spread, was.1) {
                    break;
                }
            }
            Ok((leftover, spread))
        };
        let mut from_median: Vec<f64> = Vec::new();
        for views in &points {
            let gains: Vec<f64> = views.iter().map(|v| v.gain).collect();
            let level = median(&gains);
            from_median.extend(gains.iter().map(|g| (g - level).powi(2)));
        }
        let start = (median_in_place(&mut from_median) / MEDIAN_CHI2_1).max(MIN_LEFTOVER_VARIANCE);
        let (without, _) = settle(start, 0.0, false)?;
        let (leftover_variance, coefficient_variance) = settle(without, 1.0, true)?;
        if coefficient_variance <= 0.0 || leftover_variance >= without {
            return Ok(None);
        }
        Ok(Some(Self {
            coefficient_variance,
            leftover_variance,
            leftover_share: leftover_variance / without,
            noise_factor,
            min_views: MIN_TERM_VIEWS,
        }))
    }

    /// The model a calibration stored as `figures`: the figures its terms
    /// were fitted under, which are those of a [`Self::fit`]. The views a
    /// point needs are the stored count too, whatever [`MIN_TERM_VIEWS`] is:
    /// which points have a term is part of the calibration stored.
    pub(super) fn of_figures(figures: &ViewDirectionTermFigures) -> Self {
        let square = |stops: f32| f64::from(stops).powi(2);
        let leftover_variance = square(figures.leftover_stops);
        Self {
            coefficient_variance: square(figures.coefficient_spread_stops),
            leftover_variance,
            leftover_share: leftover_variance / square(figures.leftover_without_term_stops),
            noise_factor: figures.gain_noise_factor,
            min_views: usize::try_from(figures.min_views).unwrap_or(usize::MAX),
        }
    }

    /// Per view of a point read as `views`, its error against the level and
    /// the term fitted to the point's other views, over the standard
    /// deviation expected of that error; `None` where there is no other view.
    pub(in crate::reconstruction) fn own_errors(
        &self,
        views: &[DirectionReading],
    ) -> Vec<Option<f64>> {
        (0..views.len())
            .map(|j| left_out_error(views, j, self.leftover_variance, self.coefficient_variance))
            .collect()
    }

    /// The term a view from `direction` is compared through at a point read as
    /// `views`, fitted to those views but `skip`, the view's own place among
    /// them; `None` for a view that is not one of them.
    ///
    /// The covariance of its error holds, beside the fit's own, the square of
    /// the largest change that leaving out one of those views makes
    /// ([`Fits::change_without_one_view`]): where the prediction rests on one
    /// view, and that view may be an outlier too small to be told from the
    /// rest, the error is wide.
    pub(super) fn term(
        &self,
        views: &[DirectionReading],
        skip: Option<usize>,
        direction: &Vector3<f64>,
    ) -> Option<DirectionTerm> {
        if !has_term(views, self.min_views) {
            return None;
        }
        let fit = fit_views(
            views,
            skip,
            self.leftover_variance,
            self.coefficient_variance,
        )?;
        let (coefficients, covariance) = fit.coefficients(self.coefficient_variance);
        let change = fit.change_without_one_view(
            direction,
            views,
            skip,
            self.leftover_variance,
            self.coefficient_variance,
        );
        let covariance = covariance + change * change.transpose();
        Some(DirectionTerm {
            coefficients: [0, 1, 2].map(|a| coefficients[a] as f32),
            covariance: [0, 1, 2].map(|a| [0, 1, 2].map(|b| covariance[(a, b)] as f32)),
            leftover_share: self.leftover_share as f32,
        })
    }

    /// Fit the terms of the point whose views are `views` and give each view
    /// the one it is compared through ([`View::direction_term`]). Returns
    /// whether the point has a term; where it has none its views are left as
    /// they are. The caller asks only for a point the calibration gave one.
    ///
    /// The terms are fitted to the views that are not left out
    /// ([`View::left_out`]), their gains read against those views alone, and
    /// the views a point needs are counted among them. A left-out view is
    /// given the term fitted to all of them.
    pub(super) fn take_terms(&self, views: &mut [View], r: usize) -> bool {
        let kept: Vec<usize> = (0..views.len()).filter(|&k| !views[k].left_out).collect();
        if kept.len() < self.min_views {
            return false;
        }
        let gains = {
            let refs: Vec<&View> = kept.iter().map(|&k| &views[k]).collect();
            read_gains(&refs, r)
        };
        let (rows, readings): (Vec<usize>, Vec<DirectionReading>) = (kept.iter().zip(&gains))
            .filter_map(|(&k, gain)| {
                let reading = DirectionReading::of(&views[k], gain.as_ref()?, self.noise_factor);
                Some((k, reading))
            })
            .unzip();
        if !has_term(&readings, self.min_views) {
            return false;
        }
        for (j, &k) in rows.iter().enumerate() {
            views[k].direction_term = self.term(&readings, Some(j), &readings[j].direction);
        }
        for view in views.iter_mut().filter(|view| view.left_out) {
            let direction = Vector3::from(view.direction_in_patch.map(f64::from));
            view.direction_term = self.term(&readings, None, &direction);
        }
        true
    }
}
