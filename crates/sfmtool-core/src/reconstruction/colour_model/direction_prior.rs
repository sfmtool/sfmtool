// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the calibration draws the points' view-direction terms toward zero
//! by, and what the terms change of the errors of the image records.
//!
//! A fit with view-direction terms holds three coefficients per point beside
//! the records and the curves (`fit::TermRows`), and only the points with
//! enough views (`MIN_TERM_VIEWS`) keep them as terms. How far they are drawn
//! toward zero is the variance of a view's gain about its point's level and
//! term over the variance of a coefficient between points. Both are read
//! from held-out gains by [`DirectionTermModel::fit`], the reading clearing
//! inconsistent colour makes: a point's views through the records of the
//! half fit that did not see the point ([`TermFigures::read`]). The records
//! depend on the shrinkage in turn, so the calibration reads the figures and
//! fits the pair of half fits again until the two agree.
//!
//! `specs/core/reconstruction/colour-model.md` § "The view-direction terms
//! in the fit" is the design.

use nalgebra::{Matrix3, Vector3};
use sfmtool_sfmr_format::ViewDirectionTermFigures;

use crate::numeric::median_in_place;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::inconsistent_colour::direction_term::{
    directions_give_term, DirectionReading, DirectionTermModel, MIN_FIGURE_VIEWS, MIN_TERM_VIEWS,
};
use crate::reconstruction::inconsistent_colour::tile_gain::{gain_noise_factor, GainReading};

use super::calibrate::in_first_half;
use super::fit::robust_sd;
use super::gains::PointTiles;

/// Which points have a view-direction term in a fit, and how far it is drawn
/// toward zero.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DirectionPrior {
    /// Per point of the reconstruction, up to the last one used, whether it
    /// has a term.
    pub has_term: Vec<bool>,
    /// The variance of a view's gain about its point's level and term over
    /// the variance of a coefficient between points.
    pub shrinkage: f64,
}

/// Per point of the reconstruction, up to the last of `points`, whether it
/// has a view-direction term in a fit of the images `fitted` marks: it can
/// have one, and enough of its views, not all from one direction, are of
/// those images.
pub(super) fn points_with_term(points: &[PointTiles], fitted: &[bool]) -> Vec<bool> {
    let count = points.iter().map(|p| p.point as usize + 1).max();
    let mut has_term = vec![false; count.unwrap_or(0)];
    for point in points {
        has_term[point.point as usize] = point.directions.as_ref().is_some_and(|directions| {
            directions.can_have_term
                && directions_give_term(
                    (directions.of_views.iter().zip(&point.views))
                        .filter(|(_, view)| fitted[view.image as usize])
                        .map(|(direction, _)| *direction),
                    MIN_TERM_VIEWS,
                )
        });
    }
    has_term
}

/// The held-out read of a pair of half fits, as the figures of the terms and
/// the errors of the records are read from it: per point and view.
#[derive(Clone, Copy)]
pub(super) struct HeldOutViews<'a> {
    pub points: &'a [PointTiles],
    /// Each view's own error in stops, `NaN` where it has none.
    pub own_errors: &'a [Vec<[f32; 3]>],
    /// Each view's gain as the figures are read from it.
    pub light_gains: &'a [Vec<Option<GainReading>>],
    /// Per image, whether the half fits fit it.
    pub fitted: &'a [bool],
    /// Per point of the reconstruction, whether it has a term
    /// ([`points_with_term`]).
    pub has_term: &'a [bool],
}

/// The figures the view-direction terms of a calibration are fitted under.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct TermFigures {
    model: DirectionTermModel,
    /// The variance of a view's gain about its point's level and term with
    /// the noise of its reading, the median view's of the points the figures
    /// are read from.
    view_variance: f64,
}

/// What the errors of the image records of a calibration are, common to the
/// three channels, where some points have a view-direction term.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct RecordErrors {
    /// Per image, the standard error of the exposure offset of a fit on every
    /// point, in stops; `None` for an image with no view counted.
    pub exposure_offset_stops: Vec<Option<f32>>,
    /// The variance the errors of the half fits' records add to a held-out
    /// residual over its variance without them.
    pub held_out_variance_ratio: f32,
}

/// One view of a pair of half fits as the errors of the records are read
/// from it.
struct ErrorView {
    image: usize,
    /// The half of the points its point is in, 0 for the first.
    half: usize,
    /// How much of the view's error the record of its image takes: `1 −` its
    /// leverage on its point's own level and coefficients.
    weight: f64,
    /// The variance of its error about its point's level and coefficients. In
    /// a fit without terms every view's is one number, and this is 1.
    variance: f64,
    /// Its own error common to the channels: over the standard deviation
    /// expected of it in a fit with terms, in stops in one without.
    own_error: Option<f64>,
}

impl TermFigures {
    /// What the squared length of a point's coefficients is weighed by in a
    /// fit: [`DirectionPrior::shrinkage`].
    pub(super) fn shrinkage(&self) -> f64 {
        self.view_variance / self.model.coefficient_variance
    }

    /// The figures as a file stores them, for `point_count` points with a
    /// term.
    pub(super) fn stored(&self, point_count: usize) -> ViewDirectionTermFigures {
        let model = &self.model;
        ViewDirectionTermFigures {
            leftover_stops: model.leftover_variance.sqrt() as f32,
            leftover_without_term_stops: (model.leftover_variance / model.leftover_share).sqrt()
                as f32,
            coefficient_spread_stops: model.coefficient_variance.sqrt() as f32,
            gain_noise_factor: model.noise_factor,
            min_views: MIN_TERM_VIEWS as u32,
            point_count: point_count as u64,
        }
    }

    /// The figures of the held-out gains `views`, or `None` where they give
    /// no term ([`DirectionTermModel::fit`]). They are read from the points
    /// with a term that have [`MIN_FIGURE_VIEWS`] views or more. `before` is what the half fits
    /// were fitted under, `None` for half fits without terms: the error of a
    /// half fit's record is part of the gains read through it, and depends
    /// on it.
    pub(super) fn read(
        views: &HeldOutViews<'_>,
        before: Option<&Self>,
        progress: &Progress<'_>,
    ) -> Result<Option<Self>, Cancelled> {
        let noise_factor = gain_noise_factor(views.light_gains.iter().flatten().flatten());
        let record_variances = views.record_variances(before);
        let mut readings = views.readings(noise_factor, &record_variances);
        readings.retain(|views| views.len() >= MIN_FIGURE_VIEWS);
        let Some(model) = DirectionTermModel::fit(&readings, noise_factor, progress)? else {
            return Ok(None);
        };
        let mut noise: Vec<f64> = readings.iter().flatten().map(|r| r.noise2).collect();
        Ok(Some(Self {
            view_variance: model.leftover_variance + median_in_place(&mut noise),
            model,
        }))
    }
}

/// Per image and half, the variance of the error of its exposure offset in
/// the fit on that half, in stops²; infinite where the half has no view of
/// it.
type RecordVariances = Vec<[f64; 2]>;

impl HeldOutViews<'_> {
    /// Per point with a term, its views as the figures are read from them,
    /// and an empty list for every other point.
    fn readings(
        &self,
        noise_factor: f32,
        record_variances: &RecordVariances,
    ) -> Vec<Vec<DirectionReading>> {
        (0..self.points.len())
            .map(|p| {
                if !self.has_term[self.points[p].point as usize] {
                    return Vec::new();
                }
                let readings = self.point_readings(p, noise_factor, record_variances);
                readings.into_iter().flatten().collect()
            })
            .collect()
    }

    /// Per view of the `p`-th point, its reading, `None` for a view with no
    /// gain or of an image not fitted.
    fn point_readings(
        &self,
        p: usize,
        noise_factor: f32,
        record_variances: &RecordVariances,
    ) -> Vec<Option<DirectionReading>> {
        let point = &self.points[p];
        let Some(directions) = &point.directions else {
            return vec![None; point.views.len()];
        };
        let trained_on = usize::from(in_first_half(point.point));
        (point.views.iter().enumerate())
            .map(|(v, view)| {
                let image = view.image as usize;
                let gain = self.light_gains[p].get(v)?.as_ref()?;
                let record2 = record_variances[image][trained_on];
                (self.fitted[image] && record2.is_finite()).then(|| DirectionReading {
                    direction: directions.of_views[v],
                    gain: f64::from(gain.gain),
                    noise2: f64::from(gain.noise2(noise_factor)),
                    record2,
                })
            })
            .collect()
    }

    /// Every view the errors of the records are read from, in a fit under
    /// `figures`: those with an own error in every channel, of fitted images
    /// and of a point another view of which has one. Under `figures` the own
    /// errors are read with `record_variances`, and are `None` without them.
    fn error_views(
        &self,
        figures: Option<&TermFigures>,
        record_variances: Option<&RecordVariances>,
    ) -> Vec<ErrorView> {
        let mut out = Vec::new();
        for (p, point) in self.points.iter().enumerate() {
            let counted: Vec<usize> = (0..point.views.len())
                .filter(|&v| self.fitted[point.views[v].image as usize])
                .filter(|&v| self.own_errors[p][v].iter().all(|e| e.is_finite()))
                .collect();
            if counted.len() < 2 {
                continue;
            }
            let n = counted.len() as f64;
            let half = usize::from(!in_first_half(point.point));
            let seen_from: Vec<Vector3<f64>> = (counted.iter())
                .map(|&v| (point.directions.as_ref()).map_or(Vector3::zeros(), |d| d.of_views[v]))
                .collect();
            // The leverage of each view on its point's coefficients.
            let leverages = match figures {
                Some(figures) => term_leverages(&seen_from, figures.shrinkage()),
                None => vec![0.0; counted.len()],
            };
            let own: Vec<Option<f64>> = match (figures, record_variances) {
                (Some(figures), Some(record_variances)) => {
                    let readings =
                        self.point_readings(p, figures.model.noise_factor, record_variances);
                    let used: Vec<DirectionReading> = readings.iter().flatten().copied().collect();
                    let mut errors = figures.model.own_errors(&used).into_iter();
                    (readings.iter())
                        .map(|reading| reading.as_ref().and_then(|_| errors.next()?))
                        .collect()
                }
                (Some(_), None) => vec![None; point.views.len()],
                (None, _) => (self.own_errors[p].iter())
                    .map(|e| Some(e.iter().map(|&e| f64::from(e)).sum::<f64>() / 3.0))
                    .collect(),
            };
            for (v, leverage) in counted.into_iter().zip(leverages) {
                let variance = figures.map_or(1.0, |figures| {
                    let gain = self.light_gains[p].get(v).and_then(Option::as_ref);
                    let noise = gain.map_or(0.0, |g| g.noise2(figures.model.noise_factor));
                    figures.model.leftover_variance + f64::from(noise)
                });
                out.push(ErrorView {
                    image: point.views[v].image as usize,
                    half,
                    weight: (1.0 - 1.0 / n - leverage).max(0.0),
                    variance,
                    own_error: own[v],
                });
            }
        }
        out
    }

    /// The variances of the errors of the half fits' records, fitted under
    /// `figures`.
    ///
    /// A record is the mean of its views' errors by their weights `a`, and a
    /// view's error of variance `T` has the variance `a T` once its point's
    /// level and coefficients are taken off it, so the record's error has the
    /// variance `Σ a T / (Σ a)²`. For half fits without terms `T` is one
    /// number for every view, `S² / (1 + mean of 1/Σ a)`, with `S` the spread
    /// of one view's own error, which holds the records' errors too.
    fn record_variances(&self, figures: Option<&TermFigures>) -> RecordVariances {
        let views = self.error_views(figures, None);
        let mut sums = vec![[[0.0_f64; 2]; 2]; self.fitted.len()];
        for view in &views {
            let [weight, weighted] = &mut sums[view.image][view.half];
            *weight += view.weight;
            *weighted += view.weight * view.variance;
        }
        let mut variances: RecordVariances = (sums.iter())
            .map(|halves| {
                halves.map(|[weight, weighted]| {
                    if weight > 0.0 {
                        weighted / (weight * weight)
                    } else {
                        f64::INFINITY
                    }
                })
            })
            .collect();
        if figures.is_none() {
            let (mut errors, mut added) = (Vec::new(), 0.0);
            for view in &views {
                let through = variances[view.image][1 - view.half];
                if let (Some(error), true) = (view.own_error, through.is_finite()) {
                    errors.push(error);
                    added += through;
                }
            }
            let one = if errors.is_empty() {
                0.0
            } else {
                added /= errors.len() as f64;
                robust_sd(&mut errors).powi(2) / (1.0 + added)
            };
            for variance in variances.iter_mut().flatten() {
                *variance *= one;
            }
        }
        variances
    }

    /// The errors of the records under `figures`, `spread` being the spread
    /// of one view's own error common to the channels, over every view and
    /// with no term taken out.
    pub(super) fn record_errors(&self, figures: &TermFigures, spread: f32) -> RecordErrors {
        let record_variances = self.record_variances(Some(figures));
        let views = self.error_views(Some(figures), Some(&record_variances));
        // Per image: `Σ a`, `Σ a T` and the views' errors over what is
        // expected of them.
        let mut of_image = vec![(0.0_f64, 0.0_f64, Vec::new()); self.fitted.len()];
        let (mut added, mut counted) = (0.0, 0_usize);
        for view in &views {
            let through = record_variances[view.image][1 - view.half];
            let (weight, weighted, errors) = &mut of_image[view.image];
            *weight += view.weight;
            *weighted += view.weight * view.variance;
            if !through.is_finite() {
                continue;
            }
            added += through;
            counted += 1;
            errors.extend(view.own_error);
        }
        let exposure_offset_stops = (of_image.into_iter())
            .map(|(weight, weighted, mut errors)| {
                // The views of an image that agree more closely than
                // expected do not show that its error is less.
                let own = if errors.is_empty() {
                    1.0
                } else {
                    robust_sd(&mut errors).max(1.0)
                };
                (weight > 0.0).then(|| (own * weighted.sqrt() / weight) as f32)
            })
            .collect();
        let added = added / counted.max(1) as f64;
        let without = f64::from(spread).powi(2) - added;
        RecordErrors {
            exposure_offset_stops,
            held_out_variance_ratio: if without > 0.0 {
                (added / without) as f32
            } else {
                0.0
            },
        }
    }
}

/// Per view of a point seen from `directions`, its leverage on the point's
/// view-direction term under `shrinkage`.
fn term_leverages(directions: &[Vector3<f64>], shrinkage: f64) -> Vec<f64> {
    let mean = directions.iter().sum::<Vector3<f64>>() / directions.len() as f64;
    let mut information = Matrix3::identity() * shrinkage;
    for off in directions.iter().map(|d| d - mean) {
        information += off * off.transpose();
    }
    let inverse = information.try_inverse().unwrap_or_else(Matrix3::zeros);
    (directions.iter())
        .map(|d| (d - mean).dot(&(inverse * (d - mean))))
        .collect()
}
