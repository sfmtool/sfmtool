// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The reference-view rule: one cost per view, in grid px, and the view with
//! the lowest cost is the reference.
//!
//! `specs/core/patch/reference-view.md` § "The rule" is the design.

/// What the rule reads of one view. A reading the view does not have is
/// `None`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReferenceReadings {
    /// The share of the tile's samples that carry image data. `None` for a
    /// view that renders no tile.
    pub coverage: Option<f64>,
    /// The share of the photograph's pixels under the tile that are clipped.
    pub clipped_share: Option<f64>,
    /// The viewing angle at the keypoint, in degrees.
    pub viewing_angle_deg: Option<f64>,
    /// The cell deficit
    /// ([`CellAgreement::deficit`](super::CellAgreement::deficit)).
    pub cell_deficit: Option<f64>,
    /// The median of the view's pairwise ZNCCs with the other views, from
    /// member coherence's matrix.
    pub pair_zncc: Option<f64>,
    /// The self-similarity ellipse's semi-major axis of the view's `R×R`
    /// tile, in grid px: the self-similarity radius.
    pub semi_major: Option<f64>,
    /// Its semi-minor axis, in grid px, which breaks a tie on the cost.
    pub semi_minor: Option<f64>,
    /// The largest radius the self-similarity reading searched, in grid px
    /// (`SelfSimilarityParams::max_radius` of the reading `semi_major` comes
    /// from). A `semi_major` at it reads "this far or further", a lower
    /// bound, and the rule multiplies the view's cost by
    /// [`ReferenceViewOptions::capped_radius_factor`]. `None` gives no step.
    pub max_radius: Option<f64>,
}

/// The rule's parameters: the weight of its angle factor, the step on a
/// radius read at the cap, the band and scale of each soft penalty, the
/// typical clipped share at which a track's clipping counts as its
/// surface's, the coverage floor and the radius it uses where no view has
/// one.
///
/// Each soft penalty is a hinge `1 + max(0, x − band) / scale`, `1` inside
/// its band and `2` at one scale past it, so a scale is the excess at which a
/// view counts as twice as blurry. The clipping penalty reads a view's
/// clipped share less the track's clipping allowance
/// ([`ReferenceCost::clipped_allowance`]). The defaults were measured against hand
/// picks of the reference view and on two ground truths
/// (`specs/core/patch/reference-view.md` § "How the values were measured"),
/// except [`Self::min_coverage`], which is set by decision, and
/// [`Self::capped_radius_factor`], whose value the measurements do not
/// separate from its neighbours.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Params)]
pub struct ReferenceViewOptions {
    /// The angle factor's weight, `k`: a view at viewing angle `θ` counts as
    /// `1 + k · tan θ` times as blurry as its self-similarity radius says. 0
    /// removes the angle factor.
    pub angle_weight: f64,
    /// The factor on the cost of a view whose self-similarity radius reads at
    /// the largest value a reading can give. The radius is then a lower bound,
    /// so the view counts as blurrier than that value says. 1 removes the
    /// factor.
    // That largest value is `ReferenceReadings::max_radius`.
    pub capped_radius_factor: f64,
    /// How far below the best ZNCC of a pair of views a view's may fall before
    /// the agreement penalty starts.
    pub agreement_band: f64,
    /// The agreement penalty's scale: how far past `agreement_band` the
    /// penalty doubles the cost.
    pub agreement_scale: f64,
    /// The cell deficit past which the cell penalty starts.
    pub cell_deficit_band: f64,
    /// The cell penalty's scale: how far past `cell_deficit_band` the penalty
    /// doubles the cost.
    pub cell_deficit_scale: f64,
    /// The coverage, the share of the view's tile on the photograph, at or
    /// above which there is no coverage penalty; the penalty reads the
    /// shortfall below it.
    pub coverage_band: f64,
    /// The coverage penalty's scale: how far below `coverage_band` the penalty
    /// doubles the cost.
    pub coverage_scale: f64,
    /// The share of clipped samples past which the clipping penalty starts.
    pub clipped_band: f64,
    /// The clipping penalty's scale: how far past `clipped_band` the penalty
    /// doubles the cost.
    pub clipped_scale: f64,
    /// The typical clipped share at and past which a track's clipping counts
    /// wholly as its surface's own. Each view is allowed the excess of the
    /// track's median clipped share over `clipped_band`, scaled by how far
    /// that median has come from the band to this share, at most 1. A median
    /// at or under the band gives no allowance.
    pub clipped_surface_share: f64,
    /// The hard limit on coverage: a view whose tile has less than this share
    /// of its samples on the photograph is never the reference.
    pub min_coverage: f64,
    /// The self-similarity radius, in patch-grid pixels, every view takes
    /// where no view has one.
    #[param(unit = "px")]
    pub unread_radius: f64,
}

impl Default for ReferenceViewOptions {
    fn default() -> Self {
        Self {
            angle_weight: 0.25,
            capped_radius_factor: 1.5,
            agreement_band: 0.15,
            agreement_scale: 0.15,
            cell_deficit_band: 0.3,
            cell_deficit_scale: 0.3,
            coverage_band: 0.99,
            coverage_scale: 0.03,
            clipped_band: 0.05,
            clipped_scale: 0.05,
            clipped_surface_share: 0.15,
            min_coverage: 0.9,
            unread_radius: 1.0,
        }
    }
}

impl ReferenceViewOptions {
    /// The angle factor `1 + k · tan θ` of a view at viewing angle `θ`, in
    /// degrees; a negative angle counts as `0`. `1` at `θ = 0`, and
    /// unbounded as `θ` nears `90°`.
    pub fn angle_factor(&self, viewing_angle_deg: f64) -> f64 {
        1.0 + self.angle_weight * viewing_angle_deg.max(0.0).to_radians().tan()
    }

    /// The agreement penalty `1 + max(0, x − agreement_band) / agreement_scale`
    /// of a ZNCC `shortfall` `x`: `1` inside the band, `2` at one scale past
    /// it.
    pub fn agreement_penalty(&self, shortfall: f64) -> f64 {
        hinge(shortfall, self.agreement_band, self.agreement_scale)
    }
}

/// One of the terms a view's cost is the product of
/// ([`ReferenceCost::ln_parts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceTerm {
    /// The self-similarity radius `r`.
    Sharpness,
    /// The step on a radius read at the cap.
    CappedRadius,
    /// The angle factor.
    Angle,
    /// The agreement penalty.
    Agreement,
    /// The cell penalty.
    Cells,
    /// The coverage penalty.
    Coverage,
    /// The clipping penalty.
    Clipped,
}

impl ReferenceTerm {
    /// The term's name as the wire and the bindings spell it.
    pub fn name(self) -> &'static str {
        match self {
            ReferenceTerm::Sharpness => "sharpness",
            ReferenceTerm::CappedRadius => "capped_radius",
            ReferenceTerm::Angle => "angle",
            ReferenceTerm::Agreement => "agreement",
            ReferenceTerm::Cells => "cells",
            ReferenceTerm::Coverage => "coverage",
            ReferenceTerm::Clipped => "clipped",
        }
    }
}

impl std::fmt::Display for ReferenceTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Why the rule left a view out of the views it picks from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReferenceExclusion {
    /// The view renders no tile: it has no coverage reading.
    NoTile,
    /// Its coverage is under [`ReferenceViewOptions::min_coverage`].
    Coverage,
    /// It sees the patch at a viewing angle of `90°` or more, edge on or from
    /// behind, where no patch is drawn.
    BackFacing,
}

impl ReferenceExclusion {
    /// The exclusion's name as the wire and the bindings spell it.
    pub fn name(self) -> &'static str {
        match self {
            ReferenceExclusion::NoTile => "no_tile",
            ReferenceExclusion::Coverage => "coverage",
            ReferenceExclusion::BackFacing => "back_facing",
        }
    }
}

impl std::fmt::Display for ReferenceExclusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One view's cost and the terms it is the product of:
/// `cost = radius · capped_radius · angle · agreement · cells · coverage ·
/// clipped`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCost {
    /// `r`, in grid px: the view's self-similarity radius, or the stand-in
    /// for one where it has none.
    pub radius: f64,
    /// Whether [`Self::radius`] is the view's own reading.
    pub radius_read: bool,
    /// The step on a radius read at the cap:
    /// [`ReferenceViewOptions::capped_radius_factor`] where [`Self::radius`]
    /// is a lower bound, else `1`.
    pub capped_radius: f64,
    /// The angle factor, `1 + k · tan θ`, `1` or more.
    pub angle: f64,
    /// The agreement penalty, `1` or more.
    pub agreement: f64,
    /// The cell penalty, `1` or more.
    pub cells: f64,
    /// The coverage penalty, `1` or more.
    pub coverage: f64,
    /// The clipping penalty, `1` or more: the hinge on the view's clipped
    /// share less [`Self::clipped_allowance`].
    pub clipped: f64,
    /// The track's clipping allowance, the same for every view the pick is
    /// made from: the share of each view's clipped share the clipping
    /// penalty does not charge, the excess of the track's median clipped
    /// share over the band, in full once that median reaches
    /// [`ReferenceViewOptions::clipped_surface_share`] and scaled down below
    /// it.
    pub clipped_allowance: f64,
    /// The cost, in grid px.
    pub cost: f64,
}

impl ReferenceCost {
    /// `ln cost` split into one part per term:
    /// `ln r + ln S + ln T + ln A + ln K + ln C + ln P`.
    pub fn ln_parts(&self) -> [(ReferenceTerm, f64); 7] {
        [
            (ReferenceTerm::Sharpness, self.radius.ln()),
            (ReferenceTerm::CappedRadius, self.capped_radius.ln()),
            (ReferenceTerm::Angle, self.angle.ln()),
            (ReferenceTerm::Agreement, self.agreement.ln()),
            (ReferenceTerm::Cells, self.cells.ln()),
            (ReferenceTerm::Coverage, self.coverage.ln()),
            (ReferenceTerm::Clipped, self.clipped.ln()),
        ]
    }
}

/// What the rule decided about a track's views.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceChoice {
    /// The view it picks, as an index into the readings: the one with the
    /// lowest cost. `None` where no view is eligible (or there are no views).
    pub reference: Option<usize>,
    /// Per view: its cost, or why it was left out of the views the rule picks
    /// from.
    pub costs: Vec<Result<ReferenceCost, ReferenceExclusion>>,
}

impl ReferenceChoice {
    /// What the rule decided about view `i`, or `None` for an index past the
    /// views.
    pub fn standing(&self, i: usize) -> Option<ReferenceStanding> {
        let cost = *self.costs.get(i)?;
        let pick = self.reference.and_then(|p| self.costs[p].ok());
        let costliest_term = match (cost, pick) {
            (Ok(cost), Some(pick)) if self.reference != Some(i) => costliest_term(&cost, &pick),
            _ => None,
        };
        Some(ReferenceStanding {
            cost,
            reference: self.reference == Some(i),
            pick_cost: pick.map(|p| p.cost),
            costliest_term,
        })
    }
}

/// The term whose part of `ln cost − ln pick.cost` is the largest. A part
/// that is not a number, which only a radius of `0` gives, is passed over;
/// `None` where every part is.
fn costliest_term(cost: &ReferenceCost, pick: &ReferenceCost) -> Option<ReferenceTerm> {
    cost.ln_parts()
        .into_iter()
        .zip(pick.ln_parts())
        .map(|((term, own), (_, picked))| (term, own - picked))
        .filter(|(_, part)| !part.is_nan())
        .fold(
            None,
            |best: Option<(ReferenceTerm, f64)>, (term, part)| match best {
                Some((_, b)) if b >= part => best,
                _ => Some((term, part)),
            },
        )
        .map(|(term, _)| term)
}

/// What the rule decided about one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceStanding {
    /// Its cost, or why it was left out of the views the rule picks from.
    pub cost: Result<ReferenceCost, ReferenceExclusion>,
    /// Whether the rule picks this view.
    pub reference: bool,
    /// The pick's cost, `None` where the rule picks no view.
    pub pick_cost: Option<f64>,
    /// The term that adds most to this view's cost over the pick's: the one
    /// with the largest part of `ln cost − ln pick_cost` in the split of
    /// [`ReferenceCost::ln_parts`]. `None` for the pick and an excluded view.
    pub costliest_term: Option<ReferenceTerm>,
}

impl ReferenceStanding {
    /// Whether the rule picks this view.
    pub fn is_reference(&self) -> bool {
        self.reference
    }

    /// This view's cost over the pick's; `None` for an excluded view and
    /// where the rule picks none.
    pub fn cost_ratio(&self) -> Option<f64> {
        Some(self.cost.ok()?.cost / self.pick_cost?)
    }
}

/// A hinge `1 + max(0, x − band) / scale`.
fn hinge(x: f64, band: f64, scale: f64) -> f64 {
    1.0 + (x - band).max(0.0) / scale
}

/// The track's clipping allowance ([`ReferenceCost::clipped_allowance`])
/// from the clipped shares of the views the pick is made from: `e · min(1,
/// e / (s₁ − band))`, `e` the excess of their median over the band and `s₁`
/// [`ReferenceViewOptions::clipped_surface_share`]; the whole excess where
/// `s₁` is at or under the band; `0` with no share.
fn clipped_allowance(shares: &[f64], options: &ReferenceViewOptions) -> f64 {
    if shares.is_empty() {
        return 0.0;
    }
    let excess = (crate::numeric::median(shares) - options.clipped_band).max(0.0);
    let span = options.clipped_surface_share - options.clipped_band;
    if span > 0.0 {
        excess * (excess / span).min(1.0)
    } else {
        excess
    }
}

/// The largest of `values`, `None` where it is empty.
fn largest(values: impl Iterator<Item = f64>) -> Option<f64> {
    values.fold(None, |best: Option<f64>, v| {
        Some(best.map_or(v, |b| b.max(v)))
    })
}

/// Pick the reference view of a track from its views' readings.
///
/// Each view the pick is made from gets a cost in grid px,
/// `r · S · T · A · K · C · P`, and the lowest cost is picked; a tie goes to
/// the smaller semi-minor axis, a missing one counting as infinite, and then
/// to the earlier view. `r` is the self-similarity radius; `S` is
/// [`ReferenceViewOptions::capped_radius_factor`] where `r` reads at the cap
/// of its reading ([`ReferenceReadings::max_radius`]), a lower bound, and `1`
/// otherwise; `T = 1 + k · tan θ` is the angle factor
/// ([`ReferenceViewOptions::angle_factor`]); `A`, `K`, `C` and `P` are hinges on the shortfall of the pair ZNCC below the best
/// one, the cell deficit, the shortfall of the coverage below its band, and
/// the clipped share less the track's clipping allowance: the excess `e` of
/// the median clipped share over the band times `min(1, e / (s₁ − band))`,
/// `s₁` [`ReferenceViewOptions::clipped_surface_share`], so a track whose
/// views typically clip no more than the band reads each share as it is,
/// and one whose views typically clip past `s₁` charges a view only for its
/// share above the typical view's.
///
/// - **Hard limits.** A view with no coverage reading (no tile), a coverage
///   under [`ReferenceViewOptions::min_coverage`] or a viewing angle of `90°`
///   or more (edge on or from behind) is never picked. The others are
///   **eligible**, and the pick is made from them.
/// - **Missing readings.** A view with no radius takes the largest radius
///   among the views the pick is made from, with the step where that radius
///   reads at the cap, or [`ReferenceViewOptions::unread_radius`] with no
///   step where none has one; a view with no pair ZNCC the largest
///   shortfall, or `A = 1` where none has one; a view with no angle the
///   largest angle factor, or `T = 1` where none has one; a missing clipped
///   share or cell deficit gives a factor of `1`.
///
/// ```
/// use sfmtool_core::patch::reference_view::{
///     choose_reference_view, ReferenceReadings, ReferenceTerm, ReferenceViewOptions,
/// };
///
/// let view = |angle: f64, radius: f64| ReferenceReadings {
///     coverage: Some(1.0),
///     clipped_share: Some(0.0),
///     viewing_angle_deg: Some(angle),
///     cell_deficit: Some(0.0),
///     pair_zncc: Some(0.9),
///     semi_major: Some(radius),
///     semi_minor: Some(radius / 2.0),
///     max_radius: Some(3.0),
/// };
/// // A view at 20° with a radius of 0.62 grid px beats one at 55° with 0.60.
/// let choice = choose_reference_view(
///     &[view(55.0, 0.60), view(20.0, 0.62)],
///     &ReferenceViewOptions::default(),
/// );
/// assert_eq!(choice.reference, Some(1));
/// let standing = choice.standing(0).unwrap();
/// assert_eq!(standing.costliest_term, Some(ReferenceTerm::Angle));
/// assert!(standing.cost_ratio().unwrap() > 1.15);
/// ```
pub fn choose_reference_view(
    views: &[ReferenceReadings],
    options: &ReferenceViewOptions,
) -> ReferenceChoice {
    let finite = |v: Option<f64>| v.filter(|x| x.is_finite());
    let angle = |v: &ReferenceReadings| v.viewing_angle_deg.filter(|a| !a.is_nan());
    // The hard limits.
    let exclusions: Vec<Option<ReferenceExclusion>> = views
        .iter()
        .map(|v| match v.coverage.filter(|c| !c.is_nan()) {
            None => Some(ReferenceExclusion::NoTile),
            Some(c) if c < options.min_coverage => Some(ReferenceExclusion::Coverage),
            Some(_) if angle(v).is_some_and(|a| a >= 90.0) => Some(ReferenceExclusion::BackFacing),
            Some(_) => None,
        })
        .collect();
    let from: Vec<usize> = (0..views.len())
        .filter(|&i| exclusions[i].is_none())
        .collect();

    // The readings the costs read, with the missing ones filled in.
    // A radius at the cap of its reading is a lower bound.
    let capped = |v: &ReferenceReadings| {
        finite(v.semi_major).is_some_and(|r| v.max_radius.is_some_and(|cap| r >= cap))
    };
    let largest_read = largest(from.iter().filter_map(|&i| finite(views[i].semi_major)));
    let unread_radius = largest_read.unwrap_or(options.unread_radius);
    // A view with no radius takes the largest one read, and the step with it
    // where that radius is a lower bound.
    let unread_capped = largest_read.is_some_and(|r| {
        from.iter()
            .any(|&i| finite(views[i].semi_major) == Some(r) && capped(&views[i]))
    });
    let best_pair = largest(from.iter().filter_map(|&i| finite(views[i].pair_zncc)));
    let shortfall = |v: &ReferenceReadings| Some(best_pair? - finite(v.pair_zncc)?);
    let unread_shortfall = largest(from.iter().filter_map(|&i| shortfall(&views[i])));
    let clipped_allowance = clipped_allowance(
        &from
            .iter()
            .filter_map(|&i| finite(views[i].clipped_share))
            .collect::<Vec<_>>(),
        options,
    );
    let unread_angle = largest(
        from.iter()
            .filter_map(|&i| angle(&views[i]).map(|a| options.angle_factor(a))),
    )
    .unwrap_or(1.0);

    let cost_of = |v: &ReferenceReadings| {
        let own_radius = finite(v.semi_major);
        let radius = own_radius.unwrap_or(unread_radius);
        let at_cap = if own_radius.is_some() {
            capped(v)
        } else {
            unread_capped
        };
        let capped_radius = if at_cap {
            options.capped_radius_factor
        } else {
            1.0
        };
        let angle_factor = angle(v).map_or(unread_angle, |a| options.angle_factor(a));
        let agreement = shortfall(v)
            .or(unread_shortfall)
            .map_or(1.0, |s| options.agreement_penalty(s));
        let cells = finite(v.cell_deficit).map_or(1.0, |d| {
            hinge(d, options.cell_deficit_band, options.cell_deficit_scale)
        });
        let coverage = v.coverage.map_or(1.0, |cov| {
            hinge(options.coverage_band - cov, 0.0, options.coverage_scale)
        });
        let clipped = finite(v.clipped_share).map_or(1.0, |s| {
            hinge(
                s - clipped_allowance,
                options.clipped_band,
                options.clipped_scale,
            )
        });
        ReferenceCost {
            radius,
            radius_read: own_radius.is_some(),
            capped_radius,
            angle: angle_factor,
            agreement,
            cells,
            coverage,
            clipped,
            clipped_allowance,
            cost: radius * capped_radius * angle_factor * agreement * cells * coverage * clipped,
        }
    };
    let costs: Vec<Result<ReferenceCost, ReferenceExclusion>> = views
        .iter()
        .zip(&exclusions)
        .map(|(v, exclusion)| exclusion.map_or_else(|| Ok(cost_of(v)), Err))
        .collect();

    // The lowest cost, a tie going to the smaller semi-minor axis and then to
    // the earlier view.
    let tie = |i: usize| finite(views[i].semi_minor).unwrap_or(f64::INFINITY);
    let mut reference: Option<usize> = None;
    for &i in &from {
        let cost = costs[i].map_or(f64::INFINITY, |c| c.cost);
        let better = match reference {
            None => true,
            Some(j) => {
                let best = costs[j].map_or(f64::INFINITY, |c| c.cost);
                cost < best || (cost == best && tie(i) < tie(j))
            }
        };
        if better {
            reference = Some(i);
        }
    }
    ReferenceChoice { reference, costs }
}
