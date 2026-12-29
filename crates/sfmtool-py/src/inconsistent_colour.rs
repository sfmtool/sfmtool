// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What `SfmrReconstruction.clear_inconsistent_colour` takes and returns:
//! its settings, and its report as a dict of counts and read-only arrays;
//! and the dict of arrays `SfmrReconstruction.colour_residuals` returns.
//!
//! The step and the residuals are
//! `sfmtool_core::reconstruction::inconsistent_colour`
//! (`specs/core/reconstruction/clear-inconsistent-colour.md` and
//! `specs/core/reconstruction/colour-residual.md`); this module only
//! converts.

use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::reconstruction::inconsistent_colour::{
    ClearInconsistentColourOptions, ClearInconsistentColourReport, ColourDecision,
    ColourDecisionCounts, ColourDirection, ColourResidual, NoColourResidualReason, NotJudgedReason,
    ObservationColourResidual, ReferenceOutcome, RemadeBitmaps,
};

use crate::helpers::read_only;

/// The names of the decision codes of the report's `observation_decisions`,
/// in code order.
const DECISION_NAMES: [&str; 4] = ["clean", "kept_whole", "retired", "not_judged"];

/// The names of the direction codes of the report's `observation_directions`,
/// in code order.
const DIRECTION_NAMES: [&str; 3] = ["brighter", "darker", "chroma"];

/// The names of the outcome codes of the report's
/// `reference_change_outcomes`, in code order.
const REFERENCE_OUTCOME_NAMES: [&str; 5] = [
    "replaced_by_unflagged",
    "replaced_by_least_flagged",
    "replaced_by_not_judged",
    "kept",
    "no_reference",
];

/// The code of an observation column that has no value for the view: the
/// not-judged reason of a judged view, the direction of a view with no
/// flagged texel, and the reason a view that has a colour residual has none.
const NONE_CODE: u8 = 255;

fn decision_code(decision: ColourDecision) -> u8 {
    match decision {
        ColourDecision::Clean => 0,
        ColourDecision::KeptWhole => 1,
        ColourDecision::Retired => 2,
        ColourDecision::NotJudged(_) => 3,
    }
}

fn reason_code(decision: ColourDecision) -> u8 {
    match decision {
        ColourDecision::NotJudged(reason) => NotJudgedReason::ALL
            .iter()
            .position(|&r| r == reason)
            .map_or(NONE_CODE, |k| k as u8),
        _ => NONE_CODE,
    }
}

fn direction_code(direction: Option<ColourDirection>) -> u8 {
    match direction {
        Some(ColourDirection::Brighter) => 0,
        Some(ColourDirection::Darker) => 1,
        Some(ColourDirection::Chroma) => 2,
        None => NONE_CODE,
    }
}

fn outcome_code(outcome: ReferenceOutcome) -> u8 {
    match outcome {
        ReferenceOutcome::ReplacedByUnflagged => 0,
        ReferenceOutcome::ReplacedByLeastFlagged => 1,
        ReferenceOutcome::ReplacedByNotJudged => 2,
        ReferenceOutcome::Kept => 3,
        ReferenceOutcome::NoReference => 4,
    }
}

/// The settings a binding was given, each `None` taking
/// `ClearInconsistentColourOptions::default()`'s value. Their ranges are
/// checked by the step itself (`ClearInconsistentColourOptions::validate`);
/// a sampler name is checked here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn options(
    texel_quantile: Option<f64>,
    view_quantile: Option<f64>,
    max_flagged_share_surface: Option<f32>,
    max_flagged_share_flat: Option<f32>,
    min_null_pairs: Option<usize>,
    pair_max_angle_deg: Option<f64>,
    pair_max_scale_ratio: Option<f64>,
    sampler: Option<&str>,
    view_direction_term: Option<bool>,
) -> PyResult<ClearInconsistentColourOptions> {
    let d = ClearInconsistentColourOptions::default();
    Ok(ClearInconsistentColourOptions {
        texel_quantile: texel_quantile.unwrap_or(d.texel_quantile),
        view_quantile: view_quantile.unwrap_or(d.view_quantile),
        max_flagged_share_surface: max_flagged_share_surface.unwrap_or(d.max_flagged_share_surface),
        max_flagged_share_flat: max_flagged_share_flat.unwrap_or(d.max_flagged_share_flat),
        min_null_pairs: min_null_pairs.unwrap_or(d.min_null_pairs),
        pair_max_angle_deg: pair_max_angle_deg.unwrap_or(d.pair_max_angle_deg),
        pair_max_scale_ratio: pair_max_scale_ratio.unwrap_or(d.pair_max_scale_ratio),
        sampler: match sampler {
            Some(name) => crate::patches::args::parse_sampler(name)?,
            None => d.sampler,
        },
        view_direction_term: view_direction_term.unwrap_or(d.view_direction_term),
    })
}

/// One of the report's count groups as a dict: the decisions, the views not
/// judged per reason and in total, the texels read and flagged, and the
/// directions of the flagged views.
fn counts_to_py<'py>(
    py: Python<'py>,
    counts: &ColourDecisionCounts,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("judged", counts.judged)?;
    d.set_item("clean", counts.clean)?;
    d.set_item("kept_whole", counts.kept_whole)?;
    d.set_item("retired", counts.retired)?;
    d.set_item("flagged", counts.flagged())?;
    let not_judged = PyDict::new(py);
    for (reason, count) in NotJudgedReason::ALL.iter().zip(counts.not_judged) {
        not_judged.set_item(reason.name(), count)?;
    }
    d.set_item("not_judged", not_judged)?;
    d.set_item("not_judged_total", counts.not_judged_total())?;
    d.set_item("read_texels", counts.read_texels)?;
    d.set_item("flagged_texels", counts.flagged_texels)?;
    d.set_item("brighter", counts.brighter)?;
    d.set_item("darker", counts.darker)?;
    d.set_item("chroma", counts.chroma)?;
    Ok(d)
}

/// A read-only `(len,)` numpy array of `f` over `items`.
fn column<'py, T, U: numpy::Element>(
    py: Python<'py>,
    items: &[T],
    f: impl Fn(&T) -> U,
) -> Bound<'py, numpy::PyArray1<U>> {
    read_only(ndarray::Array1::from_iter(items.iter().map(f)).into_pyarray(py))
}

/// The dict the step's report is in Python: what
/// `SfmrReconstruction.clear_inconsistent_colour` returns beside the new
/// reconstruction.
pub(crate) fn report_to_py<'py>(
    py: Python<'py>,
    report: &ClearInconsistentColourReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("bar", report.bar)?;
    d.set_item("min_region_texels", report.min_region_texels)?;
    d.set_item("null", report.null.name())?;
    d.set_item("null_pair_count", report.null_pair_count)?;
    d.set_item("null_view_count", report.null_view_count)?;
    let floors = report.noise_floors_levels;
    d.set_item(
        "noise_floors_levels",
        read_only(ndarray::Array2::from_shape_fn((3, 2), |(p, k)| floors[p][k]).into_pyarray(py)),
    )?;
    d.set_item("noise_floors_fitted", report.noise_floors_fitted)?;
    let term = match &report.view_direction_term {
        Some(term) => {
            let t = PyDict::new(py);
            t.set_item("point_count", term.point_count)?;
            t.set_item("coefficient_spread_stops", term.coefficient_spread_stops)?;
            t.set_item("leftover_common_stops", term.leftover_common_stops)?;
            Some(t)
        }
        None => None,
    };
    d.set_item("view_direction_term", term)?;

    d.set_item("counts", counts_to_py(py, &report.counts)?)?;
    d.set_item("flat", counts_to_py(py, &report.flat)?)?;
    d.set_item("surface", counts_to_py(py, &report.surface)?)?;

    d.set_item("decision_names", DECISION_NAMES.to_vec())?;
    d.set_item(
        "not_judged_reason_names",
        NotJudgedReason::ALL
            .iter()
            .map(|r| r.name())
            .collect::<Vec<_>>(),
    )?;
    d.set_item("direction_names", DIRECTION_NAMES.to_vec())?;
    let o = &report.observations;
    d.set_item(
        "observation_decisions",
        column(py, o, |o| decision_code(o.decision)),
    )?;
    d.set_item(
        "observation_not_judged_reasons",
        column(py, o, |o| reason_code(o.decision)),
    )?;
    d.set_item("observation_read_texels", column(py, o, |o| o.read_texels))?;
    d.set_item(
        "observation_flagged_texels",
        column(py, o, |o| o.flagged_texels),
    )?;
    d.set_item(
        "observation_directions",
        column(py, o, |o| direction_code(o.direction)),
    )?;

    let images = &report.images;
    d.set_item("image_judged", column(py, images, |c| c.judged as u32))?;
    d.set_item("image_clean", column(py, images, |c| c.clean as u32))?;
    d.set_item(
        "image_kept_whole",
        column(py, images, |c| c.kept_whole as u32),
    )?;
    d.set_item("image_retired", column(py, images, |c| c.retired as u32))?;
    d.set_item("image_flagged", column(py, images, |c| c.flagged() as u32))?;
    d.set_item(
        "image_not_judged",
        read_only(
            ndarray::Array2::from_shape_fn((images.len(), NotJudgedReason::ALL.len()), |(i, k)| {
                images[i].not_judged[k] as u32
            })
            .into_pyarray(py),
        ),
    )?;
    d.set_item("image_read_texels", column(py, images, |c| c.read_texels))?;
    d.set_item(
        "image_flagged_texels",
        column(py, images, |c| c.flagged_texels),
    )?;
    d.set_item(
        "image_flagged_share_of_judged",
        column(py, images, |c| c.flagged_share_of_judged()),
    )?;

    let points = &report.points;
    d.set_item("point_measured", column(py, points, |p| p.measured))?;
    d.set_item(
        "point_observations_before",
        column(py, points, |p| p.observations_before),
    )?;
    d.set_item(
        "point_observations_after",
        column(py, points, |p| p.observations_after),
    )?;
    d.set_item("point_judged", column(py, points, |p| p.judged))?;
    d.set_item("point_flagged", column(py, points, |p| p.flagged))?;
    d.set_item("point_retired", column(py, points, |p| p.retired))?;
    d.set_item(
        "point_reference_flagged",
        column(py, points, |p| p.reference_flagged),
    )?;
    d.set_item("point_dropped", column(py, points, |p| p.dropped))?;

    let changes = &report.reference_changes;
    d.set_item("reference_outcome_names", REFERENCE_OUTCOME_NAMES.to_vec())?;
    d.set_item("reference_change_points", column(py, changes, |c| c.point))?;
    d.set_item(
        "reference_change_from_images",
        column(py, changes, |c| c.from_image),
    )?;
    d.set_item(
        "reference_change_from_flagged_shares",
        column(py, changes, |c| c.from_flagged_share),
    )?;
    d.set_item(
        "reference_change_to_images",
        column(py, changes, |c| c.to_image.map_or(-1, i64::from)),
    )?;
    d.set_item(
        "reference_change_outcomes",
        column(py, changes, |c| outcome_code(c.outcome)),
    )?;

    d.set_item("dropped_points", column(py, &report.dropped_points, |&p| p))?;
    d.set_item(
        "remade",
        match report.remade {
            RemadeBitmaps::NothingToRemake => "nothing_to_remake",
            RemadeBitmaps::RenderedAgain => "rendered_again",
            RemadeBitmaps::Cleared => "cleared",
        },
    )?;
    d.set_item("changed", report.changed)?;
    Ok(d)
}

/// The dict of columns the colour residuals are in Python, one entry per
/// observation of `residuals`: what `SfmrReconstruction.colour_residuals`
/// returns. A figure of a view with no residual is NaN, and a count `0`.
pub(crate) fn residuals_to_py<'py>(
    py: Python<'py>,
    residuals: &[ObservationColourResidual],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let o = residuals;
    d.set_item("observation_indexes", column(py, o, |o| o.observation))?;
    d.set_item("point_indexes", column(py, o, |o| o.point))?;
    d.set_item("image_indexes", column(py, o, |o| o.image))?;
    let stops = |f: fn(&ColourResidual) -> f32| {
        column(py, o, move |o| o.residual.as_ref().map_or(f32::NAN, f))
    };
    let counts =
        |f: fn(&ColourResidual) -> u32| column(py, o, move |o| o.residual.as_ref().map_or(0, f));
    d.set_item("level_stops", stops(|r| r.level_stops))?;
    d.set_item("chroma_stops", stops(|r| r.chroma_stops))?;
    d.set_item(
        "stops_rgb",
        read_only(
            ndarray::Array2::from_shape_fn((o.len(), 3), |(i, c)| {
                o[i].residual.map_or(f32::NAN, |r| r.stops_rgb[c])
            })
            .into_pyarray(py),
        ),
    )?;
    d.set_item(
        "level_uncertainty_stops",
        stops(|r| r.level_uncertainty_stops),
    )?;
    d.set_item(
        "chroma_uncertainty_stops",
        stops(|r| r.chroma_uncertainty_stops),
    )?;
    d.set_item("read_texels", counts(|r| r.read_texels))?;
    d.set_item("view_counts", counts(|r| r.view_count))?;
    d.set_item(
        "no_residual_reasons",
        column(py, o, |o| match o.residual {
            Ok(_) => NONE_CODE,
            Err(reason) => NoColourResidualReason::ALL
                .iter()
                .position(|&r| r == reason)
                .map_or(NONE_CODE, |k| k as u8),
        }),
    )?;
    d.set_item(
        "no_residual_reason_names",
        NoColourResidualReason::ALL
            .iter()
            .map(|r| r.name())
            .collect::<Vec<_>>(),
    )?;
    Ok(d)
}
