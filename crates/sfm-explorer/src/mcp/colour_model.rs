// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_colour_model` and `get_colour_records`: what one reconstruction's
//! colour model holds, as the Colour Model panel shows it. Both read the
//! stored model through [`crate::colour_model_panel::figures`], which the
//! panel draws from, and open no file.
//!
//! `get_colour_residuals`: the colour residuals the panel's *Residuals*
//! section draws, from the cache it draws them from
//! ([`crate::colour_residuals`]). It reads the photographs, on a worker, where
//! the cache has no answer for the version.

use serde_json::{json, Map, Value};
use sfmtool_core::reconstruction::inconsistent_colour::ColourResidual;

use super::find_points::shortest;
use super::{read::MAX_LIMIT, JsonReply, Outcome, ToolError, ToolOutput};
use crate::colour_model_panel::figures::{
    camera_figures, connected_sets, image_figures, point_figures, COMPONENTS,
};
use crate::document::VersionSerial;
use crate::histogram::Histogram;
use crate::scene::ReconId;
use crate::state::AppState;

/// The key of each of [`COMPONENTS`]' histograms.
const HISTOGRAM_KEYS: [&str; COMPONENTS.len()] = [
    "exposure_offset_stops",
    "channel_offset_r_stops",
    "channel_offset_g_stops",
    "channel_offset_b_stops",
];

pub(super) fn get_colour_model(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let model = node.recon().image_set.colour_model_in_step();
    let figures = image_figures(&model);
    let calibration = model.calibration().map(|record| {
        json!({
            "point_count": record.point_count,
            "observation_count": record.observation_count,
            "held_out_leftover_stops_rgb": record.held_out_leftover_stops_rgb,
            "held_out_leftover_levels_rgb": record.held_out_leftover_levels_rgb,
            "held_out_leftover_common_stops": record.held_out_leftover_common_stops,
            "held_out_leftover_chromatic_stops": record.held_out_leftover_chromatic_stops,
            "held_out_view_spread_common_stops": record.held_out_view_spread_common_stops,
            "held_out_view_spread_chromatic_stops": record.held_out_view_spread_chromatic_stops,
        })
    });
    let view_direction_term = model
        .calibration()
        .and_then(|record| record.view_direction_term)
        .map(|term| {
            json!({
                "leftover_stops": term.leftover_stops,
                "leftover_without_term_stops": term.leftover_without_term_stops,
                "coefficient_spread_stops": term.coefficient_spread_stops,
                "gain_noise_factor": term.gain_noise_factor,
                "min_views": term.min_views,
                "point_count": term.point_count,
            })
        });
    let cameras: Vec<Value> = camera_figures(&model)
        .iter()
        .enumerate()
        .map(|(index, camera)| {
            let (vignetting, response) = (camera.vignetting, camera.response);
            json!({
                "camera_intrinsics_index": index,
                "vignetting": {
                    "kept": camera.vignetting_kept(),
                    "coefficients_rgb": vignetting.coefficients_rgb,
                    "covered_radius": vignetting.covered_radius,
                },
                "response": {
                    "calibrated": response.calibrated,
                    "coefficient": response.coefficient,
                    "covered_level": response.covered_level,
                },
            })
        })
        .collect();
    let sets: Vec<Value> = connected_sets(&figures)
        .iter()
        .map(|set| {
            let histograms: Map<String, Value> = HISTOGRAM_KEYS
                .iter()
                .zip(&set.histograms)
                .map(|(key, shown)| (key.to_string(), histogram(shown)))
                .collect();
            json!({
                "connected_set": set.set,
                "camera_images": set.images.len(),
                "histograms": histograms,
            })
        })
        .collect();
    let points = point_figures(node.edited());
    Ok(json!({
        "reconstruction_label": node.label,
        "camera_images": figures.len(),
        "calibrated_images": figures.iter().filter(|image| image.calibrated).count(),
        "calibration": calibration,
        "view_direction_term": view_direction_term,
        "camera_intrinsics": cameras,
        "connected_sets": sets,
        "points": {
            "with_view_direction_term": points.with_term,
            "without_view_direction_term": points.without_term,
            "with_too_few_calibrated_views": points.too_few_views.map(|(count, _)| count),
            "histograms": {
                "view_direction_term_size_stops": points.sizes.as_ref().map(histogram),
            },
        },
    }))
}

/// A histogram as both kinds of the reply give one.
fn histogram(histogram: &Histogram) -> Value {
    json!({
        "mean": histogram.mean,
        "edges": histogram.edges,
        "counts": histogram.counts(),
    })
}

pub(super) fn get_colour_records(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    offset: usize,
    limit: usize,
) -> JsonReply {
    let id = super::resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let recon = node.recon();
    let figures = image_figures(&recon.image_set.colour_model_in_step());
    let rows: Vec<Value> = figures
        .iter()
        .zip(&recon.image_set.images)
        .enumerate()
        .skip(offset)
        .take(limit.min(MAX_LIMIT))
        .map(|(index, (record, image))| {
            json!({
                "index": index,
                "name": image.name,
                "calibrated": record.calibrated,
                "exposure_offset_stops": record.exposure_offset,
                "exposure_offset_standard_error_stops": record.exposure_error,
                "channel_offsets_stops_rgb": record.channel_offsets,
                "channel_offset_standard_error_stops": record.channel_error,
                "connected_set": record.set,
            })
        })
        .collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "total": recon.image_set.images.len(),
        "offset": offset,
        "colour_records": rows,
    }))
}

/// The page of a reconstruction's views a `get_colour_residuals` call asked
/// for, and the version it asked it of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ColourResidualsPage {
    node: ReconId,
    document: VersionSerial,
    offset: usize,
    limit: usize,
}

/// `get_colour_residuals`: a page of the residuals the cache holds of the
/// version at the cursor, computing them first where it holds none.
pub(super) fn get_colour_residuals(
    state: &mut AppState,
    reconstruction_label: Option<&str>,
    offset: usize,
    limit: usize,
) -> Outcome {
    let id = match super::resolve_reconstruction(state, reconstruction_label) {
        Ok(id) => id,
        Err(error) => return Outcome::Done(Err(error)),
    };
    let node = state.node(id).expect("just resolved");
    let page = ColourResidualsPage {
        node: id,
        document: node.history.current_version().document_serial,
        offset,
        limit: limit.min(MAX_LIMIT),
    };
    if state.colour_residuals(id).is_some() {
        return Outcome::Done(colour_residuals_reply(state, &page));
    }
    match state.start_colour_residuals(id) {
        Err(why) => Outcome::Done(Err(ToolError::new(why))),
        Ok(task) => super::edit::started_or(
            state,
            Some(task),
            super::Answer::ColourResiduals(Box::new(page)),
            |_| Err(ToolError::new("The colour residuals were not started.")),
        ),
    }
}

/// What `get_colour_residuals` answers from the cache, at once or when the run
/// it waited for has landed.
pub(super) fn colour_residuals_reply(
    state: &AppState,
    page: &ColourResidualsPage,
) -> Result<ToolOutput, ToolError> {
    let node = state
        .node(page.node)
        .ok_or_else(|| ToolError::new(crate::state::NOT_LOADED))?;
    let residuals = state
        .colour_residuals(page.node)
        .filter(|_| node.history.current_version().document_serial == page.document)
        .ok_or_else(|| {
            ToolError::new(format!(
                "{} changed before its colour residuals could be read back; call \
                 get_colour_residuals again.",
                node.label
            ))
        })?;
    let images = &node.recon().image_set.images;
    let rows: Vec<Value> = (residuals.views().iter().skip(page.offset).take(page.limit))
        .map(|view| {
            let residual = view.residual.as_ref();
            json!({
                "point_index": view.point,
                "point_id": crate::scene::point_id(node, view.point as usize),
                "camera_image_index": view.image,
                "camera_image_name": images.get(view.image as usize).map(|image| &image.name),
                "colour_residual": residual.ok().map(residual_json),
                "view_count": residual.ok().map(|residual| residual.view_count),
                "read_texels": residual.ok().map(|residual| residual.read_texels),
                "no_residual_reason": residual.err().map(|reason| reason.name()),
            })
        })
        .collect();
    let without: Map<String, Value> = (residuals.without_residual().iter())
        .map(|&(reason, count)| (reason.name().to_string(), json!(count)))
        .collect();
    Ok(ToolOutput::Json(json!({
        "reconstruction_label": node.label,
        "total": residuals.views().len(),
        "with_residual": residuals.with_residual(),
        "without_residual": without,
        "histograms": {
            "level_stops": residuals.level.as_ref().map(histogram),
            "chroma_stops": residuals.chroma.as_ref().map(histogram),
        },
        "offset": page.offset,
        "views": rows,
    })))
}

/// A colour residual as `get_colour_residuals` and `get_bench_track` give one.
pub(super) fn residual_json(residual: &ColourResidual) -> Value {
    json!({
        "level_stops": shortest(residual.level_stops),
        "level_uncertainty_stops": shortest(residual.level_uncertainty_stops),
        "chroma_stops": shortest(residual.chroma_stops),
        "chroma_uncertainty_stops": shortest(residual.chroma_uncertainty_stops),
        "stops_rgb": residual.stops_rgb.map(shortest),
    })
}
