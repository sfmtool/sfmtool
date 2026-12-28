// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_colour_model` and `get_colour_records`: what one reconstruction's
//! colour model holds, as the Colour Model panel shows it. Both read the
//! stored model through [`crate::colour_model_panel::figures`], which the
//! panel draws from, and open no file.

use serde_json::{json, Map, Value};

use super::{read::MAX_LIMIT, JsonReply};
use crate::colour_model_panel::figures::{
    camera_figures, connected_sets, image_figures, point_figures, COMPONENTS,
};
use crate::histogram::Histogram;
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
