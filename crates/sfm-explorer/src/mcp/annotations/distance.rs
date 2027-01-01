// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The tools of a distance alone, `create_bench_distance`,
//! `set_bench_distance_endpoint` and `set_bench_stated_distance`, each one
//! `AppState` call the panel's gesture makes; `get_distance_endpoint_views`,
//! the offers of the panel's *Switch image…* popup;
//! `get_point_reference_pixel`, the pixel the 3D view's point menu sets an
//! endpoint to where its right-click was not on the point's drawn patch;
//! `get_measurement_scale`; and what a distance adds to the document every
//! annotation has ([`super::document`]).
//!
//! A stored distance's reading is the node's cached one
//! ([`crate::annotations::distance::readings`]), so the wire, the tree and the
//! panel report the same numbers; an item's is its live reading
//! ([`crate::annotations::distance::item_reading`]), as Annotation View's
//! edited mode reads it.

use serde_json::{json, Map, Value};
use sfmtool_core::bench::{BenchItem, EditableMeasurement};
use sfmtool_core::reconstruction::measurement_endpoint::{
    endpoint_views, CandidateStanding, EndpointCandidate, EndpointPosition, EndpointRefusal,
    EndpointResolution, EndpointView, ExtrapolatedFrom, MeasurementEndpointOptions,
};

use super::super::{
    resolve_camera_image, resolve_point_in, resolve_reconstruction, CameraImageSel, JsonReply,
    ToolError,
};
use super::{
    edited_with, insert_auto_commit, item_target, named_item, object, vertex_place, Detail, Fields,
    StoredFields,
};
use crate::annotations::distance::{
    self, DistanceResult, DistanceRow, EndpointSide, MeasurementReadings, ScaleComparison,
};
use crate::annotations::{AnnotationKind, DistanceRef};
use crate::bench::annotation::distance::EndpointMove;
use crate::bench::annotation::AnnotationItem;
use crate::bench::another_kind_of_item;
use crate::scene::SceneNode;
use crate::state::AppState;

/// One placed endpoint, read: its image, its pixel, and what it resolves to.
struct EndpointRead<'a> {
    image: u32,
    pixel: [f64; 2],
    resolution: &'a Result<EndpointResolution, EndpointRefusal>,
}

/// Every stored distance of `node`, as `list_annotations` lists it.
pub(super) fn listed(node: &SceneNode) -> Vec<StoredFields> {
    let rows = distance::distance_rows(node.edited().annotations());
    let readings = distance::readings(node);
    (0..rows.len())
        .map(|index| row_fields(node, &rows, &readings, index, Detail::Listed))
        .collect()
}

/// The stored distance at row `index` of `node`, as `get_annotation` gives it.
pub(super) fn stored(node: &SceneNode, index: usize) -> StoredFields {
    let rows = distance::distance_rows(node.edited().annotations());
    row_fields(node, &rows, &distance::readings(node), index, Detail::Whole)
}

/// One stored distance: its row's text, its stated distance and result, its
/// endpoints, and, where it is asked for whole, the header's comparison line.
fn row_fields(
    node: &SceneNode,
    rows: &[DistanceRow],
    readings: &MeasurementReadings,
    index: usize,
    detail: Detail,
) -> StoredFields {
    let unit = node.recon().metadata.world_space_unit.as_deref();
    let row = &rows[index];
    let resolved = &readings.distance[index];
    let endpoints = EndpointSide::BOTH.map(|side| {
        let endpoint = row.endpoint(side)?;
        Some(EndpointRead {
            image: endpoint.image,
            pixel: endpoint.pixel,
            resolution: distance::endpoint(resolved, side),
        })
    });
    let result = distance::distance_result(row, resolved, unit);
    let mut fields = fields(node, row, result, endpoints, detail);
    if detail == Detail::Whole {
        let line = distance::scale_comparison(rows, &readings.distance, index);
        fields
            .own
            .insert("median".into(), scale_comparison_json(line, row));
    }
    StoredFields {
        row_text: distance::row_text(DistanceRef::new(node.id, index), row, resolved, unit),
        fields,
    }
}

/// The distance item `item` of `node`'s bench, as `get_annotation` gives it:
/// the fields of a stored one, read live. The comparison line leaves out the
/// row the item's origin names.
pub(super) fn item(node: &SceneNode, item: &EditableMeasurement) -> Fields {
    let unit = node.recon().metadata.world_space_unit.as_deref();
    let reading = distance::item_reading(node.edited(), item);
    let placed = item.as_distance().map_or([None, None], |d| d.endpoints);
    let endpoints = EndpointSide::BOTH.map(|side| {
        let endpoint = placed[side.index()]?;
        Some(EndpointRead {
            image: endpoint.image,
            pixel: endpoint.pixel,
            resolution: reading.endpoints[side.index()].as_ref()?,
        })
    });
    let row = distance::item_row(item);
    let result = distance::distance_result(&row, &reading.resolved, unit);
    let mut fields = fields(node, &row, result, endpoints, Detail::Whole);
    let line = distance::item_scale_comparison(
        &distance::distance_rows(node.edited().annotations()),
        &distance::readings(node).distance,
        AnnotationItem::Distance(item)
            .origin_in(node)
            .map(|origin| origin.index() as u32),
        &row,
        &reading.resolved,
    );
    fields
        .own
        .insert("median".into(), scale_comparison_json(line, &row));
    fields
}

/// What a stored distance and an item share. The endpoints are the vertices, 0
/// and 1, each `null` where it is not placed; one that is placed has its
/// `endpoint` letter, and `resolved` in a listing or its resolution whole
/// ([`insert_resolution`]).
fn fields(
    node: &SceneNode,
    row: &DistanceRow,
    outcome: DistanceResult,
    endpoints: [Option<EndpointRead<'_>>; 2],
    detail: Detail,
) -> Fields {
    let vertices = EndpointSide::BOTH.map(|side| {
        let Some(read) = &endpoints[side.index()] else {
            return Value::Null;
        };
        let mut out = vertex_place(node, side.index(), read.image, json!(read.pixel));
        out.insert("endpoint".into(), json!(side.wire_name()));
        match detail {
            Detail::Listed => {
                let chosen = read.resolution.as_ref().ok().map(|r| r.chosen());
                insert_listed_position(&mut out, chosen);
            }
            Detail::Whole => insert_resolution(&mut out, node, read.resolution),
        }
        Value::Object(out)
    });
    Fields {
        label: row.label.clone(),
        images: endpoints.iter().flatten().map(|read| read.image).collect(),
        vertices: vertices.to_vec(),
        own: object(json!({
            "stated_distance": row.stated,
            "unit": row.unit.name(),
            "result": result(outcome),
        })),
    }
}

/// The header's comparison line, `null` with fewer than two readings.
fn scale_comparison_json(line: Option<ScaleComparison>, row: &DistanceRow) -> Value {
    json!(line.map(|line| {
        json!({
            "count": line.count,
            "median_unit_per_scene_unit": line.median_unit_per_scene_unit,
            "deviation_percent": line.deviation_percent,
            "text": distance::scale_comparison_text(&line, row.unit),
        })
    }))
}

/// `get_measurement_scale`: the scale one reconstruction's stored distance
/// measurements give it in `unit`, or in the unit the Scale to Median
/// Measurement dialog opens on, with what the dialog shows of it.
///
/// The factor and the statistics are `null` where the scale is an error, and
/// `refusal` then says why; `excluded` lists every measurement that gives no
/// factor either way. `apply_refusal` is why
/// `scale_reconstruction_to_median_measurement` would be refused right now,
/// in the words the greyed `Apply` carries.
pub(in crate::mcp) fn get_measurement_scale(
    state: &AppState,
    reconstruction_label: Option<&str>,
    unit: Option<sfmtool_core::LengthUnit>,
) -> JsonReply {
    use crate::measurement_scale_prompt::{self as prompt, ScaleView};
    let id = resolve_reconstruction(state, reconstruction_label)?;
    let node = state.node(id).expect("just resolved");
    let unit = unit.unwrap_or_else(|| prompt::default_unit(node));
    let view = ScaleView::of(node, unit);
    let label = |index: usize| view.rows.get(index).map(|row| row.label.clone());
    let excluded =
        |list: &[sfmtool_core::reconstruction::measurement_scale::ExcludedMeasurement]| {
            list.iter()
                .map(|e| {
                    json!({
                        "annotation_kind": AnnotationKind::Distance.name(),
                        "annotation_index": e.index,
                        "label": label(e.index),
                        "reason": prompt::sentence(&e.reason),
                    })
                })
                .collect::<Vec<Value>>()
        };
    let apply_refusal = state
        .edit_refusal(id)
        .or_else(|| prompt::refusal(node))
        .or_else(|| view.scale_refusal());
    let mut reply = json!({
        "reconstruction_label": node.label,
        "world_space_unit": view.file_unit,
        "unit": unit.name(),
        "disagreement_percent":
            sfmtool_core::reconstruction::measurement_scale::SCALE_DISAGREEMENT_PERCENT,
        "apply_refusal": apply_refusal,
    });
    let fields = match &view.scale {
        Ok(scale) => {
            let s = &scale.statistics;
            let file_unit = view
                .file_unit
                .as_deref()
                .and_then(sfmtool_core::LengthUnit::from_name);
            json!({
                "refusal": null,
                "factor": scale.factor(),
                "scale_text": prompt::scale_text(unit, scale.factor()),
                "correction": file_unit.map(|f| prompt::correction(f, unit, scale.factor())),
                "correction_text":
                    prompt::correction_text(view.file_unit.as_deref(), unit, scale.factor()),
                "statistics": {
                    "count": s.count,
                    "total": s.count + scale.excluded.len(),
                    "median": s.median,
                    "mean": s.mean,
                    "sample_std": s.sample_std,
                    "sample_std_percent": s.sample_std_percent,
                    "median_absolute_deviation": s.median_absolute_deviation,
                    "min": s.min,
                    "max": s.max,
                    "max_abs_deviation_percent": s.max_abs_deviation_percent,
                    "disagrees": s.disagrees,
                },
                "factors": scale.factors.iter().map(|f| {
                    let row = view.rows.get(f.index);
                    json!({
                        "annotation_kind": AnnotationKind::Distance.name(),
                        "annotation_index": f.index,
                        "label": label(f.index),
                        "stated_distance": row.map(|r| r.stated),
                        "stated_unit": row.map(|r| r.unit.name()),
                        "stated_in_unit": f.stated,
                        "scene_distance": f.scene_distance,
                        "factor": f.factor,
                        "deviation_percent": f.deviation_percent,
                        "past_border_patch_widths": f.past_border_patch_widths,
                        "extrapolated_from": f
                            .extrapolated_from
                            .map(|from| from.map(ExtrapolatedFrom::name)),
                    })
                }).collect::<Vec<Value>>(),
                "excluded": excluded(&scale.excluded),
            })
        }
        Err(e) => {
            let list = match e {
                sfmtool_core::reconstruction::measurement_scale::DistanceMeasurementScaleError::NoUsableMeasurement { excluded } => excluded.as_slice(),
                _ => &[],
            };
            json!({
                "refusal": prompt::sentence(e),
                "factor": null,
                "scale_text": null,
                "correction": null,
                "correction_text": null,
                "statistics": null,
                "factors": [],
                "excluded": excluded(list),
            })
        }
    };
    let object = reply.as_object_mut().expect("an object");
    for (key, value) in fields.as_object().expect("an object") {
        object.insert(key.clone(), value.clone());
    }
    Ok(reply)
}

/// `create_bench_distance`: *New Measurement from Here* without the raise
/// ([`AppState::start_measurement`]): a measurement item on the node's bench
/// with endpoint A at `pixel` of the camera image named, focused, and with
/// Auto-Commit ticked appended as a new row in the same version. The reply
/// names the item, carries the endpoint's image and pixel, and says what
/// became of the commit ([`insert_auto_commit`]).
pub(in crate::mcp) fn create_bench_distance(
    state: &mut AppState,
    reconstruction_label: &str,
    selector: &CameraImageSel,
    pixel: [f64; 2],
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let image = resolve_camera_image(state, id, selector)?;
    let (mut reply, started) =
        edited_with(state, id, |state| state.start_measurement(image, pixel))?;
    reply.insert("item".into(), json!(started.label));
    reply.insert("camera_image".into(), json!(image.index()));
    reply.insert("pixel".into(), json!(pixel));
    insert_auto_commit(&mut reply, state, &started.commit);
    Ok(Value::Object(reply))
}

/// `set_bench_stated_distance`: the stated distance field of Annotation
/// View's edited mode ([`AppState::set_bench_stated_distance`]), on the
/// item named or the focused one. The reply names the item, carries the
/// stated distance and its unit as they stand after the call, and says what
/// became of the commit ([`insert_auto_commit`]).
pub(in crate::mcp) fn set_bench_stated_distance(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    distance: &str,
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let (mut reply, set) = edited_with(state, id, |state| {
        state.set_bench_stated_distance(id, &item, distance)
    })?;
    let (stated, unit) = set.distance;
    reply.insert("item".into(), json!(item));
    reply.insert("stated_distance".into(), json!(stated));
    reply.insert("unit".into(), json!(unit.name()));
    insert_auto_commit(&mut reply, state, &set.commit);
    Ok(Value::Object(reply))
}

/// One offer of the *Switch image…* popup, of an endpoint or of an edge's vertex.
pub(super) fn view_json(node: &SceneNode, view: &EndpointView) -> Value {
    let images = &node.recon().image_set.images;
    json!({
        "point": view.point,
        "point_id": crate::scene::point_id(node, view.point as usize),
        "observation": view.observation,
        "camera_image": view.image,
        "camera_image_name": images.get(view.image as usize).map(|i| i.name.clone()),
        "pixel": view.pixel,
        "patch_coords": view.patch_coords,
        "localization": view.localization,
        "viewing_angle_deg": view.viewing_angle_deg,
        "resolves_to": view.resolves_to,
        "resolves_to_point_id": view
            .resolves_to
            .map(|point| crate::scene::point_id(node, point as usize)),
        "resolves_elsewhere": view.resolves_elsewhere(),
    })
}

/// `get_distance_endpoint_views`: the offers of Annotation View's *Switch
/// image…* popup for endpoint `side` of the item named, or of the focused one
/// (core's `endpoint_views`), in the popup's order: the chosen candidate's
/// point first.
///
/// Refused, in the popup button's words, where the endpoint is not placed or
/// the resolver refuses it. Not refused on a view-only bench or while a task
/// holds the node, since it changes nothing.
pub(in crate::mcp) fn get_distance_endpoint_views(
    state: &AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    side: EndpointSide,
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let node = state.node(id).expect("just resolved");
    let measurement = match named_item(node, &item)? {
        BenchItem::Measurement(measurement) => measurement,
        other => {
            return Err(ToolError::new(another_kind_of_item(
                &item,
                other,
                "a distance",
            )))
        }
    };
    let refused = |resolution: Option<&Result<EndpointResolution, EndpointRefusal>>| {
        ToolError::new(
            crate::annotation_view::switch_refusal(None, side, resolution)
                .unwrap_or_else(|| "The endpoint has no views.".to_string()),
        )
    };
    let Some(endpoint) = measurement
        .as_distance()
        .and_then(|d| d.endpoints[side.index()])
    else {
        return Err(refused(None));
    };
    let options = MeasurementEndpointOptions::default();
    let views = endpoint_views(node.edited(), endpoint.image, endpoint.pixel, &options)
        .map_err(|refusal| refused(Some(&Err(refusal))))?;
    let recon = node.recon();
    let image_name = |image: u32| {
        recon
            .image_set
            .images
            .get(image as usize)
            .map(|i| i.name.clone())
    };
    let listed: Vec<Value> = views.iter().map(|view| view_json(node, view)).collect();
    Ok(json!({
        "reconstruction_label": node.label,
        "item": item,
        "endpoint": side.wire_name(),
        "camera_image": endpoint.image,
        "camera_image_name": image_name(endpoint.image),
        "pixel": endpoint.pixel,
        "localization_unit": recon.metadata.world_space_unit,
        "views": listed,
    }))
}

/// `get_point_reference_pixel`: point `point`'s reference pixel, the image
/// and keypoint of its reference observation
/// ([`crate::annotations::distance::reference_pixel`]), which *Set Endpoint A Here*
/// and *Set Endpoint B Here* in the 3D view's point menu set an endpoint to
/// where the right-click that opened it was not on the point's drawn patch.
/// The tool has no pointer, so it gives this fallback and never a spot on the
/// patch ([`crate::annotations::distance::spot_pixel`]).
///
/// Refused in the menu entries' words where the point has no patch frame, no
/// reference observation, or is at infinity. It changes nothing, so it is not
/// refused on a view-only bench or while a task holds the node.
pub(in crate::mcp) fn get_point_reference_pixel(
    state: &AppState,
    reconstruction_label: &str,
    point: &crate::goto_point::PointQuery,
) -> JsonReply {
    let id = resolve_reconstruction(state, Some(reconstruction_label))?;
    let point = resolve_point_in(state, id, point)?;
    let node = state.node(id).expect("just resolved");
    let reference =
        distance::reference_pixel(node.edited(), point.point).map_err(ToolError::new)?;
    Ok(json!({
        "reconstruction_label": node.label,
        "point": point.point,
        "point_id": crate::scene::point_id(node, point.index()),
        "observation": reference.observation,
        "camera_image": reference.image,
        "camera_image_name": distance::image_name(node.recon(), reference.image),
        "pixel": reference.pixel,
    }))
}

/// `set_bench_distance_endpoint`: move endpoint `side` of the item named,
/// or of the focused one, to `pixel` of the camera image named
/// ([`AppState::set_bench_distance_endpoint`]). Any pixel inside the image
/// is taken, not only one the popup offers. The reply names the item,
/// carries the endpoint's image and pixel as they stand after the call, and
/// says what became of the commit ([`insert_auto_commit`]).
pub(in crate::mcp) fn set_bench_distance_endpoint(
    state: &mut AppState,
    reconstruction_label: &str,
    named: Option<&str>,
    side: EndpointSide,
    selector: &CameraImageSel,
    pixel: [f64; 2],
) -> JsonReply {
    let (id, item) = item_target(state, reconstruction_label, named)?;
    let image = resolve_camera_image(state, id, selector)?.index() as u32;
    let (mut reply, step) = edited_with(state, id, |state| {
        state.set_bench_distance_endpoint(id, &item, side, image, pixel, EndpointMove::Set)
    })?;
    reply.insert("item".into(), json!(item));
    reply.insert("endpoint".into(), json!(side.wire_name()));
    reply.insert("camera_image".into(), json!(image));
    reply.insert("pixel".into(), json!(pixel));
    insert_auto_commit(&mut reply, state, &step.commit);
    Ok(Value::Object(reply))
}

/// The result block as the wire reports it.
fn result(result: DistanceResult) -> Value {
    match result {
        DistanceResult::WithUnit {
            reconstructed,
            error,
            error_percent,
            implied_scale,
        } => json!({
            "state": "with_unit",
            "reconstructed_distance": reconstructed,
            "error": error,
            "error_percent": error_percent,
            "implied_scale": implied_scale,
        }),
        DistanceResult::SceneUnits {
            scene_distance,
            unit_per_scene_unit,
        } => json!({
            "state": "scene_units",
            "scene_distance": scene_distance,
            "unit_per_scene_unit": unit_per_scene_unit,
        }),
        DistanceResult::AtInfinity(side) => json!({
            "state": "at_infinity",
            "endpoint": side.wire_name(),
        }),
        DistanceResult::Refused(side) => json!({
            "state": "refused",
            "endpoint": side.wire_name(),
        }),
        DistanceResult::NotPlaced(side) => json!({
            "state": "not_placed",
            "endpoint": side.wire_name(),
        }),
        DistanceResult::Unstated {
            reconstructed,
            unit,
        } => json!({
            "state": "no_stated_distance",
            "reconstructed_distance": reconstructed,
            "unit": unit.map(sfmtool_core::LengthUnit::name),
        }),
    }
}

/// Insert what a listing gives of a vertex's position, of either kind of
/// annotation: whether it has one, and how far past what its patch was
/// extrapolated to it. `chosen` is the candidate it is read from.
pub(super) fn insert_listed_position(
    vertex: &mut Map<String, Value>,
    chosen: Option<&EndpointCandidate>,
) {
    vertex.insert("resolved".into(), json!(chosen.is_some()));
    vertex.insert(
        "past_border_patch_widths".into(),
        json!(chosen.map(|c| c.past_border_patch_widths)),
    );
    vertex.insert(
        "extrapolated_from".into(),
        json!(chosen
            .and_then(|c| c.extrapolated_from)
            .map(ExtrapolatedFrom::name)),
    );
}

/// Insert what an endpoint resolves to: its `resolution` with every candidate
/// or its `refusal`, the other `null`, and the unit its positions are in.
fn insert_resolution(
    vertex: &mut Map<String, Value>,
    node: &SceneNode,
    resolution: &Result<EndpointResolution, EndpointRefusal>,
) {
    let (resolution, refusal) = match resolution {
        Ok(resolution) => (Some(resolution_json(node, resolution)), None),
        Err(refusal) => (None, Some(refusal_json(refusal))),
    };
    vertex.insert(
        "position_unit".into(),
        json!(node.recon().metadata.world_space_unit),
    );
    vertex.insert("resolution".into(), json!(resolution));
    vertex.insert("refusal".into(), json!(refusal));
}

/// A resolution: the chosen candidate's index and every candidate.
pub(super) fn resolution_json(node: &SceneNode, resolution: &EndpointResolution) -> Value {
    json!({
        "chosen": resolution.chosen,
        "candidates": resolution
            .candidates
            .iter()
            .map(|candidate| candidate_json(node, candidate))
            .collect::<Vec<_>>(),
    })
}

/// One candidate: its point, observation, texel, position or direction,
/// depth and standing.
fn candidate_json(node: &SceneNode, candidate: &EndpointCandidate) -> Value {
    let (position, direction) = match candidate.position {
        EndpointPosition::Finite { position } => (Some(position), None),
        EndpointPosition::AtInfinity { direction } => (None, Some(direction)),
    };
    let (standing, exclusion, cost) = match candidate.standing {
        CandidateStanding::Alone => ("alone", None, None),
        CandidateStanding::Nearest => ("nearest", None, None),
        CandidateStanding::Ranked(cost) => (
            "ranked",
            None,
            Some(json!({
                "localization": cost.localization,
                "localization_read": cost.localization_read,
                "capped_radius": cost.capped_radius,
                "offset": cost.offset,
                "angle": cost.angle,
                "agreement": cost.agreement,
                "cost": cost.cost,
            })),
        ),
        CandidateStanding::Excluded(why) => ("excluded", Some(why.name()), None),
    };
    json!({
        "point": candidate.point,
        "point_id": crate::scene::point_id(node, candidate.point as usize),
        "observation": candidate.observation,
        "patch_coords": candidate.patch_coords,
        "past_border_patch_widths": candidate.past_border_patch_widths,
        "extrapolated_from": candidate.extrapolated_from.map(ExtrapolatedFrom::name),
        "extrapolated_from_texel": candidate.extrapolated_from.and_then(ExtrapolatedFrom::texel),
        "position": position,
        "direction": direction,
        // `null` for a square at infinity, which JSON has no number for.
        "depth": candidate.depth.is_finite().then_some(candidate.depth),
        "standing": standing,
        "exclusion": exclusion,
        "cost": cost,
    })
}

/// A refusal: its sentence, which names the remedy, its short form, and, where
/// no square reaches the pixel, the observation whose square ends nearest it.
pub(super) fn refusal_json(refusal: &EndpointRefusal) -> Value {
    let nearest = match refusal {
        EndpointRefusal::NoSquareInReach { nearest, .. } => nearest.map(|n| {
            json!({
                "point": n.point,
                "observation": n.observation,
                "past_border_patch_widths": n.past_border_patch_widths,
            })
        }),
        _ => None,
    };
    json!({
        "sentence": refusal.to_string(),
        "short": distance::refusal_short(refusal),
        "nearest": nearest,
    })
}
