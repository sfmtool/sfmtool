// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `SfmrReconstruction.resolve_measurement_endpoint`,
//! `SfmrReconstruction.resolve_distance_measurements` and
//! `SfmrReconstruction.measurement_endpoint_views`: the 3D position of a
//! measurement endpoint, a pixel in one image, read from the observations
//! whose squares hold it, and the other images that show the same place; and
//! `SfmrReconstruction.resolve_edge_vertex` and
//! `SfmrReconstruction.resolve_edge_annotations`: the same for the vertex of
//! an edge, read under its side flags (see
//! ``specs/core/reconstruction/measurement-endpoint.md``).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::reconstruction::measurement_endpoint::{
    endpoint_views as core_endpoint_views, resolve_distance_measurements as core_resolve_all,
    resolve_edge_annotations as core_resolve_edges, resolve_edge_vertex as core_resolve_vertex,
    resolve_measurement_endpoint as core_resolve, CandidateStanding, EdgeSide,
    EdgeVertexResolution, EndpointCandidate, EndpointCost, EndpointPosition, EndpointResolution,
    EndpointView, MeasurementEndpointOptions,
};
use sfmtool_core::reconstruction::EditedReconstruction;
use sfmtool_core::EdgeVertex;

use super::sfmr_reconstruction::PySfmrReconstruction;
use crate::helpers::value_err;

/// The options, each keyword left `None` taking its default, or a
/// `ValueError` where `max_past_border_patch_widths` is no limit.
#[allow(clippy::too_many_arguments)]
fn options(
    max_past_border_patch_widths: Option<f64>,
    layer_depth_factor: Option<f64>,
    offset_weight: Option<f64>,
    placeholder_normal_factor: Option<f64>,
    angle_weight: Option<f64>,
    capped_radius_factor: Option<f64>,
    unread_radius: Option<f64>,
    agreement_band: Option<f64>,
    agreement_scale: Option<f64>,
) -> PyResult<MeasurementEndpointOptions> {
    let mut o = MeasurementEndpointOptions::default();
    let set = |field: &mut f64, value: Option<f64>| {
        if let Some(v) = value {
            *field = v;
        }
    };
    set(
        &mut o.max_past_border_patch_widths,
        max_past_border_patch_widths,
    );
    set(&mut o.layer_depth_factor, layer_depth_factor);
    set(&mut o.offset_weight, offset_weight);
    set(&mut o.placeholder_normal_factor, placeholder_normal_factor);
    let rule = &mut o.reference_view;
    set(&mut rule.angle_weight, angle_weight);
    set(&mut rule.capped_radius_factor, capped_radius_factor);
    set(&mut rule.unread_radius, unread_radius);
    set(&mut rule.agreement_band, agreement_band);
    set(&mut rule.agreement_scale, agreement_scale);
    o.validate().map_err(value_err)?;
    Ok(o)
}

fn cost_to_py<'py>(py: Python<'py>, c: &EndpointCost) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("localization", c.localization)?;
    d.set_item("localization_read", c.localization_read)?;
    d.set_item("capped_radius", c.capped_radius)?;
    d.set_item("offset", c.offset)?;
    d.set_item("angle", c.angle)?;
    d.set_item("agreement", c.agreement)?;
    d.set_item("cost", c.cost)?;
    Ok(d)
}

fn candidate_to_py<'py>(py: Python<'py>, c: &EndpointCandidate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("point", c.point)?;
    d.set_item("observation", c.observation)?;
    d.set_item("patch_coords", (c.patch_coords[0], c.patch_coords[1]))?;
    d.set_item("past_border_patch_widths", c.past_border_patch_widths)?;
    let from = c.extrapolated_from;
    d.set_item("extrapolated_from", from.map(|from| from.name()))?;
    d.set_item(
        "extrapolated_from_texel",
        from.and_then(|from| from.texel()),
    )?;
    match c.position {
        EndpointPosition::Finite { position } => {
            d.set_item("position", (position[0], position[1], position[2]))?;
            d.set_item("direction", py.None())?;
        }
        EndpointPosition::AtInfinity { direction } => {
            d.set_item("position", py.None())?;
            d.set_item("direction", (direction[0], direction[1], direction[2]))?;
        }
    }
    d.set_item("depth", c.depth)?;
    let (standing, exclusion, cost) = match &c.standing {
        CandidateStanding::Alone => ("alone", None, None),
        CandidateStanding::Nearest => ("nearest", None, None),
        CandidateStanding::Ranked(cost) => ("ranked", None, Some(cost_to_py(py, cost)?)),
        CandidateStanding::Excluded(e) => ("excluded", Some(e.name()), None),
    };
    d.set_item("standing", standing)?;
    d.set_item("exclusion", exclusion)?;
    d.set_item("cost", cost)?;
    Ok(d)
}

fn resolution_to_py<'py>(py: Python<'py>, r: &EndpointResolution) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("chosen", r.chosen)?;
    let candidates = PyList::empty(py);
    for c in &r.candidates {
        candidates.append(candidate_to_py(py, c)?)?;
    }
    d.set_item("candidates", candidates)?;
    Ok(d)
}

fn vertex_resolution_to_py<'py>(
    py: Python<'py>,
    r: &EdgeVertexResolution,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("chosen_side", r.chosen_side().name())?;
    d.set_item("chosen", candidate_to_py(py, r.chosen())?)?;
    let refusals = PyDict::new(py);
    for side in EdgeSide::BOTH {
        let (resolution, refusal) = match r.side(side) {
            None => (None, None),
            Some(Ok(resolution)) => (Some(resolution_to_py(py, resolution)?), None),
            Some(Err(refusal)) => (None, Some(refusal.to_string())),
        };
        d.set_item(side.name(), resolution)?;
        refusals.set_item(side.name(), refusal)?;
    }
    d.set_item("refusals", refusals)?;
    d.set_item("distance_between_sides", r.distance_between_sides())?;
    Ok(d)
}

fn view_to_py<'py>(py: Python<'py>, v: &EndpointView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("point", v.point)?;
    d.set_item("observation", v.observation)?;
    d.set_item("image", v.image)?;
    d.set_item("pixel", (v.pixel[0], v.pixel[1]))?;
    d.set_item("patch_coords", (v.patch_coords[0], v.patch_coords[1]))?;
    d.set_item("localization", v.localization)?;
    d.set_item("viewing_angle_deg", v.viewing_angle_deg)?;
    d.set_item("resolves_to", v.resolves_to)?;
    d.set_item("resolves_elsewhere", v.resolves_elsewhere())?;
    Ok(d)
}

/// The value the core functions read, holding this reconstruction.
fn edited(recon: &PySfmrReconstruction) -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(recon.inner().clone()))
}

#[pymethods]
impl PySfmrReconstruction {
    /// Resolve one measurement endpoint, a pixel in one image, to a texel of
    /// a point's patch and the 3D position it stands for.
    ///
    /// The candidates are the observations in the image whose square (the
    /// point's patch slid onto the observation's keypoint) holds the pixel.
    /// With one, it is the answer and no stored reading is read. With several,
    /// those seen from behind and those behind the front layer are excluded
    /// and the rest ranked by a cost read from each observation's own stored
    /// readings. The position is the texel's place on the point's own patch.
    /// Where the reconstruction holds a measured patch surface for a finite
    /// point, its square carries the surface: the pixel is the place where
    /// its ray meets the surface, at a texel the observation sees, and the
    /// position is that texel at that height on the point's own surface.
    /// Where no square holds the pixel, the patch that ends nearest it
    /// answers, continued by up to ``max_past_border_patch_widths``: a flat
    /// square's plane past its border, or a measured surface past its included
    /// texels, over a hole as well as outside the square, at the height of the
    /// texel that lies nearest the pixel in the image.
    /// See ``specs/core/reconstruction/measurement-endpoint.md``.
    ///
    /// Args:
    ///     image: The image index.
    ///     xy: The pixel ``(x, y)``, top-left origin, half-pixel centres.
    ///     max_past_border_patch_widths: How far past its border a flat
    ///         square, or past its included texels a measured surface, is
    ///         extended to a pixel no square holds, as a fraction of the
    ///         patch's full width; ``0`` extends none, ``None`` takes the
    ///         default, ``0.125``.
    ///     layer_depth_factor, offset_weight, placeholder_normal_factor,
    ///         angle_weight, capped_radius_factor, unread_radius,
    ///         agreement_band, agreement_scale: The other options; ``None``
    ///         takes the default.
    ///
    /// Returns:
    ///     A dict with ``chosen`` (an index into ``candidates``) and
    ///     ``candidates``, each a dict with ``point``, ``observation``,
    ///     ``patch_coords`` ``(s, t)``, ``past_border_patch_widths`` (how far
    ///     past the square's border, or past the nearest texel on the patch
    ///     of a measured surface, the place lies, as a fraction of the patch's full
    ///     width, ``0`` where the square holds the pixel),
    ///     ``extrapolated_from`` (``"patch_plane"``, ``"measured_surface"``, or
    ///     ``None`` where the square holds the pixel),
    ///     ``extrapolated_from_texel`` (the texel at whose height a
    ///     measured surface is continued, the nearest in the photograph,
    ///     ``row * R + column``, else ``None``), ``position``
    ///     (``None`` at infinity), ``direction`` (``None`` for a finite point),
    ///     ``depth``, ``standing`` (``"alone"``, ``"ranked"``, ``"nearest"`` or
    ///     ``"excluded"``), ``exclusion`` and ``cost`` (a dict of the cost's
    ///     factors, for a ranked candidate). Raises ``ValueError`` with a
    ///     sentence naming the remedy where the endpoint has no position, and
    ///     for a ``max_past_border_patch_widths`` that is negative or not
    ///     finite.
    // A Python docstring, not Rust prose: its indented `Args:` paragraphs read
    // as Markdown code blocks, which rustdoc would parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image, xy, *, max_past_border_patch_widths=None, layer_depth_factor=None,
        offset_weight=None, placeholder_normal_factor=None, angle_weight=None, capped_radius_factor=None,
        unread_radius=None, agreement_band=None, agreement_scale=None,
    ))]
    fn resolve_measurement_endpoint<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        xy: (f64, f64),
        max_past_border_patch_widths: Option<f64>,
        layer_depth_factor: Option<f64>,
        offset_weight: Option<f64>,
        placeholder_normal_factor: Option<f64>,
        angle_weight: Option<f64>,
        capped_radius_factor: Option<f64>,
        unread_radius: Option<f64>,
        agreement_band: Option<f64>,
        agreement_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = options(
            max_past_border_patch_widths,
            layer_depth_factor,
            offset_weight,
            placeholder_normal_factor,
            angle_weight,
            capped_radius_factor,
            unread_radius,
            agreement_band,
            agreement_scale,
        )?;
        let value = edited(self);
        let resolved = py
            .detach(|| core_resolve(&value, image, [xy.0, xy.1], &opts))
            .map_err(value_err)?;
        resolution_to_py(py, &resolved)
    }

    /// The other images that show the place a measurement endpoint names:
    /// for each candidate ``resolve_measurement_endpoint`` finds at ``(image,
    /// xy)``, chosen or not, every other observation of its point, at the
    /// pixel where that observation's square holds the candidate's texel.
    ///
    /// On a measured patch surface the texel's place is at its height there.
    /// A view is left out where its texel lands outside its image or its
    /// square faces away from its camera, and on a measured surface where the
    /// observation does not show the texel. The chosen candidate's point comes
    /// first. A place past the border of its patch is offered at the same place
    /// past the other observations' squares, and one a measured surface is
    /// continued to where the other observation's surface, continued to that
    /// pixel, gives the same place.
    /// See ``specs/core/reconstruction/measurement-endpoint.md``.
    ///
    /// Args:
    ///     image: The image index.
    ///     xy: The pixel ``(x, y)``, top-left origin, half-pixel centres.
    ///     max_past_border_patch_widths, layer_depth_factor, offset_weight,
    ///         placeholder_normal_factor, angle_weight, capped_radius_factor,
    ///         unread_radius, agreement_band, agreement_scale: As
    ///         ``resolve_measurement_endpoint`` takes them.
    ///
    /// Returns:
    ///     A list of dicts, each with ``point``, ``observation`` (its index in
    ///     the point's track), ``image``, ``pixel`` ``(x, y)``,
    ///     ``patch_coords`` ``(s, t)``, ``localization`` (the observation's
    ///     stored self-similarity length on the patch, ``None`` where it has
    ///     no reading), ``viewing_angle_deg``, ``resolves_to`` (the point the
    ///     endpoint resolves to at that pixel, ``None`` where it is refused
    ///     there) and ``resolves_elsewhere`` (whether that is not ``point``).
    ///     Raises ``ValueError`` with the resolver's sentence where the
    ///     endpoint has no position.
    // A Python docstring, not Rust prose; see `resolve_measurement_endpoint`.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image, xy, *, max_past_border_patch_widths=None, layer_depth_factor=None,
        offset_weight=None, placeholder_normal_factor=None, angle_weight=None, capped_radius_factor=None,
        unread_radius=None, agreement_band=None, agreement_scale=None,
    ))]
    fn measurement_endpoint_views<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        xy: (f64, f64),
        max_past_border_patch_widths: Option<f64>,
        layer_depth_factor: Option<f64>,
        offset_weight: Option<f64>,
        placeholder_normal_factor: Option<f64>,
        angle_weight: Option<f64>,
        capped_radius_factor: Option<f64>,
        unread_radius: Option<f64>,
        agreement_band: Option<f64>,
        agreement_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let opts = options(
            max_past_border_patch_widths,
            layer_depth_factor,
            offset_weight,
            placeholder_normal_factor,
            angle_weight,
            capped_radius_factor,
            unread_radius,
            agreement_band,
            agreement_scale,
        )?;
        let value = edited(self);
        let views = py
            .detach(|| core_endpoint_views(&value, image, [xy.0, xy.1], &opts))
            .map_err(value_err)?;
        let out = PyList::empty(py);
        for v in &views {
            out.append(view_to_py(py, v)?)?;
        }
        Ok(out)
    }

    /// Resolve both endpoints of every distance measurement the reconstruction
    /// stores (``measurements["distance"]``).
    ///
    /// Args:
    ///     max_past_border_patch_widths, layer_depth_factor, offset_weight,
    ///         placeholder_normal_factor, angle_weight, capped_radius_factor,
    ///         unread_radius, agreement_band, agreement_scale: As
    ///         ``resolve_measurement_endpoint`` takes them.
    ///
    /// Returns:
    ///     A list with one dict per distance measurement, in stored order:
    ///     ``endpoints``, two resolutions as ``resolve_measurement_endpoint``
    ///     returns them (``None`` for an endpoint that has no position);
    ///     ``refusals``, two sentences naming the remedy (``None`` for an
    ///     endpoint that resolved); and ``scene_distance``, the distance
    ///     between the two positions in scene units, ``None`` unless both
    ///     resolved to finite positions. Empty where the reconstruction stores
    ///     no distance measurements.
    // A Python docstring, not Rust prose; see `resolve_measurement_endpoint`.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        *, max_past_border_patch_widths=None, layer_depth_factor=None,
        offset_weight=None, placeholder_normal_factor=None,
        angle_weight=None, capped_radius_factor=None, unread_radius=None,
        agreement_band=None, agreement_scale=None,
    ))]
    fn resolve_distance_measurements<'py>(
        &self,
        py: Python<'py>,
        max_past_border_patch_widths: Option<f64>,
        layer_depth_factor: Option<f64>,
        offset_weight: Option<f64>,
        placeholder_normal_factor: Option<f64>,
        angle_weight: Option<f64>,
        capped_radius_factor: Option<f64>,
        unread_radius: Option<f64>,
        agreement_band: Option<f64>,
        agreement_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let opts = options(
            max_past_border_patch_widths,
            layer_depth_factor,
            offset_weight,
            placeholder_normal_factor,
            angle_weight,
            capped_radius_factor,
            unread_radius,
            agreement_band,
            agreement_scale,
        )?;
        let value = edited(self);
        let resolved = py.detach(|| core_resolve_all(&value, &opts));
        let out = PyList::empty(py);
        for m in &resolved {
            let d = PyDict::new(py);
            let endpoints = PyList::empty(py);
            let refusals = PyList::empty(py);
            for e in &m.endpoints {
                match e {
                    Ok(r) => {
                        endpoints.append(resolution_to_py(py, r)?)?;
                        refusals.append(py.None())?;
                    }
                    Err(refusal) => {
                        endpoints.append(py.None())?;
                        refusals.append(refusal.to_string())?;
                    }
                }
            }
            d.set_item("endpoints", endpoints)?;
            d.set_item("refusals", refusals)?;
            d.set_item("scene_distance", m.scene_distance)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Resolve one vertex of an edge, a pixel in one image with the edge's
    /// direction there and the sides that have a surface, to a 3D position.
    ///
    /// The rule of ``resolve_measurement_endpoint`` is run on the observations
    /// of one flagged side alone. An observation is on a side by its keypoint,
    /// against the line through ``xy`` along ``tangent``; left and right are a
    /// driver's when driving along the tangent on the image. A patch on a side
    /// that is not flagged is not taken, also where it holds the pixel. With
    /// both sides flagged each is resolved by itself, and the position is the
    /// one the rule prefers of the two.
    /// See ``specs/core/reconstruction/measurement-endpoint.md``.
    ///
    /// Args:
    ///     image: The image index.
    ///     xy: The pixel ``(x, y)``, top-left origin, half-pixel centres.
    ///     tangent: The edge's direction at the vertex in the image, ``(x,
    ///         y)`` with ``y`` down, of any length.
    ///     surface_left, surface_right: Whether there is a surface on each
    ///         side of the edge. At least one is.
    ///     max_past_border_patch_widths, layer_depth_factor, offset_weight,
    ///         placeholder_normal_factor, angle_weight, capped_radius_factor,
    ///         unread_radius, agreement_band, agreement_scale: As
    ///         ``resolve_measurement_endpoint`` takes them.
    ///
    /// Returns:
    ///     A dict with ``chosen_side`` (``"left"`` or ``"right"``), ``chosen``
    ///     (the candidate the vertex's position is read from, a dict as
    ///     ``resolve_measurement_endpoint`` gives them), ``left`` and
    ///     ``right`` (each side's resolution, as
    ///     ``resolve_measurement_endpoint`` returns it, ``None`` where the side
    ///     is not flagged or has no position), ``refusals`` (a dict of
    ///     ``left`` and ``right``, the sentence for a flagged side with no
    ///     position, else ``None``) and ``distance_between_sides`` (in scene
    ///     units, where both sides have a finite position, else ``None``).
    ///     Raises ``ValueError`` where no flagged side has a position, with a
    ///     sentence that says which side had nothing and what the rule would
    ///     have answered without the flags.
    // A Python docstring, not Rust prose; see `resolve_measurement_endpoint`.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image, xy, tangent, *, surface_left, surface_right,
        max_past_border_patch_widths=None, layer_depth_factor=None,
        offset_weight=None, placeholder_normal_factor=None,
        angle_weight=None, capped_radius_factor=None, unread_radius=None,
        agreement_band=None, agreement_scale=None,
    ))]
    fn resolve_edge_vertex<'py>(
        &self,
        py: Python<'py>,
        image: u32,
        xy: (f64, f64),
        tangent: (f64, f64),
        surface_left: bool,
        surface_right: bool,
        max_past_border_patch_widths: Option<f64>,
        layer_depth_factor: Option<f64>,
        offset_weight: Option<f64>,
        placeholder_normal_factor: Option<f64>,
        angle_weight: Option<f64>,
        capped_radius_factor: Option<f64>,
        unread_radius: Option<f64>,
        agreement_band: Option<f64>,
        agreement_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = options(
            max_past_border_patch_widths,
            layer_depth_factor,
            offset_weight,
            placeholder_normal_factor,
            angle_weight,
            capped_radius_factor,
            unread_radius,
            agreement_band,
            agreement_scale,
        )?;
        let value = edited(self);
        // As the file stores a vertex.
        let vertex = EdgeVertex {
            image,
            xy: [xy.0 as f32, xy.1 as f32],
            tangent_xy: [tangent.0 as f32, tangent.1 as f32],
            surface_left,
            surface_right,
        };
        let resolved = py
            .detach(|| core_resolve_vertex(&value, &vertex, &opts))
            .map_err(value_err)?;
        vertex_resolution_to_py(py, &resolved)
    }

    /// Resolve every vertex of every edge the reconstruction stores
    /// (``annotations["edge"]``), each under its side flags.
    ///
    /// Args:
    ///     max_past_border_patch_widths, layer_depth_factor, offset_weight,
    ///         placeholder_normal_factor, angle_weight, capped_radius_factor,
    ///         unread_radius, agreement_band, agreement_scale: As
    ///         ``resolve_measurement_endpoint`` takes them.
    ///
    /// Returns:
    ///     A list with one dict per edge, in stored order: ``vertices``, a
    ///     list with what ``resolve_edge_vertex`` returns for each vertex
    ///     (``None`` for one that has no position), and ``refusals``, a list
    ///     with the sentence of each such vertex (``None`` for one that
    ///     resolved). Empty where the reconstruction stores no edges.
    // A Python docstring, not Rust prose; see `resolve_measurement_endpoint`.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        *, max_past_border_patch_widths=None, layer_depth_factor=None,
        offset_weight=None, placeholder_normal_factor=None,
        angle_weight=None, capped_radius_factor=None, unread_radius=None,
        agreement_band=None, agreement_scale=None,
    ))]
    fn resolve_edge_annotations<'py>(
        &self,
        py: Python<'py>,
        max_past_border_patch_widths: Option<f64>,
        layer_depth_factor: Option<f64>,
        offset_weight: Option<f64>,
        placeholder_normal_factor: Option<f64>,
        angle_weight: Option<f64>,
        capped_radius_factor: Option<f64>,
        unread_radius: Option<f64>,
        agreement_band: Option<f64>,
        agreement_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let opts = options(
            max_past_border_patch_widths,
            layer_depth_factor,
            offset_weight,
            placeholder_normal_factor,
            angle_weight,
            capped_radius_factor,
            unread_radius,
            agreement_band,
            agreement_scale,
        )?;
        let value = edited(self);
        let resolved = py.detach(|| core_resolve_edges(&value, &opts));
        let out = PyList::empty(py);
        for edge in &resolved {
            let vertices = PyList::empty(py);
            let refusals = PyList::empty(py);
            for vertex in edge {
                match vertex {
                    Ok(r) => {
                        vertices.append(vertex_resolution_to_py(py, r)?)?;
                        refusals.append(py.None())?;
                    }
                    Err(refusal) => {
                        vertices.append(py.None())?;
                        refusals.append(refusal.to_string())?;
                    }
                }
            }
            let d = PyDict::new(py);
            d.set_item("vertices", vertices)?;
            d.set_item("refusals", refusals)?;
            out.append(d)?;
        }
        Ok(out)
    }
}
