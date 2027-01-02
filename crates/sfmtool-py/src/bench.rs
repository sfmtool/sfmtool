// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the bench and the editable track.
//!
//! Two value classes, [`PyBench`] and [`PyEditableTrack`], and the steps as
//! module-level functions, exactly as the core module is shaped: a step takes a
//! value and gives back the next one plus a report, and nothing is mutated in
//! place. A script holding several candidate tracks gets the same list and
//! the same labels a window does, with no window; which one it is working on
//! is the script's own variable.
//!
//! An observation crosses the boundary as a dict, one key per column of the
//! table the panel draws, with the two stages' measurements under `"cluster"`
//! and `"track"` and a key present exactly when something has measured it.

use std::sync::Arc;

use ndarray::{Array2, Array3, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods, PyList};

use sfmtool_core::bench::{
    add_observation as core_add_observation, apply_thresholds as core_apply_thresholds,
    commit as core_commit, create_cluster as core_create_cluster,
    create_track as core_create_track, duplicate as core_duplicate, evaluate as core_evaluate,
    evaluate_rendering_bitmap as core_evaluate_rendering_bitmap, fit as core_fit,
    pin_verdicts as core_pin_verdicts, place_search_candidates as core_place_search_candidates,
    resize_patch as core_resize_patch, resize_patch_to_pixel as core_resize_patch_to_pixel,
    search_descriptors as core_search_descriptors, search_geometry as core_search_geometry,
    set_reference as core_set_reference, set_stage as core_set_stage,
    set_verdict as core_set_verdict, shape_observation as core_shape_observation,
    sight_observation as core_sight_observation, spin_patch as core_spin_patch,
    split as core_split, tilt_patch as core_tilt_patch, translate_patch as core_translate_patch,
    translate_patch_to_pixel as core_translate_patch_to_pixel,
    unpin_verdicts as core_unpin_verdicts, Bench, BenchItem, CellPositionsUse, ClusterSeed,
    CreateTrackOptions, Edge, EditableTrack, EvaluateOptions, EvaluateReport, FitOptions,
    FitReport, Found, GeometrySearchOptions, GeometrySearchReport, NamingObservation, Observation,
    ObservationSeed, Provenance, ResizeReport, SearchError, SearchOptions, SearchPlacement,
    SearchReport, SiftIndexRows, StageKind, TiltReport, TrackClassification, Verdict, Viewpoint,
    DEFAULT_RADIUS_PX,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::features::kdforest::{ConstellationParams, ImageKeypoints};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::self_similarity::{
    PatchEllipse, SelfSimilarityEllipse, SelfSimilarityEllipseUnits,
};
use sfmtool_core::patch::view_selection::ViewSelectParams;
use sfmtool_core::progress::Progress;

use crate::helpers::{kernel_err, value_err};
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::{PyEditedReconstruction, PyPointMap};
use crate::spatial::constellation_query::DEFAULTS as QUERY_DEFAULTS;
use crate::spatial::kdf::PyLazyKdForest;

mod annotation;
mod far_field;
mod fill_surface_gaps;
mod layers;
mod masked_plane_normal;
use masked_plane_normal::CellPositions;
mod measurement;
mod nearby;
mod nearby_tracks;
mod normal;
mod patch_cover;
mod patch_file;
mod patch_read;
mod range;
mod refit_points;
mod track_at_pixel;

/// The verdict `word` names.
fn parse_verdict(word: &str) -> PyResult<Verdict> {
    match word {
        "in" => Ok(Verdict::In),
        "out" => Ok(Verdict::Out),
        other => Err(PyValueError::new_err(format!(
            "unknown verdict: {other:?} (expected in|out)"
        ))),
    }
}

/// The provenance `word` names, with `feature`, `inliers` and `point`
/// supplying what the variant that needs one needs.
fn parse_provenance(
    word: &str,
    feature: Option<u32>,
    inliers: Option<u32>,
    point: Option<u32>,
) -> PyResult<Provenance> {
    match word {
        "origin" => Ok(Provenance::Origin),
        "sweep" => Ok(Provenance::Sweep),
        "pixel" => Ok(Provenance::Pixel),
        "descriptor" => feature
            .map(|feature| Provenance::Descriptor { feature })
            .ok_or_else(|| {
                PyValueError::new_err("a descriptor provenance needs the 'feature' it returned")
            }),
        "search" => inliers
            .map(|inliers| Provenance::Search { inliers })
            .ok_or_else(|| {
                PyValueError::new_err("a search provenance needs the 'inliers' that voted for it")
            }),
        "point" => point
            .map(|point| Provenance::Point { point })
            .ok_or_else(|| {
                PyValueError::new_err("a point provenance needs the 'point' it was pulled from")
            }),
        other => Err(PyValueError::new_err(format!(
            "unknown provenance: {other:?} (expected \r
             origin|descriptor|search|sweep|pixel|point)"
        ))),
    }
}

/// The dict form of a provenance: the kind, plus whatever the kind names.
fn provenance_to_dict<'py>(py: Python<'py>, p: Provenance) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match p {
        Provenance::Origin => d.set_item("kind", "origin")?,
        Provenance::Sweep => d.set_item("kind", "sweep")?,
        Provenance::Pixel => d.set_item("kind", "pixel")?,
        Provenance::Descriptor { feature } => {
            d.set_item("kind", "descriptor")?;
            d.set_item("feature", feature)?;
        }
        Provenance::Search { inliers } => {
            d.set_item("kind", "search")?;
            d.set_item("inliers", inliers)?;
        }
        Provenance::Point { point } => {
            d.set_item("kind", "point")?;
            d.set_item("point", point)?;
        }
    }
    Ok(d)
}

/// A 2x2 affine shape as the `(2, 2)` array Python reads it as: row `r` is the
/// image of the detector frame's `r`-th axis, which is the layout the
/// `.matches` cluster-patches section stores.
///
/// The shape is per keypoint-frame unit and the patch is `[-radius, radius]` of
/// them at the track's `radius`, so a caller that wants a size in pixels
/// multiplies a column's norm by that.
fn shape_array(shape: [[f64; 2]; 2]) -> Array2<f64> {
    Array2::from_shape_vec((2, 2), shape.concat()).expect("four values in a 2x2")
}

/// A three-by-three grid as the `(3, 3)` array Python reads it as,
/// `grid[row, col]` from the top-left cell, with NaN in a cell that has no
/// reading.
fn grid_array(grid: [[f64; 3]; 3]) -> Array2<f64> {
    Array2::from_shape_vec((3, 3), grid.concat()).expect("nine values in a 3x3")
}

/// A square ZNCC surface, stored row-major, as the `(side, side)` array Python
/// reads it as, `surface[dy + r, dx + r]`.
fn surface_array(surface: &[f64]) -> Array2<f64> {
    let side = (surface.len() as f64).sqrt().round() as usize;
    Array2::from_shape_vec((side, side), surface.to_vec()).expect("a square surface")
}

/// One self-similarity ellipse as the dict Python reads: `axes` (`(2,)`
/// float64, `[semi-major, semi-minor]`), `axes_is_at_least` (`(2,)` bool, per
/// axis whether the true length may be larger), `major_angle` (float, radians
/// in `[0, pi)` from the frame's first axis towards its second, NaN for a
/// circle) and `matrix` (`(2, 2)` float64, `E` with `dᵀ E⁻¹ d = 1` on the
/// ellipse).
fn ellipse_to_dict<'py>(
    py: Python<'py>,
    ellipse: &SelfSimilarityEllipse,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("axes", PyArray1::from_vec(py, ellipse.axes.to_vec()))?;
    d.set_item(
        "axes_is_at_least",
        PyArray1::from_vec(py, ellipse.axes_is_at_least.to_vec()),
    )?;
    d.set_item("major_angle", ellipse.major_angle)?;
    d.set_item("matrix", shape_array(ellipse.matrix).into_pyarray(py))?;
    Ok(d)
}

/// A self-similarity reading's ellipse in each unit as the nested dict Python
/// reads, in the shape `get_bench_track` reports it except that `patch`
/// carries no `unit`, since the dict does not carry the reconstruction:
/// `grid_px` in grid px; `image_px` in the photograph's px, `None` without a
/// Jacobian; and `patch`, `None` without a patch frame, as `{"kind",
/// "ellipse"}`: `kind` `"length"` in the reconstruction's `world_space_unit`,
/// or `"angle"` in degrees for a patch at infinity. Each ellipse is
/// [`ellipse_to_dict`]'s.
fn ellipse_units_to_dict<'py>(
    py: Python<'py>,
    units: &SelfSimilarityEllipseUnits,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("grid_px", ellipse_to_dict(py, &units.grid_px)?)?;
    d.set_item(
        "image_px",
        units
            .image_px
            .as_ref()
            .map(|e| ellipse_to_dict(py, e))
            .transpose()?,
    )?;
    let patch = match units.patch {
        None => None,
        Some(on_patch) => {
            let a = PyDict::new(py);
            let kind = match on_patch {
                PatchEllipse::Length(_) => "length",
                PatchEllipse::Angle(_) => "angle",
            };
            a.set_item("kind", kind)?;
            a.set_item("ellipse", ellipse_to_dict(py, on_patch.ellipse())?)?;
            Some(a)
        }
    };
    d.set_item("patch", patch)?;
    Ok(d)
}

/// Each cell's self-similarity ellipse as one dict of arrays, `[row, col]`
/// from the top-left cell: `axes` (`(3, 3, 2)`), `axes_is_at_least`
/// (`(3, 3, 2)` bool), `major_angle` (`(3, 3)`) and `matrix` (`(3, 3, 2, 2)`).
fn ellipse_grid_to_dict<'py>(
    py: Python<'py>,
    grid: &[[SelfSimilarityEllipse; 3]; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "axes",
        Array3::from_shape_fn((3, 3, 2), |(r, c, k)| grid[r][c].axes[k]).into_pyarray(py),
    )?;
    d.set_item(
        "axes_is_at_least",
        Array3::from_shape_fn((3, 3, 2), |(r, c, k)| grid[r][c].axes_is_at_least[k])
            .into_pyarray(py),
    )?;
    d.set_item(
        "major_angle",
        Array2::from_shape_fn((3, 3), |(r, c)| grid[r][c].major_angle).into_pyarray(py),
    )?;
    d.set_item(
        "matrix",
        Array4::from_shape_fn((3, 3, 2, 2), |(r, c, i, j)| grid[r][c].matrix[i][j])
            .into_pyarray(py),
    )?;
    Ok(d)
}

/// Put the ZNCC self-similarity readings a measurement carries into its dict,
/// each where it is present.
#[allow(clippy::too_many_arguments)]
fn set_self_similarity<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    radius: Option<f64>,
    middle: Option<f64>,
    grid: Option<[[f64; 3]; 3]>,
    ellipse_grid: Option<&[[SelfSimilarityEllipse; 3]; 3]>,
    surface: Option<&[f64]>,
    tolerance: Option<f64>,
    ellipses: [Option<SelfSimilarityEllipseUnits>; 2],
) -> PyResult<()> {
    for (key, units) in [
        ("zncc_self_similarity_ellipse", ellipses[0]),
        ("zncc_self_similarity_ellipse_middle", ellipses[1]),
    ] {
        if let Some(units) = units {
            d.set_item(key, ellipse_units_to_dict(py, &units)?)?;
        }
    }
    if let Some(v) = tolerance {
        d.set_item("zncc_self_similarity_tolerance", v)?;
    }
    if let Some(v) = radius {
        d.set_item("zncc_self_similarity_radius", v)?;
    }
    if let Some(v) = middle {
        d.set_item("zncc_self_similarity_radius_middle", v)?;
    }
    if let Some(g) = grid {
        d.set_item(
            "zncc_self_similarity_radius_grid",
            grid_array(g).into_pyarray(py),
        )?;
    }
    if let Some(g) = ellipse_grid {
        d.set_item(
            "zncc_self_similarity_ellipse_grid",
            ellipse_grid_to_dict(py, g)?,
        )?;
    }
    if let Some(s) = surface {
        d.set_item(
            "zncc_self_similarity_surface",
            surface_array(s).into_pyarray(py),
        )?;
    }
    Ok(())
}

/// The dict form of one observation, with each stage's measurements under its
/// own key and absent where that stage has not run.
fn observation_to_dict<'py>(py: Python<'py>, o: &Observation) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("image", o.image)?;
    d.set_item("provenance", provenance_to_dict(py, o.provenance)?)?;
    d.set_item("verdict", o.verdict.to_string())?;
    d.set_item("pinned", o.pinned)?;
    if let Some(m) = &o.cluster {
        let c = PyDict::new(py);
        c.set_item(
            "seed_position",
            PyArray1::from_vec(py, m.seed_position.to_vec()),
        )?;
        c.set_item("seed_shape", shape_array(m.seed_shape).into_pyarray(py))?;
        if let Some(p) = m.position {
            c.set_item("position", PyArray1::from_vec(py, p.to_vec()))?;
        }
        if let Some(s) = m.shape {
            c.set_item("shape", shape_array(s).into_pyarray(py))?;
        }
        if let Some(v) = m.zncc {
            c.set_item("zncc", v)?;
        }
        if let Some(v) = m.zncc_middle {
            c.set_item("zncc_middle", v)?;
        }
        if let Some(g) = m.zncc_grid {
            c.set_item("zncc_grid", grid_array(g).into_pyarray(py))?;
        }
        if let Some(v) = m.shift_px {
            c.set_item("shift_px", v)?;
        }
        set_self_similarity(
            py,
            &c,
            m.zncc_self_similarity_radius,
            m.zncc_self_similarity_radius_middle,
            m.zncc_self_similarity_radius_grid,
            m.zncc_self_similarity_ellipse_grid.as_ref(),
            m.zncc_self_similarity_surface.as_deref(),
            m.zncc_self_similarity_tolerance,
            [
                m.zncc_self_similarity_ellipse,
                m.zncc_self_similarity_ellipse_middle,
            ],
        )?;
        if let Some(s) = m.status {
            c.set_item("status", format!("{s:?}"))?;
        }
        d.set_item("cluster", c)?;
    }
    if let Some(m) = &o.track {
        let t = PyDict::new(py);
        if let Some(k) = m.keypoint {
            t.set_item("keypoint", PyArray1::from_vec(py, k.to_vec()))?;
        }
        for (key, value) in [
            // The row's score: its tile against the stored patch bitmap,
            // plain, shown beside the blur-matched one the bars judge; 1 for
            // the row the bitmap is the tile of.
            ("plain_zncc", m.plain_zncc),
            // The same tile read over the middle of the tile only.
            ("plain_zncc_middle", m.plain_zncc_middle),
            // The same two with the bitmap alone blurred to the row's
            // sharpness (the plain ones where it is not blurred), which the
            // bars judge, and the width of that blur in grid px (0 when read
            // plain).
            ("blur_matched_zncc", m.blur_matched_zncc),
            ("blur_matched_zncc_middle", m.blur_matched_zncc_middle),
            ("bitmap_blur_sigma", m.bitmap_blur_sigma),
            // How far the localizer's correlation peak against the reference
            // render sits from the row's keypoint; present exactly when the
            // localizer read the row.
            ("seed_shift_px", m.seed_shift_px),
            ("projection_offset_px", m.projection_offset_px),
            ("reprojection_error", m.reprojection_error),
            ("ray_angle_deg", m.ray_angle_deg),
            // Present exactly when the last fit refused the walk and left this
            // sighting at its seed; the number is how far the peak sat, and
            // `walked_plain_zncc` and `walked_blur_matched_zncc` the tile
            // there scored against the stored bitmap.
            ("walked_px", m.walked_px),
            ("walked_plain_zncc", m.walked_plain_zncc),
            ("walked_plain_zncc_middle", m.walked_plain_zncc_middle),
            ("walked_blur_matched_zncc", m.walked_blur_matched_zncc),
            (
                "walked_blur_matched_zncc_middle",
                m.walked_blur_matched_zncc_middle,
            ),
            // The reference view's per-view readings: the angle the view sees
            // the patch at and the direction it leans, how much of the tile
            // has data and how much of the photograph under it is clipped, and
            // how well it agrees with the other `in` rows.
            ("viewing_angle_deg", m.viewing_angle_deg),
            ("tilt_direction_deg", m.tilt_direction_deg),
            ("coverage", m.coverage),
            ("clipped_share", m.clipped_share),
            ("pair_zncc", m.pair_zncc),
            ("cell_deficit", m.cell_deficit),
        ] {
            if let Some(value) = value {
                t.set_item(key, value)?;
            }
        }
        if let Some(sharper) = m.sharper_than_bitmap {
            t.set_item("sharper_than_bitmap", sharper)?;
        }
        // Present exactly when the last fit took the keypoint the step
        // through the track's measured surface held at its reach.
        if m.clamped_at_reach {
            t.set_item("clamped_at_reach", true)?;
        }
        // What the reference-view rule decided about the row: picked, or its
        // cost over the pick's and the term that adds most to it, or why the
        // rule left it out.
        if let Some(standing) = m.reference_view {
            let r = PyDict::new(py);
            r.set_item("is_reference", standing.is_reference())?;
            let cost = standing.cost.ok();
            r.set_item("cost", cost.map(|c| c.cost))?;
            r.set_item("cost_ratio", standing.cost_ratio())?;
            let terms = match cost {
                Some(c) => {
                    let d = PyDict::new(py);
                    d.set_item("radius", c.radius)?;
                    d.set_item("radius_read", c.radius_read)?;
                    d.set_item("capped_radius", c.capped_radius)?;
                    d.set_item("angle", c.angle)?;
                    d.set_item("agreement", c.agreement)?;
                    d.set_item("cells", c.cells)?;
                    d.set_item("coverage", c.coverage)?;
                    d.set_item("clipped", c.clipped)?;
                    d.set_item("clipped_allowance", c.clipped_allowance)?;
                    Some(d)
                }
                None => None,
            };
            r.set_item("terms", terms)?;
            r.set_item("costliest_term", standing.costliest_term.map(|t| t.name()))?;
            r.set_item("excluded_by", standing.cost.err().map(|e| e.name()))?;
            t.set_item("reference_view", r)?;
        }
        // The same readings over each ninth of the tile, as `(3, 3)` arrays.
        for (key, grid) in [
            ("plain_zncc_grid", m.plain_zncc_grid),
            ("blur_matched_zncc_grid", m.blur_matched_zncc_grid),
            ("walked_plain_zncc_grid", m.walked_plain_zncc_grid),
            (
                "walked_blur_matched_zncc_grid",
                m.walked_blur_matched_zncc_grid,
            ),
            ("pair_zncc_grid", m.pair_zncc_grid),
        ] {
            if let Some(grid) = grid {
                t.set_item(key, grid_array(grid).into_pyarray(py))?;
            }
        }
        set_self_similarity(
            py,
            &t,
            m.zncc_self_similarity_radius,
            m.zncc_self_similarity_radius_middle,
            m.zncc_self_similarity_radius_grid,
            m.zncc_self_similarity_ellipse_grid.as_ref(),
            m.zncc_self_similarity_surface.as_deref(),
            m.zncc_self_similarity_tolerance,
            [
                m.zncc_self_similarity_ellipse,
                m.zncc_self_similarity_ellipse_middle,
            ],
        )?;
        // The pixel that walk would have reached: `sight_observation` there
        // accepts it.
        if let Some(to) = m.walked_to {
            t.set_item("walked_to", PyArray1::from_vec(py, to.to_vec()))?;
        }
        // Present where the localizer could not read the row, or where there
        // is no score against the bitmap; the sentence is the one the panel
        // shows in its Status cell.
        if let Some(reason) = m.reason {
            t.set_item("reason", reason.to_string())?;
        }
        d.set_item("track", t)?;
    }
    Ok(d)
}

/// A track being worked on: its observations, what has been measured about
/// each, the verdicts, the stage and the origin.
///
/// A plain value. Every step gives back a new one and leaves this object
/// exactly as it was, so a caller that keeps both can go back to the one it
/// had.
#[pyclass(name = "EditableTrack", module = "sfmtool.bench")]
#[derive(Clone)]
pub struct PyEditableTrack {
    pub(crate) inner: Arc<EditableTrack>,
}

#[pymethods]
impl PyEditableTrack {
    /// Which representation the track is in: ``"cluster"`` or ``"track"``.
    #[getter]
    fn stage(&self) -> String {
        self.inner.stage_kind().to_string()
    }

    /// How many observations the track holds.
    #[getter]
    fn observation_count(&self) -> usize {
        self.inner.observations.len()
    }

    /// ``(in, out)``.
    #[getter]
    fn verdict_counts(&self) -> (usize, usize) {
        self.inner.verdict_counts()
    }

    /// Whether the verdicts were set by the repaint of the :func:`evaluate`
    /// that returned this track, after its readings were taken. An evaluation
    /// of a track for which this is true reads it without repainting. Any step
    /// returns a track for which it is false.
    #[getter]
    fn repainted(&self) -> bool {
        self.inner.repainted()
    }

    /// The indexes of the ``in`` observations, ascending.
    #[getter]
    fn in_observations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        PyArray1::from_vec(
            py,
            self.inner
                .in_observations()
                .into_iter()
                .map(|i| i as u64)
                .collect(),
        )
    }

    /// The point this track was put on the bench from, as
    /// ``{"version": ..., "point": ...}``, or ``None`` for a track that is a
    /// point of its own.
    #[getter]
    fn origin<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.origin {
            None => Ok(None),
            Some(origin) => {
                let d = PyDict::new(py);
                d.set_item("version", origin.version)?;
                d.set_item("point", origin.point)?;
                Ok(Some(d))
            }
        }
    }

    /// Where this track was read from, as
    /// ``{"content_xxh128": ..., "point_index": ..., "world_space_unit":
    /// ...}``, or ``None`` for a track with no source. This is provenance for
    /// a save, not the :attr:`origin`: a loaded track carries its file's
    /// source and no origin.
    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.source {
            None => Ok(None),
            Some(source) => {
                let d = PyDict::new(py);
                d.set_item("content_xxh128", source.content_xxh128.clone())?;
                d.set_item("point_index", source.point_index)?;
                d.set_item("world_space_unit", source.world_space_unit.clone())?;
                Ok(Some(d))
            }
        }
    }

    /// Whether the track's coordinate is a bearing (``w == 0``) rather than a
    /// point.
    ///
    /// The track's own flag and not its patch frame's ``w``: a track put on the
    /// bench from a reconstruction with no patches carries no patch at all, and a
    /// bearing it came from is still a bearing. ``False`` at the cluster stage,
    /// which states no direction.
    #[getter]
    fn at_infinity(&self) -> bool {
        self.inner.track().is_some_and(|p| p.at_infinity)
    }

    /// Where the track's point stands, or ``None`` at the cluster stage, before
    /// anything has triangulated it, **or when the track is at infinity** --
    /// which has no position, and whose coordinate is :attr:`direction`.
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if self.at_infinity() {
            return None;
        }
        let p = self.inner.track()?.position?;
        Some(PyArray1::from_vec(py, vec![p.x, p.y, p.z]))
    }

    /// The unit bearing a track at infinity points along, or ``None`` when the
    /// track is not at infinity.
    ///
    /// The coordinate a `w = 0` row of a `.sfmr` stores: the same three numbers
    /// :attr:`position` would hold for a finite track, under the other rule.
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if !self.at_infinity() {
            return None;
        }
        let p = self.inner.track()?.position?;
        Some(PyArray1::from_vec(py, vec![p.x, p.y, p.z]))
    }

    /// The track's patch, or ``None`` at the cluster stage or before anything
    /// has fitted one.
    ///
    /// A dict of ``center``, ``u_halfvec``, ``v_halfvec`` and ``w`` -- the two
    /// half-vectors being the axes scaled by the half-extents, which is how a
    /// `.sfmr` stores them, and ``w`` being ``1.0`` for a position and ``0.0``
    /// for a bearing, whose ``center`` is a unit direction. The patch covers
    /// ``center + s * u + t * v`` for ``(s, t)`` in ``[-1, 1]^2``, so this is
    /// what :func:`resize_patch`, :func:`resize_patch_to_pixel` and
    /// :func:`spin_patch` are read back through.
    #[getter]
    fn patch_frame<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(patch_frame) = self.inner.track().and_then(|p| p.patch_frame.as_ref()) else {
            return Ok(None);
        };
        let vector = |v: nalgebra::Vector3<f64>| PyArray1::from_vec(py, vec![v.x, v.y, v.z]);
        let d = PyDict::new(py);
        d.set_item("center", vector(patch_frame.center.coords))?;
        d.set_item(
            "u_halfvec",
            vector(patch_frame.u_axis * patch_frame.half_extent[0]),
        )?;
        d.set_item(
            "v_halfvec",
            vector(patch_frame.v_axis * patch_frame.half_extent[1]),
        )?;
        d.set_item("w", patch_frame.w)?;
        Ok(Some(d))
    }

    /// The patch surface a commit of the track writes, in a reconstruction
    /// that holds patch surfaces: the rows of the point it was put on the
    /// bench from, or those :func:`masked_plane_normal` measured, read in the
    /// track's patch as it now stands. ``None`` at the cluster stage and for
    /// a track that carries none.
    ///
    /// A dict of ``patch_surface_status`` (``"unmeasured"`` or
    /// ``"measured"``), ``patch_height_codes_y_x`` (``(R, R)`` ``int8``) and
    /// ``patch_visibility_y_x_bits`` (``(M, ceil(R² / 8))`` ``uint8``, one
    /// packed row per observation of :attr:`observations`, in that order),
    /// coded as a ``.sfmr`` file's patch surface is. The rows are kept with
    /// the patch they were measured in, and a step that moves the patch
    /// moves none of them: read here, they are carried into the patch the
    /// track has now by the rule every edit of a reconstruction follows, so a
    /// patch moved too far from its surface reads unmeasured.
    #[getter]
    fn patch_surface<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(rows) = self.inner.track().and_then(|p| p.patch_surface_in_frame()) else {
            return Ok(None);
        };
        let r = rows.resolution;
        let d = PyDict::new(py);
        d.set_item("patch_surface_status", rows.status.name())?;
        let heights = numpy::ndarray::Array2::from_shape_vec((r, r), rows.height_codes_y_x.clone())
            .map_err(value_err)?;
        d.set_item(
            "patch_height_codes_y_x",
            PyArray2::from_owned_array(py, heights),
        )?;
        let bytes = sfmtool_sfmr_format::visibility_row_bytes(r).unwrap_or(0);
        let mut bits = numpy::ndarray::Array2::<u8>::zeros((self.inner.observations.len(), bytes));
        for (k, observation) in self.inner.observations.iter().enumerate() {
            let row = rows.visibility_row(observation.image);
            bits.row_mut(k)
                .assign(&numpy::ndarray::ArrayView1::from(&row[..]));
        }
        d.set_item(
            "patch_visibility_y_x_bits",
            PyArray2::from_owned_array(py, bits),
        )?;
        Ok(Some(d))
    }

    /// The track's reference observation, the one in use: which observation
    /// the track stage's stored bitmap is the tile of, as an index into
    /// :attr:`observations`, or ``None``: at the cluster stage, for a track
    /// with no bitmap, and for a bitmap that names no observation (a mean of
    /// the views, one stored before the reference observation was recorded,
    /// or the render of an observation since removed from the point).
    ///
    /// The pin of its row holds it: while that row is pinned every render
    /// renders from it, so it can differ from the row the last evaluation's
    /// reference-view rule picked (:attr:`reference_view_observation`). While
    /// the row is unpinned the next render (``evaluate(...,
    /// render_bitmap=True)``, :func:`fit`) moves it to the rule's pick.
    /// A point stored at ``-1`` with a bitmap that names no row reads
    /// ``None`` until the first evaluation that renders where the rule picks a
    /// row, which renders the bitmap from that pick whatever the pins and makes it the reference.
    /// :func:`set_reference` makes a row the reference and pins it, and drops
    /// the bitmap unless the row was the reference already, so this reads
    /// ``None`` until the next render renders the bitmap from that row; the
    /// step's report names the row.
    #[getter]
    fn reference_observation(&self) -> Option<usize> {
        let payload = self.inner.track()?;
        payload.bitmap.as_ref().and(payload.reference)
    }

    /// Whether the track's patch bitmap is one for judging only: rendered by
    /// an evaluation where the ``in`` rows give no bitmap (fewer than two of
    /// them carry a keypoint), from the reference-view rule's pick among
    /// every row with a keypoint, so that the bars still score the rows and a
    /// loosened bar can turn them back ``in``. It names no reference and a
    /// commit does not write it; the first evaluation after two ``in`` rows
    /// carry a keypoint renders the bitmap by the usual rule. ``False`` at the
    /// cluster stage and where the track has no bitmap.
    #[getter]
    fn bitmap_for_judging(&self) -> bool {
        self.inner.track().is_some_and(|p| p.bitmap_for_judging)
    }

    /// Whether the track's patch bitmap is kept only until the next render
    /// replaces it: an unpin handed the reference to the reference-view rule,
    /// whose pick is another row. No row is scored against the bitmap until
    /// that render (``evaluate(..., render_bitmap=True)``, :func:`fit`), and
    /// pinning the reference's row again ends the wait. ``False`` at the
    /// cluster stage and where the track has no bitmap.
    #[getter]
    fn bitmap_pending(&self) -> bool {
        self.inner.bitmap_pending()
    }

    /// The row the last evaluation's reference-view rule picked, as an index
    /// into :attr:`observations` (the row whose ``reference_view`` has
    /// ``is_reference``), or ``None``: at the cluster stage, before an
    /// evaluation, and where the rule picked none.
    #[getter]
    fn reference_view_observation(&self) -> Option<usize> {
        self.inner.reference_view_pick()
    }

    /// Which observation the cluster stage cuts its template around, or
    /// ``None`` at the track stage.
    #[getter]
    fn reference(&self) -> Option<usize> {
        Some(self.inner.cluster()?.reference)
    }

    /// The cluster stage's template half-width in keypoint-frame units, or
    /// ``None`` at the track stage.
    ///
    /// This is the cluster's one scale: every ``seed_shape`` and ``shape`` on
    /// its observations maps one keypoint-frame unit to that image's pixels and
    /// the patch is the square ``[-radius, radius]`` of them, so a sighting's
    /// pixel half-width along a column is ``radius * norm(column)``.
    #[getter]
    fn radius(&self) -> Option<f64> {
        Some(self.inner.cluster()?.radius)
    }

    /// The bars the threshold painting judges against.
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = &self.inner.thresholds;
        let d = PyDict::new(py);
        d.set_item("min_zncc", t.min_zncc)?;
        d.set_item("min_zncc_middle", t.min_zncc_middle)?;
        d.set_item("cluster_min_zncc", t.cluster_min_zncc)?;
        d.set_item("cluster_min_zncc_middle", t.cluster_min_zncc_middle)?;
        d.set_item("max_shift_px", t.max_shift_px)?;
        d.set_item(
            "max_zncc_self_similarity_radius",
            t.max_zncc_self_similarity_radius,
        )?;
        d.set_item("max_projection_error_px", t.max_projection_error_px)?;
        d.set_item(
            "geometry_search_min_relative_zncc",
            t.geometry_search_min_relative_zncc,
        )?;
        d.set_item(
            "geometry_search_min_relative_zncc_long_move",
            t.geometry_search_min_relative_zncc_long_move,
        )?;
        Ok(d)
    }

    /// Every observation as a dict, in the order they were added.
    #[getter]
    fn observations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            self.inner
                .observations
                .iter()
                .map(|o| observation_to_dict(py, o))
                .collect::<PyResult<Vec<_>>>()?,
        )
    }

    /// One observation as a dict, or ``None`` when the index is past the end.
    fn observation<'py>(
        &self,
        py: Python<'py>,
        observation: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.observations.get(observation) {
            None => Ok(None),
            Some(o) => Ok(Some(observation_to_dict(py, o)?)),
        }
    }

    /// A copy of this track whose origin is `point` in version `version`.
    ///
    /// What a caller re-seats a committed track with, so a second commit of it
    /// replaces what the first wrote.
    fn with_origin(&self, version: u64, point: u32) -> Self {
        Self {
            inner: Arc::new(self.inner.with_origin(version, point)),
        }
    }

    fn __repr__(&self) -> String {
        let (inside, out) = self.inner.verdict_counts();
        format!(
            "EditableTrack(stage={}, {inside} in, {out} out)",
            self.inner.stage_kind()
        )
    }
}

/// The things being worked on beside one reconstruction, in the order they were
/// put there.
///
/// The bench is only its list: which item a script is working on is the
/// script's to hold, and a step that puts an item on returns the label it took.
///
/// A plain value: every operation returns the next bench and leaves this object
/// as it was. Items the operation did not touch are shared, not copied.
#[pyclass(name = "Bench", module = "sfmtool.bench")]
#[derive(Clone, Default)]
pub struct PyBench {
    pub(crate) inner: Bench,
}

impl PyBench {
    /// The wrapper around a core bench.
    fn wrap(inner: Bench) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBench {
    /// A bench with nothing on it.
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Every label, in the order the items were put on.
    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels().map(str::to_string).collect()
    }

    /// The ID of the item called `label`, as an ``int``, or ``None`` when
    /// nothing is.
    ///
    /// The ID stays the same across :meth:`rename` and :meth:`replace`, and a
    /// put gives a new item an ID no other item in the process has had, so it
    /// names an item where its label would change.
    fn id(&self, label: &str) -> Option<u64> {
        self.inner.id(label).map(|id| id.get())
    }

    /// The track called `label`, or ``None`` when nothing is or the item is
    /// of another kind.
    fn track(&self, label: &str) -> Option<PyEditableTrack> {
        self.inner.track(label).map(|t| PyEditableTrack {
            inner: Arc::clone(t),
        })
    }

    /// The measurement called `label`, or ``None`` when nothing is or the
    /// item is of another kind.
    fn measurement(&self, label: &str) -> Option<measurement::PyEditableMeasurement> {
        self.inner
            .measurement(label)
            .map(|m| measurement::PyEditableMeasurement {
                inner: Arc::clone(m),
            })
    }

    /// The annotation called `label`, or ``None`` when nothing is or the
    /// item is of another kind.
    fn annotation(&self, label: &str) -> Option<annotation::PyEditableAnnotation> {
        self.inner
            .annotation(label)
            .map(|a| annotation::PyEditableAnnotation {
                inner: Arc::clone(a),
            })
    }

    /// The kind of the item called `label`, ``"track"``, ``"measurement"``
    /// or ``"annotation"``, or ``None`` when nothing is called that.
    fn kind(&self, label: &str) -> Option<String> {
        self.inner.get(label).map(|item| item.kind().to_string())
    }

    /// Put `item`, an :class:`EditableTrack`, an :class:`EditableMeasurement`
    /// or an :class:`EditableAnnotation`, back in the place of the item
    /// called `label`, leaving the order, the label and the ID as they were.
    ///
    /// How a step on one item is installed: the step gives back a value, and
    /// this is what puts that value on the bench.
    fn replace(&self, label: &str, item: &Bound<'_, PyAny>) -> PyResult<Self> {
        let item = if let Ok(track) = item.extract::<PyRef<'_, PyEditableTrack>>() {
            BenchItem::Track(Arc::clone(&track.inner))
        } else if let Ok(m) = item.extract::<PyRef<'_, measurement::PyEditableMeasurement>>() {
            BenchItem::Measurement(Arc::clone(&m.inner))
        } else if let Ok(a) = item.extract::<PyRef<'_, annotation::PyEditableAnnotation>>() {
            BenchItem::Annotation(Arc::clone(&a.inner))
        } else {
            return Err(PyValueError::new_err(
                "an item on the bench is an EditableTrack, an EditableMeasurement or an \
                 EditableAnnotation",
            ));
        };
        self.inner
            .replace(label, item)
            .map(Self::wrap)
            .map_err(value_err)
    }

    /// Take the item called `label` off the bench, every other item keeping its
    /// place. Its label is then free to be minted again.
    fn discard(&self, label: &str) -> PyResult<Self> {
        self.inner.discard(label).map(Self::wrap).map_err(value_err)
    }

    /// Rename the item called `label` to `to`.
    fn rename(&self, label: &str, to: &str) -> PyResult<Self> {
        self.inner
            .rename(label, to)
            .map(Self::wrap)
            .map_err(value_err)
    }

    fn __repr__(&self) -> String {
        format!("Bench({} items)", self.inner.len())
    }
}

/// Put the point at `point` on the bench as a track-stage editable track.
///
/// The track arrives with the point's own patch frame, bitmap and keypoints, its
/// origin set to that point, and every observation ``in`` and pinned, so an
/// :func:`evaluate` leaves those verdicts alone until :func:`unpin_verdict`
/// hands them to the bars. The measurements are
/// carried from what the record stores and nothing is recomputed, so putting a
/// track on the bench and doing nothing shows the numbers the reconstruction
/// already holds.
///
/// `label` is what the track is put on the bench under, before any collision
/// suffix; the viewer passes the point's portable id. With none, the
/// label is ``pt3d_<hash>_<index>`` over the base's own content hash for a point
/// that is a row of it, and ``point_<index>`` for one an edit added.
/// `version` is the version serial the origin records, which is the caller's own
/// numbering and is not interpreted here.
///
/// Returns ``(Bench, EditableTrack)``. A ``sift_files`` reconstruction is put on
/// the bench like any other -- inspecting a track is allowed everywhere -- and
/// it is :func:`commit` that refuses to write one back.
#[pyfunction]
#[pyo3(signature = (bench, edited, point, *, version = 0, label = None))]
fn create_track(
    bench: &PyBench,
    edited: &PyEditedReconstruction,
    point: u32,
    version: u64,
    label: Option<String>,
) -> PyResult<(PyBench, PyEditableTrack)> {
    let (next, report) = core_create_track(
        &bench.inner,
        &edited.inner,
        point,
        &CreateTrackOptions { version, label },
    )
    .map_err(value_err)?;
    let track = PyEditableTrack {
        inner: Arc::clone(next.track(&report.label).expect("just put on")),
    };
    Ok((PyBench::wrap(next), track))
}

/// Put a new cluster-stage track on the bench with one observation in `image`.
///
/// `image_stem` is what the label is minted from: a hand-placed seed is labelled
/// ``<stem>@<x>,<y>`` and a ``.sift`` feature ``<stem>#<feature>``. Either
/// `radius_px` (an isotropic seed around a pixel nobody detected, in
/// source-image pixels from the pixel to the patch's edge) or `shape` (a
/// ``2x2`` affine shape, the map from the detector's canonical **keypoint
/// frame** onto this image's pixels) says how large the patch is. A shape is
/// read over the square ``[-radius, radius]`` of keypoint-frame units, where
/// ``radius`` is the new track's :attr:`EditableTrack.radius`, so a
/// `radius_px` becomes the shape ``radius_px / radius`` times the identity.
///
/// The template is left uncut: cutting it reads the reference's pixels, and this
/// step reads no photograph. Returns ``(Bench, EditableTrack)``.
#[pyfunction]
#[pyo3(signature = (bench, image, image_stem, pixel, *, radius_px = None, shape = None, feature = None))]
fn create_cluster(
    bench: &PyBench,
    image: u32,
    image_stem: &str,
    pixel: [f64; 2],
    radius_px: Option<f64>,
    shape: Option<[[f64; 2]; 2]>,
    feature: Option<u32>,
) -> PyResult<(PyBench, PyEditableTrack)> {
    let shape = match (shape, radius_px) {
        (Some(shape), _) => shape,
        (None, Some(r)) => ClusterSeed::shape_from_radius_px(r),
        (None, None) => {
            return Err(PyValueError::new_err(
                "a cluster seed needs a 'radius_px' or a 2x2 'shape': nothing in a \
                 pixel says how large the patch around it is",
            ))
        }
    };
    let seed = ClusterSeed {
        image,
        image_stem: image_stem.to_string(),
        pixel,
        shape,
        feature,
        label: None,
    };
    let (next, report) = core_create_cluster(&bench.inner, &seed).map_err(value_err)?;
    let track = PyEditableTrack {
        inner: Arc::clone(next.track(&report.label).expect("just put on")),
    };
    Ok((PyBench::wrap(next), track))
}

/// Add an observation to `track`.
///
/// It joins ``out`` and unpinned: nothing has measured it yet, and the first
/// :func:`evaluate` that does turns it ``in`` when it clears the thresholds,
/// as every evaluation sets each unpinned verdict to what the bars propose. A
/// second observation in an image the track already holds is allowed and
/// is scored like any other; what it cannot do is be turned ``in`` while the
/// other is.
///
/// At the track stage `pixel` is also the observation's keypoint, so an
/// evaluation measures it there and, once it is ``in``, a commit writes it
/// without a fit. At the cluster stage it is a seed alone.
///
/// `shape` is in the cluster stage's own convention (keypoint-frame units to
/// pixels, over ``[-radius, radius]``) and defaults to the reference
/// observation's own, so a pixel gesture on a track that already has a scale
/// needs no radius. `provenance` is one of
/// ``origin``, ``descriptor`` (with `feature`), ``search`` (with `inliers`),
/// ``sweep``, ``pixel`` or ``point`` (with `point`, which a commit then
/// absorbs).
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
#[pyo3(signature = (track, image, pixel, *, shape = None, provenance = "pixel", feature = None,
                    inliers = None, point = None))]
#[allow(clippy::too_many_arguments)]
fn add_observation(
    py: Python<'_>,
    track: &PyEditableTrack,
    image: u32,
    pixel: [f64; 2],
    shape: Option<[[f64; 2]; 2]>,
    provenance: &str,
    feature: Option<u32>,
    inliers: Option<u32>,
    point: Option<u32>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let seed = ObservationSeed {
        image,
        pixel,
        shape,
        provenance: parse_provenance(provenance, feature, inliers, point)?,
    };
    let (next, report) = core_add_observation(&track.inner, &seed).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("image", report.image)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Set the verdict of one observation, by hand.
///
/// The verdict is pinned by this, so neither :func:`apply_thresholds` nor an
/// :func:`evaluate` moves it. Turning an observation ``in`` is refused when another ``in`` observation
/// already holds its image, because a track observes an image once.
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
fn set_verdict(
    py: Python<'_>,
    track: &PyEditableTrack,
    observation: usize,
    verdict: &str,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) =
        core_set_verdict(&track.inner, observation, parse_verdict(verdict)?).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("was", report.was.to_string())?;
    d.set_item("is", report.is.to_string())?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// The observations a pin or an unpin names: one index, a list of them, or
/// ``"all"``.
fn verdict_targets(track: &EditableTrack, observations: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(word) = observations.extract::<String>() {
        if word == "all" {
            return Ok((0..track.observations.len()).collect());
        }
        return Err(PyValueError::new_err(format!(
            "unknown observations: {word:?} (expected an index, a list of indices, or \"all\")"
        )));
    }
    if let Ok(index) = observations.extract::<usize>() {
        return Ok(vec![index]);
    }
    observations.extract::<Vec<usize>>().map_err(|_| {
        PyValueError::new_err(
            "observations must be an index, a list of indices, or \"all\"".to_string(),
        )
    })
}

/// Hand the verdicts of `observations` back to the thresholds, in one step:
/// clear the pins :func:`set_verdict` set, and let the bars decide the rows
/// together, as :func:`apply_thresholds` does -- best score first, one ``in``
/// per image. An observation nothing has measured keeps its verdict until an
/// evaluation measures it.
///
/// `observations` is one index, a list of indices, or ``"all"`` for every
/// observation of the track. When none of them is pinned nothing changes and
/// the report says ``changed: False``.
///
/// Returns ``(EditableTrack, report)``. The report carries ``unpinned`` (how
/// many pins were cleared), ``turned_in``, ``turned_out``, ``bitmap_pending``
/// and ``changed``. ``bitmap_pending`` is true in two cases: the unpin handed
/// the reference to the rule's pick on another row, so every row's score was
/// cleared and the bitmap kept until the render replaces it (each row's
/// ``reason`` says so, and ``evaluate(..., render_bitmap=False)`` scores no
/// row against it); or the repaint turned the reference row ``out``, which
/// drops the bitmap with every score against it. Either way the bars judged
/// nothing, and ``evaluate(..., render_bitmap=True)`` renders, scores and
/// judges.
/// Raises ``ValueError`` for an index past the end.
#[pyfunction]
fn unpin_verdict(
    py: Python<'_>,
    track: &PyEditableTrack,
    observations: &Bound<'_, PyAny>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let targets = verdict_targets(&track.inner, observations)?;
    let (next, report) = core_unpin_verdicts(&track.inner, &targets).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("unpinned", report.unpinned)?;
    d.set_item("turned_in", report.turned_in)?;
    d.set_item("turned_out", report.turned_out)?;
    d.set_item("bitmap_pending", report.bitmap_pending)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Pin the verdicts of `observations` as they stand, in one step: each named
/// observation that is not pinned becomes pinned and keeps its verdict, so
/// :func:`apply_thresholds` and :func:`evaluate` leave it where it is. The
/// inverse of :func:`unpin_verdict`.
///
/// `observations` is one index, a list of indices, or ``"all"`` for every
/// observation of the track. When every one of them is pinned already nothing
/// changes and the report says ``changed: False``.
///
/// Returns ``(EditableTrack, report)``. The report carries ``pinned`` (how
/// many pins were set) and ``changed``. Raises ``ValueError`` for an index past
/// the end.
#[pyfunction]
fn pin_verdict(
    py: Python<'_>,
    track: &PyEditableTrack,
    observations: &Bound<'_, PyAny>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let targets = verdict_targets(&track.inner, observations)?;
    let (next, report) = core_pin_verdicts(&track.inner, &targets).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("pinned", report.pinned)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Make ``observation`` the track's reference observation, the row its patch
/// bitmap is rendered from, and pin it: *Set as reference* on a row of Track
/// View.
///
/// The row's pin then holds the reference: every render renders the bitmap
/// from it, whichever row the reference-view rule picks, until the row is
/// unpinned, deleted, split off or turned ``out``. The bitmap the track
/// carries is dropped unless the row was the reference already, and the next
/// render (``evaluate(..., render_bitmap=True)`` or :func:`fit`) renders it
/// from the row and scores every row against it. Pinning a row by itself
/// (:func:`pin_verdict`) does not make it the reference.
///
/// Returns ``(EditableTrack, report)``. The report carries ``observation``,
/// ``was`` (the reference before, or ``None``) and ``changed``. Raises
/// ``ValueError`` at the cluster stage, for an index past the end, for an
/// ``out`` row, and for a row with no keypoint.
#[pyfunction]
fn set_reference(
    py: Python<'_>,
    track: &PyEditableTrack,
    observation: usize,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) = core_set_reference(&track.inner, observation).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("was", report.was)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Slide the track's patch across its own plane until ``observation``'s
/// sighting sits under ``pixel`` in that observation's photograph.
///
/// This moves the **patch**, not one sighting: a track-stage track has one
/// patch and every observation is a view of it, so the centre moves in-plane,
/// the half-vectors and the normal are kept, and every observation's keypoint
/// is carried in 3D. A keypoint marks where its photograph sees the patch's
/// centre, so that photograph sees the patch slid onto the
/// keypoint's ray; that slid centre moves with the patch and is projected
/// again. A sighting never localized takes the projection of the
/// moved centre. Nothing is pinned -- a
/// translation says where the patch is, not whether a sighting belongs to it --
/// and the measurements and the bitmap go, because all of them were read at a
/// place the patch has left. A sighting the moved centre no longer projects
/// into is left with no keypoint and ``NoProjection`` as its reason.
///
/// The pointer is read against the patch slid onto that observation's
/// keypoint's ray, the outline drawn there, so that sighting lands under
/// ``pixel``.
/// :func:`sight_observation` is the step for **one** keypoint.
///
/// A pixel off the photograph names no place on it, so it is brought to the
/// nearest pixel of ``[0, width) x [0, height)`` before anything is moved; the
/// report says whether it had to be. A centre that ends within a millionth of
/// the patch's own half-length of where it started did not move, and the track
/// comes back as it was.
///
/// ``masked_plane_fit`` is :func:`translate_patch`'s. Where ``observation``
/// is ``in``, in an image of that fit and has a keypoint, the place the cell
/// positions are read at is ``pixel`` in its photograph: that sighting still
/// lands under ``pixel``, and the fit's other views, its reference among
/// them, are placed from it. Through an ``out`` observation, one in no image
/// of the fit and one with no keypoint, the place is named as
/// :func:`translate_patch` names it, and that sighting is carried onto
/// ``pixel``. Where no observation can name the place, the positions place
/// nothing, as in :func:`translate_patch`.
///
/// Returns ``(EditableTrack, report)`` carrying ``observation``, ``image``,
/// ``pixel`` (where that observation's sighting now sits), ``center``, ``moved``,
/// ``placed``, ``changed``, ``clamped``, ``clamped_from``, ``from_cells``,
/// ``cell_positions``, ``cell_positions_reason`` and ``naming``, the last
/// four as :func:`translate_patch` reports them.
#[pyfunction]
#[pyo3(signature = (track, edited, observation, pixel, *, masked_plane_fit = None))]
fn translate_patch_to_pixel(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    observation: usize,
    pixel: [f64; 2],
    masked_plane_fit: Option<&Bound<'_, PyDict>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let cells = masked_plane_fit.map(CellPositions::parse).transpose()?;
    let (next, report) = core_translate_patch_to_pixel(
        &track.inner,
        &edited.inner,
        Viewpoint::Observation(observation),
        pixel,
        cells.as_ref().map(CellPositions::view).as_ref(),
    )
    .map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("image", report.image)?;
    d.set_item("pixel", report.pixel)?;
    d.set_item(
        "center",
        PyArray1::from_vec(py, vec![report.center.x, report.center.y, report.center.z]),
    )?;
    d.set_item("moved", report.moved)?;
    d.set_item("placed", report.placed)?;
    d.set_item("changed", report.changed)?;
    d.set_item("clamped", report.clamped_from.is_some())?;
    d.set_item("clamped_from", report.clamped_from)?;
    set_cell_positions_use(
        py,
        &d,
        report.from_cells,
        report.cell_positions,
        report.naming,
    )?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Move the patch of a track-stage `track` by ``by``, read on the patch's
/// **own orthonormal axes** ``[u, v, n]`` in scene units.
///
/// ``u`` and ``v`` slide it across its own plane and ``n`` moves it along its
/// outward normal, the one direction no photograph can name; a mixed ``by``
/// does both. Every keypoint is carried in 3D: the point its ray meets the
/// plane moves by the displacement and is projected again. A sighting never
/// localized takes the moved centre's projection, and one whose carried point
/// no longer projects is left with no keypoint. The axes, the normal and the size are
/// untouched and nothing is pinned.
///
/// ``masked_plane_fit`` is the ``estimate`` dict of a
/// :func:`masked_plane_normal` call on this track, or on one beside it, that
/// was given ``report_cell_positions=True``, or ``None``. With it, each
/// observation in an image of that fit is placed where its photograph shows
/// the place the patch moved to, read from the fit's cell positions, in
/// place of its carried keypoint: the place is the pixel that the keypoint
/// of the ``in`` observation in the fit's reference's image is carried to,
/// and every other observation in an image of the fit with an answer there
/// takes it, so the placed keypoints are only as right as that carried
/// keypoint. Where the track has no ``in`` observation in the reference's
/// image, or that observation has no keypoint or the move leaves it with
/// none, another view of the fit names the place: of the ``in``
/// observations in images of the fit with a keypoint the move carries, the
/// one whose direction from the patch's centre to its camera is nearest the
/// mean of theirs, ties to the earlier observation, which is the rule the
/// fit picks its reference by. The report's ``naming`` says which
/// observation named the place. That naming observation, an observation in
/// no image of the fit
/// and one with no answer (the place is outside the fit's read square, or
/// too few of the view's cells about it are matched) are carried. Carrying
/// is right where the surface is the patch's plane and the poses are right;
/// the positions were measured in the photographs, so they hold where the
/// surface leaves the plane and where a pose is wrong. Nothing else the step
/// does changes. A row of the positions is matched to an observation by its
/// image (``cell_position_images``), so the track's observations may have
/// been reordered, removed, added, moved or fitted since. Positions that
/// cannot be read for the track (its rows are not one of every cell for
/// each of its ``cell_position_images``, those name one image twice, or the
/// track has two ``in`` observations in one of them) place nothing, and the
/// report says why.
/// Only an ``in`` observation's keypoint names the place: where the track
/// has no ``in`` observation in an image of the fit, and where none of
/// those it has there has a keypoint that names it, because it was never
/// localized or because the move leaves it with none,
/// the positions place nothing either, and the report says so. A sighting
/// never localized has the moved centre's projection, which is only as
/// right as its pose. Where the naming observation is not the reference's,
/// the place can have no answer though it is inside the fit's read square,
/// since that view's row has only the cells it matched: every keypoint is
/// then carried and ``from_cells`` is ``0``.
/// A dict with no ``cell_positions``, or one whose ``cell_positions``,
/// ``cell_position_images``, ``cells_per_side`` or ``state`` is missing or
/// not what an estimate holds, raises ``ValueError``.
///
/// Returns ``(EditableTrack, report)`` carrying ``by``, ``center``, ``moved``,
/// ``placed``, ``changed``, ``from_cells`` (how many keypoints were placed
/// from the cell positions), ``cell_positions`` (``"not_given"``,
/// ``"used"`` or ``"ignored"``), ``cell_positions_reason`` (why they
/// were ignored, else ``None``) and ``naming`` (``None`` unless
/// ``cell_positions`` is ``"used"``, else a dict of the ``observation``
/// whose carried keypoint named the place, its ``image``, and
/// ``reference``, ``True`` where that image is the fit's reference's and
/// ``False`` for another view of the fit). Raises ``ValueError`` with the
/// reason when the move is refused -- a cluster, a track with no patch, a
/// ``by`` that is not finite, or a normal part on a bearing.
#[pyfunction]
#[pyo3(signature = (track, edited, by, *, masked_plane_fit = None))]
fn translate_patch(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    by: [f64; 3],
    masked_plane_fit: Option<&Bound<'_, PyDict>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let cells = masked_plane_fit.map(CellPositions::parse).transpose()?;
    let (next, report) = core_translate_patch(
        &track.inner,
        &edited.inner,
        nalgebra::Vector3::new(by[0], by[1], by[2]),
        cells.as_ref().map(CellPositions::view).as_ref(),
    )
    .map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item(
        "by",
        PyArray1::from_vec(py, vec![report.by.x, report.by.y, report.by.z]),
    )?;
    d.set_item(
        "center",
        PyArray1::from_vec(py, vec![report.center.x, report.center.y, report.center.z]),
    )?;
    d.set_item("moved", report.moved)?;
    d.set_item("placed", report.placed)?;
    d.set_item("changed", report.changed)?;
    set_cell_positions_use(
        py,
        &d,
        report.from_cells,
        report.cell_positions,
        report.naming,
    )?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Write what a translation did with the cell positions it was given into
/// its report: `from_cells`, `cell_positions` as a word,
/// `cell_positions_reason`, and `naming`, the observation that named the
/// place, as a dict or `None`.
fn set_cell_positions_use(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    from_cells: usize,
    cell_positions: CellPositionsUse,
    naming: Option<NamingObservation>,
) -> PyResult<()> {
    let (word, why) = match cell_positions {
        CellPositionsUse::NotGiven => ("not_given", None),
        CellPositionsUse::Used => ("used", None),
        CellPositionsUse::Ignored(reason) => ("ignored", Some(reason)),
    };
    d.set_item("from_cells", from_cells)?;
    d.set_item("cell_positions", word)?;
    d.set_item("cell_positions_reason", why)?;
    match naming {
        Some(naming) => {
            let n = PyDict::new(py);
            n.set_item("observation", naming.observation)?;
            n.set_item("image", naming.image)?;
            n.set_item("reference", naming.reference)?;
            d.set_item("naming", n)
        }
        None => d.set_item("naming", py.None()),
    }
}

/// Turn the patch of a track-stage `track` about its centre, by the least
/// rotation, toward the outward ``normal`` named (any non-zero length),
/// stopping ``MAX_TILT_DEG`` from any observation's camera.
///
/// The centre and the half-lengths do not move, so no keypoint moves: a
/// keypoint marks where its photograph sees the centre. A sighting never
/// localized takes the centre's projection. The bitmap and the measurements are
/// dropped, and nothing is pinned.
///
/// Returns ``(EditableTrack, report)`` carrying ``degrees``, ``asked``,
/// ``normal`` (the one the patch now shows), ``stopped`` (``None``, or a dict
/// with the ``observation`` and ``image`` whose cap ended the turn),
/// ``placed`` and ``changed``. Raises ``ValueError`` with the reason when the
/// turn is refused.
#[pyfunction]
fn tilt_patch(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    normal: [f64; 3],
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) = core_tilt_patch(
        &track.inner,
        &edited.inner,
        nalgebra::Vector3::new(normal[0], normal[1], normal[2]),
    )
    .map_err(value_err)?;
    let d = tilt_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// The dict form of one turn's report: ``degrees``, ``asked``, ``normal``,
/// ``stopped`` (``None``, or the ``observation`` and ``image`` whose cap ended
/// the turn), ``placed`` and ``changed``.
fn tilt_report_dict<'py>(py: Python<'py>, report: &TiltReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("degrees", report.degrees)?;
    d.set_item(
        "asked",
        PyArray1::from_vec(py, vec![report.asked.x, report.asked.y, report.asked.z]),
    )?;
    d.set_item(
        "normal",
        PyArray1::from_vec(py, vec![report.normal.x, report.normal.y, report.normal.z]),
    )?;
    match report.stopped {
        Some(stop) => {
            let s = PyDict::new(py);
            s.set_item("observation", stop.observation)?;
            s.set_item("image", stop.image)?;
            d.set_item("stopped", s)?;
        }
        None => d.set_item("stopped", py.None())?,
    }
    d.set_item("placed", report.placed)?;
    d.set_item("changed", report.changed)?;
    Ok(d)
}

/// Put **one** observation's own sighting at ``pixel``, by hand, leaving every
/// other where it is.
///
/// At the track stage this writes the observation's keypoint, which is the pixel
/// a commit writes; at the cluster stage it moves its seed and keeps the shape
/// it is read at. Either way every measurement that was read at the old pixel is
/// dropped -- none of them says anything about the new one -- and the
/// observation is pinned, so :func:`apply_thresholds` leaves its verdict alone.
///
/// :func:`translate_patch_to_pixel` is the step that moves the **patch**, which is what
/// the viewer's dot drag means at the track stage.
///
/// The pixel is brought inside the photograph, and a sighting put back within a
/// thousandth of a pixel of where it sits reports ``changed`` false.
///
/// Returns ``(EditableTrack, report)``, the report carrying ``clamped`` and
/// ``clamped_from`` beside the rest.
#[pyfunction]
fn sight_observation(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    observation: usize,
    pixel: [f64; 2],
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) = core_sight_observation(&track.inner, &edited.inner, observation, pixel)
        .map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("image", report.image)?;
    d.set_item("was", report.was)?;
    d.set_item("pixel", report.pixel)?;
    d.set_item("moved_px", report.moved_px)?;
    d.set_item("changed", report.changed)?;
    d.set_item("clamped", report.clamped_from.is_some())?;
    d.set_item("clamped_from", report.clamped_from)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Resize the track's patch to ``half_length`` on both of its axes, about its
/// own centre.
///
/// One scalar, because a patch is square: the stored half-vector pair has
/// ``|u| == |v|`` and the tile grid is square with it, so a resize that moved
/// one axis alone would stretch the template rather than enlarge it. The centre,
/// the axes' directions and the normal are untouched. The patch bitmap and
/// every track measurement but the keypoints are dropped, because all of them
/// were read over the square as it stood.
///
/// ``moved_edge`` is ``"+u"``, ``"-u"``, ``"+v"``, ``"-v"`` or ``None``, and it
/// is the discriminator for what becomes of the sightings: named, that edge
/// moves and the far one is held, so the centre shifts and every keypoint is
/// carried with it in 3D, as :func:`translate_patch` carries them; omitted,
/// both edges move about a held centre and no keypoint moves. Either way a
/// sighting never localized takes the new centre's projection.
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
#[pyo3(signature = (track, edited, half_length, *, moved_edge = None))]
fn resize_patch(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    half_length: f64,
    moved_edge: Option<&str>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let moved_edge = match moved_edge {
        None => None,
        Some(word) => Some(word.parse::<Edge>().map_err(value_err)?),
    };
    let (next, report) = core_resize_patch(&track.inner, &edited.inner, half_length, moved_edge)
        .map_err(value_err)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        resize_report_dict(py, &report)?,
    ))
}

/// Resize the patch by putting one edge of the outline drawn at ``observation``
/// under ``pixel``, with the **opposite edge left where it is**.
///
/// ``edge`` is ``"+u"``, ``"-u"``, ``"+v"`` or ``"-v"``. At the track stage the
/// pixel is unprojected onto the patch's own plane through that observation's
/// camera, so the edge lands there exactly under any lens; the patch takes the
/// centre the outline had plus the edge's shift, the track's position follows
/// it, and that observation's keypoint is set to the projection of the new
/// centre and pinned. At the cluster stage the same arithmetic runs in that
/// image's pixels over the observation's own affine shape.
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
fn resize_patch_to_pixel(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    observation: usize,
    edge: &str,
    pixel: [f64; 2],
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let edge: Edge = edge.parse().map_err(value_err)?;
    let (next, report) = core_resize_patch_to_pixel(
        &track.inner,
        &edited.inner,
        Viewpoint::Observation(observation),
        edge,
        pixel,
    )
    .map_err(value_err)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        resize_report_dict(py, &report)?,
    ))
}

/// Turn the track's patch by ``angle_rad`` about its own outward normal.
///
/// Both axes are rotated by a rotation whose axis is the normal, so they keep
/// their lengths and the patch keeps its plane and the face it shows: what
/// changes is which way up the square sits. The centre is untouched, so no
/// keypoint moves; a sighting never localized takes the centre's projection
/// through its image's camera in ``edited``, as under every patch step.
///
/// Returns ``(EditableTrack, report)`` with ``degrees`` and ``changed``.
#[pyfunction]
fn spin_patch(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    angle_rad: f64,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) =
        core_spin_patch(&track.inner, &edited.inner, angle_rad).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("degrees", report.degrees)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Give one cluster-stage observation the affine shape ``shape``, by hand.
///
/// The shape is the cluster stage's own convention: the detector's canonical
/// keypoint frame mapped onto this image's pixels, read over ``[-r, r]^2`` at
/// the cluster's radius. The observation is re-seeded where it is already drawn
/// and its refinement is dropped, because those numbers were the refinement's
/// answer about another shape. The verdict is not pinned: a size or a turn is
/// not a ruling on whether the sighting belongs.
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
fn shape_observation(
    py: Python<'_>,
    track: &PyEditableTrack,
    observation: usize,
    shape: [[f64; 2]; 2],
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let (next, report) =
        core_shape_observation(&track.inner, observation, shape).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("image", report.image)?;
    d.set_item("shape", shape_array(report.shape).into_pyarray(py))?;
    d.set_item("half_px", report.half_px)?;
    d.set_item("was_half_px", report.was_half_px)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// What a resize reported, as a dict: the size, what it was, whether anything
/// changed, and -- for the edge form -- the pixel the edge was put under and the
/// pixel that was asked for when that one was off the photograph.
fn resize_report_dict(py: Python<'_>, report: &ResizeReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("image", report.image)?;
    d.set_item("half", report.half)?;
    d.set_item("was", report.was)?;
    d.set_item("changed", report.changed)?;
    d.set_item("clamped", report.clamped_from.is_some())?;
    d.set_item("clamped_from", report.clamped_from)?;
    Ok(d.unbind())
}

/// Paint the proposed verdicts from the stored measurements onto the unpinned
/// observations.
///
/// Each keyword moves one bar and leaves the others where the track has them,
/// so a script can differ from the pipeline's default in one number. An
/// observation nothing has measured at the track's current stage is left where
/// it is: there is no proposal to apply. One ``in`` per image survives the
/// painting -- where several would pass, the best-scoring takes the image.
///
/// ``min_zncc`` and ``min_zncc_middle`` are the track stage's bars, on each
/// row's blur-matched score against the stored patch bitmap
/// (``blur_matched_zncc``, ``blur_matched_zncc_middle``; defaults 0.70 and
/// 0.50); ``cluster_min_zncc`` and ``cluster_min_zncc_middle`` are
/// the cluster stage's, on the achieved template ZNCC. Each stage judges only
/// its own pair. A track-stage row with no score against a bitmap is not
/// judged.
///
/// Returns ``(EditableTrack, report)``.
#[pyfunction]
#[pyo3(signature = (
    track, *, min_zncc = None, max_shift_px = None, max_zncc_self_similarity_radius = None,
    geometry_search_min_relative_zncc = None, min_zncc_middle = None,
    max_projection_error_px = None, cluster_min_zncc = None, cluster_min_zncc_middle = None,
    geometry_search_min_relative_zncc_long_move = None
))]
#[allow(clippy::too_many_arguments)]
fn apply_thresholds(
    py: Python<'_>,
    track: &PyEditableTrack,
    min_zncc: Option<f64>,
    max_shift_px: Option<f64>,
    max_zncc_self_similarity_radius: Option<f64>,
    geometry_search_min_relative_zncc: Option<f64>,
    min_zncc_middle: Option<f64>,
    max_projection_error_px: Option<f64>,
    cluster_min_zncc: Option<f64>,
    cluster_min_zncc_middle: Option<f64>,
    geometry_search_min_relative_zncc_long_move: Option<f64>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let mut seeded = (*track.inner).clone();
    let t = &mut seeded.thresholds;
    for (slot, value) in [
        (&mut t.min_zncc, min_zncc),
        (&mut t.max_shift_px, max_shift_px),
        (
            &mut t.max_zncc_self_similarity_radius,
            max_zncc_self_similarity_radius,
        ),
        (
            &mut t.geometry_search_min_relative_zncc,
            geometry_search_min_relative_zncc,
        ),
        (
            &mut t.geometry_search_min_relative_zncc_long_move,
            geometry_search_min_relative_zncc_long_move,
        ),
        (&mut t.min_zncc_middle, min_zncc_middle),
        (&mut t.max_projection_error_px, max_projection_error_px),
        (&mut t.cluster_min_zncc, cluster_min_zncc),
        (&mut t.cluster_min_zncc_middle, cluster_min_zncc_middle),
    ] {
        if let Some(value) = value {
            *slot = value;
        }
    }
    let (next, report) = core_apply_thresholds(&seeded);
    let d = PyDict::new(py);
    d.set_item("turned_in", report.turned_in)?;
    d.set_item("turned_out", report.turned_out)?;
    d.set_item("pinned", report.pinned)?;
    d.set_item("unmeasured", report.unmeasured)?;
    d.set_item("changed", report.changed)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// The decoded views a photometric step reads, one per image of `edited`.
///
/// `images` is what every patch kernel takes -- a list of ``HxW[xC]`` ``uint8``
/// arrays, one per image of the base, or a prebuilt :class:`ImagePyramidSet` --
/// because registering a patch needs pixels and a reconstruction carries poses
/// and lenses rather than photographs.
pub(crate) fn views_of<'a>(
    posed: &'a PosedViews,
    pyramids: &'a crate::patches::views::PyramidSet,
) -> Vec<ProjectedImage<'a>> {
    posed.views(pyramids.as_slice())
}

/// The dict form of one evaluation's report.
fn evaluate_report_dict<'py>(
    py: Python<'py>,
    report: &EvaluateReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("stage", report.stage.to_string())?;
    d.set_item("measured", report.measured)?;
    d.set_item("unmeasured", report.unmeasured)?;
    d.set_item("scored", report.scored)?;
    d.set_item("turned_in", report.turned_in)?;
    d.set_item("turned_out", report.turned_out)?;
    if let Some(reference) = report.reference {
        d.set_item("reference", reference)?;
    }
    if report.stage == StageKind::Cluster {
        d.set_item("elongated", report.elongated)?;
    }
    d.set_item("at_infinity", report.at_infinity)?;
    if let Some(p) = report.position {
        let key = if report.at_infinity {
            "direction"
        } else {
            "position"
        };
        d.set_item(key, PyArray1::from_vec(py, vec![p.x, p.y, p.z]))?;
    }
    if let Some(condition_number) = report.condition_number {
        d.set_item("condition_number", condition_number)?;
    }
    Ok(d)
}

/// The dict form of one classification: which representation the rays earned,
/// and the numbers behind the call.
fn classification_dict<'py>(
    py: Python<'py>,
    call: &TrackClassification,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("at_infinity", call.at_infinity)?;
    let c = call.coordinate;
    let key = if call.at_infinity {
        "direction"
    } else {
        "position"
    };
    d.set_item(key, PyArray1::from_vec(py, vec![c.x, c.y, c.z]))?;
    d.set_item("reason", call.reason.name())?;
    d.set_item("sigma_px", call.sigma_px)?;
    d.set_item("threshold", call.threshold)?;
    d.set_item("bearing_cost", call.bearing_cost)?;
    d.set_item("depth_score", call.depth_score)?;
    d.set_item("midpoint_bound", call.midpoint_bound)?;
    d.set_item("depth_likelihood_ratio", call.depth_likelihood_ratio)?;
    d.set_item("distance", call.distance)?;
    d.set_item("min_depth", call.min_depth)?;
    d.set_item("num_views", call.num_views)?;
    d.set_item("max_pair_angle_deg", call.max_pair_angle_deg)?;
    d.set_item("text", call.to_string())?;
    Ok(d)
}

/// The dict form of one fit's report, the reading it ended with inside it.
fn fit_report_dict<'py>(py: Python<'py>, report: &FitReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("placed", report.placed)?;
    d.set_item("kept_at_seed", report.kept_at_seed)?;
    d.set_item("clamped_at_reach", report.clamped_at_reach)?;
    let at_infinity = report.classification.is_some_and(|c| c.at_infinity);
    d.set_item("at_infinity", at_infinity)?;
    if let Some(p) = report.position {
        let key = if at_infinity { "direction" } else { "position" };
        d.set_item(key, PyArray1::from_vec(py, vec![p.x, p.y, p.z]))?;
    }
    if let Some(condition_number) = report.condition_number {
        d.set_item("condition_number", condition_number)?;
    }
    if let Some(call) = &report.classification {
        d.set_item("classification", classification_dict(py, call)?)?;
    }
    d.set_item("evaluate", evaluate_report_dict(py, &report.evaluate)?)?;
    Ok(d)
}

/// The reading options a call runs with: the defaults, with the caller's own
/// memory bounds where they named them. The search radius is the track's own
/// ``max_shift_px``.
fn evaluate_options(
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
) -> EvaluateOptions {
    let mut options = EvaluateOptions::default();
    if let Some(max_seed_offset_px) = max_seed_offset_px {
        options.max_seed_offset_px = max_seed_offset_px;
    }
    if let Some(max_cache_bytes) = max_cache_bytes {
        options.max_cache_bytes = max_cache_bytes;
    }
    options
}

/// The fit options a call runs with. The reading the fit ends with takes the
/// same bounds, so a fit and an `evaluate` of its result are stated in one set
/// of terms.
fn fit_options(
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
) -> FitOptions {
    let mut options = FitOptions {
        evaluate: evaluate_options(max_seed_offset_px, max_cache_bytes),
        sigma_px,
        ..FitOptions::default()
    };
    if let Some(threshold) = depth_likelihood_ratio_threshold {
        options.depth_likelihood_ratio_threshold = threshold;
    }
    options
}

/// The stage `word` names.
fn parse_stage(word: &str) -> PyResult<StageKind> {
    match word {
        "cluster" => Ok(StageKind::Cluster),
        "track" => Ok(StageKind::Track),
        other => Err(PyValueError::new_err(format!(
            "unknown stage: {other:?} (expected cluster|track)"
        ))),
    }
}

/// Read `track` as it stands: fill the measurement slots of every observation,
/// whatever its verdict, at the stage it is in, then let the bars decide every
/// unpinned verdict from those readings, and **move nothing else**. The
/// position, the patch frame, the bitmap and every keypoint come back exactly as they
/// went in; each unpinned observation takes the verdict :func:`apply_thresholds`
/// would give it, best score first and one ``in`` per image, and a pinned one
/// keeps its own. An ``out`` observation is scored the way an ``in`` one is.
///
/// A track-stage reading is scored against the ``in`` rows, so when that
/// repaint changes the ``in`` set the track returned says so
/// (:attr:`EditableTrack.repainted`), and an evaluation of that same track
/// reads it again under the new set **without** repainting. Evaluating twice
/// therefore settles the table, and a row the second reading puts out of step
/// with the bars stays as it is until the next step.
///
/// Nothing is dropped. The kernels run with their per-view gates off and the
/// reference observation left where it is, because a gate is a decision and
/// this makes none; an observation that cannot be read at all comes back with a ``reason``
/// sentence instead of a blank row.
///
/// At the **cluster stage** the seeds are an in-memory ``.matches`` cluster and
/// the refinement kernel is run over it: the kernel picks the reference, cuts
/// the template there and warps every other seed onto it, and each observation
/// gets the refined position and shape, the achieved ZNCC, the drift from its
/// seed, its own tile's ZNCC self-similarity
/// radius, and the kernel's ``member_status``. No pose is read.
///
/// At the **track stage** the localizer aligns every observation to the
/// track's reference render from the pixel it already sits at: each gets
/// ``seed_shift_px`` (how far the correlation peak sits from the observation
/// itself, ``0`` on the reference's own row), ``projection_offset_px``
/// (how far the observation sits from the point's projection -- the number
/// that says how far the *point* is off), the reprojection error, the ray
/// angle, and its tile's ZNCC self-similarity radius. Each row's score is
/// its tile against the track's stored patch bitmap, read blur-matched
/// (``blur_matched_zncc``, ``blur_matched_zncc_middle``,
/// ``blur_matched_zncc_grid``), which the bars judge, with the plain readings
/// beside it (``plain_zncc``, ``plain_zncc_middle``, ``plain_zncc_grid``); a
/// track with no bitmap scores no row, and
/// the bars then leave every verdict where it is.
///
/// By default (``render_bitmap=True``) the reading is the viewer's live
/// evaluation: a track with a patch and no bitmap, or whose reference row is
/// unpinned and is not the rule's pick, has its bitmap rendered where the
/// patch stands, moving nothing, every row is scored against it, and the
/// repaint judges those scores. A track whose ``in`` rows give no bitmap
/// (fewer than two carry a keypoint) gets a bitmap for judging
/// (``bitmap_for_judging``), so the bars still score its rows. The render
/// reuses the reading's tile, so it costs about what the reading does.
/// ``render_bitmap=False`` renders nothing: after a step that leaves the
/// bitmap to be rendered (an unpin that reports ``bitmap_pending``,
/// :func:`set_reference`, a patch move) it scores no row, and the bars judge
/// nothing.
///
/// The peak is looked for within the track's ``max_shift_px`` of each
/// observation, in patch-grid px, the bar the shift is judged by; both shifts
/// are in patch-grid px.
///
/// Two bounds keep a wide window from asking for memory the machine does not
/// have -- the window is widened to reach the furthest seed and each view's
/// tile costs the square of it. `max_seed_offset_px` (64 patch-grid px by
/// default) is how far from the point's projection a seed may sit and still be
/// read: past it the row comes back with a ``reason`` naming the bound instead
/// of a score. `max_cache_bytes` (256 MiB by default) is what one round's tiles
/// may take together; a round past it is refused rather than attempted.
///
/// Returns ``(EditableTrack, report)``. The report carries ``stage``,
/// ``measured`` and ``unmeasured`` (the rows the localizer read and did not),
/// ``scored`` (the rows that carry a score against the bitmap, which are the
/// ones the bars judge), and ``turned_in`` and ``turned_out`` for
/// what the repaint moved; ``reference`` at the cluster stage; and
/// ``position`` and ``condition_number`` at the track stage. Raises
/// ``ValueError`` with the reason when the reading is refused.
#[pyfunction]
#[pyo3(signature = (
    track,
    edited,
    images,
    *,
    max_seed_offset_px = None,
    max_cache_bytes = None,
    render_bitmap = true,
))]
fn evaluate(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    render_bitmap: bool,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let options = evaluate_options(max_seed_offset_px, max_cache_bytes);
    let (next, report) = if render_bitmap {
        core_evaluate_rendering_bitmap(
            &track.inner,
            &edited.inner,
            &views,
            &RegionPool::for_kernel_call(),
            &options,
            &FitOptions::default(),
            &Progress::none(),
        )
    } else {
        core_evaluate(
            &track.inner,
            &edited.inner,
            &views,
            &RegionPool::for_kernel_call(),
            &options,
            &Progress::none(),
        )
    }
    .map_err(kernel_err)?;
    let d = evaluate_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Fit `track` at the stage it is in: the step that **moves** it.
///
/// At the **track stage** the patch is localized into every view, refined to
/// sub-pixel, the ``in`` results are re-triangulated, the patch is placed at
/// what they resolve to and the patch bitmap is rendered over them; the
/// keypoints, the coordinate, the patch frame and the bitmap are written. At the
/// **cluster stage** a fit is the refinement, which is what a reading is too: a
/// cluster has no geometry behind it to move.
///
/// **A track-stage fit decides finite versus at infinity afresh.** The rays are
/// put through the point-or-bearing likelihood-ratio test the reconstruction's
/// own reclassification decides with, so a track whose sightings have just
/// given it a depth becomes a point and one whose rays no longer fix one becomes
/// a bearing. ``sigma_px`` is the per-axis pixel noise the rays are weighted by,
/// by default the reconstruction's measured reprojection noise (measured once
/// per loaded reconstruction), and ``depth_likelihood_ratio_threshold`` the bar
/// the depth score, the midpoint bound and the point fit's likelihood ratio are
/// judged against (25.0). A finite track is placed by the plain least-squares
/// point fit started from where it stood, and kept only where that point is in
/// front of every observing camera and no nearer one than the reconstruction's
/// minimum point depth; otherwise it is written as the bearing. The report's
/// ``classification`` carries the numbers and the ``reason`` that settled it.
/// A reconstruction with no observation of a finite point has no noise level
/// to measure, and a fit there without ``sigma_px`` is refused.
///
/// A fit ends by evaluating its own result, so every number in the observations'
/// slots and in the report is that reading's and :func:`evaluate` called after
/// it agrees to the last digit.
///
/// Returns ``(EditableTrack, report)``. The report carries ``placed`` (how many
/// observations the kernels moved), ``kept_at_seed`` (how many the kernels
/// wanted to walk further than ``max_shift_px`` and were left where they were),
/// ``clamped_at_reach`` (how many took the keypoint the step through the
/// track's measured surface held at its reach),
/// ``at_infinity`` with ``position`` or ``direction``, ``condition_number`` and
/// ``classification`` at the track stage, and ``evaluate``: the reading's own
/// report. Raises ``ValueError`` with the reason when the fit is refused -- a
/// track stage with fewer than two ``in`` observations among them, which a
/// reading permits.
#[pyfunction]
#[pyo3(signature = (
    track,
    edited,
    images,
    *,
    max_seed_offset_px = None,
    max_cache_bytes = None,
    sigma_px = None,
    depth_likelihood_ratio_threshold = None,
))]
#[allow(clippy::too_many_arguments)]
fn fit(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (next, report) = core_fit(
        &track.inner,
        &edited.inner,
        &views,
        &RegionPool::for_kernel_call(),
        &fit_options(
            max_seed_offset_px,
            max_cache_bytes,
            sigma_px,
            depth_likelihood_ratio_threshold,
        ),
        &Progress::none(),
    )
    .map_err(kernel_err)?;
    let d = fit_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Put `track` into `stage`, which is ``"cluster"`` or ``"track"``.
///
/// **Up**, cluster to track: the ``in`` observations' refined cluster positions
/// are triangulated, the patch is placed at that position from the reference
/// observation's affine shape at the triangulated depth, and the track-stage
/// fit then runs over it. The cluster-stage measurements are dropped with the
/// stage.
///
/// **Down**, track to cluster: always possible and lossy on purpose. The
/// reference becomes the ``in`` observation with the largest projected patch
/// scale, every observation is re-seeded at its keypoint with the shape the
/// patch projects to there, and the position, the patch frame, the bitmap and the
/// track-stage measurements are dropped.
///
/// Setting the stage a track is already at gives the track back unchanged, with
/// ``changed`` false, and the caller pushes no version for it.
///
/// The upgrade puts the triangulated rays through the same classification, as
/// finite or at infinity, that a fit does, so a cluster whose sightings only
/// ever stated a direction becomes a ``w = 0`` track rather than a point at a
/// depth they never carried. ``sigma_px`` and
/// ``depth_likelihood_ratio_threshold`` are that classification's, exactly as
/// on :func:`fit`.
///
/// Returns ``(EditableTrack, report)``, whose report carries ``from``, ``to``,
/// ``changed``, the upgrade's ``fit`` report (``classification`` inside it) and
/// the downgrade's ``reference``.
#[pyfunction]
#[pyo3(signature = (
    track,
    edited,
    images,
    stage,
    *,
    sigma_px = None,
    depth_likelihood_ratio_threshold = None,
))]
#[allow(clippy::too_many_arguments)]
fn set_stage(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    stage: &str,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let stage = parse_stage(stage)?;
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (next, report) = core_set_stage(
        &track.inner,
        &edited.inner,
        &views,
        &RegionPool::for_kernel_call(),
        stage,
        &fit_options(None, None, sigma_px, depth_likelihood_ratio_threshold),
        &Progress::none(),
    )
    .map_err(kernel_err)?;
    let d = PyDict::new(py);
    d.set_item("from", report.from.to_string())?;
    d.set_item("to", report.to.to_string())?;
    d.set_item("changed", report.changed)?;
    if let Some(fitted) = &report.fit {
        d.set_item("fit", fit_report_dict(py, fitted)?)?;
    }
    if let Some(reference) = report.reference {
        d.set_item("reference", reference)?;
    }
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// Split the observations at `observations` off the track called `label` into a
/// second track beside it on the bench.
///
/// The observations are named explicitly rather than read off the verdicts,
/// because ``out`` says an observation does not belong *here* and cannot say
/// which of two surfaces it belongs to. The moved observations keep their
/// verdicts, their provenance and both stages' measurements; the second track
/// has no origin, so a commit of it creates a point while a commit of the first
/// still replaces the one it came from. An empty list, or every observation, is
/// refused.
///
/// **The second track is a cluster.** The half being taken off is a set of
/// sightings that agree with each other and not with a 3D hypothesis fitted to
/// both, so a track-stage half is put down to the cluster stage through the
/// same downgrade :func:`set_stage` runs -- which is why `edited` is needed:
/// the downgrade projects the patch through each observation's camera.
///
/// Returns ``(Bench, report)``; the report's ``label`` names the second track.
#[pyfunction]
fn split(
    py: Python<'_>,
    bench: &PyBench,
    edited: &PyEditedReconstruction,
    label: &str,
    observations: Vec<usize>,
) -> PyResult<(PyBench, Py<PyDict>)> {
    let (next, report) =
        core_split(&bench.inner, &edited.inner, label, &observations).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("label", report.label)?;
    d.set_item("moved", report.moved)?;
    d.set_item("kept", report.kept)?;
    Ok((PyBench::wrap(next), d.unbind()))
}

/// Put a copy of the item called ``label`` on the bench beside it.
///
/// What a second patch over neighbouring ground is started from: the copy
/// carries the stage and all of its data, every observation with its keypoint,
/// seed, shape, verdict and pin, the measurements, and the thresholds. The one
/// field it does not carry is the **origin**, so a commit of the copy creates a
/// point rather than replacing the one the original came from. Its label is the
/// original's with ``" copy"`` after it, through the bench's own collision
/// rule, and the report's ``label`` is the one the copy took.
///
/// Returns ``(Bench, report)`` with ``label``, ``from`` and
/// ``observation_count``.
#[pyfunction]
fn duplicate(py: Python<'_>, bench: &PyBench, label: &str) -> PyResult<(PyBench, Py<PyDict>)> {
    let (next, report) = core_duplicate(&bench.inner, label).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("label", report.label)?;
    d.set_item("from", report.from)?;
    d.set_item("observation_count", report.observation_count)?;
    Ok((PyBench::wrap(next), d.unbind()))
}

/// Write `track` into `edited` as one point.
///
/// The record is the track's payload plus its ``in`` observations' keypoints.
/// With no origin that resolves the point is appended; with one that does it
/// takes that point's place; and ``in`` observations pulled from other points
/// delete those points, which is what a merge is.
///
/// Nothing here triangulates: the track commits with the position it carries,
/// and a track that carries none refuses naming the evaluation as the step that
/// is missing.
///
/// A commit onto an origin that already holds exactly the record this would
/// write -- every column, exactly -- writes nothing: the value comes back as it
/// stands with ``changed`` false and ``point`` naming that point, and the
/// caller pushes no version for it.
///
/// Returns ``(EditedReconstruction, report)``. The report carries ``point``,
/// the index the written point took; ``changed``, whether anything was
/// written; ``replaced``, the index it took the place of, present only when the
/// track's origin resolved; the ``absorbed`` point indexes;
/// ``observation_count``; ``label``, the sentence a log records; and ``map``,
/// the :class:`PointMap` the commit made -- the write, with the absorbed
/// points' removal chained after it when there was one.
#[pyfunction]
#[pyo3(signature = (edited, track, *, node = "the reconstruction"))]
fn commit(
    py: Python<'_>,
    edited: &PyEditedReconstruction,
    track: &PyEditableTrack,
    node: &str,
) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
    let (next, report) = core_commit(&edited.inner, &track.inner).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("point", report.point)?;
    d.set_item("changed", report.changed)?;
    if let Some(replaced) = report.replaced {
        d.set_item("replaced", replaced)?;
    }
    d.set_item("absorbed", report.absorbed().to_vec().into_pyarray(py))?;
    d.set_item("observation_count", report.observation_count)?;
    d.set_item("label", report.label(node))?;
    d.set_item("map", PyPointMap::wrap(report.map))?;
    Ok((PyEditedReconstruction { inner: next }, d.unbind()))
}

/// Ask a SIFT index which other images hold the patch around one
/// observation, and add each as a candidate.
///
/// This is a **constellation query**, not a lookup of one descriptor: the
/// keypoints inside `radius_px` of the observation are looked up in `forest`,
/// the hits are grouped by image, and an image whose hits agree on one affine
/// warp with at least `min_inliers` of them is a candidate. The warp applied to
/// the observation's own pixel and keypoint-frame shape is the seed the new
/// observation takes, so a candidate arrives at the place and the size the warp
/// says the patch has in that image.
///
/// Args:
///     track: The track to search from.
///     observation: Which of its observations, by position in the list.
///     positions: `(N, 2)` float32 keypoint centres of the **searched image**,
///         in its own `.sift` row order, as
///         :meth:`SiftFile.read_positions_and_shapes` returns them. Nothing
///         here opens a `.sift` file.
///     affine_shapes: `(N, 2, 2)` float32 shapes for those same keypoints.
///     forest: The SIFT index, an open :class:`LazyKdForest`. Its images are
///         matched to the reconstruction's by name, and what it finds in one the
///         reconstruction does not hold is left out.
///     image_names: The names of the reconstruction's images, in its order.
///     radius_px: The constellation's radius around the observation, in that
///         image's pixels.
///     min_inliers: Fewest agreeing correspondences an image needs.
///     Remaining arguments are the constellation query's, as
///     :meth:`LazyKdForest.constellation_query` takes them.
///     edited: The :class:`EditedReconstruction` ``track`` belongs to, given
///         with ``images`` to place the candidates.
///     images: The photographs, one per image of ``edited``, as
///         :func:`search_geometry` takes them. With both, each candidate added
///         to a track that holds a patch is looked for in its photograph, as far
///         as the track's ``max_shift_px`` from the projection of the patch's
///         centre where the warp's place is within that of it, then from the
///         warp's place, and is moved onto the patch. One found from neither
///         keeps the warp's place, which every candidate keeps without the two.
///     progress: A :class:`sfmtool.progress.Progress` the search reports
///         through, in the phases ``query index`` and ``place candidates``,
///         and is cancelled by. The
///         search runs with the GIL released on a thread of its own, so Ctrl+C
///         stops it too, with or without a ``progress``.
///
/// Returns:
///     ``(EditableTrack, report)``. The report carries ``observation``,
///     ``observation_count``, ``image``, ``center``, ``constellation`` (how
///     many keypoints were asked about), ``added``, ``already_in_track``,
///     ``moved`` (how many of the added stand half a texel or more from the
///     warp's place), ``largest_move_px``, ``not_found`` (how many were looked
///     for and not found), ``sentence`` and ``matches``: one dict per found
///     image with its ``image``, ``inliers``, ``correspondences``, ``affine``,
///     ``pixel`` (where the warp puts the observation), ``found`` --
///     ``"added"`` with the index it took, ``"already_in_track"``
///     with the observation that holds the image, or ``"own_image"`` -- and
///     ``placement``: ``None`` where the patch was not looked for, else a dict
///     with ``found``, and where that is true the ``start`` of the search that
///     found it (``"projection"`` or ``"warp"``), the ``pixel`` the candidate
///     stands at and ``moved_px``, its distance from the warp's place.
///
/// Raises:
///     ValueError: the search is refused, with the reason, one of ``edited``
///         and ``images`` is given without the other, ``image_names`` are not
///         the names of the images of ``edited``, or ``k`` is above 1024 or
///         ``iterations`` above 100,000.
///     RuntimeError: a photograph could not be read.
///     InterruptedError: ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (track, observation, positions, affine_shapes, forest, image_names, *,
                    radius_px = DEFAULT_RADIUS_PX, min_inliers = QUERY_DEFAULTS.min_inliers,
                    k = QUERY_DEFAULTS.k, max_leaf_checks = QUERY_DEFAULTS.max_leaf_checks,
                    threshold_px = QUERY_DEFAULTS.threshold_px,
                    iterations = QUERY_DEFAULTS.iterations,
                    min_correspondences = QUERY_DEFAULTS.min_correspondences,
                    one_hit_per_image = QUERY_DEFAULTS.one_hit_per_image,
                    same_image_ratio = QUERY_DEFAULTS.same_image_ratio,
                    max_scale = QUERY_DEFAULTS.max_scale, seed = QUERY_DEFAULTS.seed,
                    edited = None, images = None, progress = None))]
#[allow(clippy::too_many_arguments)]
fn search_descriptors(
    py: Python<'_>,
    track: &PyEditableTrack,
    observation: usize,
    positions: PyReadonlyArray2<'_, f32>,
    affine_shapes: PyReadonlyArray3<'_, f32>,
    forest: &PyLazyKdForest,
    image_names: Vec<String>,
    radius_px: f32,
    min_inliers: usize,
    k: usize,
    max_leaf_checks: usize,
    threshold_px: f64,
    iterations: usize,
    min_correspondences: usize,
    one_hit_per_image: bool,
    same_image_ratio: f32,
    max_scale: f64,
    seed: u64,
    edited: Option<&PyEditedReconstruction>,
    images: Option<&Bound<'_, PyAny>>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let keypoints = read_keypoints(&positions, &affine_shapes)?;
    let rows = SiftIndexRows::new(forest.inner(), &image_names);
    let photographs = match (edited, images) {
        (None, None) => None,
        (Some(edited), Some(images)) => {
            let held = &edited.inner.base.image_set.images;
            if !held.iter().map(|image| &image.name).eq(&image_names) {
                return Err(PyValueError::new_err(
                    "image_names are not the names of the images of edited, in its order",
                ));
            }
            let posed = PosedViews::from_reconstruction(&edited.inner.base);
            let pyramids = resolve_pyramids(&posed, images)?;
            Some((&edited.inner, posed, pyramids))
        }
        _ => {
            return Err(PyValueError::new_err(
                "edited and images go together: the candidates are placed with both or neither",
            ))
        }
    };
    let options = SearchOptions {
        constellation: ConstellationParams {
            k,
            max_leaf_checks,
            threshold_px,
            iterations,
            min_correspondences,
            one_hit_per_image,
            same_image_ratio,
            // Not read: the search writes its own `min_inliers` below into
            // the params it runs the query with.
            min_inliers: QUERY_DEFAULTS.min_inliers,
            max_scale,
            // The search's centre is the observation's own pixel, and the query
            // takes it from the radius it is given, so the default weighted
            // refit needs nothing said here.
            refit: QUERY_DEFAULTS.refit,
            seed,
        },
        radius_px,
        min_inliers,
    };
    let (next, report) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let (grown, report) = core_search_descriptors(
            &track.inner,
            observation,
            &keypoints,
            forest.inner(),
            &rows,
            &options,
            progress,
        )?;
        match &photographs {
            None => Ok((grown, report)),
            Some((edited, posed, pyramids)) => core_place_search_candidates(
                &grown,
                &report,
                edited,
                &views_of(posed, pyramids),
                &RegionPool::for_kernel_call(),
                progress,
            ),
        }
    })?
    .map_err(kernel_err::<SearchError>)?;
    let d = search_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// The searched image's keypoints, from the two arrays a `.sift` read gives.
fn read_keypoints(
    positions: &PyReadonlyArray2<'_, f32>,
    affine_shapes: &PyReadonlyArray3<'_, f32>,
) -> PyResult<ImageKeypoints> {
    let positions = positions.as_array();
    let affine_shapes = affine_shapes.as_array();
    let n = positions.nrows();
    if positions.ncols() != 2 || affine_shapes.shape() != [n, 2, 2] {
        return Err(PyValueError::new_err(format!(
            "positions must be (N, 2) and affine_shapes (N, 2, 2) for N={n}"
        )));
    }
    Ok(ImageKeypoints {
        positions: (0..n)
            .map(|i| [positions[[i, 0]], positions[[i, 1]]])
            .collect(),
        affine_shapes: (0..n)
            .map(|i| {
                [
                    [affine_shapes[[i, 0, 0]], affine_shapes[[i, 0, 1]]],
                    [affine_shapes[[i, 1, 0]], affine_shapes[[i, 1, 1]]],
                ]
            })
            .collect(),
    })
}

/// The dict form of a search report, with one entry per found image.
fn search_report_dict<'py>(py: Python<'py>, report: &SearchReport) -> PyResult<Bound<'py, PyDict>> {
    let matches = PyList::empty(py);
    for found in &report.matches {
        let entry = PyDict::new(py);
        entry.set_item("image", found.image)?;
        entry.set_item("inliers", found.inliers)?;
        entry.set_item("correspondences", found.correspondences)?;
        entry.set_item(
            "affine",
            PyArray1::from_vec(py, found.affine.iter().flatten().copied().collect())
                .reshape([2, 3])?,
        )?;
        entry.set_item("pixel", found.pixel)?;
        match found.found {
            Found::Added { observation } => {
                entry.set_item("found", "added")?;
                entry.set_item("observation", observation)?;
            }
            Found::AlreadyInTrack { observation } => {
                entry.set_item("found", "already_in_track")?;
                entry.set_item("observation", observation)?;
            }
            Found::OwnImage => entry.set_item("found", "own_image")?,
        }
        let placement = found.placement.map(|placement| {
            let d = PyDict::new(py);
            match placement {
                SearchPlacement::Found {
                    start,
                    pixel,
                    moved_px,
                } => {
                    d.set_item("found", true)?;
                    d.set_item("start", start.name())?;
                    d.set_item("pixel", pixel)?;
                    d.set_item("moved_px", moved_px)?;
                }
                SearchPlacement::NotFound => d.set_item("found", false)?,
            }
            Ok::<_, PyErr>(d)
        });
        entry.set_item("placement", placement.transpose()?)?;
        matches.append(entry)?;
    }
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("observation_count", report.observation_count)?;
    d.set_item("image", report.image)?;
    d.set_item("center", report.center)?;
    d.set_item("constellation", report.constellation)?;
    d.set_item("added", report.added())?;
    d.set_item("already_in_track", report.already_in_track())?;
    d.set_item("moved", report.moved())?;
    d.set_item("largest_move_px", report.largest_move_px())?;
    d.set_item("not_found", report.not_found())?;
    d.set_item("sentence", report.to_string())?;
    d.set_item("matches", matches)?;
    Ok(d)
}

/// Grow a track-stage `track` from its geometry: project its patch into every
/// image of `edited`, vet each projected appearance against a reference fused
/// from observation `observation` and the track's ``in`` observations, and
/// append every admitted image the track does not name yet, ``out`` and
/// unpinned.
///
/// This is the single-point form of the view expansion ``sfm embed-patches``
/// runs. A track that carries a measured patch surface, where ``edited`` holds
/// patch surfaces at ``resolution``, is searched through its surface: each
/// image with the visibility bits the track holds for it, and an image the
/// track does not name with every included texel seen.
///
/// Each image is searched for the patch from the projection of its centre, as
/// far as the track's ``max_shift_px`` threshold, and scored where it was
/// found. An image whose best match is on the edge of the search is refused.
/// An admitted image arrives at the place found, seeded with the projected
/// patch as its shape, and ``out`` and unpinned: the next :func:`evaluate` or
/// :func:`fit` judges it. The admission bar is the track's own
/// ``geometry_search_min_relative_zncc`` threshold, as it is in the viewer,
/// and an image in which the patch was found further than half of
/// ``max_shift_px`` from its projection has to clear
/// ``geometry_search_min_relative_zncc_long_move`` as well. The keywords are
/// the view selector's rendering and trust tunables, each defaulting to the
/// selector's own.
///
/// Returns ``(EditableTrack, report)``. The report carries ``observation``,
/// ``observation_count``, ``image``, ``reference_views``, ``self_agreement``
/// (``NaN`` when no reference could be built), ``added``,
/// ``already_in_track``, ``moved`` (how many of the added were found half a
/// texel or more from the projection), ``largest_move_px``,
/// ``refused_at_edge``, ``sentence`` and ``matches``: one dict per admitted
/// image with its ``image``, ``zncc``, ``pixel``, ``projection``, ``moved_px``
/// and ``found`` -- ``"added"`` or ``"already_in_track"`` with the observation
/// that goes with it. Raises
/// ``ValueError`` with the reason when the search is refused.
#[pyfunction]
#[pyo3(signature = (
    track,
    observation,
    edited,
    images,
    *,
    resolution = None,
    min_valid_fraction = None,
    min_track_views = None,
    robust_iters = None,
    min_self_agreement = None,
))]
#[allow(clippy::too_many_arguments)]
fn search_geometry(
    py: Python<'_>,
    track: &PyEditableTrack,
    observation: usize,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    resolution: Option<u32>,
    min_valid_fraction: Option<f64>,
    min_track_views: Option<u32>,
    robust_iters: Option<u32>,
    min_self_agreement: Option<f64>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let defaults = ViewSelectParams::default();
    let options = GeometrySearchOptions {
        selection: ViewSelectParams {
            resolution: resolution.unwrap_or(defaults.resolution),
            min_valid_fraction: min_valid_fraction.unwrap_or(defaults.min_valid_fraction),
            min_track_views: min_track_views.unwrap_or(defaults.min_track_views),
            robust_iters: robust_iters.unwrap_or(defaults.robust_iters),
            min_self_agreement: min_self_agreement.unwrap_or(defaults.min_self_agreement),
            ..defaults
        },
    };
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (next, report) = core_search_geometry(
        &track.inner,
        observation,
        &edited.inner,
        &views,
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .map_err(kernel_err)?;
    let d = geometry_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

/// The dict form of a geometry search report, with one entry per admitted image.
fn geometry_report_dict<'py>(
    py: Python<'py>,
    report: &GeometrySearchReport,
) -> PyResult<Bound<'py, PyDict>> {
    let matches = PyList::empty(py);
    for found in &report.matches {
        let entry = PyDict::new(py);
        entry.set_item("image", found.image)?;
        entry.set_item("zncc", found.zncc)?;
        entry.set_item("pixel", found.pixel)?;
        entry.set_item("projection", found.projection)?;
        entry.set_item("moved_px", found.moved_px)?;
        match found.found {
            Found::Added { observation } => {
                entry.set_item("found", "added")?;
                entry.set_item("observation", observation)?;
            }
            Found::AlreadyInTrack { observation } => {
                entry.set_item("found", "already_in_track")?;
                entry.set_item("observation", observation)?;
            }
            Found::OwnImage => entry.set_item("found", "own_image")?,
        }
        matches.append(entry)?;
    }
    let d = PyDict::new(py);
    d.set_item("observation", report.observation)?;
    d.set_item("observation_count", report.observation_count)?;
    d.set_item("image", report.image)?;
    d.set_item("reference_views", report.reference_views)?;
    d.set_item("self_agreement", report.self_agreement)?;
    d.set_item("added", report.added())?;
    d.set_item("already_in_track", report.already_in_track())?;
    d.set_item("moved", report.moved())?;
    d.set_item("largest_move_px", report.largest_move_px())?;
    d.set_item("refused_at_edge", report.refused_at_edge)?;
    d.set_item("sentence", report.to_string())?;
    d.set_item("matches", matches)?;
    Ok(d)
}

/// Register the bench bindings on the `sfmtool.bench` submodule.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBench>()?;
    m.add_class::<PyEditableTrack>()?;
    m.add_function(wrap_pyfunction!(create_track, m)?)?;
    m.add_function(wrap_pyfunction!(create_cluster, m)?)?;
    m.add_function(wrap_pyfunction!(add_observation, m)?)?;
    m.add_function(wrap_pyfunction!(set_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(unpin_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(pin_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(set_reference, m)?)?;
    m.add_function(wrap_pyfunction!(translate_patch_to_pixel, m)?)?;
    m.add_function(wrap_pyfunction!(translate_patch, m)?)?;
    m.add_function(wrap_pyfunction!(tilt_patch, m)?)?;
    m.add_function(wrap_pyfunction!(sight_observation, m)?)?;
    m.add_function(wrap_pyfunction!(resize_patch, m)?)?;
    m.add_function(wrap_pyfunction!(resize_patch_to_pixel, m)?)?;
    m.add_function(wrap_pyfunction!(spin_patch, m)?)?;
    m.add_function(wrap_pyfunction!(shape_observation, m)?)?;
    m.add_function(wrap_pyfunction!(apply_thresholds, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(set_stage, m)?)?;
    m.add_function(wrap_pyfunction!(split, m)?)?;
    m.add_function(wrap_pyfunction!(duplicate, m)?)?;
    m.add_function(wrap_pyfunction!(search_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(search_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(commit, m)?)?;
    far_field::register(m)?;
    fill_surface_gaps::register(m)?;
    layers::register(m)?;
    masked_plane_normal::register(m)?;
    measurement::register(m)?;
    annotation::register(m)?;
    nearby::register(m)?;
    nearby_tracks::register(m)?;
    normal::register(m)?;
    patch_cover::register(m)?;
    patch_file::register(m)?;
    patch_read::register(m)?;
    range::register(m)?;
    refit_points::register(m)?;
    track_at_pixel::register(m)?;
    Ok(())
}
