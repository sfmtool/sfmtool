// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the reconstruction core types: the `SfmrReconstruction`
//! wrapper (with its `clone_with_changes` editor), the `EditedReconstruction`
//! overlay of point edits on a shared base with the `PointMap` its edits report
//! their index effect in, and the `RangeExpr` integer-range parser used for
//! image/frame selection, plus the rule-carrying triangulation of a track set
//! and the per-camera release checks of bundle adjustment, the
//! `DemoScene` that renders a known scene and writes down its reconstruction,
//! and the saving and loading of one point's patch file.

use pyo3::prelude::*;

pub mod add_image_to_tracks;
pub mod bundle_adjust;
pub mod clone;
pub mod demo_scene;
pub mod drop_image_adjustments;
pub mod edited;
pub mod measurement_endpoint;
pub mod measurement_scale;
pub mod patch_file;
pub mod range_expr;
pub mod render_patch_surfaces;
pub mod sfmr_reconstruction;
pub mod switch_camera_model;
pub mod triangulate_points;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<sfmr_reconstruction::PySfmrReconstruction>()?;
    m.add_class::<edited::PyEditedReconstruction>()?;
    m.add_class::<edited::PyPointMap>()?;
    m.add_class::<range_expr::PyRangeExpr>()?;
    m.add_class::<demo_scene::PyDemoScene>()?;
    triangulate_points::register(m)?;
    bundle_adjust::register(m)?;
    Ok(())
}
