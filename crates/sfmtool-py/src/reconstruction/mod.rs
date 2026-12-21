// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the reconstruction core types: the `SfmrReconstruction`
//! wrapper (with its `clone_with_changes` editor), the `EditedReconstruction`
//! overlay of point edits on a shared base with the `PointMap` its edits report
//! their index effect in, and the `RangeExpr` integer-range parser used for
//! image/frame selection, plus the rule-carrying triangulation of a track set,
//! the point-subset selection over track arrays, the per-camera release checks
//! of bundle adjustment, the image-table edits (adding images and sorting them
//! by name) and the
//! `DemoScene` that renders a known scene and writes down its reconstruction.

use pyo3::prelude::*;

pub mod add_image_to_tracks;
pub mod add_images;
pub mod bundle_adjust;
pub mod clone;
pub mod demo_scene;
pub mod drop_image_adjustments;
pub mod edited;
pub mod measurement_endpoint;
pub mod measurement_scale;
pub mod point_subset;
pub mod range_expr;
pub mod read_texel_agreement;
pub mod render_patch_surfaces;
pub mod sfmr_reconstruction;
pub mod sort_images;
pub mod switch_camera_model;
pub mod triangulate_points;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<sfmr_reconstruction::PySfmrReconstruction>()?;
    m.add_class::<edited::PyEditedReconstruction>()?;
    m.add_class::<edited::PyPointMap>()?;
    m.add_class::<range_expr::PyRangeExpr>()?;
    m.add_class::<demo_scene::PyDemoScene>()?;
    triangulate_points::register(m)?;
    point_subset::register(m)?;
    bundle_adjust::register(m)?;
    Ok(())
}
