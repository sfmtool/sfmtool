// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The demo reconstruction with three stored edges, for the tests of the
//! selection, the Scene tree rows and the wire.
//!
//! | # | Label | Vertices, as image and x |
//! |---|---|---|
//! | 0 | `ridge` | image 0 at 10, image 1 at 11, image 3 at 12 |
//! | 1 | `sill` | image 1 at 13, image 2 at 14 |
//! | 2 | `eave` | image 0 at 15, image 0 at 16, image 2 at 17 |
//!
//! Every vertex is at `y = 20`. Deleting image 1 leaves `ridge` two vertices,
//! drops `sill`, which is left with one, and leaves `eave` as it is.

use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, SfmrReconstruction};

/// The tangent every vertex of `ridge` and `eave` stores.
pub(crate) const ALONG_X: [f32; 2] = [1.0, 0.0];

/// The tangent every vertex of `sill` stores, a unit vector as `float32`
/// holds it.
pub(crate) const SLANTED: [f32; 2] = [0.6, 0.8];

fn vertex(image: u32, x: f32, tangent_xy: [f32; 2], sides: (bool, bool)) -> EdgeVertex {
    EdgeVertex {
        image,
        xy: [x, 20.0],
        tangent_xy,
        surface_left: sides.0,
        surface_right: sides.1,
    }
}

/// The three edges of the fixture.
pub(crate) fn edges() -> Vec<EdgeAnnotationRow> {
    vec![
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, 10.0, ALONG_X, (true, false)),
                vertex(1, 11.0, ALONG_X, (true, false)),
                vertex(3, 12.0, ALONG_X, (true, true)),
            ],
            label: "ridge".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(1, 13.0, SLANTED, (false, true)),
                vertex(2, 14.0, SLANTED, (false, true)),
            ],
            label: "sill".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, 15.0, ALONG_X, (true, true)),
                vertex(0, 16.0, ALONG_X, (true, true)),
                vertex(2, 17.0, ALONG_X, (true, true)),
            ],
            label: "eave".into(),
        },
    ]
}

/// `recon` storing the fixture's edges.
pub(crate) fn with_edges(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&edges()));
    recon
}

/// The demo reconstruction, eight images named `image_000.jpg` to
/// `image_007.jpg`, storing the fixture's edges.
pub(crate) fn edged_reconstruction() -> SfmrReconstruction {
    with_edges(SfmrReconstruction::demo(64))
}

/// [`edged_reconstruction`] in a fresh viewer state, as its one node, with
/// its id.
pub(crate) fn edged_state() -> (crate::state::AppState, crate::scene::ReconId) {
    let mut state = crate::state::AppState::new();
    let node = crate::scene::SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        edged_reconstruction(),
    );
    let id = state.append_node(node);
    (state, id)
}

/// [`edged_reconstruction`] with embedded patches, whose bench takes every
/// step: the demo reconstruction keeps its patches in `.sift` files, which
/// makes its bench view-only.
pub(crate) fn editable_edged_reconstruction() -> SfmrReconstruction {
    with_edges(crate::state::edits::tests::embedded_demo(64))
}

/// [`editable_edged_reconstruction`] in a fresh viewer state, as its one
/// node, labelled `edged`, with its id.
pub(crate) fn editable_edged_state() -> (crate::state::AppState, crate::scene::ReconId) {
    let mut state = crate::state::AppState::new();
    let node = crate::scene::SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        editable_edged_reconstruction(),
    );
    let id = state.append_node(node);
    (state, id)
}

/// The edges [`measured_and_edged_state`] stores, in the three images of the
/// measured fixture:
///
/// | # | Label | Vertices, as image and x |
/// |---|---|---|
/// | 0 | `ridge` | image 0 at 10, image 1 at 11, image 2 at 12 |
/// | 1 | `sill` | image 1 at 13, image 2 at 14 |
/// | 2 | `eave` | image 0 at 15, image 0 at 16, image 1 at 17 |
///
/// No measurement of that fixture has an endpoint in image 2, so deleting
/// image 2 keeps every measurement at its row, while it leaves `ridge` two
/// vertices at row 0, drops `sill` and moves `eave` to row 1: the two row
/// maps of that delete differ at rows 1 and 2.
pub(crate) fn edges_in_three_images() -> Vec<EdgeAnnotationRow> {
    vec![
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, 10.0, ALONG_X, (true, false)),
                vertex(1, 11.0, ALONG_X, (true, false)),
                vertex(2, 12.0, ALONG_X, (true, true)),
            ],
            label: "ridge".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(1, 13.0, SLANTED, (false, true)),
                vertex(2, 14.0, SLANTED, (false, true)),
            ],
            label: "sill".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, 15.0, ALONG_X, (true, true)),
                vertex(0, 16.0, ALONG_X, (true, true)),
                vertex(1, 17.0, ALONG_X, (true, true)),
            ],
            label: "eave".into(),
        },
    ]
}

/// The measured fixture ([`crate::annotations::distance::fixture`]), in metres, also
/// storing [`edges_in_three_images`], in a fresh viewer state, as its one
/// node, labelled `measured`, with its id: five distance measurements and
/// three edges in one reconstruction, for the tests of the one selection of
/// both kinds. Its bench takes every step.
pub(crate) fn measured_and_edged_state() -> (crate::state::AppState, crate::scene::ReconId) {
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    recon.image_set.annotations.edge =
        Some(EdgeAnnotationsData::from_rows(&edges_in_three_images()));
    let mut state = crate::state::AppState::new();
    let node = crate::scene::SceneNode::from_path(std::path::Path::new("measured.sfmr"), recon);
    let id = state.append_node(node);
    (state, id)
}

/// How far past its patch's border an extrapolated vertex of [`cliff_state`]
/// is, in patch widths.
pub(crate) const CLIFF_PAST: f64 = 0.05;

/// How far apart the two sides of vertex 1 of [`cliff_state`] are, in metres:
/// along the ray of image 0's camera, at `8 (-sin 0.1, 0, cos 0.1)`, through
/// `(0.22, 0, 0)`, from `z = 0` to `z = -1`.
pub(crate) const CLIFF_APART: f64 = 1.00816;

/// The measured fixture ([`crate::annotations::distance::fixture`]) in metres
/// with its point 1 a metre behind the others, its patch reaching across the
/// right border of point 0's in image 0, and one edge, `cliff`, whose vertices
/// all run up image 0:
///
/// | # | Just past | Flags | Reads |
/// |---|---|---|---|
/// | 0 | the right border of point 0 | left | point 0, extrapolated |
/// | 1 | the right border of point 0 | both | point 1 on the right, which holds the pixel; point 0 on the left, a metre nearer |
/// | 2 | the left border of point 2 | left | nothing; point 2 without the flags |
/// | 3 | the left border of point 2 | both | point 2 on the right, extrapolated; nothing on the left |
pub(crate) fn cliff_state() -> (crate::state::AppState, crate::scene::ReconId) {
    use crate::annotations::distance::fixture::{measured_reconstruction, project};
    use nalgebra::{Point3, Vector3};

    let mut recon = measured_reconstruction(Some("m"));
    recon.image_set.annotations.distance = None;
    let behind = Vector3::new(1.5, 0.0, -1.0);
    recon.point_set.points[1].position = Point3::from(behind);
    let u = recon.point_set.patch_u_halfvec_xyz.as_mut();
    u.expect("the fixture stores patch frames")[[1, 0]] = 1.6;
    for i in 0..2 {
        let [x, y] = project(&recon, i, behind, 1.0);
        let keypoints = recon.point_set.keypoints_xy.as_mut();
        let keypoints = keypoints.expect("the fixture stores keypoints");
        keypoints[[2 + i, 0]] = x;
        keypoints[[2 + i, 1]] = y;
    }
    let half = 0.2 * (1.0 + 2.0 * CLIFF_PAST);
    let at = |x: f64, sides: (bool, bool)| EdgeVertex {
        image: 0,
        xy: project(&recon, 0, Vector3::new(x, 0.0, 0.0), 1.0),
        tangent_xy: [0.0, -1.0],
        surface_left: sides.0,
        surface_right: sides.1,
    };
    let row = EdgeAnnotationRow {
        vertices: vec![
            at(half, (true, false)),
            at(half, (true, true)),
            at(-1.5 - half, (true, false)),
            at(-1.5 - half, (true, true)),
        ],
        label: "cliff".into(),
    };
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[row]));
    let mut state = crate::state::AppState::new();
    let node = crate::scene::SceneNode::from_path(std::path::Path::new("cliff.sfmr"), recon);
    let id = state.append_node(node);
    (state, id)
}
