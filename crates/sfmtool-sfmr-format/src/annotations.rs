// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The geometric annotations stored in the optional `annotations/` section of
//! a `.sfmr` file, one subdirectory per kind of annotation.
//!
//! An annotation is something a person marked in the photographs. The kinds are
//! **distance**, under `annotations/distance/`, a physical distance between two
//! pixels, whose types are in [`distance`], and **edge**, under
//! `annotations/edge/`, whose types are here: each row is a polyline
//! a person drew in the photographs where a surface creases or ends. A vertex
//! of an edge is a pixel of one image, with the edge's tangent there and two
//! flags that say whether there is a surface to the left of the edge and to
//! its right, and the vertices of one edge may be in different images. The
//! file stores no 3D position. See `specs/formats/sfmr-file-format.md`
//! § "10. Annotations (Optional, version 17+)".

pub(crate) mod distance;

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::label::validate_label_row;
use crate::types::{SfmrCamera, SfmrMetadata};
use distance::{validate_distance_annotations, DistanceAnnotationsData};

/// The largest amount by which the Euclidean length of a stored tangent
/// ([`EdgeAnnotationsData::vertex_tangents_xy`]) may differ from `1`.
///
/// A `float32` vector normalised in `float32` is within a few `10^-7` of unit
/// length, so this accepts every tangent a writer normalised and refuses one
/// that was never normalised.
pub const EDGE_TANGENT_LENGTH_TOLERANCE: f64 = 1e-5;

/// The fewest vertices a stored edge has. An edge of one vertex draws no
/// segment, so it is not stored.
pub const EDGE_MIN_VERTEX_COUNT: usize = 2;

/// One vertex of a stored edge as the file stores it: a pixel of one image,
/// the edge's tangent there and its two side flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeVertex {
    /// The image, by its index into `images/`.
    pub image: u32,
    /// The pixel `(x, y)` in that image (top-left origin, half-pixel centres).
    pub xy: [f32; 2],
    /// The edge's tangent at the vertex, a unit vector in the pixel axes of
    /// [`Self::image`], pointing the way the vertex index increases.
    pub tangent_xy: [f32; 2],
    /// Whether there is a surface to the left of the edge at the vertex: the
    /// side `(ty, -tx)` of the tangent `(tx, ty)`, a driver's left when
    /// driving along the tangent on the image.
    pub surface_left: bool,
    /// Whether there is a surface to the right of the edge at the vertex: the
    /// side `(-ty, tx)` of the tangent `(tx, ty)`.
    pub surface_right: bool,
}

/// One row of [`EdgeAnnotationsData`]: what [`EdgeAnnotationsData::rows`]
/// gives and [`EdgeAnnotationsData::from_rows`] takes.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeAnnotationRow {
    /// The vertices, in the order the polyline is parametrised.
    pub vertices: Vec<EdgeVertex>,
    /// The label ([`validate_stored_label`](crate::validate_stored_label)).
    pub label: String,
}

/// Metadata from `annotations/edge/metadata.json.zst`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeAnnotationsMetadata {
    /// Number of edges (`>= 1`). Must match top-level
    /// `SfmrMetadata::annotation_edge_count`.
    pub annotation_edge_count: u32,
    /// Number of vertices of all the edges together: the sum of
    /// `annotations/edge/vertex_counts`.
    pub edge_vertex_count: u32,
}

/// Edges drawn in the photographs, the edge kind of the `.sfmr`
/// `annotations/` section, stored under `annotations/edge/`.
///
/// `N` edges with `V` vertices in all. The per-vertex columns are flat over
/// the vertices of every edge, edge by edge, each edge's vertices in the
/// order its polyline is parametrised, and [`Self::vertex_counts`] gives the
/// number of each edge's vertices, as `tracks/observation_counts` gives each
/// point's observations. Absent (`None` on [`AnnotationsData::edge`]) when the
/// reconstruction has no edges; when present, there is at least one.
///
/// A vertex's pixel and tangent are `float32`: a pixel for the reason
/// `tracks/keypoints_xy` is, and a tangent because `float32` holds a direction
/// to about `10^-7` of a radian, far finer than a person sets one.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeAnnotationsData {
    /// `(N,)` number of vertices of each edge, each at least
    /// [`EDGE_MIN_VERTEX_COUNT`]. Edge `i`'s vertices are the next
    /// `vertex_counts[i]` rows of the four per-vertex columns.
    ///
    /// On disk `annotations/edge/vertex_counts.{N}.uint32.zst`.
    pub vertex_counts: Array1<u32>,
    /// `(V,)` index into `images/` of the image each vertex's pixel is in,
    /// below `image_count`. An edge has no absent vertex, so no value stands
    /// for one.
    ///
    /// On disk `annotations/edge/image_indexes.{V}.uint32.zst`.
    pub image_indexes: Array1<u32>,
    /// `(V, 2)` pixel `(x, y)` of each vertex in its own image (top-left
    /// origin, half-pixel centres), finite and within
    /// `[0, width) × [0, height)` of that image's camera.
    ///
    /// On disk `annotations/edge/vertices_xy.{V}.2.float32.zst`.
    pub vertices_xy: Array2<f32>,
    /// `(V, 2)` tangent `(tx, ty)` of the edge at each vertex, in the pixel
    /// axes of the vertex's own image, pointing the way the vertex index
    /// increases: finite, and of unit length within
    /// [`EDGE_TANGENT_LENGTH_TOLERANCE`].
    ///
    /// On disk `annotations/edge/vertex_tangents_xy.{V}.2.float32.zst`.
    pub vertex_tangents_xy: Array2<f32>,
    /// `(V, 2)` side flags of each vertex: column `0` is `1` where there is a
    /// surface to the left of the edge at the vertex and `0` where there is
    /// not, and column `1` the same for the right. No other value is allowed,
    /// and at least one of the two is `1`.
    ///
    /// On disk `annotations/edge/vertex_sides_left_right.{V}.2.uint8.zst`.
    pub vertex_sides_left_right: Array2<u8>,
    /// `N` labels, one per edge, each valid by
    /// [`validate_stored_label`](crate::validate_stored_label).
    ///
    /// On disk `annotations/edge/labels.json.zst`.
    pub labels: Vec<String>,
}

impl EdgeAnnotationsData {
    /// Number of edges.
    pub fn len(&self) -> usize {
        self.vertex_counts.len()
    }

    /// Whether this struct holds zero edges (which is invalid on disk; leave
    /// [`AnnotationsData::edge`] `None` instead).
    pub fn is_empty(&self) -> bool {
        self.vertex_counts.is_empty()
    }

    /// Number of vertices of all the edges together: the rows of
    /// [`Self::image_indexes`].
    pub fn vertex_count(&self) -> usize {
        self.image_indexes.len()
    }

    /// Vertex `j` of the flat per-vertex columns, or `None` where one of the
    /// four columns has no row `j`.
    fn vertex(&self, j: usize) -> Option<EdgeVertex> {
        let pair = |a: &Array2<f32>| Some([*a.get((j, 0))?, *a.get((j, 1))?]);
        Some(EdgeVertex {
            image: *self.image_indexes.get(j)?,
            xy: pair(&self.vertices_xy)?,
            tangent_xy: pair(&self.vertex_tangents_xy)?,
            surface_left: *self.vertex_sides_left_right.get((j, 0))? != 0,
            surface_right: *self.vertex_sides_left_right.get((j, 1))? != 0,
        })
    }

    /// Every edge, in stored order, each with its vertices in order.
    ///
    /// Read through `.get`, so a value built by hand whose columns disagree
    /// in length does not panic: an edge has the vertices its count names for
    /// which every per-vertex column has a row, and a missing label reads as
    /// empty. A load refuses such a value, so a row read from a file is read
    /// exactly.
    pub fn rows(&self) -> Vec<EdgeAnnotationRow> {
        let mut next = 0usize;
        self.vertex_counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let end = next.saturating_add(count as usize);
                let vertices = (next..end).map_while(|j| self.vertex(j)).collect();
                next = end;
                EdgeAnnotationRow {
                    vertices,
                    label: self.labels.get(i).cloned().unwrap_or_default(),
                }
            })
            .collect()
    }

    /// The columns that hold `rows`, a flag that is set written as `1`.
    ///
    /// A file holds at least one edge, so for an empty `rows` this gives
    /// columns [`validate_edge_annotations`] refuses; leave
    /// [`AnnotationsData::edge`] `None` instead.
    pub fn from_rows(rows: &[EdgeAnnotationRow]) -> Self {
        let vertices: Vec<&EdgeVertex> = rows.iter().flat_map(|r| &r.vertices).collect();
        let v = vertices.len();
        Self {
            vertex_counts: Array1::from_iter(rows.iter().map(|r| r.vertices.len() as u32)),
            image_indexes: Array1::from_iter(vertices.iter().map(|vertex| vertex.image)),
            vertices_xy: Array2::from_shape_fn((v, 2), |(j, c)| vertices[j].xy[c]),
            vertex_tangents_xy: Array2::from_shape_fn((v, 2), |(j, c)| vertices[j].tangent_xy[c]),
            vertex_sides_left_right: Array2::from_shape_fn((v, 2), |(j, c)| {
                u8::from([vertices[j].surface_left, vertices[j].surface_right][c])
            }),
            labels: rows.iter().map(|r| r.label.clone()).collect(),
        }
    }
}

/// The annotations a `.sfmr` file stores in its optional
/// `annotations/` section, one field per kind of annotation, each stored in
/// the subdirectory of that section named for the kind.
///
/// A kind is `None` when the reconstruction has none of it. The section is
/// present in a file exactly when at least one kind is present; the default
/// value, with every kind `None`, is a reconstruction with no annotations.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnnotationsData {
    /// Physical distances, under `annotations/distance/`.
    pub distance: Option<DistanceAnnotationsData>,
    /// Edges drawn in the photographs, under `annotations/edge/`.
    pub edge: Option<EdgeAnnotationsData>,
}

impl AnnotationsData {
    /// Whether no kind of annotation is present, so a file stores no
    /// `annotations/` section.
    pub fn is_empty(&self) -> bool {
        self.distance.is_none() && self.edge.is_none()
    }

    /// Number of distances, `0` when there are none.
    pub fn annotation_distance_count(&self) -> usize {
        self.distance
            .as_ref()
            .map_or(0, DistanceAnnotationsData::len)
    }

    /// Number of edges, `0` when there are none.
    pub fn annotation_edge_count(&self) -> usize {
        self.edge.as_ref().map_or(0, EdgeAnnotationsData::len)
    }

    /// Number of vertices of all the edges together, `0` when there are no
    /// edges.
    pub fn edge_vertex_count(&self) -> usize {
        self.edge
            .as_ref()
            .map_or(0, EdgeAnnotationsData::vertex_count)
    }

    /// Set each kind's top-level count in `metadata` to what this holds:
    /// `annotation_distance_count` to the number of distances and
    /// `annotation_edge_count` to the number of edges, each `None` when there
    /// are none.
    pub fn set_metadata_counts(&self, metadata: &mut SfmrMetadata) {
        metadata.annotation_distance_count = self.distance.as_ref().map(|d| d.len() as u32);
        metadata.annotation_edge_count = self.edge.as_ref().map(|e| e.len() as u32);
    }
}

/// Validate an [`AnnotationsData`] against the reconstruction's images and
/// cameras: each kind that is present, by its own rules
/// ([`validate_distance_annotations`] for the distance kind,
/// [`validate_edge_annotations`] for the edge kind).
pub fn validate_annotations(
    annotations: &AnnotationsData,
    camera_indexes: &[u32],
    cameras: &[SfmrCamera],
) -> Result<(), String> {
    if let Some(distance) = &annotations.distance {
        validate_distance_annotations(distance, camera_indexes, cameras)?;
    }
    if let Some(edge) = &annotations.edge {
        validate_edge_annotations(edge, camera_indexes, cameras)?;
    }
    Ok(())
}

/// Validate an [`EdgeAnnotationsData`] against the reconstruction's images
/// and cameras.
///
/// Checks that there is at least one edge and that the edge and vertex counts
/// fit in `u32`, that every edge has at least [`EDGE_MIN_VERTEX_COUNT`]
/// vertices, that the per-vertex columns have one row for each vertex the
/// counts name and the labels one per edge, that every label is valid
/// ([`validate_stored_label`](crate::validate_stored_label)), and for every vertex that its image
/// index is below `camera_indexes.len()` with a valid camera index, its
/// `(x, y)` is finite and within `[0, width) × [0, height)` of its image's
/// camera, its tangent is finite and of unit length within
/// [`EDGE_TANGENT_LENGTH_TOLERANCE`], and each of its side flags is `0` or
/// `1` with at least one of them `1`.
///
/// No rule compares a tangent with the neighbouring vertices: a tangent that
/// points against the order of its edge's vertices is valid.
///
/// Read, write and verify all route through this so the three enforce the
/// same rules.
pub fn validate_edge_annotations(
    edges: &EdgeAnnotationsData,
    camera_indexes: &[u32],
    cameras: &[SfmrCamera],
) -> Result<(), String> {
    let n = edges.vertex_counts.len();
    if n == 0 {
        return Err(
            "the edge kind must have at least one edge (leave it None when there are none)".into(),
        );
    }
    if u32::try_from(n).is_err() {
        return Err(format!(
            "annotation edge count {n} exceeds u32::MAX ({})",
            u32::MAX
        ));
    }
    let v = edges
        .vertex_counts
        .iter()
        .try_fold(0u32, |sum, &count| sum.checked_add(count))
        .ok_or_else(|| {
            format!(
                "the sum of annotations/edge/vertex_counts exceeds u32::MAX ({})",
                u32::MAX
            )
        })? as usize;
    if edges.image_indexes.len() != v {
        return Err(format!(
            "annotations/edge/image_indexes len {} != edge_vertex_count {v}, the sum of \
             annotations/edge/vertex_counts",
            edges.image_indexes.len()
        ));
    }
    for (name, shape) in [
        ("vertices_xy", edges.vertices_xy.shape()),
        ("vertex_tangents_xy", edges.vertex_tangents_xy.shape()),
        (
            "vertex_sides_left_right",
            edges.vertex_sides_left_right.shape(),
        ),
    ] {
        if shape != [v, 2] {
            return Err(format!(
                "annotations/edge/{name} shape {shape:?} != [{v}, 2]"
            ));
        }
    }
    if edges.labels.len() != n {
        return Err(format!(
            "annotations/edge/labels len {} != annotation_edge_count {n}",
            edges.labels.len()
        ));
    }

    let image_count = camera_indexes.len();
    let mut row = 0usize;
    for (i, &count) in edges.vertex_counts.iter().enumerate() {
        if (count as usize) < EDGE_MIN_VERTEX_COUNT {
            return Err(format!(
                "annotations/edge/vertex_counts row {i} is {count}, and an edge has at least \
                 {EDGE_MIN_VERTEX_COUNT} vertices"
            ));
        }
        validate_label_row("annotations/edge/labels", i, &edges.labels[i])?;
        for k in 0..count as usize {
            let at = format!("vertex {k} of edge {i} (row {row})");
            let image = edges.image_indexes[row] as usize;
            let cam = *camera_indexes.get(image).ok_or_else(|| {
                format!(
                    "annotations/edge/image_indexes: {at} is in image {image}, which is out of \
                     range for {image_count} images"
                )
            })? as usize;
            let c = cameras.get(cam).ok_or_else(|| {
                format!(
                    "annotations/edge/image_indexes: {at} is in image {image}, whose camera \
                     index {cam} is out of range"
                )
            })?;
            let (x, y) = (edges.vertices_xy[[row, 0]], edges.vertices_xy[[row, 1]]);
            if !x.is_finite() || !y.is_finite() {
                return Err(format!(
                    "annotations/edge/vertices_xy: {at} is not finite: ({x}, {y})"
                ));
            }
            if !(x >= 0.0 && x < c.width as f32 && y >= 0.0 && y < c.height as f32) {
                return Err(format!(
                    "annotations/edge/vertices_xy: {at} = ({x}, {y}) is outside image bounds \
                     [0, {}) x [0, {})",
                    c.width, c.height
                ));
            }
            let (tx, ty) = (
                edges.vertex_tangents_xy[[row, 0]],
                edges.vertex_tangents_xy[[row, 1]],
            );
            if !tx.is_finite() || !ty.is_finite() {
                return Err(format!(
                    "annotations/edge/vertex_tangents_xy: {at} is not finite: ({tx}, {ty})"
                ));
            }
            // The length is taken in `float64`, whose rounding, about
            // `10^-16`, is far below the tolerance it is compared with.
            let length = f64::from(tx).hypot(f64::from(ty));
            if (length - 1.0).abs() > EDGE_TANGENT_LENGTH_TOLERANCE {
                return Err(format!(
                    "annotations/edge/vertex_tangents_xy: {at} = ({tx}, {ty}) has length \
                     {length}, and a tangent is a unit vector (its length differs from 1 by at \
                     most {EDGE_TANGENT_LENGTH_TOLERANCE})"
                ));
            }
            let (left, right) = (
                edges.vertex_sides_left_right[[row, 0]],
                edges.vertex_sides_left_right[[row, 1]],
            );
            if left > 1 || right > 1 {
                return Err(format!(
                    "annotations/edge/vertex_sides_left_right: {at} is ({left}, {right}), and \
                     each side flag is 0 or 1"
                ));
            }
            if left == 0 && right == 0 {
                return Err(format!(
                    "annotations/edge/vertex_sides_left_right: {at} has neither side flag set; \
                     at least one of left and right must be 1"
                ));
            }
            row += 1;
        }
    }
    Ok(())
}
