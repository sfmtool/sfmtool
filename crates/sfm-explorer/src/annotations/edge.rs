// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The edges a reconstruction stores, as the viewer reads them: the reference
//! that names one, and the text the Scene tree's rows, Annotation View and the
//! wire print.
//!
//! An edge is a polyline of vertices, each a pixel of one image with the edge's
//! unit tangent there and two side flags. An [`EdgeRef`] names one by its node
//! and its row within the `edge` subdirectory of the file's `annotations/`
//! section. An edge states no quantity, so a row of the tree has no reading.
//! Each of its vertices has a 3D position, read under its side flags, which
//! Annotation View and the wire give ([`reading`]).
//!
//! See `specs/gui/scene-graph.md` ("Annotations group row") and
//! `specs/gui/annotation-view.md`.

use sfmtool_core::{AnnotationsData, EdgeAnnotationRow, SfmrReconstruction, EDGE_MIN_VERTEX_COUNT};

use super::distinct_images;
use crate::scene::ReconId;

#[cfg(test)]
pub(crate) mod fixture;
pub(crate) mod reading;
pub(crate) mod shape;
#[cfg(test)]
mod tests;

/// Core's kind of the bench's editable annotation, which has the edge and not
/// the distance: a distance is put on the bench as an editable measurement, of
/// kind [`sfmtool_core::bench::MeasurementKind`].
pub(crate) use sfmtool_core::bench::AnnotationKind as StoredKind;

/// One edge of one loaded reconstruction: its node, and its row within the
/// edge kind's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct EdgeRef {
    pub(crate) recon: ReconId,
    pub(crate) index: u32,
}

impl EdgeRef {
    /// The edge at row `index` of `recon`.
    pub(crate) fn new(recon: ReconId, index: usize) -> Self {
        Self {
            recon,
            index: index as u32,
        }
    }

    /// Its kind in the file's `annotations/` section.
    pub(crate) fn kind(self) -> StoredKind {
        StoredKind::Edge
    }

    /// The row within its kind's rows.
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }

    /// `Edge #2`: the kind and the row, as the Scene tree's row names it.
    pub(crate) fn title(self) -> String {
        format!("{} #{}", self.kind().title(), self.index)
    }

    /// `edge #2`, the same in the middle of a sentence.
    pub(crate) fn lower_title(self) -> String {
        sfmtool_core::bench::annotation_title(self.kind(), self.index)
    }
}

/// The edges `annotations` holds, in stored order; empty where it holds none.
///
/// A version's annotations are its own where an edit set them, so a caller
/// reads them through `EditedReconstruction::annotations` rather than off the
/// base. The format crate's rows read a value built by hand whose columns
/// disagree in length without a panic.
pub(crate) fn edge_rows(annotations: &AnnotationsData) -> Vec<EdgeAnnotationRow> {
    annotations
        .edge
        .as_ref()
        .map_or_else(Vec::new, |edges| edges.rows())
}

/// `3 vertices in 2 images`, for an edge with one vertex in each of `images`.
pub(crate) fn count_text(images: impl IntoIterator<Item = u32>) -> String {
    let images: Vec<u32> = images.into_iter().collect();
    let vertices = images.len();
    let images = distinct_images(images);
    format!(
        "{vertices} {} in {images} {}",
        if vertices == 1 { "vertex" } else { "vertices" },
        if images == 1 { "image" } else { "images" },
    )
}

/// A vertex's side flags in words: on which sides of the edge there is a
/// surface, left and right being a driver's when driving along the tangent.
pub(crate) fn sides_words(left: bool, right: bool) -> &'static str {
    match (left, right) {
        (true, true) => "surface on the left and right",
        (true, false) => "surface on the left",
        (false, true) => "surface on the right",
        (false, false) => "no surface on either side",
    }
}

/// A Scene tree row's whole text, and that of a link in Annotation View's
/// empty state: `Edge #0  ridge  3 vertices in 2 images`,
/// the label left out where it is empty.
pub(crate) fn row_text(annotation: EdgeRef, row: &EdgeAnnotationRow) -> String {
    let mut text = annotation.title();
    if !row.label.is_empty() {
        text.push_str("  ");
        text.push_str(&row.label);
    }
    format!(
        "{text}  {}",
        count_text(row.vertices.iter().map(|vertex| vertex.image))
    )
}

/// The hover text of an edge item drawn in a view: its label on the bench, its
/// own label, and how many vertices it has in how many images.
pub(crate) fn item_text(label: &str, item: &sfmtool_core::bench::EditableAnnotation) -> String {
    let vertices = item.as_edge().map_or(&[][..], |edge| &edge.vertices);
    format!(
        "{label}  {}  {}",
        item.label,
        count_text(vertices.iter().map(|v| v.image))
    )
}

/// Where the vertices of `annotation` that have a finite position are drawn, in
/// the shared world space, as [`super::distance::world_endpoints`] gives a
/// distance's endpoints. What a Scene tree double-click on the edge's row
/// frames.
pub(crate) fn world_vertices(
    scene: &[crate::scene::SceneNode],
    annotation: EdgeRef,
) -> Vec<nalgebra::Point3<f64>> {
    let Some(node) = crate::scene::node_by_id(scene, annotation.recon) else {
        return Vec::new();
    };
    let readings = node.edge_readings();
    let Some(vertices) = readings.get(annotation.index()) else {
        return Vec::new();
    };
    vertices
        .iter()
        .filter_map(|reading| reading.as_ref().ok()?.position().finite())
        .map(|p| node.transform().apply_to_point(&nalgebra::Point3::from(p)))
        .collect()
}

/// Where each stored edge of `recon` goes when image `removed` is deleted:
/// entry `i` is `None` for an edge left with fewer than
/// [`EDGE_MIN_VERTEX_COUNT`] vertices in the images that are kept, which the
/// subset drops whole, and otherwise its index among the edges that survive,
/// in stored order, as `SfmrReconstruction::subset_by_image_indices` keeps
/// them. A vertex in an image past the set is dropped as one in the deleted
/// image is.
pub(crate) fn edge_rows_after_deleting_image(
    recon: &SfmrReconstruction,
    removed: u32,
) -> Vec<Option<u32>> {
    let mut next = 0;
    let count = recon.image_count() as u32;
    edge_rows(&recon.image_set.annotations)
        .iter()
        .map(|row| {
            let kept = row
                .vertices
                .iter()
                .filter(|vertex| vertex.image != removed && vertex.image < count)
                .count();
            if kept < EDGE_MIN_VERTEX_COUNT {
                None
            } else {
                next += 1;
                Some(next - 1)
            }
        })
        .collect()
}
