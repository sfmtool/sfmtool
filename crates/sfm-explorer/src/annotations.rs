// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotations a reconstruction stores, as the viewer reads them: the
//! selection that names one, and the text the Scene tree's rows, Annotation
//! View and the wire print.
//!
//! An annotation is named by an [`AnnotationRef`]: its node, its kind and its
//! row within that kind's subdirectory of the file's `annotations/` section.
//! The one kind is the edge ([`AnnotationKind::Edge`]), a polyline of
//! vertices, each a pixel of one image with the edge's unit tangent there and
//! two side flags. An annotation states no quantity, so a row has no reading:
//! what the viewer shows of an edge is what the file stores.
//!
//! See `specs/gui/scene-graph.md` ("Annotations group row") and
//! `specs/gui/annotation-view.md`.

use sfmtool_core::{AnnotationsData, EdgeAnnotationRow, SfmrReconstruction, EDGE_MIN_VERTEX_COUNT};

use crate::scene::ReconId;

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

/// The kind of a stored annotation: core's, which names the subdirectory of
/// the file's `annotations/` section its rows are in (`title()` for a row and
/// the Action Log; `name()` in a sentence and on the wire).
pub(crate) use sfmtool_core::bench::AnnotationKind;

/// One annotation of one loaded reconstruction: its node, its kind, and its
/// row within that kind's rows.
///
/// The kind is part of the reference because each kind's rows are numbered
/// within their own subdirectory of the file, and a later kind would
/// otherwise reuse the same indexes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct AnnotationRef {
    pub(crate) recon: ReconId,
    pub(crate) kind: AnnotationKind,
    pub(crate) index: u32,
}

impl AnnotationRef {
    /// The edge at row `index` of `recon`.
    pub(crate) fn edge(recon: ReconId, index: usize) -> Self {
        Self {
            recon,
            kind: AnnotationKind::Edge,
            index: index as u32,
        }
    }

    /// The row within its kind's rows.
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }

    /// `Edge #2`: the kind and the row, as the Scene tree's row names it.
    pub(crate) fn title(self) -> String {
        format!("{} #{}", self.kind.title(), self.index)
    }

    /// `edge #2`, the same in the middle of a sentence.
    pub(crate) fn lower_title(self) -> String {
        sfmtool_core::bench::annotation_title(self.kind, self.index)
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

/// How many annotations of every kind `annotations` holds.
pub(crate) fn annotation_count(annotations: &AnnotationsData) -> usize {
    AnnotationKind::ALL
        .into_iter()
        .map(|kind| kind.count(annotations))
        .sum()
}

/// How many different images `images` names, one entry per vertex.
pub(crate) fn distinct_images(images: impl IntoIterator<Item = u32>) -> usize {
    let mut images: Vec<u32> = images.into_iter().collect();
    images.sort_unstable();
    images.dedup();
    images.len()
}

/// How many different images the vertices of `row` are in.
pub(crate) fn image_count(row: &EdgeAnnotationRow) -> usize {
    distinct_images(row.vertices.iter().map(|vertex| vertex.image))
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
pub(crate) fn row_text(annotation: AnnotationRef, row: &EdgeAnnotationRow) -> String {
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
