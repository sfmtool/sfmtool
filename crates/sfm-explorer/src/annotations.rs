// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotations a reconstruction stores, as the viewer reads them: the
//! selection that names one, and the text the Scene tree's rows, Annotation
//! View and the wire print.
//!
//! An annotation is something a person marks in the photographs, and it has a
//! kind, a distance or an edge. An [`AnnotationRef`] names a stored one of
//! either kind. A distance is a measurement, an annotation whose kind states a
//! quantity, and [`crate::measurements`] holds what is about it alone.
//!
//! The rest of this module is about the edge: a polyline of vertices, each a
//! pixel of one image with the edge's unit tangent there and two side flags.
//! An [`EdgeRef`] names one by its node and its row within the `edge`
//! subdirectory of the file's `annotations/` section. An edge states no
//! quantity, so a row has no reading: what the viewer shows of an edge is what
//! the file stores.
//!
//! See `specs/gui/scene-graph.md` ("Annotations group row") and
//! `specs/gui/annotation-view.md`.

use sfmtool_core::{AnnotationsData, EdgeAnnotationRow, SfmrReconstruction, EDGE_MIN_VERTEX_COUNT};

use crate::measurements::MeasurementRef;
use crate::scene::ReconId;

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

/// The kind of a row of the file's `annotations/` section: core's, which names
/// the subdirectory its rows are in, so it has the edge and not the distance,
/// whose rows are in the `measurements/` section (`title()` for a row and
/// the Action Log; `name()` in a sentence and on the wire).
pub(crate) use sfmtool_core::bench::AnnotationKind;

/// A stored annotation of one loaded reconstruction, of either kind: what a
/// person marked in the photographs, a distance or an edge. What the one
/// selection holds (`AppState::selected_annotation`).
///
/// A measurement is an annotation whose kind states a quantity. The two kinds
/// are stored in two sections of the file, each with its own rows, so each
/// keeps the reference its section's code takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AnnotationRef {
    /// A stored measurement: a distance.
    Measurement(MeasurementRef),
    /// A stored edge.
    Edge(EdgeRef),
}

impl AnnotationRef {
    /// The node that stores it.
    pub(crate) fn recon(self) -> ReconId {
        match self {
            Self::Measurement(measurement) => measurement.recon,
            Self::Edge(edge) => edge.recon,
        }
    }

    /// The row within its kind's rows.
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Measurement(measurement) => measurement.index(),
            Self::Edge(edge) => edge.index(),
        }
    }

    /// The same kind of annotation of the same node, at row `index`.
    pub(crate) fn at_row(self, index: u32) -> Self {
        match self {
            Self::Measurement(measurement) => Self::Measurement(MeasurementRef {
                index,
                ..measurement
            }),
            Self::Edge(edge) => Self::Edge(EdgeRef { index, ..edge }),
        }
    }

    /// `distance` or `edge`: its kind on the wire.
    #[cfg(feature = "mcp")]
    pub(crate) fn kind_name(self) -> &'static str {
        match self {
            Self::Measurement(measurement) => measurement.kind.name(),
            Self::Edge(edge) => edge.kind().name(),
        }
    }

    /// `distance #2` or `edge #2`, in the middle of a sentence.
    pub(crate) fn lower_title(self) -> String {
        match self {
            Self::Measurement(measurement) => measurement.lower_title(),
            Self::Edge(edge) => edge.lower_title(),
        }
    }
}

impl From<MeasurementRef> for AnnotationRef {
    fn from(measurement: MeasurementRef) -> Self {
        Self::Measurement(measurement)
    }
}

impl From<EdgeRef> for AnnotationRef {
    fn from(edge: EdgeRef) -> Self {
        Self::Edge(edge)
    }
}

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
    pub(crate) fn kind(self) -> AnnotationKind {
        AnnotationKind::Edge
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
