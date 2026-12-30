// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The annotations a reconstruction stores, as the viewer reads them.
//!
//! An annotation is something a person marks in the photographs, and it has a
//! kind, a distance or an edge. An [`AnnotationRef`] names a stored one of
//! either kind. [`distance`] holds what is about the distance alone, whose kind
//! states a quantity and which is therefore a measurement, and [`edge`] what is
//! about the edge.
//!
//! See `specs/gui/scene-graph.md` ("Annotations group row") and
//! `specs/gui/annotation-view.md`.

use sfmtool_core::bench::MeasurementKind;
use sfmtool_core::EditedReconstruction;

use crate::scene::ReconId;

pub(crate) mod distance;
pub(crate) mod edge;
#[cfg(test)]
mod tests;

pub(crate) use distance::DistanceRef;
pub(crate) use edge::EdgeRef;

/// The kind of an annotation: what the person marked. The kinds in the order
/// the Scene tree and the listings give them.
///
/// Core has one type per section of the file, [`MeasurementKind`] for the
/// `measurements/` section and [`edge::StoredKind`] for the `annotations/`
/// section, and this is the two together, which is how the viewer and the wire
/// name an annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AnnotationKind {
    /// Two endpoints and the distance stated between them: a measurement.
    Distance,
    /// A polyline of vertices, each with a tangent and side flags.
    Edge,
}

impl AnnotationKind {
    /// Every kind, in the order a list gives them.
    pub(crate) const ALL: [Self; 2] = [Self::Distance, Self::Edge];

    /// `distance` or `edge`: the kind in a sentence and on the wire.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Distance => MeasurementKind::Distance.name(),
            Self::Edge => edge::StoredKind::Edge.name(),
        }
    }

    /// The kind `name` spells on the wire, or `None`.
    #[cfg(feature = "mcp")]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// How many annotations of this kind `edited` stores.
    pub(crate) fn count(self, edited: &EditedReconstruction) -> usize {
        match self {
            Self::Distance => MeasurementKind::Distance.count(edited.measurements()),
            Self::Edge => edge::StoredKind::Edge.count(edited.annotations()),
        }
    }
}

/// A stored annotation of one loaded reconstruction, of either kind: what a
/// person marked in the photographs, a distance or an edge. What the one
/// selection holds (`AppState::selected_annotation`).
///
/// A measurement is an annotation whose kind states a quantity. The two kinds
/// are stored in two sections of the file, each with its own rows, so each
/// keeps the reference its section's code takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AnnotationRef {
    /// A stored distance.
    Distance(DistanceRef),
    /// A stored edge.
    Edge(EdgeRef),
}

impl AnnotationRef {
    /// The annotation of kind `kind` at row `index` of `recon`.
    #[cfg(feature = "mcp")]
    pub(crate) fn new(recon: ReconId, kind: AnnotationKind, index: usize) -> Self {
        match kind {
            AnnotationKind::Distance => DistanceRef::new(recon, index).into(),
            AnnotationKind::Edge => EdgeRef::new(recon, index).into(),
        }
    }

    /// The node that stores it.
    pub(crate) fn recon(self) -> ReconId {
        match self {
            Self::Distance(distance) => distance.recon,
            Self::Edge(edge) => edge.recon,
        }
    }

    /// Its kind.
    pub(crate) fn kind(self) -> AnnotationKind {
        match self {
            Self::Distance(_) => AnnotationKind::Distance,
            Self::Edge(_) => AnnotationKind::Edge,
        }
    }

    /// The row within its kind's rows.
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Distance(distance) => distance.index(),
            Self::Edge(edge) => edge.index(),
        }
    }

    /// The same kind of annotation of the same node, at row `index`.
    pub(crate) fn at_row(self, index: u32) -> Self {
        match self {
            Self::Distance(distance) => Self::Distance(DistanceRef { index, ..distance }),
            Self::Edge(edge) => Self::Edge(EdgeRef { index, ..edge }),
        }
    }

    /// `distance #2` or `edge #2`, in the middle of a sentence.
    pub(crate) fn lower_title(self) -> String {
        match self {
            Self::Distance(distance) => distance.lower_title(),
            Self::Edge(edge) => edge.lower_title(),
        }
    }
}

impl From<DistanceRef> for AnnotationRef {
    fn from(distance: DistanceRef) -> Self {
        Self::Distance(distance)
    }
}

impl From<EdgeRef> for AnnotationRef {
    fn from(edge: EdgeRef) -> Self {
        Self::Edge(edge)
    }
}

/// How many annotations of every kind `edited` stores.
pub(crate) fn annotation_count(edited: &EditedReconstruction) -> usize {
    AnnotationKind::ALL
        .into_iter()
        .map(|kind| kind.count(edited))
        .sum()
}

/// How many different images `images` names, one entry per vertex.
pub(crate) fn distinct_images(images: impl IntoIterator<Item = u32>) -> usize {
    let mut images: Vec<u32> = images.into_iter().collect();
    images.sort_unstable();
    images.dedup();
    images.len()
}
