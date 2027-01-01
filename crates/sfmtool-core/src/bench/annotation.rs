// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The editable annotation: a stored annotation put on the bench to be worked
//! on, or a new edge started from one vertex, the steps that edit it, the
//! commit that writes it back, and the function that offers a tangent for a
//! vertex.
//!
//! `specs/core/bench/editable-annotation.md` is the design. An
//! [`EditableAnnotation`] holds only what the file stores of an annotation:
//! for an edge its vertices in order, each an image, a pixel, the edge's
//! tangent there and two side flags, and the label. No 3D position is held.
//!
//! Every function here is pure, as the measurement's steps are:
//! [`put_annotation`] and [`start_edge`] give back the next bench, each step
//! the next item, [`commit_annotation`] the next reconstruction value, and
//! [`delete_annotation`] the value with one row fewer, which is a direct edit
//! of the reconstruction and no bench step.

use std::sync::Arc;

use sfmtool_sfmr_format::{validate_edge_annotations, SfmrCamera};

use crate::reconstruction::edited::EditedReconstruction;
use crate::reconstruction::measurement_endpoint::{
    edge_direction_in_image, move_edge_vertices, MeasurementEndpointOptions,
};
use crate::{
    validate_stored_label, AnnotationsData, EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex,
    StoredLabelError, EDGE_MIN_VERTEX_COUNT, EDGE_TANGENT_LENGTH_TOLERANCE,
};

use super::steps::ClusterSeed;
use super::{image_stem, Bench, BenchItem};

/// The turn between the segment arriving at a vertex and the segment leaving
/// it, in degrees, past which [`offer_edge_vertex_tangent`] says the polyline
/// doubles back and offers no bisector.
///
/// The bisector of two unit directions that turn by `θ` has length
/// `2 cos(θ / 2)` before it is normalised, which goes to zero as `θ` goes to
/// `180°`, so near that turn a small move of a vertex turns the bisector by a
/// large angle. At `150°` the length is about `0.52`.
pub const EDGE_DOUBLE_BACK_TURN_DEG: f64 = 150.0;

/// The kind of a stored annotation that is put on the bench as an
/// [`EditableAnnotation`], which names the subdirectory of the file's
/// `annotations/` section its rows are in. The distance is not one of them:
/// it is put on the bench as an [`EditableMeasurement`](super::EditableMeasurement).
/// Each kind's rows are numbered within that kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AnnotationKind {
    /// A polyline along an edge of the scene, under `annotations/edge/`.
    Edge,
}

impl AnnotationKind {
    /// Every kind, in the order a list of them is given.
    pub const ALL: [AnnotationKind; 1] = [AnnotationKind::Edge];

    /// The kind's name at the start of a title: `Edge`.
    pub fn title(self) -> &'static str {
        match self {
            AnnotationKind::Edge => "Edge",
        }
    }

    /// The kind's name in the middle of a sentence: the file's subdirectory
    /// name, `edge`.
    pub fn name(self) -> &'static str {
        match self {
            AnnotationKind::Edge => "edge",
        }
    }

    /// The kind [`Self::name`] spells, or `None`.
    pub fn from_name(name: &str) -> Option<AnnotationKind> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// How many annotations of this kind `annotations` holds.
    pub fn count(self, annotations: &AnnotationsData) -> usize {
        match self {
            AnnotationKind::Edge => annotations.annotation_edge_count(),
        }
    }
}

impl std::fmt::Display for AnnotationKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// `edge #2`: a stored annotation named by its kind and row, which is the
/// label an annotation put on the bench from that row is minted from.
pub fn annotation_title(kind: AnnotationKind, index: u32) -> String {
    format!("{} #{index}", kind.name())
}

/// The two side flags of a vertex: whether there is a surface to the left of
/// the edge there and whether there is one to the right, left and right being
/// a driver's when driving along the vertex's tangent on its image.
///
/// A vertex states at least one side, so a pair with neither set is refused
/// by every step that takes one and by the commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeSides {
    /// A surface to the left of the edge: the side `(ty, -tx)` of the tangent
    /// `(tx, ty)`.
    pub left: bool,
    /// A surface to the right of the edge: the side `(-ty, tx)`.
    pub right: bool,
}

impl EdgeSides {
    /// A surface on both sides.
    pub const BOTH: EdgeSides = EdgeSides {
        left: true,
        right: true,
    };

    /// Whether at least one side is set, which every vertex needs.
    pub fn any(self) -> bool {
        self.left || self.right
    }

    /// The pair with the left and the right exchanged: what the same sides of
    /// the edge in the photograph are once the tangent is negated.
    pub fn exchanged(self) -> EdgeSides {
        EdgeSides {
            left: self.right,
            right: self.left,
        }
    }
}

/// One vertex of an edge being worked on: what the file stores of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EditableEdgeVertex {
    /// The image, by its index in the reconstruction's image set.
    pub image: u32,
    /// The pixel in that image (top-left origin, half-pixel centres).
    pub pixel: [f64; 2],
    /// The edge's tangent at the vertex, in the pixel axes of [`Self::image`]
    /// and pointing the way the vertex index increases: the `float32` unit
    /// vector the file will hold. Every step that takes a tangent stores it
    /// normalised.
    pub tangent: [f32; 2],
    /// The vertex's side flags.
    pub sides: EdgeSides,
}

impl From<&EdgeVertex> for EditableEdgeVertex {
    /// The stored vertex as an item holds it.
    fn from(v: &EdgeVertex) -> Self {
        EditableEdgeVertex {
            image: v.image,
            pixel: v.xy.map(f64::from),
            tangent: v.tangent_xy,
            sides: EdgeSides {
                left: v.surface_left,
                right: v.surface_right,
            },
        }
    }
}

impl From<&EditableEdgeVertex> for EdgeVertex {
    /// The vertex as a commit writes it: its pixel narrowed to the file's
    /// `float32`.
    fn from(v: &EditableEdgeVertex) -> Self {
        EdgeVertex {
            image: v.image,
            xy: v.pixel.map(|c| c as f32),
            tangent_xy: v.tangent,
            surface_left: v.sides.left,
            surface_right: v.sides.right,
        }
    }
}

/// An edge being worked on: its vertices in the order the polyline is
/// parametrised.
#[derive(Debug, Clone, PartialEq)]
pub struct EditableEdge {
    /// The vertices. Each may be in any image of the reconstruction.
    pub vertices: Vec<EditableEdgeVertex>,
}

/// What an editable annotation marks, one variant per kind.
#[derive(Debug, Clone, PartialEq)]
pub enum EditableAnnotationBody {
    /// A polyline along an edge of the scene.
    Edge(EditableEdge),
}

/// Where an editable annotation came from: a stored row, named by the version
/// it was read out of.
///
/// An annotation has no portable id, so the row is the only name it has, and
/// a caller that keeps versions follows the row from `version` to the one it
/// stands at, as it follows a measurement's
/// [`MeasurementOrigin`](super::MeasurementOrigin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnnotationOrigin {
    /// The version the annotation was read out of, as the caller numbers
    /// versions. Not interpreted here.
    pub version: u64,
    /// The kind, whose rows `index` counts.
    pub kind: AnnotationKind,
    /// The row within that kind's rows.
    pub index: u32,
}

/// An annotation being worked on: where it came from, and what it will write.
///
/// It holds only what the file stores. A vertex's 3D position is not held: it
/// is read from the vertex's image and pixel against whichever version the
/// caller stands at.
#[derive(Debug, Clone, PartialEq)]
pub struct EditableAnnotation {
    /// The stored annotation it was taken from, or `None` for one with no row
    /// to replace. A commit replaces the row the origin resolves to, and
    /// appends a row where it resolves to none.
    pub origin: Option<AnnotationOrigin>,
    /// The annotation's own label, written into the file on commit. A commit
    /// needs it to be one the file stores ([`validate_stored_label`]), but it
    /// need not be unique, so it is not the item's bench label.
    pub label: String,
    /// What it marks.
    pub body: EditableAnnotationBody,
}

/// An annotation item after an image was deleted from its reconstruction
/// ([`EditableAnnotation::delete_image`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AnnotationImageDeletion {
    /// The item as it now reads.
    pub annotation: EditableAnnotation,
    /// Where each vertex the item had is among those it has now, `None` for one
    /// removed.
    pub places: Vec<Option<usize>>,
    /// How many of its vertices were in the image and moved to another.
    pub vertices_moved: usize,
}

impl AnnotationImageDeletion {
    /// How many of the item's vertices were removed.
    pub fn vertices_removed(&self) -> usize {
        self.places.iter().filter(|place| place.is_none()).count()
    }
}

/// A stored annotation that is not there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoSuchAnnotation {
    /// The kind asked for.
    pub kind: AnnotationKind,
    /// The row asked for.
    pub index: u32,
    /// How many of that kind the reconstruction holds.
    pub count: usize,
}

impl std::fmt::Display for NoSuchAnnotation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = self.kind.name();
        match self.count {
            0 => write!(
                f,
                "there is no {kind} #{}: the reconstruction has no {kind} annotations",
                self.index
            ),
            1 => write!(
                f,
                "there is no {kind} #{}: the reconstruction has 1 {kind} annotation, {kind} #0",
                self.index
            ),
            n => write!(
                f,
                "there is no {kind} #{}: the reconstruction has {n} {kind} annotations, \
                 {kind} #0 to #{}",
                self.index,
                n - 1
            ),
        }
    }
}

impl std::error::Error for NoSuchAnnotation {}

impl EditableAnnotation {
    /// The stored annotation at row `index` of `kind` in `edited`, as an item
    /// whose origin is that row at `version`.
    ///
    /// The vertices and the label are copied as the file holds them, so a
    /// commit of the item unchanged writes the same row.
    pub fn from_stored(
        edited: &EditedReconstruction,
        kind: AnnotationKind,
        index: u32,
        version: u64,
    ) -> Result<Self, NoSuchAnnotation> {
        let annotations = edited.annotations();
        let missing = || NoSuchAnnotation {
            kind,
            index,
            count: kind.count(annotations),
        };
        let (body, label) = match kind {
            AnnotationKind::Edge => {
                let edges = annotations.edge.as_ref().ok_or_else(missing)?;
                let stored = edges
                    .rows()
                    .into_iter()
                    .nth(index as usize)
                    .ok_or_else(missing)?;
                let vertices = stored
                    .vertices
                    .iter()
                    .map(EditableEdgeVertex::from)
                    .collect();
                (
                    EditableAnnotationBody::Edge(EditableEdge { vertices }),
                    stored.label,
                )
            }
        };
        Ok(Self {
            origin: Some(AnnotationOrigin {
                version,
                kind,
                index,
            }),
            label,
            body,
        })
    }

    /// The kind of annotation this is.
    pub fn kind(&self) -> AnnotationKind {
        match self.body {
            EditableAnnotationBody::Edge(_) => AnnotationKind::Edge,
        }
    }

    /// The edge this is, when it is one.
    pub fn as_edge(&self) -> Option<&EditableEdge> {
        match &self.body {
            EditableAnnotationBody::Edge(edge) => Some(edge),
        }
    }

    /// How many vertices it has.
    pub fn vertex_count(&self) -> usize {
        match &self.body {
            EditableAnnotationBody::Edge(edge) => edge.vertices.len(),
        }
    }

    /// This item with its origin set to row `index` at `version`, and nothing
    /// else changed: what a commit seats the item on.
    pub fn with_origin(&self, version: u64, index: u32) -> Self {
        Self {
            origin: Some(AnnotationOrigin {
                version,
                kind: self.kind(),
                index,
            }),
            ..self.clone()
        }
    }

    /// This item with `vertices` in place of the ones it has.
    fn with_vertices(&self, vertices: Vec<EditableEdgeVertex>) -> Self {
        Self {
            body: EditableAnnotationBody::Edge(EditableEdge { vertices }),
            ..self.clone()
        }
    }

    /// This item as it reads after image `image` is deleted from `edited`, the
    /// reconstruction it is beside as it was before the delete, which moves
    /// every later image down by one.
    ///
    /// A vertex in `image` moves to another image that sees the same place, as a
    /// stored edge's does
    /// ([`move_edge_vertices`]), and is removed where there is none. The vertices
    /// keep their order, and one in another image its pixel, its tangent and its
    /// flags; one in a later image moves down by one.
    ///
    /// `None` when no vertex is in `image` or after it, so the caller keeps
    /// the item it has. The item may be left with one vertex, or with none. The
    /// origin is left alone: it names a row at a version, and the caller
    /// follows it through the delete's own row map.
    pub fn delete_image(
        &self,
        edited: &EditedReconstruction,
        image: u32,
    ) -> Option<AnnotationImageDeletion> {
        let EditableAnnotationBody::Edge(edge) = &self.body;
        if !edge.vertices.iter().any(|v| v.image >= image) {
            return None;
        }
        let leaving: Vec<EdgeVertex> = edge
            .vertices
            .iter()
            .filter(|v| v.image == image)
            .map(EdgeVertex::from)
            .collect();
        let mut kept = vec![true; edited.image_count()];
        if let Some(deleted) = kept.get_mut(image as usize) {
            *deleted = false;
        }
        let options = MeasurementEndpointOptions::default();
        let mut moved = move_edge_vertices(edited, &leaving, &kept, &options).into_iter();

        let mut vertices = Vec::with_capacity(edge.vertices.len());
        let mut places = Vec::with_capacity(edge.vertices.len());
        let mut vertices_moved = 0;
        for vertex in &edge.vertices {
            let vertex = if vertex.image == image {
                let moved = moved.next().flatten();
                vertices_moved += usize::from(moved.is_some());
                moved.as_ref().map(EditableEdgeVertex::from)
            } else {
                Some(*vertex)
            };
            places.push(vertex.map(|_| vertices.len()));
            vertices.extend(vertex.map(|v| EditableEdgeVertex {
                image: v.image - u32::from(v.image > image),
                ..v
            }));
        }
        Some(AnnotationImageDeletion {
            annotation: self.with_vertices(vertices),
            places,
            vertices_moved,
        })
    }

    /// This item as it reads after its reconstruction's images are put in
    /// another order, `new_indexes[i]` being the index image `i` takes: each
    /// vertex follows its image and keeps its pixel, its tangent and its
    /// flags. An image past `new_indexes` keeps its index.
    ///
    /// `None` when no vertex's image takes a new index, so the caller keeps
    /// the item it has. The origin is left alone: it names an annotation row,
    /// which a reorder of the images does not move.
    pub fn renumber_images(&self, new_indexes: &[u32]) -> Option<EditableAnnotation> {
        let EditableAnnotationBody::Edge(edge) = &self.body;
        let renumbered = |image: u32| new_indexes.get(image as usize).copied().unwrap_or(image);
        if !edge.vertices.iter().any(|v| renumbered(v.image) != v.image) {
            return None;
        }
        let vertices = edge
            .vertices
            .iter()
            .map(|v| EditableEdgeVertex {
                image: renumbered(v.image),
                ..*v
            })
            .collect();
        Some(self.with_vertices(vertices))
    }
}

/// Put the stored annotation at row `index` of `kind` on the bench, under a
/// label minted from its kind and row (`edge #2`), and give back the bench
/// and the label it took.
///
/// The item's origin is that row at `version`, the caller's own numbering of
/// the version `edited` is. Whether the annotation is on the bench already is
/// the caller's to ask, since only the caller can follow an origin from the
/// version it was read at to the one it stands at.
pub fn put_annotation(
    bench: &Bench,
    edited: &EditedReconstruction,
    kind: AnnotationKind,
    index: u32,
    version: u64,
) -> Result<(Bench, String), NoSuchAnnotation> {
    let item = EditableAnnotation::from_stored(edited, kind, index, version)?;
    Ok(bench.put(
        &annotation_title(kind, index),
        BenchItem::Annotation(Arc::new(item)),
    ))
}

/// Put a new edge on the bench with one vertex, at `pixel` of image `image`
/// with the tangent `tangent` and the side flags `sides`, under a label
/// minted from where it starts, and give back the bench and the label it
/// took.
///
/// The item has no origin, so its commit appends a row, and its own label is
/// [`default_edge_label`]. `tangent` is any finite direction that is not
/// zero, in the pixel axes of `image`, and is held normalised. The flags have
/// no default: a vertex states at least one side. Its bench label is
/// `edge from ` and the form a cluster seeded at the pixel is labelled with,
/// the image stem and the rounded pixel (`edge from IMG_0042@142,198`), with
/// the bench's collision suffix where another item holds that.
///
/// # Errors
///
/// What [`add_edge_vertex`] refuses of a vertex: an image past the image set,
/// a pixel outside its image, a tangent that is zero or not finite, and a
/// pair of flags with neither set.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::bench::{start_edge, Bench, EdgeSides};
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::SfmrReconstruction;
///
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let sides = EdgeSides { left: true, right: false };
/// let (bench, label) =
///     start_edge(&Bench::new(), &edited, 1, [141.6, 198.2], [3.0, 4.0], sides).unwrap();
/// assert!(label.starts_with("edge from ") && label.ends_with("@142,198"));
/// let item = bench.annotation(&label).unwrap();
/// let vertex = item.as_edge().unwrap().vertices[0];
/// assert_eq!(vertex.tangent, [0.6, 0.8]);
/// assert_eq!(item.label, "edge 1");
/// ```
pub fn start_edge(
    bench: &Bench,
    edited: &EditedReconstruction,
    image: u32,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: EdgeSides,
) -> Result<(Bench, String), EdgeStepRefusal> {
    let vertex = new_vertex(edited, 0, image, pixel, tangent, sides)?;
    let kind = AnnotationKind::Edge;
    let seed = ClusterSeed::from_pixel(image, image_stem(edited, image), pixel, 1.0);
    let item = EditableAnnotation {
        origin: None,
        label: default_edge_label(bench, edited),
        body: EditableAnnotationBody::Edge(EditableEdge {
            vertices: vec![vertex],
        }),
    };
    Ok(bench.put(
        &format!("{} from {}", kind.name(), seed.label()),
        BenchItem::Annotation(Arc::new(item)),
    ))
}

/// `edge N`, the label a new edge starts with: `N` the smallest integer from
/// 1 that no stored edge of `edited` and no annotation item on `bench` has as
/// its own label.
pub fn default_edge_label(bench: &Bench, edited: &EditedReconstruction) -> String {
    let stored = edited
        .annotations()
        .edge
        .as_ref()
        .map_or(&[][..], |e| e.labels.as_slice());
    let taken = |label: &str| {
        stored.iter().any(|l| l == label)
            || bench
                .labels()
                .any(|item| bench.annotation(item).is_some_and(|a| a.label == label))
    };
    (1..)
        .map(|n: u64| format!("edge {n}"))
        .find(|label| !taken(label))
        .expect("an unbounded range always has a free label")
}

/// The item with its own label set to `label`, and nothing else changed: the
/// step that sets the label the file stores for the annotation.
///
/// Labels need not be unique, and the text is kept as given, untrimmed.
///
/// # Errors
///
/// The part of the file's rule for a label ([`validate_stored_label`]) that
/// `label` breaks: it is empty or only white space, has more than
/// [`STORED_LABEL_MAX_CHARACTERS`](crate::STORED_LABEL_MAX_CHARACTERS)
/// characters, or holds a control character or a line break.
pub fn set_annotation_label(
    item: &EditableAnnotation,
    label: &str,
) -> Result<EditableAnnotation, StoredLabelError> {
    validate_stored_label(label)?;
    Ok(EditableAnnotation {
        label: label.to_string(),
        ..item.clone()
    })
}

/// `direction` as the `float32` unit vector the file holds, or `None` where
/// it is zero or not finite.
///
/// The components are divided by the larger of their sizes first, so a
/// direction whose length would overflow or underflow a `float64` is still
/// normalised.
fn unit_tangent(direction: [f64; 2]) -> Option<[f32; 2]> {
    let [x, y] = direction;
    if !(x.is_finite() && y.is_finite()) {
        return None;
    }
    let largest = x.abs().max(y.abs());
    if largest == 0.0 {
        return None;
    }
    let (x, y) = (x / largest, y / largest);
    let length = x.hypot(y);
    Some([(x / length) as f32, (y / length) as f32])
}

/// Whether `tangent` is finite and of unit length within the format's
/// tolerance, which is what the file's validation asks of a stored tangent.
fn tangent_is_unit(tangent: [f32; 2]) -> bool {
    let [tx, ty] = tangent;
    tx.is_finite()
        && ty.is_finite()
        && (f64::from(tx).hypot(f64::from(ty)) - 1.0).abs() <= EDGE_TANGENT_LENGTH_TOLERANCE
}

/// Whether vertex `vertex`, at `pixel` of `image`, names an image of `base`
/// and a pixel inside `[0, width) × [0, height)` of its camera as the
/// `float32` the file will hold: what the commit asks of each vertex, and
/// what the steps that place a vertex ask of the one they place.
fn check_place(
    base: &EditedReconstruction,
    vertex: usize,
    image: u32,
    pixel: [f64; 2],
) -> Result<(), AnnotationCommitRefusal> {
    let images = &base.base.image_set;
    let camera = images
        .images
        .get(image as usize)
        .and_then(|i| images.cameras.get(i.camera_index as usize))
        .ok_or(AnnotationCommitRefusal::NoSuchImage {
            vertex,
            image,
            image_count: images.image_count(),
        })?;
    // The pixel the file will hold is the `float32` one, so that is the one
    // checked against the bounds.
    let (xf, yf) = (pixel[0] as f32, pixel[1] as f32);
    let inside = xf.is_finite()
        && yf.is_finite()
        && xf >= 0.0
        && xf < camera.width as f32
        && yf >= 0.0
        && yf < camera.height as f32;
    if !inside {
        return Err(AnnotationCommitRefusal::PixelOutsideImage {
            vertex,
            image,
            pixel,
            width: camera.width,
            height: camera.height,
        });
    }
    Ok(())
}

/// A vertex at `pixel` of `image` with `tangent` normalised and `sides`, once
/// every refusal of a new vertex has been asked. `vertex` is the index the
/// refusals name it by.
fn new_vertex(
    edited: &EditedReconstruction,
    vertex: usize,
    image: u32,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: EdgeSides,
) -> Result<EditableEdgeVertex, EdgeStepRefusal> {
    check_place(edited, vertex, image, pixel)?;
    let unit =
        unit_tangent(tangent).ok_or(EdgeStepRefusal::TangentNotADirection { vertex, tangent })?;
    if !sides.any() {
        return Err(AnnotationCommitRefusal::NoSide { vertex }.into());
    }
    Ok(EditableEdgeVertex {
        image,
        pixel,
        tangent: unit,
        sides,
    })
}

/// The vertices of `item` and vertex `vertex` of them, or the refusal of an
/// index past them.
fn vertex_of(
    item: &EditableAnnotation,
    vertex: usize,
) -> Result<(&[EditableEdgeVertex], EditableEdgeVertex), EdgeStepRefusal> {
    let EditableAnnotationBody::Edge(edge) = &item.body;
    let held = edge
        .vertices
        .get(vertex)
        .copied()
        .ok_or(EdgeStepRefusal::NoSuchVertex {
            vertex,
            vertex_count: edge.vertices.len(),
        })?;
    Ok((&edge.vertices, held))
}

/// The item with one more vertex, which takes index `index`, and nothing else
/// changed: `index` is the number of vertices for a vertex at the end, and
/// `k` from 1 for one between vertices `k - 1` and `k`.
///
/// The vertex is at `pixel` of image `image`, which may be any image of the
/// reconstruction, whichever images the other vertices are in. `tangent` is
/// any finite direction that is not zero, in the pixel axes of `image`, and
/// is held normalised. With `sides` `None` the vertex takes the flags of the
/// vertex before it, vertex `index - 1`, also where that vertex is in another
/// image.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchPlace`] for an index that is `0` or past the
/// number of vertices, [`EdgeStepRefusal::TangentNotADirection`] for a
/// tangent that is zero or not finite, and the commit's own refusals of a
/// vertex in its sentences: an image past the image set, a pixel outside its
/// image, and a pair of flags with neither set.
pub fn add_edge_vertex(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    index: usize,
    image: u32,
    pixel: [f64; 2],
    tangent: [f64; 2],
    sides: Option<EdgeSides>,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let EditableAnnotationBody::Edge(edge) = &item.body;
    let count = edge.vertices.len();
    if index == 0 || index > count {
        return Err(EdgeStepRefusal::NoSuchPlace {
            index,
            vertex_count: count,
        });
    }
    let sides = sides.unwrap_or(edge.vertices[index - 1].sides);
    let vertex = new_vertex(edited, index, image, pixel, tangent, sides)?;
    let mut vertices = edge.vertices.clone();
    vertices.insert(index, vertex);
    Ok(item.with_vertices(vertices))
}

/// The item with vertex `vertex` at `pixel` of image `image`, and nothing
/// else changed but its tangent where one is given: the step that moves a
/// vertex within its image or to another one.
///
/// The vertex keeps its side flags, also in another image. With `tangent`
/// `None` it keeps its tangent, which is allowed only while it stays in its
/// image: a tangent is a direction in one image's pixel axes, so a move to
/// another image takes the tangent there with it. A tangent that is given is
/// held normalised.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`] for a vertex past the vertices,
/// [`EdgeStepRefusal::TangentNeeded`] for a move to another image with no
/// tangent, [`EdgeStepRefusal::TangentNotADirection`] for a tangent that is
/// zero or not finite, and the commit's refusals of an image past the image
/// set and of a pixel outside its image.
pub fn set_edge_vertex(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    vertex: usize,
    image: u32,
    pixel: [f64; 2],
    tangent: Option<[f64; 2]>,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let (vertices, held) = vertex_of(item, vertex)?;
    check_place(edited, vertex, image, pixel)?;
    let tangent = match tangent {
        Some(tangent) => unit_tangent(tangent)
            .ok_or(EdgeStepRefusal::TangentNotADirection { vertex, tangent })?,
        None if image == held.image => held.tangent,
        None => {
            return Err(EdgeStepRefusal::TangentNeeded {
                vertex,
                from_image: held.image,
                to_image: image,
            })
        }
    };
    let mut vertices = vertices.to_vec();
    vertices[vertex] = EditableEdgeVertex {
        image,
        pixel,
        tangent,
        sides: held.sides,
    };
    Ok(item.with_vertices(vertices))
}

/// The item with vertex `vertex` in image `image` at the pixel coordinates it
/// has, and nothing else changed but its tangent: the step for a person who picks
/// another image for a vertex and then says where in it the vertex is.
///
/// The tangent is the edge's direction on the surface the vertex reads, as
/// `image` shows it at the pixel ([`edge_direction_in_image`], with the default
/// options). Where that has no answer, as for a vertex with no position, the
/// vertex keeps the two numbers of its tangent as it keeps those of its pixel:
/// both are then to be set in the new image. A vertex already in `image` is not
/// changed. The side flags are kept.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`], and the commit's refusals of an image past
/// the image set and of a pixel outside its image.
pub fn set_edge_vertex_image(
    edited: &EditedReconstruction,
    item: &EditableAnnotation,
    vertex: usize,
    image: u32,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let (_, held) = vertex_of(item, vertex)?;
    let tangent = (image != held.image).then(|| {
        let options = MeasurementEndpointOptions::default();
        edge_direction_in_image(edited, &EdgeVertex::from(&held), image, &options)
            .unwrap_or(held.tangent.map(f64::from))
    });
    set_edge_vertex(edited, item, vertex, image, held.pixel, tangent)
}

/// The item with the tangent of vertex `vertex` set to `tangent`, normalised,
/// and nothing else changed.
///
/// `tangent` is any finite direction that is not zero, in the pixel axes of
/// the vertex's image. It is not compared with the neighbouring vertices: a
/// tangent that points against the order of the vertices is kept.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`], and
/// [`EdgeStepRefusal::TangentNotADirection`] for a tangent that is zero or
/// not finite.
pub fn set_edge_vertex_tangent(
    item: &EditableAnnotation,
    vertex: usize,
    tangent: [f64; 2],
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let (vertices, held) = vertex_of(item, vertex)?;
    let unit =
        unit_tangent(tangent).ok_or(EdgeStepRefusal::TangentNotADirection { vertex, tangent })?;
    let mut vertices = vertices.to_vec();
    vertices[vertex] = EditableEdgeVertex {
        tangent: unit,
        ..held
    };
    Ok(item.with_vertices(vertices))
}

/// The item with the side flags of vertex `vertex` set to `sides`, and
/// nothing else changed. The two flags are set together.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`], and the commit's refusal of a pair with
/// neither flag set, so no step leaves a vertex with both flags clear.
pub fn set_edge_vertex_sides(
    item: &EditableAnnotation,
    vertex: usize,
    sides: EdgeSides,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let (vertices, held) = vertex_of(item, vertex)?;
    if !sides.any() {
        return Err(AnnotationCommitRefusal::NoSide { vertex }.into());
    }
    let mut vertices = vertices.to_vec();
    vertices[vertex] = EditableEdgeVertex { sides, ..held };
    Ok(item.with_vertices(vertices))
}

/// The item with the side flags of every vertex set to `sides`, and nothing
/// else changed.
///
/// # Errors
///
/// The commit's refusal of a pair with neither flag set, naming vertex 0.
pub fn set_edge_sides(
    item: &EditableAnnotation,
    sides: EdgeSides,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    if !sides.any() {
        return Err(AnnotationCommitRefusal::NoSide { vertex: 0 }.into());
    }
    let EditableAnnotationBody::Edge(edge) = &item.body;
    let vertices = edge
        .vertices
        .iter()
        .map(|v| EditableEdgeVertex { sides, ..*v })
        .collect();
    Ok(item.with_vertices(vertices))
}

/// The item with its vertices in the opposite order, each with its tangent
/// negated and its two side flags exchanged, and nothing else changed.
///
/// A tangent points the way the vertex index increases, so reversing the
/// order negates every one. Negating a tangent exchanges its left and its
/// right, so each vertex's flags are exchanged too, and every flag then
/// states the same side of the edge in the photograph as before. Reversing
/// twice gives the item back.
pub fn reverse_edge(item: &EditableAnnotation) -> EditableAnnotation {
    let EditableAnnotationBody::Edge(edge) = &item.body;
    let vertices = edge
        .vertices
        .iter()
        .rev()
        .map(|v| EditableEdgeVertex {
            tangent: [-v.tangent[0], -v.tangent[1]],
            sides: v.sides.exchanged(),
            ..*v
        })
        .collect();
    item.with_vertices(vertices)
}

/// The item without vertex `vertex`, and nothing else changed: the other
/// vertices keep their order, their tangents and their flags.
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`], and [`EdgeStepRefusal::OnlyVertex`] for
/// the one vertex of an edge that has no other: every step that adds a vertex
/// places it after one, so an item with none could take no vertex.
pub fn remove_edge_vertex(
    item: &EditableAnnotation,
    vertex: usize,
) -> Result<EditableAnnotation, EdgeStepRefusal> {
    let (vertices, _) = vertex_of(item, vertex)?;
    if vertices.len() == 1 {
        return Err(EdgeStepRefusal::OnlyVertex);
    }
    let mut vertices = vertices.to_vec();
    vertices.remove(vertex);
    Ok(item.with_vertices(vertices))
}

/// Why a step on an edge's vertices was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeStepRefusal {
    /// The edge has no vertex of that index.
    NoSuchVertex {
        /// The vertex asked for.
        vertex: usize,
        /// How many vertices the edge has.
        vertex_count: usize,
    },
    /// A vertex cannot be added at that index: it is `0`, or past the number
    /// of vertices.
    NoSuchPlace {
        /// The index asked for.
        index: usize,
        /// How many vertices the edge has.
        vertex_count: usize,
    },
    /// The tangent is zero or not finite, so it names no direction.
    TangentNotADirection {
        /// The vertex it was given for.
        vertex: usize,
        /// The tangent given.
        tangent: [f64; 2],
    },
    /// A vertex was moved to another image with no tangent given for it
    /// there.
    TangentNeeded {
        /// The vertex.
        vertex: usize,
        /// The image it is in.
        from_image: u32,
        /// The image it was moved to.
        to_image: u32,
    },
    /// The vertex is the only one the edge has.
    OnlyVertex,
    /// The image is past the image set, the pixel is outside the image, or
    /// neither side flag is set: the commit's refusal of such a vertex, in
    /// its sentence.
    Vertex(AnnotationCommitRefusal),
}

impl std::fmt::Display for EdgeStepRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EdgeStepRefusal::NoSuchVertex {
                vertex,
                vertex_count,
            } => match vertex_count {
                0 => write!(
                    f,
                    "the edge has no vertices, so there is no vertex {vertex}"
                ),
                1 => write!(
                    f,
                    "the edge has 1 vertex, vertex 0, so there is no vertex {vertex}"
                ),
                n => write!(
                    f,
                    "the edge has {n} vertices, 0 to {}, so there is no vertex {vertex}",
                    n - 1
                ),
            },
            EdgeStepRefusal::NoSuchPlace {
                index,
                vertex_count,
            } => match vertex_count {
                0 => write!(
                    f,
                    "a vertex is added after another one, and the edge has no vertices"
                ),
                n => write!(
                    f,
                    "a vertex is added between two vertices or at the end, at an index from 1 \
                     to {n}, so not at index {index}"
                ),
            },
            EdgeStepRefusal::TangentNotADirection { vertex, tangent } => write!(
                f,
                "vertex {vertex}'s tangent ({}, {}) is not a direction: it must be finite and \
                 not zero",
                tangent[0], tangent[1]
            ),
            EdgeStepRefusal::TangentNeeded {
                vertex,
                from_image,
                to_image,
            } => write!(
                f,
                "vertex {vertex} moves from image {from_image} to image {to_image}, and its \
                 tangent is a direction in image {from_image}: give its tangent in image \
                 {to_image}"
            ),
            EdgeStepRefusal::OnlyVertex => write!(
                f,
                "this is the edge's only vertex, and an edge on the bench keeps at least one"
            ),
            EdgeStepRefusal::Vertex(refusal) => write!(f, "{refusal}"),
        }
    }
}

impl std::error::Error for EdgeStepRefusal {}

impl From<AnnotationCommitRefusal> for EdgeStepRefusal {
    fn from(refusal: AnnotationCommitRefusal) -> Self {
        EdgeStepRefusal::Vertex(refusal)
    }
}

/// Which neighbours a tangent [`offer_edge_vertex_tangent`] offers was worked
/// out from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeTangentSource {
    /// The segment from the vertex to the next one in its image.
    NextVertex,
    /// The segment to the vertex from the one before it in its image.
    PreviousVertex,
    /// Both: the bisector of the arriving and the leaving segment.
    Bisector,
}

impl EdgeTangentSource {
    /// The source's name: `next_vertex`, `previous_vertex` or `bisector`.
    pub fn name(self) -> &'static str {
        match self {
            EdgeTangentSource::NextVertex => "next_vertex",
            EdgeTangentSource::PreviousVertex => "previous_vertex",
            EdgeTangentSource::Bisector => "bisector",
        }
    }
}

/// What [`offer_edge_vertex_tangent`] answers for one vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeTangentOffer {
    /// A tangent worked out from the vertex's neighbours in its own image.
    Tangent {
        /// The tangent, the `float32` unit vector a step would hold.
        tangent: [f32; 2],
        /// Which neighbours it is from.
        from: EdgeTangentSource,
    },
    /// No neighbour of the vertex is in its image at another pixel, so
    /// nothing gives a direction there.
    NoNeighbourInImage,
    /// The polyline doubles back at the vertex: the arriving and the leaving
    /// segment turn by more than [`EDGE_DOUBLE_BACK_TURN_DEG`], so their
    /// bisector is not stable.
    DoublesBack {
        /// The turn between the two segments, in degrees, from `0` for a
        /// straight line to `180`.
        turn_deg: f64,
    },
}

impl EdgeTangentOffer {
    /// The tangent offered, or `None` where none is.
    pub fn tangent(&self) -> Option<[f32; 2]> {
        match self {
            EdgeTangentOffer::Tangent { tangent, .. } => Some(*tangent),
            _ => None,
        }
    }

    /// Why no tangent is offered, as a sentence, or `None` where one is.
    pub fn reason(&self) -> Option<String> {
        match self {
            EdgeTangentOffer::Tangent { .. } => None,
            EdgeTangentOffer::NoNeighbourInImage => Some(
                "no neighbouring vertex is in this vertex's image at another pixel, so nothing \
                 gives a direction there"
                    .to_string(),
            ),
            EdgeTangentOffer::DoublesBack { turn_deg } => Some(format!(
                "the edge doubles back at this vertex, turning by {turn_deg:.0} degrees, more \
                 than {EDGE_DOUBLE_BACK_TURN_DEG:.0}, so the bisector of its two segments is not \
                 stable"
            )),
        }
    }
}

/// A tangent to offer for vertex `vertex` of `item`, worked out from its
/// neighbours in its own image by their pixels, or why there is none.
///
/// The result is an offer for a caller to show and a person to accept or
/// change; it is no part of how an edge is read, and the item is not changed.
///
/// On each side the neighbour is the nearest vertex of the edge that is in
/// the vertex's image at another pixel, with no vertex of another image in
/// between: a neighbour at the vertex's own pixel gives no direction and is
/// passed over, and a vertex in another image ends the search on that side.
/// Pixels are compared as the `float32` the file holds. With a neighbour
/// after and none before, the offer is the direction to it; with one before
/// and none after, the direction from it; with both, the bisector
/// `(a + b) / |a + b|` of the unit direction `a` of the arriving segment and
/// `b` of the leaving one, unless the two turn by more than
/// [`EDGE_DOUBLE_BACK_TURN_DEG`].
///
/// # Errors
///
/// [`EdgeStepRefusal::NoSuchVertex`] for a vertex past the vertices.
///
/// ```
/// use sfmtool_core::bench::{
///     offer_edge_vertex_tangent, EdgeSides, EdgeTangentOffer, EdgeTangentSource,
///     EditableAnnotation, EditableAnnotationBody, EditableEdge, EditableEdgeVertex,
/// };
///
/// let at = |pixel| EditableEdgeVertex {
///     image: 0,
///     pixel,
///     tangent: [1.0, 0.0],
///     sides: EdgeSides::BOTH,
/// };
/// let item = EditableAnnotation {
///     origin: None,
///     label: "rim".to_string(),
///     body: EditableAnnotationBody::Edge(EditableEdge {
///         vertices: vec![at([10.0, 10.0]), at([10.0, 50.0])],
///     }),
/// };
/// assert_eq!(
///     offer_edge_vertex_tangent(&item, 0),
///     Ok(EdgeTangentOffer::Tangent {
///         tangent: [0.0, 1.0],
///         from: EdgeTangentSource::NextVertex,
///     })
/// );
/// ```
pub fn offer_edge_vertex_tangent(
    item: &EditableAnnotation,
    vertex: usize,
) -> Result<EdgeTangentOffer, EdgeStepRefusal> {
    let (vertices, held) = vertex_of(item, vertex)?;
    let stored = |v: &EditableEdgeVertex| [v.pixel[0] as f32, v.pixel[1] as f32];
    let here = stored(&held);
    // The nearest vertex on one side that is in this image at another pixel,
    // as its `float32` pixel.
    let neighbour = |side: &mut dyn Iterator<Item = &EditableEdgeVertex>| {
        side.take_while(|v| v.image == held.image)
            .map(stored)
            .find(|pixel| *pixel != here)
    };
    // The unit direction from `from` to `to`, two different `float32` pixels.
    let direction = |from: [f32; 2], to: [f32; 2]| {
        let (dx, dy) = (
            f64::from(to[0]) - f64::from(from[0]),
            f64::from(to[1]) - f64::from(from[1]),
        );
        let length = dx.hypot(dy);
        [dx / length, dy / length]
    };
    let arriving = neighbour(&mut vertices[..vertex].iter().rev()).map(|p| direction(p, here));
    let leaving = neighbour(&mut vertices[vertex + 1..].iter()).map(|p| direction(here, p));
    let offer = |d: [f64; 2], from| match unit_tangent(d) {
        Some(tangent) => EdgeTangentOffer::Tangent { tangent, from },
        None => EdgeTangentOffer::NoNeighbourInImage,
    };
    Ok(match (arriving, leaving) {
        (None, None) => EdgeTangentOffer::NoNeighbourInImage,
        (None, Some(b)) => offer(b, EdgeTangentSource::NextVertex),
        (Some(a), None) => offer(a, EdgeTangentSource::PreviousVertex),
        (Some(a), Some(b)) => {
            let cross = a[0] * b[1] - a[1] * b[0];
            let dot = a[0] * b[0] + a[1] * b[1];
            let turn_deg = cross.abs().atan2(dot).to_degrees();
            if turn_deg > EDGE_DOUBLE_BACK_TURN_DEG {
                EdgeTangentOffer::DoublesBack { turn_deg }
            } else {
                offer([a[0] + b[0], a[1] + b[1]], EdgeTangentSource::Bisector)
            }
        }
    })
}

/// Why an annotation cannot be written into the reconstruction.
///
/// Each says what is missing or wrong in a sentence a person can act on,
/// naming a vertex by its index in the edge.
#[derive(Debug, Clone, PartialEq)]
pub enum AnnotationCommitRefusal {
    /// The label is not one the file stores ([`validate_stored_label`]).
    Label(StoredLabelError),
    /// The edge has fewer vertices than a stored edge has
    /// ([`EDGE_MIN_VERTEX_COUNT`]).
    TooFewVertices {
        /// How many it has.
        vertex_count: usize,
    },
    /// A vertex names an image past the image set.
    NoSuchImage {
        /// The vertex.
        vertex: usize,
        /// The image named.
        image: u32,
        /// How many images the reconstruction has.
        image_count: usize,
    },
    /// A vertex's pixel is not finite or lies outside
    /// `[0, width) × [0, height)` of its image's camera.
    PixelOutsideImage {
        /// The vertex.
        vertex: usize,
        /// The image.
        image: u32,
        /// The pixel.
        pixel: [f64; 2],
        /// The camera's width in pixels.
        width: u32,
        /// The camera's height in pixels.
        height: u32,
    },
    /// A vertex's tangent is not finite or not of unit length within
    /// [`EDGE_TANGENT_LENGTH_TOLERANCE`].
    TangentNotUnit {
        /// The vertex.
        vertex: usize,
        /// The tangent held.
        tangent: [f32; 2],
    },
    /// A vertex has neither side flag set.
    NoSide {
        /// The vertex.
        vertex: usize,
    },
    /// The row the commit was asked to replace is not there.
    NoSuchRow(NoSuchAnnotation),
    /// The annotations with the item written are not ones a file may hold,
    /// in the words of the format's own check. The item's own vertices and
    /// label are checked before this, so it names another stored row or the
    /// counts.
    Invalid(String),
}

impl std::fmt::Display for AnnotationCommitRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnnotationCommitRefusal::Label(error) => write!(f, "{error}"),
            AnnotationCommitRefusal::TooFewVertices { vertex_count } => write!(
                f,
                "a stored edge has at least {EDGE_MIN_VERTEX_COUNT} vertices, and this one has \
                 {vertex_count}"
            ),
            AnnotationCommitRefusal::NoSuchImage {
                vertex,
                image,
                image_count,
            } => write!(
                f,
                "vertex {vertex} is in image {image}, past the reconstruction's {image_count} \
                 images"
            ),
            AnnotationCommitRefusal::PixelOutsideImage {
                vertex,
                image,
                pixel,
                width,
                height,
            } => write!(
                f,
                "vertex {vertex}'s pixel ({}, {}) is outside image {image}, which is \
                 [0, {width}) x [0, {height})",
                pixel[0], pixel[1]
            ),
            AnnotationCommitRefusal::TangentNotUnit { vertex, tangent } => write!(
                f,
                "vertex {vertex}'s tangent ({}, {}) is not a unit vector: its length must be \
                 finite and differ from 1 by at most {EDGE_TANGENT_LENGTH_TOLERANCE}",
                tangent[0], tangent[1]
            ),
            AnnotationCommitRefusal::NoSide { vertex } => write!(
                f,
                "vertex {vertex} has neither side flag set: a vertex states a surface to the \
                 left of the edge, to the right, or both"
            ),
            AnnotationCommitRefusal::NoSuchRow(missing) => write!(f, "{missing}"),
            AnnotationCommitRefusal::Invalid(reason) => {
                write!(f, "the annotations would not be valid: {reason}")
            }
        }
    }
}

impl std::error::Error for AnnotationCommitRefusal {}

/// What [`commit_annotation`] wrote.
#[derive(Debug, Clone)]
pub struct AnnotationCommit {
    /// The reconstruction with the annotation written. Its base is the same
    /// `Arc` as the one committed into, and its point overlay the same edits
    /// ([`EditedReconstruction::with_annotations`]). Where nothing was
    /// written it is a clone of the value committed into.
    pub value: EditedReconstruction,
    /// The kind of the row written.
    pub kind: AnnotationKind,
    /// The row written, or, where nothing was written, the row that already
    /// holds the item.
    pub index: u32,
    /// Whether a stored row was replaced, rather than one appended.
    pub replaced: bool,
    /// `false` where the row already held exactly what the item holds, as the
    /// file stores it, so the caller pushes no version.
    pub wrote: bool,
}

impl AnnotationCommit {
    /// The sentence the log records, given the name the caller knows the
    /// reconstruction by: `Committed edge #2 in dino` for a replaced row,
    /// `Added edge #4 in dino` for an appended one, and a no-effect sentence
    /// where nothing was written.
    pub fn label(&self, node: &str) -> String {
        let title = annotation_title(self.kind, self.index);
        if !self.wrote {
            format!("Committed {title} in {node}: no effect, the row already holds it")
        } else if self.replaced {
            format!("Committed {title} in {node}")
        } else {
            format!("Added {title} in {node}")
        }
    }
}

/// What a commit of an item does, once every refusal has been asked.
enum Planned {
    /// Row `index` already holds the item, so nothing is written.
    NoEffect { index: u32 },
    /// The annotations with the item written at row `index`.
    Write {
        annotations: Box<AnnotationsData>,
        index: u32,
    },
}

/// The row `item` writes, as the file stores it, once the label, the number
/// of vertices and each vertex have been checked.
fn checked_edge(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
) -> Result<EdgeAnnotationRow, AnnotationCommitRefusal> {
    let EditableAnnotationBody::Edge(edge) = &item.body;
    validate_stored_label(&item.label).map_err(AnnotationCommitRefusal::Label)?;
    if edge.vertices.len() < EDGE_MIN_VERTEX_COUNT {
        return Err(AnnotationCommitRefusal::TooFewVertices {
            vertex_count: edge.vertices.len(),
        });
    }
    for (vertex, v) in edge.vertices.iter().enumerate() {
        check_place(base, vertex, v.image, v.pixel)?;
        if !tangent_is_unit(v.tangent) {
            return Err(AnnotationCommitRefusal::TangentNotUnit {
                vertex,
                tangent: v.tangent,
            });
        }
        if !v.sides.any() {
            return Err(AnnotationCommitRefusal::NoSide { vertex });
        }
    }
    Ok(EdgeAnnotationRow {
        vertices: edge.vertices.iter().map(EdgeVertex::from).collect(),
        label: item.label.clone(),
    })
}

/// Every refusal a commit of `item` into `base` makes, and what it writes
/// where it makes none.
fn planned(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
    origin_row: Option<u32>,
) -> Result<Planned, AnnotationCommitRefusal> {
    let row = checked_edge(base, item)?;
    let kind = item.kind();
    let held = base.annotations();
    let mut rows: Vec<EdgeAnnotationRow> = held
        .edge
        .as_ref()
        .map(EdgeAnnotationsData::rows)
        .unwrap_or_default();
    let index = match origin_row {
        Some(at) => {
            let Some(stored) = rows.get_mut(at as usize) else {
                return Err(AnnotationCommitRefusal::NoSuchRow(NoSuchAnnotation {
                    kind,
                    index: at,
                    count: kind.count(held),
                }));
            };
            if *stored == row {
                return Ok(Planned::NoEffect { index: at });
            }
            *stored = row;
            at
        }
        None => {
            rows.push(row);
            (rows.len() - 1) as u32
        }
    };
    let edges = EdgeAnnotationsData::from_rows(&rows);
    // The rows as a whole are asked what a file's are, by the check the
    // reader, the writer and the verifier share, so a commit never gives a
    // value a save would refuse.
    let images = &base.base.image_set;
    let camera_indexes: Vec<u32> = images.images.iter().map(|i| i.camera_index).collect();
    let cameras: Vec<SfmrCamera> = images.cameras.iter().map(SfmrCamera::from).collect();
    validate_edge_annotations(&edges, &camera_indexes, &cameras)
        .map_err(AnnotationCommitRefusal::Invalid)?;
    Ok(Planned::Write {
        // The other kinds of annotation stay as `base` holds them.
        annotations: Box::new(AnnotationsData {
            edge: Some(edges),
            ..held.clone()
        }),
        index,
    })
}

/// Why `item` cannot be written into `base`, or `Ok` when it can: each
/// refusal [`commit_annotation`] makes, without building the value.
///
/// What a caller greys a commit button with, asked of the item the button
/// would commit, so the button and the step give one answer. `origin_row` is
/// the row the item's origin resolves to in `base`, as [`commit_annotation`]
/// takes it.
pub fn commit_annotation_preconditions(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
    origin_row: Option<u32>,
) -> Result<(), AnnotationCommitRefusal> {
    planned(base, item, origin_row).map(|_| ())
}

/// Write `item` into `base`: replace row `origin_row` of its kind, or append
/// a row where `origin_row` is `None`.
///
/// The caller resolves the item's origin to a row of `base` first. The new
/// value replaces the edges and nothing else: it shares `base`'s base and
/// carries its point overlay and its distances across unchanged
/// ([`EditedReconstruction::with_annotations`]).
///
/// A row that already holds exactly what the item holds, as the file stores
/// it (`float32` pixels and tangents), is not written: the commit reports
/// `wrote: false` and the caller pushes no version.
///
/// # Errors
///
/// Every refusal [`commit_annotation_preconditions`] makes: a label that
/// is not one the file stores, fewer than [`EDGE_MIN_VERTEX_COUNT`] vertices,
/// a vertex in an image past the image set or at a pixel outside its image,
/// a tangent that is not a unit vector, a vertex with neither side flag set,
/// a row past the rows, and annotations the format's check refuses. A tangent
/// is not compared with the neighbouring vertices, two neighbouring vertices
/// may be at one pixel, and a vertex whose pixel no square of the
/// reconstruction holds does not stop a commit.
pub fn commit_annotation(
    base: &EditedReconstruction,
    item: &EditableAnnotation,
    origin_row: Option<u32>,
) -> Result<AnnotationCommit, AnnotationCommitRefusal> {
    let kind = item.kind();
    Ok(match planned(base, item, origin_row)? {
        Planned::NoEffect { index } => AnnotationCommit {
            value: base.clone(),
            kind,
            index,
            replaced: true,
            wrote: false,
        },
        Planned::Write { annotations, index } => AnnotationCommit {
            value: base.with_annotations(*annotations),
            kind,
            index,
            replaced: origin_row.is_some(),
            wrote: true,
        },
    })
}

/// Delete the stored annotation at row `index` of `kind` from `base`: a
/// direct edit of the reconstruction, as deleting a measurement is, and no
/// bench step.
///
/// Gives back the value, which shares `base`'s base and point overlay
/// ([`EditedReconstruction::with_annotations`]), and the row map of the kind:
/// entry `i` is where row `i` went, `None` for the deleted row. The rows
/// after it move down by one. Deleting the last row of a kind leaves the kind
/// absent, as a file with none of it stores it.
pub fn delete_annotation(
    base: &EditedReconstruction,
    kind: AnnotationKind,
    index: u32,
) -> Result<(EditedReconstruction, Vec<Option<u32>>), NoSuchAnnotation> {
    let count = kind.count(base.annotations());
    let missing = NoSuchAnnotation { kind, index, count };
    if index as usize >= count {
        return Err(missing);
    }
    match kind {
        AnnotationKind::Edge => {
            let Some(held) = base.annotations().edge.as_ref() else {
                return Err(missing);
            };
            let mut rows = held.rows();
            rows.remove(index as usize);
            let map = (0..count as u32)
                .map(|i| match i.cmp(&index) {
                    std::cmp::Ordering::Less => Some(i),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some(i - 1),
                })
                .collect();
            let annotations = AnnotationsData {
                edge: (!rows.is_empty()).then(|| EdgeAnnotationsData::from_rows(&rows)),
                ..base.annotations().clone()
            };
            Ok((base.with_annotations(annotations), map))
        }
    }
}
