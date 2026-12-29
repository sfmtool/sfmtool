// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the editable annotation: the item, putting a stored
//! edge on the bench or starting a new one from a vertex, the steps that edit
//! its vertices and its label, the tangent offered for a vertex, and the
//! commit that writes it back.
//!
//! `specs/core/bench/editable-annotation.md` is the design. The item is a
//! plain value like the track and the measurement, and each step gives back
//! the next value and leaves its inputs as they were.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods};

use sfmtool_core::bench::{
    add_edge_vertex as core_add_edge_vertex, commit_annotation as core_commit_annotation,
    default_edge_label as core_default_edge_label,
    offer_edge_vertex_tangent as core_offer_edge_vertex_tangent,
    put_annotation as core_put_annotation, remove_edge_vertex as core_remove_edge_vertex,
    reverse_edge as core_reverse_edge, set_annotation_label as core_set_annotation_label,
    set_edge_sides as core_set_edge_sides, set_edge_vertex as core_set_edge_vertex,
    set_edge_vertex_sides as core_set_edge_vertex_sides,
    set_edge_vertex_tangent as core_set_edge_vertex_tangent, start_edge as core_start_edge,
    AnnotationKind, EdgeSides, EdgeTangentOffer, EditableAnnotation, EditableAnnotationBody,
};

use super::PyBench;
use crate::helpers::value_err;
use crate::reconstruction::edited::PyEditedReconstruction;

/// The kind `name` spells, or a ``ValueError`` naming the kinds there are.
fn kind_named(name: &str) -> PyResult<AnnotationKind> {
    AnnotationKind::from_name(name).ok_or_else(|| {
        let kinds: Vec<&str> = AnnotationKind::ALL.iter().map(|k| k.name()).collect();
        PyValueError::new_err(format!(
            "{name:?} is not a kind of annotation; the kinds are {kinds:?}"
        ))
    })
}

/// A ``(left, right)`` pair of booleans as side flags.
fn sides_of(sides: (bool, bool)) -> EdgeSides {
    EdgeSides {
        left: sides.0,
        right: sides.1,
    }
}

/// One vertex as Python reads it: ``(image, (x, y), (tx, ty), (left, right))``.
type PyVertex = (u32, (f64, f64), (f32, f32), (bool, bool));

/// An annotation being worked on: where it came from, and what it will write.
///
/// It holds only what the file stores of an annotation: for an edge, its
/// vertices in order, each an image, a pixel, the edge's tangent there and
/// two side flags, and the label. No 3D position is held.
///
/// A plain value, as :class:`EditableTrack` is.
#[pyclass(name = "EditableAnnotation", module = "sfmtool.bench")]
#[derive(Clone)]
pub struct PyEditableAnnotation {
    pub(crate) inner: Arc<EditableAnnotation>,
}

impl PyEditableAnnotation {
    /// The wrapper around a core item.
    fn wrap(inner: EditableAnnotation) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }
}

#[pymethods]
impl PyEditableAnnotation {
    /// The kind of annotation, ``"edge"``.
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind().name()
    }

    /// The annotation's own label, written into the file on commit. A commit
    /// needs it to be a label :func:`set_annotation_label` takes, and it is
    /// not the item's label on the bench.
    #[getter]
    fn label(&self) -> String {
        self.inner.label.clone()
    }

    /// The stored row this annotation was put on the bench from, as
    /// ``{"version": ..., "kind": ..., "index": ...}``, or ``None`` for one
    /// with no row to replace.
    #[getter]
    fn origin<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.origin {
            None => Ok(None),
            Some(origin) => {
                let d = PyDict::new(py);
                d.set_item("version", origin.version)?;
                d.set_item("kind", origin.kind.name())?;
                d.set_item("index", origin.index)?;
                Ok(Some(d))
            }
        }
    }

    /// The edge's vertices in the order the polyline is parametrised, each
    /// ``(image, (x, y), (tx, ty), (left, right))``: the image's index, the
    /// pixel in it, the edge's unit tangent there in that image's pixel axes,
    /// and whether there is a surface to the left of the edge and to its
    /// right.
    #[getter]
    fn vertices(&self) -> Vec<PyVertex> {
        let EditableAnnotationBody::Edge(edge) = &self.inner.body;
        edge.vertices
            .iter()
            .map(|v| {
                (
                    v.image,
                    (v.pixel[0], v.pixel[1]),
                    (v.tangent[0], v.tangent[1]),
                    (v.sides.left, v.sides.right),
                )
            })
            .collect()
    }

    /// This annotation with its origin set to row `index` at `version`, and
    /// nothing else changed: what a caller re-seats a committed annotation
    /// on, so a second commit of it replaces what the first wrote.
    fn with_origin(&self, version: u64, index: u32) -> Self {
        Self::wrap(self.inner.with_origin(version, index))
    }

    fn __repr__(&self) -> String {
        format!(
            "EditableAnnotation(kind={}, label={:?}, {} vertices)",
            self.inner.kind(),
            self.inner.label,
            self.inner.vertex_count()
        )
    }
}

/// Put the stored annotation at row `index` of `kind` on the bench.
///
/// The item copies the row's vertices and label, and its origin is that row
/// at `version`, the caller's own numbering of the version `edited` is. Its
/// label on the bench is minted from the kind and the row, ``"edge #2"``,
/// with a collision suffix where another item holds it. A row past the
/// kind's rows is a ``ValueError`` naming the count.
///
/// Returns ``(Bench, EditableAnnotation)``.
#[pyfunction]
#[pyo3(signature = (bench, edited, kind, index, *, version = 0))]
fn put_annotation(
    bench: &PyBench,
    edited: &PyEditedReconstruction,
    kind: &str,
    index: u32,
    version: u64,
) -> PyResult<(PyBench, PyEditableAnnotation)> {
    let kind = kind_named(kind)?;
    let (next, label) = core_put_annotation(&bench.inner, &edited.inner, kind, index, version)
        .map_err(value_err)?;
    let annotation = PyEditableAnnotation {
        inner: Arc::clone(next.annotation(&label).expect("just put on")),
    };
    Ok((PyBench { inner: next }, annotation))
}

/// Put a new edge on the bench with one vertex, at pixel `xy` of image
/// `image`, with the tangent `tangent` and the side flags `sides`.
///
/// `tangent` is any finite direction ``(tx, ty)`` that is not zero, in the
/// pixel axes of `image`, pointing the way the edge goes on; it is held as a
/// unit vector. `sides` is ``(left, right)``, whether there is a surface to
/// the left of the edge and to its right when driving along the tangent on
/// the image, and at least one of the two is ``True``. The edge has no
/// origin, so its commit appends a row, and its own label is
/// :func:`default_edge_label`'s, ``"edge 1"``. Its label on the bench is
/// minted from where it starts, ``"edge from IMG_0042@142,198"``. An image
/// past `edited`'s images, a pixel outside its image, a tangent that is zero
/// or not finite, and ``(False, False)`` are each a ``ValueError``.
///
/// Returns ``(Bench, EditableAnnotation)``.
#[pyfunction]
fn start_edge(
    bench: &PyBench,
    edited: &PyEditedReconstruction,
    image: u32,
    xy: (f64, f64),
    tangent: (f64, f64),
    sides: (bool, bool),
) -> PyResult<(PyBench, PyEditableAnnotation)> {
    let (next, label) = core_start_edge(
        &bench.inner,
        &edited.inner,
        image,
        [xy.0, xy.1],
        [tangent.0, tangent.1],
        sides_of(sides),
    )
    .map_err(value_err)?;
    let annotation = PyEditableAnnotation {
        inner: Arc::clone(next.annotation(&label).expect("just put on")),
    };
    Ok((PyBench { inner: next }, annotation))
}

/// The label a new edge on `bench` over `edited` starts with, ``"edge N"``:
/// the smallest ``N`` from 1 that no stored edge of `edited` and no
/// annotation on `bench` holds as its own label.
#[pyfunction]
fn default_edge_label(bench: &PyBench, edited: &PyEditedReconstruction) -> String {
    core_default_edge_label(&bench.inner, &edited.inner)
}

/// `annotation` with its own label set to `label`, and nothing else changed.
///
/// The label is kept as given. One the file does not store is a
/// ``ValueError``: one that is empty or only white space, has more than 512
/// characters, or holds a control character or a line break. Returns the new
/// :class:`EditableAnnotation` and leaves `annotation` as it was.
#[pyfunction]
fn set_annotation_label(
    annotation: &PyEditableAnnotation,
    label: &str,
) -> PyResult<PyEditableAnnotation> {
    core_set_annotation_label(&annotation.inner, label)
        .map(PyEditableAnnotation::wrap)
        .map_err(value_err)
}

/// `annotation` with one more vertex, which takes index `index`: the number
/// of vertices for a vertex at the end, and ``k`` from 1 for one between
/// vertices ``k - 1`` and ``k``.
///
/// The vertex is at pixel `xy` of image `image`, which may be any image of
/// `edited`, with the tangent `tangent`, held as a unit vector. With `sides`
/// ``None`` it takes the flags of the vertex before it, also where that one
/// is in another image. An index of 0 or past the vertices, an image past the
/// images, a pixel outside its image, a tangent that is zero or not finite,
/// and ``(False, False)`` are each a ``ValueError``. Returns the new
/// :class:`EditableAnnotation` and leaves `annotation` as it was.
#[pyfunction]
#[pyo3(signature = (edited, annotation, index, image, xy, tangent, sides = None))]
fn add_edge_vertex(
    edited: &PyEditedReconstruction,
    annotation: &PyEditableAnnotation,
    index: usize,
    image: u32,
    xy: (f64, f64),
    tangent: (f64, f64),
    sides: Option<(bool, bool)>,
) -> PyResult<PyEditableAnnotation> {
    core_add_edge_vertex(
        &edited.inner,
        &annotation.inner,
        index,
        image,
        [xy.0, xy.1],
        [tangent.0, tangent.1],
        sides.map(sides_of),
    )
    .map(PyEditableAnnotation::wrap)
    .map_err(value_err)
}

/// `annotation` with vertex `vertex` moved to pixel `xy` of image `image`.
///
/// The vertex keeps its side flags. With `tangent` ``None`` it keeps its
/// tangent, which is allowed only while it stays in its image: a move to
/// another image needs the tangent there. A vertex past the vertices, an
/// image past the images, a pixel outside its image, a move to another image
/// with no tangent, and a tangent that is zero or not finite are each a
/// ``ValueError``. Returns the new :class:`EditableAnnotation` and leaves
/// `annotation` as it was.
#[pyfunction]
#[pyo3(signature = (edited, annotation, vertex, image, xy, tangent = None))]
fn set_edge_vertex(
    edited: &PyEditedReconstruction,
    annotation: &PyEditableAnnotation,
    vertex: usize,
    image: u32,
    xy: (f64, f64),
    tangent: Option<(f64, f64)>,
) -> PyResult<PyEditableAnnotation> {
    core_set_edge_vertex(
        &edited.inner,
        &annotation.inner,
        vertex,
        image,
        [xy.0, xy.1],
        tangent.map(|t| [t.0, t.1]),
    )
    .map(PyEditableAnnotation::wrap)
    .map_err(value_err)
}

/// `annotation` with the tangent of vertex `vertex` set to `tangent`, held
/// as a unit vector, and nothing else changed.
///
/// A vertex past the vertices and a tangent that is zero or not finite are
/// each a ``ValueError``. Returns the new :class:`EditableAnnotation` and
/// leaves `annotation` as it was.
#[pyfunction]
fn set_edge_vertex_tangent(
    annotation: &PyEditableAnnotation,
    vertex: usize,
    tangent: (f64, f64),
) -> PyResult<PyEditableAnnotation> {
    core_set_edge_vertex_tangent(&annotation.inner, vertex, [tangent.0, tangent.1])
        .map(PyEditableAnnotation::wrap)
        .map_err(value_err)
}

/// `annotation` with the side flags of vertex `vertex` set to `sides`,
/// ``(left, right)``, and nothing else changed.
///
/// A vertex past the vertices and ``(False, False)`` are each a
/// ``ValueError``. Returns the new :class:`EditableAnnotation` and leaves
/// `annotation` as it was.
#[pyfunction]
fn set_edge_vertex_sides(
    annotation: &PyEditableAnnotation,
    vertex: usize,
    sides: (bool, bool),
) -> PyResult<PyEditableAnnotation> {
    core_set_edge_vertex_sides(&annotation.inner, vertex, sides_of(sides))
        .map(PyEditableAnnotation::wrap)
        .map_err(value_err)
}

/// `annotation` with the side flags of every vertex set to `sides`,
/// ``(left, right)``, and nothing else changed. ``(False, False)`` is a
/// ``ValueError``.
#[pyfunction]
fn set_edge_sides(
    annotation: &PyEditableAnnotation,
    sides: (bool, bool),
) -> PyResult<PyEditableAnnotation> {
    core_set_edge_sides(&annotation.inner, sides_of(sides))
        .map(PyEditableAnnotation::wrap)
        .map_err(value_err)
}

/// `annotation` with its vertices in the opposite order, each with its
/// tangent negated and its two side flags exchanged, so that every tangent
/// still points the way the vertex index increases and every flag states the
/// same side of the edge in the photograph as before.
#[pyfunction]
fn reverse_edge(annotation: &PyEditableAnnotation) -> PyEditableAnnotation {
    PyEditableAnnotation::wrap(core_reverse_edge(&annotation.inner))
}

/// `annotation` without vertex `vertex`, the other vertices keeping their
/// order, tangents and flags.
///
/// A vertex past the vertices, and the only vertex of an edge, are each a
/// ``ValueError``. Returns the new :class:`EditableAnnotation` and leaves
/// `annotation` as it was.
#[pyfunction]
fn remove_edge_vertex(
    annotation: &PyEditableAnnotation,
    vertex: usize,
) -> PyResult<PyEditableAnnotation> {
    core_remove_edge_vertex(&annotation.inner, vertex)
        .map(PyEditableAnnotation::wrap)
        .map_err(value_err)
}

/// A tangent to offer for vertex `vertex` of `annotation`, worked out from
/// its neighbours in its own image by their pixels.
///
/// Returns a dict with ``tangent``, a unit ``(tx, ty)`` or ``None``;
/// ``from``, which neighbours it is from, ``"next_vertex"``,
/// ``"previous_vertex"`` or ``"bisector"``, or ``None``; and ``reason``, the
/// sentence that says why none is offered, or ``None`` where one is. None is
/// offered where no neighbour is in the vertex's image at another pixel, and
/// where the edge doubles back at the vertex. The annotation is not changed:
/// a caller that takes the offer sets it with :func:`set_edge_vertex_tangent`.
/// A vertex past the vertices is a ``ValueError``.
#[pyfunction]
fn offer_edge_vertex_tangent(
    py: Python<'_>,
    annotation: &PyEditableAnnotation,
    vertex: usize,
) -> PyResult<Py<PyDict>> {
    let offer = core_offer_edge_vertex_tangent(&annotation.inner, vertex).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("tangent", offer.tangent().map(|t| (t[0], t[1])))?;
    let from = match offer {
        EdgeTangentOffer::Tangent { from, .. } => Some(from.name()),
        _ => None,
    };
    d.set_item("from", from)?;
    d.set_item("reason", offer.reason())?;
    Ok(d.unbind())
}

/// Write `annotation` into `edited`: replace row `origin_row` of its kind, or
/// append a row where `origin_row` is ``None``.
///
/// The caller resolves the annotation's origin to a row of `edited` first.
/// The new value shares `edited`'s points, tracks and patch bitmaps and
/// carries its point edits and measurements across unchanged. A row that
/// already holds exactly what the annotation holds, as the file stores it, is
/// not written.
///
/// Refused with a ``ValueError`` naming what is wrong: a label that
/// :func:`set_annotation_label` refuses, an edge of fewer than two vertices, an
/// image past the image set, a pixel outside its image, a tangent that is not a
/// unit vector, a vertex with neither side flag set, or a row past the rows.
///
/// Returns ``(EditedReconstruction, report)``. The report carries ``index``,
/// the row written (or the row that already holds it); ``replaced``, whether
/// a row was replaced rather than appended; ``wrote``, whether anything was
/// written; and ``label``, the sentence a log records.
#[pyfunction]
#[pyo3(signature = (edited, annotation, origin_row = None, *, node = "the reconstruction"))]
fn commit_annotation(
    py: Python<'_>,
    edited: &PyEditedReconstruction,
    annotation: &PyEditableAnnotation,
    origin_row: Option<u32>,
    node: &str,
) -> PyResult<(PyEditedReconstruction, Py<PyDict>)> {
    let commit =
        core_commit_annotation(&edited.inner, &annotation.inner, origin_row).map_err(value_err)?;
    let d = PyDict::new(py);
    d.set_item("index", commit.index)?;
    d.set_item("replaced", commit.replaced)?;
    d.set_item("wrote", commit.wrote)?;
    d.set_item("label", commit.label(node))?;
    Ok((
        PyEditedReconstruction {
            inner: commit.value,
        },
        d.unbind(),
    ))
}

/// Register the annotation bindings on the `sfmtool.bench` submodule.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEditableAnnotation>()?;
    m.add_function(wrap_pyfunction!(put_annotation, m)?)?;
    m.add_function(wrap_pyfunction!(start_edge, m)?)?;
    m.add_function(wrap_pyfunction!(default_edge_label, m)?)?;
    m.add_function(wrap_pyfunction!(set_annotation_label, m)?)?;
    m.add_function(wrap_pyfunction!(add_edge_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(set_edge_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(set_edge_vertex_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(set_edge_vertex_sides, m)?)?;
    m.add_function(wrap_pyfunction!(set_edge_sides, m)?)?;
    m.add_function(wrap_pyfunction!(reverse_edge, m)?)?;
    m.add_function(wrap_pyfunction!(remove_edge_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(offer_edge_vertex_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(commit_annotation, m)?)?;
    Ok(())
}
