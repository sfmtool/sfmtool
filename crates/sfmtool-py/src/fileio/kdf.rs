// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for `.kdf` file I/O: `write_kdf`, `read_kdf`,
//! `read_kdf_metadata` and `verify_kdf`, the four every format has, and
//! `verify_sift_sources`, which only `.kdf` needs.
//!
//! The format crate `sfmtool-kdf-format` reads, validates and verifies the
//! file. A forest is converted to and from the format's neutral trees by
//! `sfmtool-core`, whose `KdForestU8::write_kdf_ordered` and
//! `KdForestU8::read_kdf` these call. The file-backed query object,
//! `LazyKdForest`, is in `sfmtool.spatial` beside the eager `KdForest`.

use std::path::PathBuf;

use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::features::kdforest::KdForestU8;
use sfmtool_core::progress::Progress;
use sfmtool_kdf_format::{
    kdf_summary, FeatureOrigin, KdfError, KdfOpenOptions, KdfSiftSources, KdfWorkspaceContents,
    KdfWorkspaceMetadata, KdfWriteOptions,
};

use crate::format_errors::{fault_to_py, Direction, FormatFault};
use crate::helpers::py_to_u128_bytes;
use crate::progress::{run, PyProgress, Watch};
use crate::spatial::kdforest::PyKdForest;

/// Map a `.kdf` error raised while reading, verifying or querying a file onto
/// the closest Python exception.
///
/// The variants split by who is at fault: a bad argument is a `ValueError`, a
/// budget that cannot hold what was asked for is a `MemoryError`, a damaged or
/// malformed file is an `OSError`, and a missing source file is a
/// `FileNotFoundError`. Collapsing all of them into one exception type would
/// make a benchmark sweep unable to tell "this cache budget is too small"
/// (retry smaller) from "this file is corrupt" (stop). The variants every
/// format shares go through the table in [`crate::format_errors`].
///
/// A cancelled operation, which the `progress` of `read_kdf`, `verify_kdf`,
/// `verify_sift_sources` and `constellation_at_pixel` can stop, is an
/// `InterruptedError`.
pub(crate) fn to_py_err(err: KdfError) -> PyErr {
    kdf_err_to_py(&err, Direction::Read)
}

/// [`to_py_err`] for an error that is shared.
pub(crate) fn shared_to_py_err(err: &KdfError) -> PyErr {
    kdf_err_to_py(err, Direction::Read)
}

/// [`to_py_err`] for a `.kdf` error raised while writing the caller's data, or
/// building a value from it: a structural or shape error there is the
/// caller's, so it is a `ValueError` rather than an `OSError`.
pub(crate) fn write_to_py_err(err: KdfError) -> PyErr {
    kdf_err_to_py(&err, Direction::Write)
}

fn kdf_err_to_py(err: &KdfError, direction: Direction) -> PyErr {
    let message = err.to_string();
    kdf_message_to_py(err, message, direction)
}

/// The exception for `err`, with `message` as its text.
fn kdf_message_to_py(err: KdfError, message: String, direction: Direction) -> PyErr {
    let fault = match err {
        // The class is that of what is wrong with the file; `message` names it.
        KdfError::InFile { source, .. } => return kdf_message_to_py(*source, message, direction),
        KdfError::Cancelled(_) => {
            return pyo3::exceptions::PyInterruptedError::new_err(message);
        }
        KdfError::MissingSource(path) => {
            return pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                "SIFT source is missing: {}",
                path.display()
            ));
        }
        KdfError::ResourceLimit(_) => return pyo3::exceptions::PyMemoryError::new_err(message),
        KdfError::Io(e) => FormatFault::Io(e.kind()),
        KdfError::IoPath { source, .. } => FormatFault::Io(source.kind()),
        KdfError::Zip(_) | KdfError::Json(_) => FormatFault::Container,
        KdfError::InvalidFormat(_) | KdfError::ShapeMismatch(_) | KdfError::Integrity(_) => {
            FormatFault::Content
        }
        KdfError::InvalidQuery(_) | KdfError::InvalidOptions(_) | KdfError::ScalarType { .. } => {
            FormatFault::Request
        }
    };
    fault_to_py(fault, message, direction)
}

/// Build [`KdfSiftSources`] from the plain Python mapping the bindings accept.
///
/// The Rust type wants parallel arrays plus a workspace record; expressing that
/// as one dict keeps the binding free of a class whose only job would be to
/// carry six fields from Python to Rust.
fn parse_sources(sources: &Bound<'_, PyAny>) -> PyResult<KdfSiftSources> {
    fn need<'py>(d: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        d.get_item(key).map_err(|_| {
            pyo3::exceptions::PyKeyError::new_err(format!("sources is missing {key:?}"))
        })
    }
    let workspace = need(sources, "workspace")?;
    let contents = need(&workspace, "contents")?;

    let image_names: Vec<String> = need(sources, "image_names")?.extract()?;
    let feature_tool_hashes = py_to_u128_bytes(&need(sources, "feature_tool_hashes")?)?;
    let sift_content_hashes = py_to_u128_bytes(&need(sources, "sift_content_hashes")?)?;

    // Origins arrive as two parallel uint32 columns, the same shape they are
    // stored in and the shape `resolve_origins` hands back, so a round trip
    // through Python needs no reshaping in either direction.
    let image_indexes: Vec<u32> = need(sources, "image_indexes")?.extract()?;
    let image_feature_indexes: Vec<u32> = need(sources, "image_feature_indexes")?.extract()?;
    if image_indexes.len() != image_feature_indexes.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "image_indexes has {} entries but image_feature_indexes has {}",
            image_indexes.len(),
            image_feature_indexes.len()
        )));
    }

    let positions: PyReadonlyArray2<'_, f32> = need(sources, "positions")?.extract()?;
    let affine_shapes: PyReadonlyArray3<'_, f32> = need(sources, "affine_shapes")?.extract()?;
    let positions = positions.as_array();
    let affine_shapes = affine_shapes.as_array();
    if positions.shape() != [image_indexes.len(), 2]
        || affine_shapes.shape() != [image_indexes.len(), 2, 2]
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "positions must be (N, 2) and affine_shapes (N, 2, 2) for N={}",
            image_indexes.len()
        )));
    }
    let geometry = (0..image_indexes.len())
        .map(|i| {
            [
                [positions[[i, 0]], positions[[i, 1]]],
                [affine_shapes[[i, 0, 0]], affine_shapes[[i, 0, 1]]],
                [affine_shapes[[i, 1, 0]], affine_shapes[[i, 1, 1]]],
            ]
        })
        .collect();

    // A JSON *string* rather than a Python object: this crate has no
    // Python-to-serde_json bridge, and adding one for a provenance field no
    // benchmark reads would be a dependency for a single call site. Callers
    // already hold this value as workspace JSON, so `json.dumps` is a no-op for
    // them and an explicit parse error for anything else.
    let feature_options: String = need(&contents, "feature_options")?.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "sources['workspace']['contents']['feature_options'] must be a JSON string",
        )
    })?;
    let feature_options: serde_json::Value = serde_json::from_str(&feature_options)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("feature_options: {e}")))?;

    Ok(KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: need(&workspace, "absolute_path")?.extract()?,
            relative_path: need(&workspace, "relative_path")?.extract()?,
            contents: KdfWorkspaceContents {
                feature_tool: need(&contents, "feature_tool")?.extract()?,
                feature_type: need(&contents, "feature_type")?.extract()?,
                feature_options,
                feature_prefix_dir: need(&contents, "feature_prefix_dir")?.extract()?,
            },
        },
        image_names,
        feature_tool_hashes,
        sift_content_hashes,
        origins: image_indexes
            .into_iter()
            .zip(image_feature_indexes)
            .map(|(image_index, image_feature_index)| FeatureOrigin {
                image_index,
                image_feature_index,
            })
            .collect(),
        geometry,
    })
}

/// Export an in-memory forest to a `.kdf`.
///
/// Implemented as a free function rather than a `KdForest` method because it
/// belongs to the persistence layer, not to the index: the eager forest is
/// usable, and testable, with no `.kdf` support compiled in at all.
///
/// Args:
///     forest: The `KdForest` to write.
///     path: Destination; the call fails if it already exists.
///     descriptor_block_bytes: Target size of one descriptor block
///         (default 2 KiB).
///     chunk_bytes: Target decoded size of one tree chunk (default 1 MiB).
///     compression_level: zstd level (default 3).
///     origin_block_rows: Rows per origin block (default 131072).
///     sources: Optional dict of SIFT provenance with keys `workspace`,
///         `image_names`, `feature_tool_hashes`, `sift_content_hashes`,
///         `image_indexes`, `image_feature_indexes`, `positions`, and
///         `affine_shapes`.
///     descriptor_order: Order the corpus is stored in, as a permutation
///         of 0..N where entry r is the feature at row r. None uses tree 0's
///         leaf order. Any permutation is valid — the stored row map is what a
///         reader follows — so this selects an ordering policy without changing
///         the file format.
///
/// Raises:
///     FileExistsError: `path` already exists. Writing goes through a sibling
///         temporary file and publishes only a complete archive, so an
///         interrupted export never leaves a half-written `.kdf` in place.
///     ValueError: The options or the sources are inconsistent, an image name
///         is not a path relative to the workspace directory, or two images
///         have one name.
#[pyfunction]
#[pyo3(signature = (forest, path, *, descriptor_block_bytes=None, chunk_bytes=None,
                    compression_level=None, origin_block_rows=None, sources=None,
                    descriptor_order=None))]
#[allow(clippy::too_many_arguments)]
pub fn write_kdf(
    py: Python<'_>,
    forest: PyRef<'_, PyKdForest>,
    path: PathBuf,
    descriptor_block_bytes: Option<usize>,
    chunk_bytes: Option<usize>,
    compression_level: Option<i32>,
    origin_block_rows: Option<usize>,
    sources: Option<&Bound<'_, PyAny>>,
    descriptor_order: Option<Vec<u32>>,
) -> PyResult<()> {
    let mut options = KdfWriteOptions::default();
    if let Some(v) = descriptor_block_bytes {
        options.target_descriptor_block_bytes = v;
    }
    if let Some(v) = chunk_bytes {
        options.target_chunk_bytes = v;
    }
    if let Some(v) = compression_level {
        options.compression_level = v;
    }
    if let Some(v) = origin_block_rows {
        options.origin_block_rows = v;
    }
    let sources = sources.map(parse_sources).transpose()?;

    let inner = forest.inner();
    py.detach(|| {
        inner.write_kdf_ordered(
            &path,
            sources.as_ref(),
            &options,
            descriptor_order.as_deref(),
            &Progress::none(),
        )
    })
    .map_err(write_to_py_err)
}

/// Load a `.kdf` fully into memory as a `KdForest`.
///
/// The third option between querying a file lazily and rebuilding an index from
/// the descriptor corpus. The file stores the exact topology, leaf order and
/// feature IDs of the forest it was written from, so this is decompression and
/// reassembly rather than a build — no median splits and no randomization to
/// reproduce — and the result answers exactly as the original did.
///
/// Use it when many queries will follow: it pays the whole file's read up front
/// and then queries at in-memory speed, where `LazyKdForest` pays almost nothing
/// up front and more per query.
///
/// Args:
///     path: The `.kdf` file to load.
///     max_chunk_bytes / max_compressed_bytes / max_metadata_bytes: reader
///         limits, as for `LazyKdForest`. The cache only buffers the load here,
///         so its budget bounds working memory during the read, not after.
///     progress: A `sfmtool.progress.Progress` that receives the count of
///         tree chunks and descriptor blocks read, as `block`, and stops the
///         read when it is cancelled.
///
/// Returns:
///     A `KdForest` holding the corpus and every tree.
///
/// Raises:
///     OSError: The file is malformed, two of its images have one name, or a
///         hash does not match.
///     MemoryError: A limit is too small for the file's chunks.
///     InterruptedError: `progress` was cancelled.
#[pyfunction]
#[pyo3(signature = (path, *, cache_bytes=None, max_chunk_bytes=None,
                    max_compressed_bytes=None, max_metadata_bytes=None, progress=None))]
pub fn read_kdf(
    py: Python<'_>,
    path: PathBuf,
    cache_bytes: Option<usize>,
    max_chunk_bytes: Option<usize>,
    max_compressed_bytes: Option<usize>,
    max_metadata_bytes: Option<usize>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<PyKdForest> {
    let mut options = KdfOpenOptions::default();
    if let Some(v) = cache_bytes {
        options.cache_bytes = v;
        options.max_in_flight_bytes = v;
    }
    if let Some(v) = max_chunk_bytes {
        options.max_chunk_bytes = v;
    }
    if let Some(v) = max_compressed_bytes {
        options.max_compressed_bytes = v;
    }
    if let Some(v) = max_metadata_bytes {
        options.max_metadata_bytes = v;
    }
    let inner = run(py, progress.as_deref(), Watch::AtEvents, |p| {
        KdForestU8::read_kdf(&path, options, p)
    })?
    .map_err(to_py_err)?;
    Ok(PyKdForest::from_inner(inner))
}

/// Read a `.kdf`'s metadata, and account for its size, without decoding any
/// payload.
///
/// It reads the ZIP central directory and the JSON entries only, so it costs
/// the same on a 5 GB file as on a 5 KB one, and splits the total by each
/// section's role.
///
/// Args:
///     path: The `.kdf` to inspect.
///     max_metadata_bytes: Ceiling on the decoded metadata JSON (default 384 MiB,
///         matching the limit an open applies).
///
/// Returns:
///     A dict describing the file: `feature_count`, `dimension`, `scalar_type`,
///     `tree_count`, `descriptor_block_rows`,
///     `target_chunk_bytes`, `chunks_per_tree`, `nodes_per_tree`,
///     `has_sources`, `has_feature_geometry`, `file_bytes`, `payload_compressed_bytes`,
///     `payload_decoded_bytes`, and `sections` — a list of per-role dicts with
///     `section`, `entries`, `compressed_bytes` and `decoded_bytes`.
///
/// `file_bytes` exceeds `payload_compressed_bytes` by the ZIP headers and the
/// central directory, which is a real cost at high entry counts and one no
/// per-section total shows.
///
/// Raises:
///     OSError: The file is not a `.kdf`, is of a version this build does not
///         read, or its metadata breaks a rule of the format.
///     MemoryError: The metadata is larger than `max_metadata_bytes`.
#[pyfunction]
#[pyo3(signature = (path, *, max_metadata_bytes=None))]
pub fn read_kdf_metadata<'py>(
    py: Python<'py>,
    path: PathBuf,
    max_metadata_bytes: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let limit = max_metadata_bytes.unwrap_or_else(|| KdfOpenOptions::default().max_metadata_bytes);
    let summary = py.detach(|| kdf_summary(&path, limit)).map_err(to_py_err)?;

    let d = PyDict::new(py);
    d.set_item("feature_count", summary.feature_count)?;
    d.set_item("dimension", summary.dimension)?;
    d.set_item("scalar_type", &summary.scalar_type)?;
    d.set_item("tree_count", summary.tree_count)?;
    d.set_item("descriptor_block_rows", summary.descriptor_block_rows)?;
    d.set_item("target_chunk_bytes", summary.target_chunk_bytes)?;
    d.set_item("chunks_per_tree", summary.chunks_per_tree.clone())?;
    d.set_item("nodes_per_tree", summary.nodes_per_tree.clone())?;
    d.set_item("has_sources", summary.has_sources)?;
    d.set_item("has_feature_geometry", summary.has_feature_geometry)?;
    d.set_item("file_bytes", summary.file_bytes)?;
    d.set_item("payload_compressed_bytes", summary.payload_compressed_bytes)?;
    d.set_item("payload_decoded_bytes", summary.payload_decoded_bytes)?;

    let sections = PyList::empty(py);
    for section in &summary.sections {
        let entry = PyDict::new(py);
        entry.set_item("section", &section.section)?;
        entry.set_item("entries", section.entries)?;
        entry.set_item("compressed_bytes", section.compressed_bytes)?;
        entry.set_item("decoded_bytes", section.decoded_bytes)?;
        sections.append(entry)?;
    }
    d.set_item("sections", sections)?;
    Ok(d.unbind())
}

/// Verify integrity of a `.kdf` file, reading every entry.
///
/// Recomputes every digest and checks the structural constraints that only a
/// whole-file pass can see: reachability, ID permutations, cross-tree vector
/// equality and split constraints. Opening a file checks none of these beyond
/// the parts it reads, so a lazily-queried file can hold corruption in a chunk
/// no query ever reached — this is what settles that. It also checks that no
/// two images have one name, as opening does. A file of either scalar type is
/// verified.
///
/// Returns a tuple `(is_valid, error_messages)`. The checks stop at the first
/// failure, so a damaged file gives one message.
///
/// `progress`, a `sfmtool.progress.Progress`, receives the count of blocks
/// whose digests were checked, as `block`, over the first half of its range,
/// and the count of trees walked, as `tree`, over the second, and stops the
/// check when it is cancelled.
///
/// Raises:
///     OSError: The file cannot be read, is not a ZIP archive, or holds a
///         zstd frame that does not decode.
///     MemoryError: The file needs more than the default reader limits.
///     InterruptedError: `progress` was cancelled.
#[pyfunction]
#[pyo3(signature = (path, progress=None))]
pub fn verify_kdf(
    py: Python<'_>,
    path: PathBuf,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(bool, Vec<String>)> {
    // The descriptor and geometry digests are taken on the rayon pool, whose
    // workers cannot run Python's signal handlers.
    run(py, progress.as_deref(), Watch::Polled, |p| {
        sfmtool_kdf_format::verify_kdf(&path, p)
    })?
    .map_err(to_py_err)
}

/// Verify the `.sift` files named by a KDF provenance table.
///
/// This is deliberately separate from [`verify_kdf`]: ordinary queries and KDF
/// verification are self-contained and keep working after their source files
/// move or disappear. Call this only when auditing provenance against a live
/// workspace. It checks each referenced SIFT identity, feature bound, and
/// descriptor byte row.
///
/// Args:
///     path: A `.kdf` carrying SIFT source provenance.
///     progress: A `sfmtool.progress.Progress` that receives the count of
///         images checked, as `image`, and stops the check when it is
///         cancelled, in the middle of an image's `.sift` read included.
///
/// Returns:
///     A dict of what was checked: `features`, `trees`, `chunks` (zero
///     here), `descriptor_blocks`, `geometry_blocks` and `origin_blocks`.
///
/// Raises:
///     FileNotFoundError: A referenced workspace or `.sift` file is absent.
///     OSError: A source identity, feature bound, or descriptor does not match.
///     InterruptedError: `progress` was cancelled.
#[pyfunction]
#[pyo3(signature = (path, progress=None))]
pub fn verify_sift_sources<'py>(
    py: Python<'py>,
    path: PathBuf,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<Py<PyDict>> {
    let verified = run(py, progress.as_deref(), Watch::AtEvents, |p| {
        sfmtool_kdf_format::verify_sift_sources(&path, KdfOpenOptions::default(), p)
    })?
    .map_err(to_py_err)?;
    verification_dict(py, verified)
}

fn verification_dict<'py>(
    py: Python<'py>,
    verified: sfmtool_kdf_format::Verification,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("features", verified.features)?;
    d.set_item("trees", verified.trees)?;
    d.set_item("chunks", verified.chunks)?;
    d.set_item("descriptor_blocks", verified.descriptor_blocks)?;
    d.set_item("geometry_blocks", verified.geometry_blocks)?;
    d.set_item("origin_blocks", verified.origin_blocks)?;
    Ok(d.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_kdf, m)?)?;
    m.add_function(wrap_pyfunction!(read_kdf_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(write_kdf, m)?)?;
    m.add_function(wrap_pyfunction!(verify_kdf, m)?)?;
    m.add_function(wrap_pyfunction!(verify_sift_sources, m)?)?;
    Ok(())
}
