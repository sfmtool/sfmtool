// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for sfmtool core functionality.
//!
//! Exposes file I/O (`.sfmr`, `.sift`, and COLMAP formats), geometric types,
//! feature matching, alignment, optical flow, and the GUI viewer to Python via
//! PyO3.
//!
//! Every binding lives on a PyO3 submodule (`_sfmtool.geometry`,
//! `_sfmtool.fileio`, `_sfmtool.sift`, `_sfmtool.reconstruction`,
//! `_sfmtool.patches`, `_sfmtool.bench`, `_sfmtool.matching`,
//! `_sfmtool.analysis`, `_sfmtool.flow`, `_sfmtool.spatial`,
//! `_sfmtool.spherical`, `_sfmtool.explorer`, `_sfmtool.workspace`,
//! `_sfmtool.photographs`, `_sfmtool.progress`). The
//! extension is internal to the Python package:
//! each submodule's public home is the Python module `sfmtool.<name>`, which
//! re-exports it (`sfmtool/sift/__init__.py` for `sift`). Each submodule's
//! `__name__` reads as that public name, so binding objects report the public
//! location in tracebacks, IPython and Sphinx.
//! The only root-level registrations are `build_profile` (build
//! introspection of this extension), `ProgressCounter` (cross-cutting
//! progress instrumentation shared by patch and matching kernels),
//! `THUMBNAIL_SIZE` (the edge both on-disk formats pin, which the Python
//! extractors resize to), `run_explorer` (the viewer, which `sfm explorer`
//! calls from `sfmtool/_commands/explorer.py`), `_build_git_describe`
//! (the commit the extension was built from, which `sfm version` reads in
//! `sfmtool/cli.py`) and `_machine_facts` (the SIMD level, CPU, thread pool,
//! memory and GPU adapter, which `sfm version` reads in
//! `sfmtool/_machine_report.py`). The first three are re-exported by
//! `sfmtool/__init__.py`; `run_explorer`, `_build_git_describe` and
//! `_machine_facts` are not. The package root re-exports no other binding.
//!
//! # Example
//!
//! ```python
//! from sfmtool.fileio import read_sfmr, write_sfmr, verify_sfmr
//! from sfmtool.fileio import read_sift, write_sift, verify_sift
//!
//! data = read_sfmr("reconstruction.sfmr")
//! valid, errors = verify_sfmr("reconstruction.sfmr")
//! ```

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Every allocation the extension's Rust code makes, the viewer's included
/// (`run_explorer`), goes through `mimalloc` rather than the system
/// allocator; Python's own allocations do not. After the thousands of tile
/// decodes a kernel reading photographs from their mipmaps runs, the system
/// allocators (the Windows process heap, glibc's `malloc`) slow the
/// allocations that follow, and `mimalloc` does not. The reasons and the
/// measurements are in `specs/python-bindings.md` § "The global allocator".
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Try zero-copy `as_slice()` for C-contiguous arrays, fall back to copying
/// in logical (row-major) order otherwise. The C-contiguity guard matters:
/// `as_slice()` also succeeds for Fortran-contiguous arrays and returns the
/// raw column-major memory, silently transposing every row of a 2-D input.
///
/// **Use this for every numpy input whose buffer you read positionally.** A
/// bare `as_slice()` whose result is indexed as `s[i * cols + j]`, or handed to
/// a kernel as a flat row-major buffer, is wrong for Fortran-ordered input, and
/// wrong *silently* — no error, just transposed data. A
/// `map_err(… "must be C-contiguous")` does not save you: F-contiguous arrays
/// pass that check.
///
/// Expands to a `std::borrow::Cow`, fully qualified so no import is needed at
/// the call site.
///
/// # Do not reason from rank
///
/// It is tempting to write off 1-D inputs as "always contiguous, so exempt".
/// That is false twice over, and the false version of this rule is how the bug
/// kept being re-introduced:
///
/// * A 1-D *numpy* array need not be contiguous at all — `a[::2]`, `a[::-1]`
///   and `np.broadcast_to(...)` are all 1-D and neither C nor F. At an
///   `as_slice()` site those are rejected rather than corrupted, which is safe
///   but is not the same thing as exempt.
/// * ndarray treats a **negative** stride as contiguous
///   (`Dimension::is_contiguous`: `dim[0] <= 1 || strides[0] == -1`, and the
///   N-D branch compares `unsigned_abs()`). So `a[::-1]` — 1-D, no Fortran
///   order anywhere — survives `to_owned()` with its `-1` stride intact, and
///   `as_slice()` on the result is then `None`.
///
/// The rule is about how the buffer is *read*, never about the array's rank.
///
/// # The other spelling of this bug
///
/// `as_slice()` is not the only way in. `arr.as_array().to_owned()` **also**
/// carries a non-standard layout through: ndarray's `to_owned` preserves
/// strides whenever the source is contiguous in memory order — which covers
/// both F-contiguous and negative-stride input. The resulting `ArrayN` is not
/// standard-layout, so a core function that calls `.as_slice().unwrap()` on it
/// raises a `PanicException` far from the binding that let it through. Always
/// write
/// `.as_array().as_standard_layout().into_owned()` instead; it costs nothing
/// extra when the input is already C-ordered. Note this spelling can be split
/// across statements (`let v = arr.as_array();` … `v.to_owned()`), so grepping
/// for the literal `as_array().to_owned()` will miss sites — grep for
/// `to_owned` and check each one.
macro_rules! to_contiguous {
    ($arr:expr) => {
        match $arr.as_slice() {
            Ok(s) if $arr.as_array().is_standard_layout() => ::std::borrow::Cow::Borrowed(s),
            _ => ::std::borrow::Cow::Owned($arr.as_array().iter().copied().collect::<Vec<_>>()),
        }
    };
}

// ── Shared helpers ────────────────────────────────────────────────────────

pub(crate) mod helpers;

pub(crate) mod format_errors;

pub(crate) mod csr_args;

pub(crate) mod measurements;

pub(crate) mod readings;

// ── Geometric types ───────────────────────────────────────────────────────

mod geometry;
// Re-exported at the crate root so intra-crate users keep referring to these
// value types as `crate::PyCameraIntrinsics` etc.; the public Python surface
// lives on the `_sfmtool.geometry` submodule (see `geometry::register`).
pub use geometry::{PyCameraIntrinsics, PyRigidTransform, PyRotQuaternion, PySe3Transform};

// ── Reconstruction core types ─────────────────────────────────────────────

mod reconstruction;
pub use reconstruction::range_expr::PyRangeExpr;
pub use reconstruction::sfmr_reconstruction::PySfmrReconstruction;

// ── File I/O (incl. header-only image inspection) ─────────────────────────

mod fileio;

// ── Feature matching ──────────────────────────────────────────────────────

mod matching;

mod sift;

// ── Patches (surfels) + photometric refinement ───────────────────────────

mod patches;
pub use patches::{
    PyCameraViews, PyImagePyramidSet, PyOrientedPatch, PyPatchCloud, PyRansacPhotometricOutput,
};

mod py_progress;
pub use py_progress::ProgressCounter;

pub(crate) mod signals;

mod phase_record;

// The binding of the whole `Progress`, and `run`, through which a binding
// runs its core call under one.
mod progress;

// ── The bench beside a reconstruction, and the editable track on it ───────

mod bench;

// ── Optical flow + warp maps ─────────────────────────────────────────────

mod flow;

// ── Analysis & algorithms ─────────────────────────────────────────────────

mod analysis;

// ── Spatial indices (KD-trees, kd-tree forest) ───────────────────────────

mod spatial;

// ── Spherical (tile rigs, source stacks, sphere points) ──────────────────

mod spherical;

// ── The viewer's MCP tool catalog and call parse ─────────────────────────

mod explorer;

// ── Workspace configuration files (named image lists) ────────────────────

mod workspace;

// ── The photograph cache and the mipmaps it makes ────────────────────────

mod photographs;

// ── Module registration ───────────────────────────────────────────────────

/// Cargo build profile this extension was compiled with: `"debug"` or `"release"`.
///
/// The Rust numeric kernels (SIFT, optical flow, matching) run roughly an order
/// of magnitude slower without optimizations, so performance-sensitive callers
/// (benchmarks) check this to refuse accidental debug builds, whose timings are
/// meaningless. `cfg!(debug_assertions)` is the standard release/debug split.
#[pyfunction]
fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

/// The output of `git describe --tags --long --always` for the source tree this
/// extension was built from, with `-dirty` added when a tracked file differed
/// from that commit, such as `"v0.3-385-g276e8d986"`, or `None` when the build
/// found no git checkout or git failed (a build from the sdist, or a machine
/// without git).
///
/// `build.rs` records it when the crate is compiled, and runs again when the
/// commit or a Rust source of the workspace changes. `sfm version`
/// prints it beside the package version, and beside the describe of the
/// checkout it runs from when the two differ, which shows an extension that
/// was not rebuilt after a change.
///
/// Registered as `_build_git_describe`: it is internal to the package, and
/// `sfm version` is how users read it.
#[pyfunction(name = "_build_git_describe")]
fn build_git_describe() -> Option<&'static str> {
    match env!("SFMTOOL_BUILD_GIT_DESCRIBE") {
        "" => None,
        describe => Some(describe),
    }
}

/// The facts about this machine that `sfm version` reports, read in Rust the
/// way the code that depends on them reads them (`sfmtool_core::machine`), as
/// a dict:
///
/// - `simd`: the SIMD level the kernels dispatch to, `"AVX2+FMA"`, `"AVX2"`,
///   `"SSE2"` or `"none (scalar)"`;
/// - `cpu_model`: the CPU's model name, or `None`;
/// - `logical_cores`: the logical CPUs this process may run on, or `None`;
/// - `rayon_threads`: the threads of the rayon pool the kernels run on;
/// - `memory_bytes`: physical memory, or `None`;
/// - `gpu`: a dict whose `status` is `"found"` (with `name`, `backend` and
///   `device_type`), `"no_adapter"` (with wgpu's `reason`), `"timed_out"`,
///   `"failed"` (the request panicked) or `"not_built"`.
///
/// The GPU adapter request waits at most `gpu_timeout_s` seconds, so a driver
/// that hangs cannot hang the caller, and the GIL is released while it runs.
///
/// Raises `ValueError` when `gpu_timeout_s` is negative, not finite, or too
/// large to be a duration.
///
/// Registered as `_machine_facts`: it is internal to the package, and
/// `sfm version` is how users read it.
#[pyfunction(name = "_machine_facts")]
fn machine_facts<'py>(py: Python<'py>, gpu_timeout_s: f64) -> PyResult<Bound<'py, PyDict>> {
    use sfmtool_core::machine::{self, GpuProbe};
    use sfmtool_core::Progress;

    let timeout = std::time::Duration::try_from_secs_f64(gpu_timeout_s).map_err(|_| {
        PyValueError::new_err(format!(
            "gpu_timeout_s must be a finite number of seconds, at least 0 and \
             representable as a duration, not {gpu_timeout_s:?}"
        ))
    })?;
    // `Progress::none()` is never cancelled, so the probe always answers.
    let probe = py
        .detach(|| machine::probe_gpu_adapter(timeout, &Progress::none()))
        .unwrap_or(GpuProbe::Failed);

    let gpu = PyDict::new(py);
    match probe {
        GpuProbe::Found(adapter) => {
            gpu.set_item("status", "found")?;
            gpu.set_item("name", adapter.name)?;
            gpu.set_item("backend", adapter.backend)?;
            gpu.set_item("device_type", adapter.device_type.label())?;
        }
        GpuProbe::NoAdapter(reason) => {
            gpu.set_item("status", "no_adapter")?;
            gpu.set_item("reason", reason)?;
        }
        GpuProbe::TimedOut(_) => gpu.set_item("status", "timed_out")?,
        GpuProbe::Failed => gpu.set_item("status", "failed")?,
        GpuProbe::NotBuilt => gpu.set_item("status", "not_built")?,
    }

    let facts = PyDict::new(py);
    facts.set_item("simd", machine::simd_level().label())?;
    facts.set_item("cpu_model", machine::cpu_model())?;
    facts.set_item("logical_cores", machine::logical_cores())?;
    facts.set_item("rayon_threads", machine::rayon_threads())?;
    facts.set_item("memory_bytes", machine::physical_memory_bytes())?;
    facts.set_item("gpu", gpu)?;
    Ok(facts)
}

/// Run SfM Explorer, the 3D viewer, with the command line `args` (without a
/// program name), and return its exit status when its window closes: 0 when
/// the viewer ran and its window was closed, or `--help` printed the usage.
///
/// This is how `sfm explorer` runs the viewer: it calls this function in the
/// `sfm` process, on its main thread, with the viewer's command line, and exits
/// with the status returned. This function does not end the process. When the
/// viewer cannot run it prints the error to stderr and returns the error's
/// status: 2 when `args` does not parse (an unknown option, or `--mcp=` with
/// something that is not a port number) or asks for `--mcp` in a build without
/// the `mcp` feature, and 1 when its MCP endpoint cannot bind or its window
/// cannot be created. See `sfm_explorer::run_with_args`.
///
/// Call it on the main thread, and once per process: `winit` creates the
/// window's event loop only on the main thread, on every platform, and panics
/// when called from another thread; and only once per process, so a second
/// call returns 1. The viewer also sets process-wide state, the
/// `env_logger` logger and on Windows the DPI awareness, so a caller that
/// goes on running after the viewer closes carries that state with it.
/// `sfm explorer` ends the process once this returns.
///
/// The GIL is released while the viewer runs.
#[pyfunction]
fn run_explorer(py: Python<'_>, args: Vec<String>) -> i32 {
    match py.detach(|| sfm_explorer::run_with_args(args)) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("{error}");
            error.exit_status()
        }
    }
}

/// Python module for sfmtool core functionality.
#[pymodule]
fn _sfmtool(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Build introspection
    m.add_function(wrap_pyfunction!(build_profile, m)?)?;
    // Internal (`_build_git_describe`): `sfm version` reads it in
    // `sfmtool/cli.py`. Not re-exported by `sfmtool/__init__.py`.
    m.add_function(wrap_pyfunction!(build_git_describe, m)?)?;
    // Internal (`_machine_facts`): `sfm version` reads it in
    // `sfmtool/_machine_report.py`. Not re-exported by `sfmtool/__init__.py`.
    m.add_function(wrap_pyfunction!(machine_facts, m)?)?;

    // The viewer. Root-level because it is not a binding of any one area of
    // the library; it is the program `sfm explorer` runs (see
    // `sfmtool/_commands/explorer.py`). Not re-exported by
    // `sfmtool/__init__.py`.
    m.add_function(wrap_pyfunction!(run_explorer, m)?)?;

    // Geometric value types: camera intrinsics, quaternions, rigid + SE3 transforms.
    helpers::install_submodule(m, "sfmtool.geometry", geometry::register)?;

    // File-format I/O: `.sfmr`, `.sift`, `.matches`, `.camrig`, COLMAP binary
    // + db, header-only image inspection.
    helpers::install_submodule(m, "sfmtool.fileio", fileio::register)?;

    // sfmtool SIFT detection / extraction.
    helpers::install_submodule(m, "sfmtool.sift", sift::register)?;

    // Reconstruction core types: SfmrReconstruction + RangeExpr.
    helpers::install_submodule(m, "sfmtool.reconstruction", reconstruction::register)?;

    // Patches (surfels): OrientedPatch, PatchCloud + its kernels, scene
    // inputs, photometric RANSAC, consensus atlas.
    helpers::install_submodule(m, "sfmtool.patches", patches::register)?;

    // The bench beside a reconstruction: the item list and its labels, the
    // editable track, and the steps that work one up to a point and commit it.
    helpers::install_submodule(m, "sfmtool.bench", bench::register)?;

    // Feature matching: descriptor + image-pair + sweep + cluster.
    helpers::install_submodule(m, "sfmtool.matching", matching::register)?;

    // Reconstruction analysis: pose/track ops, alignment, correspondence,
    // triangulation, epipolar curves, image-pair graphs.
    helpers::install_submodule(m, "sfmtool.analysis", analysis::register)?;

    // Optical flow + warp maps.
    helpers::install_submodule(m, "sfmtool.flow", flow::register)?;

    // Spatial indices: 2D/3D KD-trees + randomized kd-tree forest.
    helpers::install_submodule(m, "sfmtool.spatial", spatial::register)?;

    // Spherical: tile rigs + per-tile source stacks + sphere-point generation.
    helpers::install_submodule(m, "sfmtool.spherical", spherical::register)?;

    // The viewer's MCP tool catalog and the parse its `tools/call` runs, which
    // `sfm explorer-call` checks a call against before it sends it.
    helpers::install_submodule(m, "sfmtool.explorer", explorer::register)?;

    // The files in a workspace root that configure the workspace as a whole:
    // its named image lists.
    helpers::install_submodule(m, "sfmtool.workspace", workspace::register)?;

    // The photograph cache, which makes the mipmaps of out-of-core
    // photographs.
    helpers::install_submodule(m, "sfmtool.photographs", photographs::register)?;

    // Progress: what a long call reports and how it is cancelled, delivered
    // to Python while the call runs.
    helpers::install_submodule(m, "sfmtool.progress", progress::register)?;

    // Deliberately root-level: `ProgressCounter` is cross-cutting progress
    // instrumentation consumed by patch AND matching kernels, so no single
    // submodule is its honest home. `sfmtool/__init__.py` re-exports both
    // root names explicitly (no wildcard).
    m.add_class::<ProgressCounter>()?;

    // Also deliberately root-level: the thumbnail edge is one fact shared by
    // both on-disk formats and by the Python side that *produces* the pixels
    // (the SIFT extractors and `_undistort_images` resize to it; `sift/file.py`
    // validates against it). Exposing the Rust constant is what stops the
    // producer from drifting away from the format that stores its output — a
    // drift no Rust-side check could catch, because it would arrive as
    // correctly-shaped data of the wrong size.
    m.add("THUMBNAIL_SIZE", sfmtool_core::THUMBNAIL_SIZE)?;

    Ok(())
}
