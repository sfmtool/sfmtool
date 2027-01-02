# Python Bindings

The Python package reaches the Rust code through one compiled extension module,
`sfmtool._sfmtool`, built from the [`sfmtool-py`](../crates/sfmtool-py/src/lib.rs)
crate with PyO3. The extension is internal: each of its submodules has a
public module of the same name on the package, `sfmtool.<name>`, and code
outside the package imports the bindings from there
(`from sfmtool.fileio import read_sfmr`). The bindings convert NumPy arrays and
Python objects to the Rust types and back; the behaviour of each binding is the
behaviour of the Rust code it calls, and that code's spec is where the behaviour
is described. This page is the index from the bindings to those specs: for each
submodule, the source files that define its names, the main classes and
functions each file exposes, and the spec that describes them. A row whose spec
column reads *none* is a binding that no spec describes.

## How the module is assembled

[`lib.rs`](../crates/sfmtool-py/src/lib.rs) registers fifteen submodules, each
through the `register` function of its source module, and sets each
submodule's `__name__` to the public `sfmtool.<name>`, so tracebacks and help
text name the public location. Two names are registered at the root for
the package, and three more for one command each: `run_explorer`, the viewer
that `sfm explorer` calls
([explorer-command.md](cli/visualization/explorer-command.md));
`_build_git_describe()`, the `git describe` of the source tree the extension
was built from, which [`build.rs`](../crates/sfmtool-py/build.rs) records
(`None` when the build found no git checkout) and `sfm version` prints; and
`_machine_facts(gpu_timeout_s)`, the SIMD level, CPU, thread count, memory
and GPU adapter that `sfm version` reports
([version-command.md](cli/other/version-command.md) gives both). Their
leading `_` marks them internal, and the package root re-exports none of the
three:

| Name | What it is | Spec |
|------|------------|------|
| `build_profile()` | `"debug"` or `"release"`, the Cargo profile the extension was built with; benchmarks refuse a debug build | none |
| `THUMBNAIL_SIZE` | the thumbnail edge length both on-disk formats store, which the Python SIFT extractors resize to | [sift-file-format.md](formats/sift-file-format.md), [sfmr-file-format.md](formats/sfmr-file-format.md) |

A binding that reports what a long call does, or lets it be stopped, takes a
`sfmtool.progress.Progress` as `progress`, default `None`: what the call
reports reaches Python while it runs, and its counts, phases and messages
are read from the `Progress` afterwards, `progress.collected().phases()` for
the phases a step closed ([python-progress.md](python-progress.md)).

## The global allocator

The extension sets [`mimalloc`](https://github.com/microsoft/mimalloc) as
its global allocator (`#[global_allocator]` in
[`lib.rs`](../crates/sfmtool-py/src/lib.rs)), so every allocation its Rust
code makes, the viewer's included when `sfm explorer` runs it through
`run_explorer`, goes through `mimalloc`. Python's own allocations, and
NumPy's, do not: a Rust buffer handed to NumPy is freed by Rust's drop, so
each block is freed by the allocator that made it. The viewer's own binary
sets the same allocator ([gui/architecture.md § "Key Rust
Crates"](gui/architecture.md#key-rust-crates)); the library crates set none,
since a global allocator is the choice of the final artifact.

The reason is the kernels that read photographs from their mipmaps. Each
decodes thousands of JPEG tiles on its rayon threads, allocating and freeing
blocks of tens to hundreds of KB, and the system allocators slow the
allocations that follow: on Windows the process heap spent 100 to 210 s of
kernel-mode time in an `embed_patches` run from current mipmaps where
`mimalloc` spends 11 s, and on Linux glibc's `malloc` made the same run take
longer than in core. With `mimalloc` a run from current mipmaps takes about
the time of the same run in core, or less, on both, and runs in core are
faster too. The peak resident memory is mostly 10 to 30% higher, which the
photograph cache's budget does not count ([core/camera/photograph-cache.md §
"Budget and eviction"](core/camera/photograph-cache.md#budget-and-eviction)).
Measured on eight 200 MP photographs, wall clock and peak resident memory
(on Windows two runs each, alternating the two builds; on Linux, under WSL 2
with a cache budget of 7.8 GiB, one run each):

| Run | Windows, system | Windows, `mimalloc` | Linux, glibc | Linux, `mimalloc` |
|-----|-----------------|---------------------|--------------|-------------------|
| `xform` steps, in core | 22.9, 23.5 s; 8.5 GB | 18.8, 18.4 s; 10.9 GB | 32.7 s; 8.7 GB | 21.6 s; 10.6 GB |
| `xform` steps, from mipmaps | 31.5, 33.0 s; 3.1 GB | 17.4, 17.5 s; 3.6 GB | 20.0 s; 3.2 GB | 19.8 s; 3.8 GB |
| `embed_patches`, in core | 37.7, 38.5 s; 8.4 GB | 31.4, 31.6 s; 10.5 GB | 56.0 s; 9.2 GB | 36.9 s; 10.9 GB |
| `embed_patches`, from mipmaps | 59.4, 46.2 s; 3.8 GB | 30.5, 30.5 s; 4.3 GB | 82.2 s; 3.9 GB | 35.6 s; 4.6 GB |
| `embed_patches`, from mipmaps, 0.8 GiB cache | 80.6, 106.7 s; 4.2 GB | 62.7, 63.4 s; 5.5 GB | 70.7 s; 5.2 GB | 69.2 s; 4.5 GB |
| `sfm cluster-patches`, in core | 6.7, 6.6 s; 8.8 GB | 5.5, 5.6 s; 10.5 GB | 17.3 s; 9.2 GB | 16.7 s; 10.2 GB |
| `sfm cluster-patches`, from mipmaps | 4.4, 4.5 s; 2.3 GB | 4.0, 4.1 s; 2.8 GB | 15.0 s; 2.3 GB | 14.2 s; 2.8 GB |

On Windows the `xform` steps from mipmaps spent 85 and 86 s of kernel-mode
time with the system allocator and 9 and 8 s with `mimalloc`. Under WSL 2
`sfm cluster-patches` spent about 45 s of kernel-mode time with either
allocator, which these runs did not look into. Every output was the same file
with either allocator, byte for byte but the write record. macOS was not
measured; the CI's macOS jobs build the extension and the viewer with
`mimalloc` and run the full suites.

`mimalloc` keeps the pages it frees for its purge delay, 1 s by default,
before returning them to the system, which is where most of the extra
memory comes from. `MIMALLOC_PURGE_DELAY=0` in the environment returns them
at once and brings the peak back to the system allocator's, but measured
the same way it multiplied the kernel-mode time of the `xform` and
`embed_patches` runs by 5 to 18 and gave back much of the gain
(`embed_patches` from mipmaps at 0.8 GiB: 105 s on Windows, 89 s on
Linux), so the extension keeps the default; the variable
stays available to a user short of memory, as do mimalloc's other
`MIMALLOC_*` options.

The dependency enables `mimalloc`'s `local_dynamic_tls` feature. Python
loads the extension with `dlopen`, and a shared library built with
`mimalloc`'s default initial-exec thread-local storage fails to load on
Linux with "cannot allocate memory in static TLS block". On Windows the
feature changes nothing. `mimalloc` is MIT-licensed and compiles its C
sources with the `cc` crate, which needs a C compiler on every platform the
extension builds on, as `zstd-sys` and `libsqlite3-sys` already do. On
Linux the pixi environments set `CC_x86_64_unknown_linux_gnu` to the conda
compiler that the conda `rust` package links with, so C code is compiled
against the same glibc 2.28 sysroot it is linked against: compiled with the
system `cc` against glibc 2.38 or later, `mimalloc` calls `__isoc23_strtol`,
which that sysroot lacks, and the viewer binary fails to link.

## Where Python code reads a binding

Each extension submodule `<name>` has a public module `sfmtool.<name>`, a
Python file that re-exports it with `from ._sfmtool.<name> import *` and takes
its `__all__`, so the public module exports exactly the submodule's names, as
the same objects:

| Public module | Extension submodule |
|---------------|---------------------|
| [`sfmtool.analysis`](../src/sfmtool/analysis.py) | `_sfmtool.analysis` |
| [`sfmtool.bench`](../src/sfmtool/bench.py) | `_sfmtool.bench` |
| [`sfmtool.explorer`](../src/sfmtool/explorer.py) | `_sfmtool.explorer` |
| [`sfmtool.fileio`](../src/sfmtool/fileio.py) | `_sfmtool.fileio` |
| [`sfmtool.flow`](../src/sfmtool/flow.py) | `_sfmtool.flow` |
| [`sfmtool.geometry`](../src/sfmtool/geometry.py) | `_sfmtool.geometry` |
| [`sfmtool.matching`](../src/sfmtool/matching.py) | `_sfmtool.matching` |
| [`sfmtool.ops`](../src/sfmtool/ops.py) | `_sfmtool.ops` |
| [`sfmtool.patches`](../src/sfmtool/patches.py) | `_sfmtool.patches` |
| [`sfmtool.photographs`](../src/sfmtool/photographs.py) | `_sfmtool.photographs` |
| [`sfmtool.progress`](../src/sfmtool/progress.py) | `_sfmtool.progress` |
| [`sfmtool.reconstruction`](../src/sfmtool/reconstruction.py) | `_sfmtool.reconstruction` |
| [`sfmtool.sift`](../src/sfmtool/sift/__init__.py) | `_sfmtool.sift` |
| [`sfmtool.spatial`](../src/sfmtool/spatial.py) | `_sfmtool.spatial` |
| [`sfmtool.spherical`](../src/sfmtool/spherical.py) | `_sfmtool.spherical` |
| [`sfmtool.workspace`](../src/sfmtool/workspace.py) | `_sfmtool.workspace` |

`sfmtool.sift` is the one package among them, so the file is its
[`__init__.py`](../src/sfmtool/sift/__init__.py), which imports from
`sfmtool._sfmtool.sift`: beside the bindings, `sfmtool/sift/` holds the Python
SIFT extraction pipeline, the OpenCV and COLMAP extractors, and the helpers
that find an image's `.sift` path, imported by module path
(`sfmtool.sift.extract`). Reading and writing a `.sift` file is
`sfmtool.fileio`'s, as it is for every other format. `sfmtool.analysis` holds
the analysis bindings and is a different module from `sfmtool.analyze`, the
Python reconstruction analysis that calls some of them; each keeps its name,
the one from the extension and the one from the code it holds. In the same
way `sfmtool.workspace` holds the bindings for a workspace's named image lists,
the rules of its feature options, `find_workspace_for_path`, the upward
search for a path's workspace, `search_boundary_of` and
`search_boundary_of_match`, the rule for the directories a search for
photographs leaves out, and the writer of a new `sfmtool`
workspace's `.sfm-workspace.json`, and `sfmtool._workspace` is the internal
Python that writes the other tools' `.sfm-workspace.json` and reads every one.
`sfmtool.fileio` is named `fileio` rather than `io` because
`from sfmtool import *` binds it with the other public modules (see below),
and a module named `io` would replace the standard library's `io` in the
importing namespace.

The package root [`sfmtool/__init__.py`](../src/sfmtool/__init__.py) imports
the three root names of the extension and no binding from a submodule, so a
binding is always read through its module: `sfmtool.fileio.read_sfmr`, or
`bench.commit(…)` after `from sfmtool import bench`. One name means one thing
this way, where a flat root surface would hold the binding
`match_image_pair` and `sfmtool.feature_match` the Python
`match_image_pair` that takes different arguments, and the bench's steps
(`commit`, `split`, `fit`) would read as something else beside the rest. The
fifteen public modules, and `sfmtool.rig`, are listed in `_LAZY_SUBPACKAGES`
and bound on the root on first use by the root's module `__getattr__`, so
`import sfmtool` followed by `sfmtool.fileio.read_sfmr(…)` works and
`import sfmtool` still loads nothing but the extension. The root also holds
Python names, none of them a binding: `_LAZY_NAMES` maps eight Python
submodules to the names the root reads from each on first use, such as
`get_sift_path_for_image` from `sfmtool.sift.file`, `extract_sift_with_colmap`
from `sfmtool.sift.extract_colmap` and `init_workspace` from
`sfmtool._workspace`. The root's `__all__` is the three extension names, the
`_LAZY_NAMES` names and the `_LAZY_SUBPACKAGES` modules, so
`from sfmtool import *` imports and binds exactly those, and no other
subpackage: not `sfmtool.align`, `sfmtool.analyze` or `sfmtool.camera`. Since
each binding's `__module__` is its public module, a class with a `__reduce__`,
such as `CameraIntrinsics`, pickles and unpickles through that path. A file
format has no Python wrapper over its bindings: `sfmtool.fileio.write_sift`
checks its own arguments, in Rust, and `sfmtool.fileio.SiftFile` is the
`.sift` reader the package uses, as `MatchesFile` is the `.matches` one.

On Windows, the package root also sets the environment variable
`MKL_THREADING_LAYER` to `TBB` when it is unset, before anything imports
numpy or pycolmap, and keeps a value that is already set. The win-64
environment links numpy and COLMAP to MKL 2026.1 from conda-forge, whose
default Intel threading layer calls two functions that the environment's
`libiomp5md.dll`, from llvm-openmp 23.1.5, does not export. When the
environment's `Library\bin` is not on `PATH`, as when its `sfm.exe` runs
without `pixi run`, an MKL call that uses threads, such as the one in
`pycolmap.match_exhaustive` that `sfm solve` makes, ends the process with no
Python error. The TBB layer does not use `libiomp5md.dll`. The linux-64 and
osx-arm64 environments use OpenBLAS, so the root sets nothing there. The
comment above the line in `sfmtool/__init__.py` says when to re-evaluate it
and how to check whether it is still needed, and
[`tests/test_mkl_threading_layer.py`](../tests/test_mkl_threading_layer.py)
checks both cases.

Code inside `src/sfmtool/` may import from `._sfmtool` directly, as it may
import any internal name. Tests, scripts, the docs and spec examples import
from the public modules; [`tests/test_module_layout.py`](../tests/test_module_layout.py)
fails on a path into the extension in `tests/` or `scripts/` outside its
allowlist, which names the registration tests (their subject is what each
extension submodule registers), the test of `run_explorer` (which has no
public home) and two monkeypatches that replace a binding where `src/` looks
it up. The same test parses each script's imports and fails on one that names
an internal `sfmtool` module or name, since a script, unlike a test, never has
an internal name as its subject.
[`test_reconstruction_patches_registration.py`](../tests/rust_bindings/reconstruction/test_reconstruction_patches_registration.py)
checks that each public module exports exactly its submodule's `__all__`.

A binding's Python name carries no language suffix such as `_py` or `_rs`.
Where the Rust function behind it is named `<name>_py` to keep it apart from
the core function it calls, `#[pyo3(name = "<name>")]` gives Python the plain
name. A Python wrapper of the same name in `src/sfmtool/` imports the binding
under an alias, for example `match_image_pair as _rust_match_image_pair` in
[`feature_match/_core.py`](../src/sfmtool/feature_match/_core.py).

## Array arguments

A NumPy array passed to a binding may have any memory layout: C order, Fortran
order (`np.asfortranarray(a)`, `a.T`), a stride (`a[::2]`, the column
`a[:, 0]`), a negative stride (`a[::-1]`) or a broadcast
(`np.broadcast_to(a, shape)`). A binding reads the values in row-major
order of their indexes, whatever the layout, so it gives the same result for
each layout of the same values:

```python
import numpy as np
from sfmtool.spatial import KdTree2d

positions = np.random.default_rng(0).random((16, 2))
queries = np.random.default_rng(1).random((5, 2))
a = KdTree2d(positions).nearest(queries)
b = KdTree2d(np.asfortranarray(positions)).nearest(np.asfortranarray(queries))
assert (a == b).all()
```

The binding takes the array as a `PyReadonlyArray`, which also accepts a
read-only array such as a reconstruction getter returns, and reads its buffer
in one of three ways:

- **As a flat slice, through `to_contiguous!`.** The macro in
  [`lib.rs`](../crates/sfmtool-py/src/lib.rs) expands to a
  `std::borrow::Cow<[T]>`: it borrows the NumPy buffer when the array is in
  ndarray's standard layout (C order, with positive strides) and otherwise
  copies the elements into a `Vec` in row-major order. A C-ordered argument,
  the usual case, costs no copy.

  ```rust
  let descriptors = to_contiguous!(descriptors); // descriptors: PyReadonlyArray2<u8>
  let flat: &[u8] = &descriptors; // row i is flat[i * cols..(i + 1) * cols]
  ```

- **As an owned array, through `.as_array().as_standard_layout().into_owned()`**,
  when the binding keeps an ndarray `Array` (to store in a reconstruction or
  pass to a core function that takes one). `as_standard_layout` borrows a
  standard-layout array and copies any other into row-major order, so the
  owned array is always in standard layout, and a C-ordered argument is
  copied once, as `to_owned()` would copy it.
- **By index, through the view.** `arr.as_array()[[i, j]]`, `.row(i)` and
  `.iter()` follow the strides, so a binding that reads only through the view
  needs neither of the two above.

Two other ways to reach the buffer go wrong without an error.
`PyReadonlyArray::as_slice()` succeeds for a Fortran-contiguous array as well
as a C-contiguous one and returns the memory in Fortran order, so a slice
indexed as `s[i * cols + j]` reads the transpose; an error message such as
"must be C-contiguous" on its failure does not catch this, since a Fortran
array never fails. ndarray's `to_owned()` keeps the strides of any array whose
elements are contiguous in memory, which includes a Fortran array and a
reversed one: ndarray's `Dimension::is_contiguous` counts a stride of `-1` as
contiguous, and compares the absolute values of the strides in more than one
dimension. The owned array is then not in standard layout, so a later
`as_slice()` on it returns `None`, and a reconstruction column built from it
is returned by its getter as a view that is not C-contiguous. This spelling
can be split across statements (`let v = arr.as_array();` and later
`v.to_owned()`), so a search for the literal `as_array().to_owned()` misses
some sites; a review checks every `to_owned` on an array view.

The rule is about how a buffer is read, not about the array's rank. A 1-D
NumPy array need not be contiguous (`a[::2]`, `a[::-1]` and
`np.broadcast_to(...)` are 1-D and neither C- nor Fortran-contiguous), and
`as_slice()` returns an error for each, so a binding that read a 1-D argument
through it would refuse an argument it can read. A reversed 1-D array keeps
its `-1` stride through `to_owned()`.

[`test_fortran_order_bindings.py`](../tests/rust_bindings/test_fortran_order_bindings.py)
passes Fortran-ordered and reversed arrays to bindings of these
families: the spatial indexes, optical flow, SIFT extraction,
`Se3Transform`, `clone_with_changes`, descriptor matching, the spherical
atlas, the COLMAP binary and database writers, point subset selection and
the reconstruction's image and mask filters. It checks each result against the same call with the C-ordered array.
The writers of the file formats read a Rust caller's arrays in any layout too,
through `sfmtool-archive-io`'s `row_major_bytes` and `row_major_elements`
([formats/archive-io-crate.md § "Rust API"](formats/archive-io-crate.md#rust-api)).

## Reconstruction array getters

Every numpy array a getter of `SfmrReconstruction`
([sfmr_reconstruction.rs](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs))
returns is read-only: numpy's writeable flag is cleared, so a write raises
`ValueError`, and a caller that wants to edit the values takes `.copy()` and
passes the copy back through `clone_with_changes`. Where the array comes from
depends on how `sfmtool-core` stores the column:

- **Gathered once.** A column stored as one field of each point, image or
  observation record (`positions`, `positions_xyzw`, `point_is_at_infinity`,
  `colors`, `normals`, `rms_reprojection_errors`,
  `point_view_direction_coefficients`, `point_view_direction_status`,
  `camera_indexes`,
  `quaternions_wxyz`, `translations`, the four per-image adjustment columns,
  the two image-reading columns `sharpness` and
  `gradient_structure_tensors_xx_yy_xy`, `track_image_indexes`, `track_point_indexes`, and `depth_histogram_counts`,
  stored as one `Vec` per image) is copied into one flat buffer on its
  getter's first read, which becomes the numpy array's own without a second
  copy. The object keeps that array, in a `PyOnceLock` per getter, and every
  later read returns the same object. A getter that returns `None` keeps the
  `None`.
- **A view.** A column already stored as one contiguous block
  (`observation_counts`, `track_feature_indexes`, `keypoints_xy`,
  `observation_confidence`, `normal_confidence`, `reference_observations`,
  `patch_parent_point_indexes`, the
  three point-constraint columns, `patch_bitmaps`, the patch surface's
  `patch_height_codes_y_x`, `patch_visibility_y_x_bits` and
  `patch_surface_status`, and
  `thumbnails_y_x_rgb`) is returned as a numpy view of that block, whose base is the reconstruction
  object. It copies nothing, and the view keeps the object alive. Each read
  makes a new view object of the same memory: the object does not keep its
  views, since a kept view would hold a reference back to the object and the
  pair could then only be freed by the cycle collector.

`observation_readings` returns a dict of arrays built on each read,
`annotations` a dict of kinds holding such dicts
(`{"distance": {...}, "edge": {...}}`, or
`None` when there are no annotations; the distance arrays carry the file's
sentinels, `NaN` for no stated distance and `0xFFFFFFFF` with `NaN`
coordinates for an absent endpoint,
[formats/sfmr-file-format.md](formats/sfmr-file-format.md#distances-annotationsdistance)),
`image_to_gray` a new dict on each
read, and the list getters (`cameras`, `image_names`, the hash lists, …) build
a new list on each read.

A view is sound only while the block it points into stays where it is, so the
binding keeps one invariant: **no method replaces, reallocates or writes a
block a view is taken of, once the reconstruction is wrapped.** The wrapped
`SfmrReconstruction` is a private field, so the only code that can reach it
mutably is the class's own `&mut self` methods, and the bindings in other
modules read it through `PySfmrReconstruction::inner()`, which hands out a
shared reference. Those methods are `save`, which changes only the metadata
(it gathers the image readings a value lacks for the write alone, with the GIL
released and counted through an optional `sfmtool.progress.Progress`, and
keeps none),
and `recompute_point_errors` and `recompute_infinity_point_errors`, which
rewrite each point's `rms_reprojection_error` in place. Every other method
returns a new reconstruction, with no array gathered yet. A new `&mut self`
method that changes a block must stop handing out views of it, and one that
changes a gathered column must clear that column's entry, as the two
recompute methods clear `rms_reprojection_errors`'s, so the next read gathers
the new values and an array read before keeps the values it was read with.
[`test_sfmr_reconstruction_getters_rust_bindings.py`](../tests/rust_bindings/reconstruction/test_sfmr_reconstruction_getters_rust_bindings.py)
holds a view of every block across each of the three methods and checks that
the views still read the same values from the same memory.

The blocks behind `patch_bitmaps`, the patch surface and `thumbnails_y_x_rgb`
sit in an `Arc` that every reconstruction made from this one without replacing
them shares
([edited-reconstruction.md](core/reconstruction/edited-reconstruction.md)), so
a writeable view would let a Python write reach every sharer at once.

### The patch surface

`SfmrReconstruction.patch_height_codes_y_x` (`(N, R, R)` `int8`, one height
code per texel, `-128` excluded), `patch_visibility_y_x_bits`
(`(M, ⌈R² / 8⌉)` `uint8`, packed bits) and `patch_surface_status` (`(N,)`
`uint8`, `0` unmeasured and `1` measured) are named after the `sfmtool.fileio`
keys and hold the columns as the format stores them, the status in the
canonical numbering a read resolves the file's `patch_surface_status_names`
legend onto; `patch_surface_resolution` is `R`. All four are `None` for a
reconstruction without a patch surface. The legend and the two coding objects
are written and checked by the format crate, so neither `read_sfmr`'s dict
nor `write_sfmr` carries them. A render of patch
bitmaps that names no resolution, `PatchCloud.render_bitmaps` and
`PatchCloud.refine_keypoints` with `resolution=None` (their default), runs at
`SfmrReconstruction.default_bitmap_resolution`: the surface's `R` where the
reconstruction holds a surface, else 24, decided by
`PointSet::default_bitmap_resolution`, which the viewer's display render reads
too
([core/reconstruction/patch-surface.md](core/reconstruction/patch-surface.md)).
At that resolution `PatchCloud.render_bitmaps` renders a measured point's
bitmap through its surface, with `[0, 0, 0, 0]` at its excluded texels and at
the texels its reference observation's bits mark unseen, and every other
point's through the flat square, as the format spec defines the stored bitmap
([core/patch/reference-view.md § The stored bitmap](core/patch/reference-view.md#the-stored-bitmap));
at another resolution it renders every point flat. The `bitmap` each result of
`PatchCloud.refine_keypoints(render_bitmaps=True)` carries is the refiner's
flat render; `--refine-keypoints` and `sfm embed-patches` store the render
`render_bitmaps` makes from the references instead. `PatchCloud.read_observations`
reads each observation of a measured point on its tile through the surface,
at any `resolution`, over the included texels the observation's bits mark
seen, and every other observation on the flat tile, as the format spec defines
the readings
([formats/sfmr-file-format.md § A measured point](formats/sfmr-file-format.md#a-measured-point)).

A script renders one observation's tile through a measured point's surface
with `sfmtool.patches.BitmapSurface`, which it does not construct but looks
up: `BitmapSurface.of_observation(recon, point_index, observation)`, the
observation counted within the point's own track as
`reference_observations` counts it, and `of_new_observation(recon,
point_index)` for a view outside the track, every included texel seen. Each
is `None` where the render is the flat one (a reconstruction without a
surface, an unmeasured point, a measured point with the default rows), and
an index past the points or the track raises `IndexError`. Its result goes
to the `surface=` keyword of `OrientedPatch.render_view_tile`, whose tile at
the stored frame and the reference observation's keypoint is then the
point's stored bitmap, and of `WarpMap.from_patch`; `None` there renders
flat, byte for byte. The object's `heights` (`(R, R)` `float64`, `NaN`
excluded) and `visible` (`(R, R)` `bool`) are read-only arrays, and
`shows_samples(resolution)` is the `(resolution, resolution)` mask of the
samples whose texel is included and seen, which a caller sampling the warp
map applies, since the map leaves out only the excluded texels
([core/patch/patch-cloud.md § Through a patch surface](core/patch/patch-cloud.md#through-a-patch-surface)).

`SfmrReconstruction.to_patch_surfaces(progress=None)` converts a
reconstruction with patch frames and no patch surface into patch surfaces,
every point unmeasured, and returns the new reconstruction.
`drop_patch_surfaces(images=None, progress=None)` takes one out of them,
measured surfaces included, rendering and reading each measured point again on
its flat square from `images` (one decoded image per image, or an
`ImagePyramidSet`), or without them dropping the bitmap column and clearing
those points' readings, and returns `(reconstruction, how)`, `how` being
`"rendered_again"`, `"cleared"` or `"nothing_else"`. Each raises `ValueError`
where the reconstruction is not in the mode it leaves, `KeyboardInterrupt`
when Ctrl+C stops it, `InterruptedError` when its `Progress` is cancelled, and the drop `OSError` for a photograph it cannot read
([core/reconstruction/patch-surface.md](core/reconstruction/patch-surface.md)).
`clone_with_changes(patch_height_codes_y_x=..., patch_visibility_y_x_bits=...,
patch_surface_status=...)` takes the three together: three arrays replace the
surface, checked in Rust by the format crate's one validation
(`sfmtool_sfmr_format::validate_patch_surface`) against the result's points,
patch frames, tracks and bitmaps, a refusal (a status other than `0` or `1`,
an unmeasured point whose rows are not the default, a wrong length among
them) raising `ValueError`; three `None`s drop it; any of them passed without
the others, or some as arrays and some as `None`, raises `ValueError`; an
array of another dtype raises `TypeError` naming the key. When they are not
passed, the result keeps the surface by the rule every edit follows: with the
point count unchanged each point is the input's point of the same index; an
unmeasured patch stays unmeasured, and a measured one keeps its rows where its
patch frame (position, `w`, `u` and `v`) is unchanged or moved by less than
the keep threshold, has its old surface read again from its new frame where
it moved further, and becomes unmeasured where that leaves less than half of
it ([core/reconstruction/patch-surface.md § The rule](core/reconstruction/patch-surface.md#the-rule));
with the tracks kept each observation keeps or carries its bits, and with the
tracks replaced each new observation takes the bits the rule carries from the
input's observation with the same point index and image name, each matched
once, or the default row; with the point count changed every patch is
unmeasured; with the patch frames dropped (`patches=None`) the surface goes
with them. A value without a surface gains none.

### The patch parents

`SfmrReconstruction.patch_parent_point_indexes` (`(N,)` `uint32`) holds, per
point, the index of the point whose patch is the parent of its patch, or
`0xFFFFFFFF` for none, and is `None` exactly where the reconstruction has no
patch frames
([formats/sfmr-file-format.md](formats/sfmr-file-format.md#points3dpatch_parent_point_indexesnuint32zst-version-23-with-the-patch-frame)).
`clone_with_changes(patch_parent_point_indexes=...)` replaces the column. The
rows are the result's own indexes, and one that breaks a rule of the format
raises `ValueError`, as do an array for a result without patch frames and
`None` for a result with them. When it is not passed, the links follow the
points by the rule every edit follows
([core/reconstruction/patch-parents.md](core/reconstruction/patch-parents.md)):
with the point count unchanged each point is the input's point of the same
index, with `source_point_indexes` each is the input's point it names, and with
the count changed and no `source_point_indexes` no patch has a parent.
A result that gains its patch frames has no links, and one that loses them has
no column.

`read_sfmr` returns the column under the same key, `None` for a file without
the patch frame, and with every row `0xFFFFFFFF` for a file of an older version
with it. `write_sfmr` writes `0xFFFFFFFF` in every row for a dict that has the
patch frame and leaves the key out or `None`, as it writes `-1` for a missing
`reference_observations`, and raises `ValueError` for a column without the
frame.

The record dicts of `EditedReconstruction` carry a point's height row as
`patch_height_codes_y_x` (`(R, R)` `int8`), its status as `patch_surface_status`
(an `int`, `0` or `1`) and its observations' bits as
`patch_visibility_y_x_bits` (`(K, ⌈R² / 8⌉)` `uint8`) where the base holds a
surface; all three are optional in a record handed back, as
[edited-reconstruction.md § The patch surface](core/reconstruction/edited-reconstruction.md#the-patch-surface)
says, and a status other than `0` or `1` raises `ValueError`. Rows a record
states are stored as stated, measured unless its `patch_surface_status` is
`0`, so a caller that changes the position, `w` or patch frame of a record it
read deletes the three keys before handing it back, and the edit carries the
patch's rows and status into its frame by the rule. A status stated without
`patch_height_codes_y_x` is stored or refused: `0` makes the point unmeasured
with the default rows, and `1` is accepted where the rule keeps or resamples
the replaced point's measured rows and raises `ValueError` where the rule
would leave the patch unmeasured, as for a new point.

`clone_with_changes(source_point_indexes=...)` (`(N,)` `int64`, one per point
of the result) names the point of the input each point of the result is, `-1`
for a new one, so a call that drops, reorders or adds points carries the
patch surface rows and status of each point it names by the same rule, its
observations matched by image name, and a point that names none is
unmeasured. The compaction behind `sfm xform --localize-keypoints`
and `sfm embed-patches` passes it.

### The colour model

`SfmrReconstruction` has two read-only properties for the colour model.
`colour_model` is the model as a dict of the form below, built on each read
with read-only arrays, in the one spelling a file stores (`+0` for a `-0`,
the format's one `NaN`), as `observation_readings` and `annotations` are
built on each read. `colour_model_is_identity` is `True` where no image is
calibrated and no camera has a vignetting curve or a response (a covered
radius, a covered level or a calibrated response), which `sfm merge` reads to
say when it leaves an input's colour model out. A `load` followed by a
`save` writes the file's `colour_model/` section as it was read, and the
dict of `read_sfmr`, `write_sfmr` and `from_data` holds it under
`colour_model` ([`fileio`](#fileio)).

**The view-direction terms.** `point_view_direction_coefficients` (`(P, 3)`
float32, in stops along the patch frame's unit `u`, unit `v` and normal) and
`point_view_direction_status` (`(P,)` uint8, `0` not fitted and `1` fitted)
are two more read-only properties, always arrays: a reconstruction with no
terms gives zeros
([core/reconstruction/colour-model.md § "The view-direction terms"](core/reconstruction/colour-model.md#the-view-direction-terms)).
The dict of `read_sfmr`, `write_sfmr` and `from_data` holds the two columns
under the same names. `write_sfmr` and `from_data` take both or neither,
neither being every point not fitted, and raise `ValueError` for one alone or
for columns the format refuses.
`clone_with_changes(point_view_direction_coefficients=...,
point_view_direction_status=...)` takes the two together, two arrays or two
`None`s, which drop the terms, and applies them after `colour_model`: they
are checked in Rust (`SfmrReconstruction::set_view_direction_terms`) against
the result's points, patch frames and calibration figures, a refusal raising
`ValueError`. When they are not passed, each point keeps, turns or loses its
term by the rule every edit follows, its source point found as for the patch
surface: the same index with the point count unchanged, `source_point_indexes`
where passed, and no source otherwise. A `colour_model` whose figures are not
the ones held drops the terms.

**The operations.** Three methods return a new reconstruction with the
model changed and leave the input as it is; each is the `sfmtool-core`
operation of the same name on `SfmrReconstruction`
([core/reconstruction/colour-model.md § "Calibrating, storing and dropping the model"](core/reconstruction/colour-model.md#calibrating-storing-and-dropping-the-model)):

- `calibrate_colour_model(images, *, left_out_views=None,
  min_observations=None, min_texels=None, trim_share=None, max_rounds=None,
  tolerance_stops=None, sampler=None, progress=None)` calibrates jointly and
  returns `(reconstruction, report)`. `left_out_views` is a 1-D `bool` array
  with one entry per observation, in track order: an observation it marks
  takes no part in the calibration, as if the reconstruction did not hold it,
  nor in the colour test stored with the result. `None` leaves none out, an
  array of another length raises `ValueError` and one of another dtype or rank
  `TypeError`. Beside the records, the vignetting and the
  held-out leftover in stops, its report holds `rounds` and `converged`,
  the rounds of the fit on every point that gave the model and whether it
  met its tolerance rather than ending on `max_rounds`, that fit holding no
  response where it did not (`True` where nothing was calibrated);
  `keep_passes`, how many passes judged the vignetting and the responses
  (1, or 2 where the first dropped a term and kept another, and 0 where
  nothing was fitted), and `judged_fit_returned`, whether the terms kept
  were judged in the fit that gave the model; the core's vignetting
  figures, per camera, of the curve the keep rule judged:
  `camera_vignetting_log2_gains_at_covered_radii_rgb` (`(C, 3)` float32,
  the curve's value at the covered radius per channel, in stops),
  `camera_vignetting_standard_errors_stops_rgb` (`(C, 3)` float32, its
  standard errors from the jackknife over groups of photographs),
  `camera_vignetting_f_values` and `camera_vignetting_p_values` (`(C,)`
  float32, `F` of the three values taken together and its `p`, under which
  a curve is kept where it is below 0.05), all `NaN` for a camera with no
  data and where nothing was calibrated, and the standard errors infinite,
  `F` `0` and `p` `1` for a camera whose views are in fewer than four
  groups; `camera_vignetting_reasons`, per camera `None` where it keeps its
  vignetting and otherwise a dict whose `reason` is `"no_data"`,
  `"not_converged"`, or `"not_determined"` with `f`, `p`, the `max_p` it
  was not under (0.05) and `standard_errors_stops_rgb` (three floats)
  (the core's `VignettingNotKeptReason`);
  and the core's response
  figures: `held_out_leftover_levels_rgb`, the held-out leftover in stored
  levels per channel (`NaN` where nothing was calibrated);
  `held_out_view_spread_common_stops` and
  `held_out_view_spread_chromatic_stops`, the spread of one view's own error
  in stops, common to the channels and chromatic (`NaN` where nothing was
  calibrated);
  `held_out_record_variance_ratio_common` and
  `held_out_record_variance_ratio_chromatic`, the variance the errors of the
  half fits' image records add to the part of a held-out residual common to the
  channels and to its chromatic part, over the part's variance without
  them (`NaN` where nothing was calibrated);
  `view_direction_term`, the figures the points' view-direction terms were
  fitted under, as the dict of the same name in `colour_model["calibration"]`,
  or `None` where no point has one; the terms themselves are the returned
  reconstruction's `point_view_direction_coefficients` and
  `point_view_direction_status`;
  `camera_response_coefficients`, `camera_response_covered_levels` and
  `camera_response_calibrated`, per camera, the response the model holds;
  `camera_response_log2_gains_at_covered_levels`, per camera, the
  response's `log2 w` at its covered level, in stops
  (`CameraResponse::log2_gain` there, `0` for a response that is not
  calibrated);
  `camera_response_coefficient_standard_errors`, per camera, the standard
  error of the response's coefficient from the jackknife over groups of
  photographs, and `camera_response_z_values`, per camera, the
  coefficient in absolute value over it, both `NaN` for a camera the
  jackknife was not read for (one with no data, one refused before it, and
  every camera where nothing was calibrated), and the standard error
  infinite and `z` `0` for a camera whose views are in fewer than three
  groups; and `camera_response_reasons`, per camera `None` where its
  response is calibrated and otherwise a dict shaped as an entry of
  `not_calibrated_reasons` is: its `reason` is `"no_data"`,
  `"not_converged"`, `"not_increasing"`, `"not_better"` with the
  camera's held-out leftover in stored levels, its three channels'
  residuals taken together, without and with the responses,
  `levels_without` and `levels_with` (two floats, the second not below the
  first or one of them `NaN`), or `"not_determined"` with `z`, the `min_z`
  it was under (3)
  and the `coefficient_standard_error` (the core's
  `UncalibratedResponseReason`);
- `calibrate_uncalibrated_images(images, *, min_observations=None,
  min_texels=None, trim_share=None, sampler=None, progress=None)`
  calibrates the images the model holds as not calibrated against its
  settled records and returns `(reconstruction, report)`. It takes no
  `max_rounds` or `tolerance_stops`, which that calibration does not read,
  and raises `ValueError` where the model has no calibrated image. Its
  report says, in `not_calibrated_reasons`, why each image it left not
  calibrated was left so: a dict whose `reason` is `"no_comparable_view"`,
  or `"standard_error"` with the `part` (`"exposure_offset"` or
  `"channel_offsets"`) and the
  `standard_error_stops` and `held_out_leftover_stops` there, the core's
  `UncalibratedImageReason`. The read-only property
  `calibrate_uncalibrated_images_refusal` is the sentence of the
  `ValueError` it would raise before reading anything, or `None` where it
  can run, from the check the operation makes
  (`SfmrReconstruction::can_calibrate_uncalibrated_images`);
- `drop_colour_model()` returns `(reconstruction, dropped)`: the
  reconstruction with the identity model, or as it is, content hash
  included, where it holds the identity model already, and a dict of what
  the model held, `calibrated_images`, `cameras_with_vignetting` and
  `cameras_with_response`, the cameras whose response was calibrated (the
  core's `DroppedColourModel`).

`images` is one decoded image per image, or an `ImagePyramidSet`, as
`drop_patch_surfaces` takes them. A setting left `None` takes its default in core's
`ColourCalibrationOptions`, or `UncalibratedImageCalibrationOptions` for
`calibrate_uncalibrated_images`. A value out of range raises
`ValueError` before a list of images is built into pyramids
(the struct's `validate`), as does a `sampler` that is not
`per_view`, `bilinear`, `bilinear_mip` or `anisotropic`, and a model with no
calibrated image given to `calibrate_uncalibrated_images`, and a negative
count raises `OverflowError`. `progress` is a `sfmtool.progress.Progress`
as [python-progress.md](python-progress.md) specifies: the call runs with
the GIL released under `Watch::Polled`, since the points are rendered on the
rayon pool, a cancelled `Progress` raises `InterruptedError`, Ctrl+C raises
`KeyboardInterrupt`, and a photograph that cannot be read raises
`RuntimeError` (the core error goes through `kernel_err`). Each report is a
dict whose per-image and per-camera columns are read-only numpy arrays; the
methods' docstrings list their keys.

**`clone_with_changes(colour_model=...)`** sets the model by hand: a dict
of the form below replaces it after every other keyword argument is
applied, checked by the format's rules against the result's image and
camera counts in Rust (`StoredColourModel::from_columns`), and `None`
replaces it with the identity model. A refusal raises `ValueError` naming
`colour_model`: columns of another image or camera count, an identity
model of other counts among them, channel offsets that do not sum to zero,
a record on an image that is not calibrated, a standard error on one, a
response coefficient on a camera whose response is not calibrated, a
covered level outside `0 ..= 255`, a response that is not strictly
increasing, and a calibration record that does not match the images
calibrated. A key the
dict does not define raises `ValueError`, a column of another dtype
`TypeError` and a missing column `KeyError`, as for the dict `write_sfmr`
takes (below). The model given replaces
what the call would carry: where the same call renames an image, which the
rule below would leave not calibrated, the image holds the record the dict
gives it. Without the keyword the call carries the model by the rule below.

**The dict.** `colour_model` is a dict of the section's ten columns, under
the names of their entries, and `calibration`, a dict or `None`. The three
columns of the response are `camera_response_q2` `(C,)` float32, each
camera's coefficient; `camera_response_covered_levels` `(C,)` float32, its
covered level; and `camera_response_status` `(C,)` uint8, `0` not
calibrated and `1` calibrated. The `calibration` dict holds
`held_out_leftover_levels_rgb`, three numbers, or `None` where the
calibration that fitted the records did not measure it, as for a version 19
file read; `held_out_view_spread_common_stops`,
`held_out_view_spread_chromatic_stops`,
`held_out_record_variance_ratio_common` and
`held_out_record_variance_ratio_chromatic`, each a float, or `None` where the
calibration did not measure it, as for a version 19 or 20 file read; and `colour_test`, the colour test the calibration read through
the model, or `None` where it read none, as for a version 19 or 20 file
read; and `view_direction_term`, the figures the points' view-direction terms
were fitted under, a dict of `leftover_stops`,
`leftover_without_term_stops`, `coefficient_spread_stops`,
`gain_noise_factor`, `min_views` and `point_count`, or `None` where no point
has a term. A `colour_test` dict holds the keys of the file's `colour_test`
object ([formats/sfmr-file-format.md § The colour test](formats/sfmr-file-format.md#the-colour-test)):
`resolution`, `noise_floor_variances_levels2` (three lists of two floats),
`noise_floors_fitted`, `bar` (a float, or `None` where the null views held
no read texel), `min_region_texels`, `null_source`
(`"near_identical_pairs"` or `"all_views"`), `null_pair_count`,
`null_view_count` and `options`, a dict of `texel_quantile`,
`view_quantile`, `min_null_pairs`, `pair_max_angle_deg`,
`pair_max_scale_ratio`, `sampler`, `anisotropic_threshold` and
`view_direction_term` (a bool).
`calibrate_colour_model` stores one, and `calibrate_uncalibrated_images`
reads it again where it calibrated an image:

- a key the dict, its `calibration`, the calibration's `options`, its
  `colour_test`, the test's `options` or its `view_direction_term` does not
  define raises
  `ValueError`, a `null_source` the format does not name raises
  `ValueError`, a column that is not an array of its
  rank and dtype raises `TypeError`, and a missing column, or a missing
  key of a `calibration` dict or of its `options` but
  `anisotropic_threshold`, which is `None` when missing, raises `KeyError`
  naming it, as a missing key of the rest of the dict `write_sfmr` and
  `from_data` take does; a missing `calibration` is `None`;
- the columns have the shapes the file's image and camera counts give.
  One other form is taken: an identity model of other counts, each column
  of its shape for some image count and some camera count with nothing
  fitted in it. It stands for the identity model of the file's counts, so
  a dict that `read_sfmr` returned still writes after its `cameras` or
  images were replaced. Columns of any other shape, zeros in a column of
  another trailing dimension among them, are refused, as are columns of
  other counts that hold a fitted value: `write_sfmr` and `from_data`
  raise `ValueError`, as each does for any other entry the format refuses;
- a `-0` and a `NaN` of any bit pattern are taken and written as `+0` and
  the format's one `NaN`.

**`clone_with_changes`** carries the model by this rule, applied after
every keyword argument. A calibrated image's correction is its own record
and its camera's curve together, so the rule keeps each image with the
curve its record was fitted with, or resets it:

- an image is **carried by name** where the source holds an image of its
  name. A reconstruction holds each name once, as a `.sfmr` file does, and
  `clone_with_changes` and `from_data` raise `ValueError` for a value that
  would repeat one, so this is one image on each side;
- a camera takes the vignetting curve and covered radius, and the response
  with its covered level and status, of a source camera where at least one
  image carried by name uses it, every such image used that one source
  camera, and the two cameras have the same width and height. A response
  is carried and reset with the vignetting, by this one rule, although it
  does not depend on the camera's size: a camera has all of its curves or
  none, and here a curve stands for both. A camera that takes no curve has
  the identity response, a coefficient of `0`, a covered level of `0` and
  not calibrated. The cameras' indexes play no part, so a call that
  renumbers the cameras moves each curve with its images. Any other camera
  has no curve: one that no carried image uses, one whose carried images
  used two source cameras, and one of another size. So images moved from
  one camera onto a new camera of the same size keep their records and the
  new camera takes a copy of that camera's curve, and an image moved onto
  a camera that keeps images of its own leaves that camera with no curve
  and all of its images not calibrated;
- an image carried by name keeps its colour record, with its standard
  error and its connected set, where its camera took a curve. Every other
  image is not calibrated, and the calibration record is dropped when no
  calibrated image is left.

[core/reconstruction/colour-model.md § The operations](core/reconstruction/colour-model.md#the-operations)
gives the rule of every other operation.

### Clearing inconsistent colour

`SfmrReconstruction.clear_inconsistent_colour(images, *,
left_out_views=None, texel_quantile=None, view_quantile=None,
max_flagged_share_surface=None, max_flagged_share_flat=None,
min_null_pairs=None, pair_max_angle_deg=None, pair_max_scale_ratio=None,
sampler=None, view_direction_term=None, progress=None)` runs the `sfmtool-core` step
`clear_inconsistent_colour_at_views` and returns
`(reconstruction, report)`, leaving the input as it is
([core/reconstruction/clear-inconsistent-colour.md](core/reconstruction/clear-inconsistent-colour.md)).
`images` and `progress` are as the colour calibrations take them
([§ "The colour model"](#the-colour-model)): one decoded image per image, or
an `ImagePyramidSet`, and a `sfmtool.progress.Progress` run under
`Watch::Polled`. `left_out_views` is a `bool` array with one entry per
observation, checked as the calibration checks its own: a view it marks takes
no part in what the views are judged against, and is judged itself
([core/reconstruction/clear-inconsistent-colour.md § Left-out views](core/reconstruction/clear-inconsistent-colour.md#left-out-views)).
The other keywords are the fields of `ClearInconsistentColourOptions`, a
keyword left `None` taking its default
(0.9973, 0.99, 0.33, 0.5, 100, 5, 1.15, `"per_view"` and `True`). A value out of
range raises `ValueError` before a list of images is built into pyramids
(`ClearInconsistentColourOptions::validate`), as does a `sampler` that is not
`per_view`, `bilinear`, `bilinear_mip` or `anisotropic`, and a negative
`min_null_pairs` raises `OverflowError`. A colour model with no calibrated
image, and a reconstruction with no inline keypoints, raise `ValueError`
before the images are read too; the read-only property
`clear_inconsistent_colour_refusal` is the sentence of that `ValueError`, or
`None` where the step can run, from the check the step makes
(`can_clear_inconsistent_colour`). A cancelled `Progress` raises
`InterruptedError` and a photograph that cannot be read `RuntimeError`
(the core's `ClearInconsistentColourError` goes through `kernel_err`).

The report is a dict of the core's `ClearInconsistentColourReport`: the
bar, the minimum region, what they were read from (`null`,
`"near_identical_pairs"` or `"all_views"`) and the pair and null view
counts, the noise floors and whether they were fitted; `view_direction_term`,
`None` with the option off (it is on by default) and otherwise a dict of `point_count`, the points
compared through a term, `coefficient_spread_stops`, the colour model's figure
of that name, and `leftover_common_stops`, what the terms leave
of the calibration's view spread without its records' errors (`0`, `0` and
all of it where no point stores a term); `counts`, `flat` and
`surface`, each the decision counts as a dict with the views not judged per
reason; per observation of the input, in its track order, the decision, the
not-judged reason, the read and flagged texels and the direction, each
decision, reason and direction a `uint8` code indexing a list the report
carries (`decision_names`, `not_judged_reason_names`, `direction_names`),
with 255 where a view has no reason or no direction; per image and per point
the same counts as columns; the points whose reference view was flagged,
with the image before and after (`-1` for none) and the outcome, a code
indexing `reference_outcome_names`; the points dropped, in the input's
numbering; how the bitmaps and readings were left (`remade`) and whether
anything changed. Its arrays are read-only. The
method's docstring lists every key.

### Colour residuals

`SfmrReconstruction.colour_residuals(images, points=None, *, progress=None)`
runs the `sfmtool-core` function `colour_residuals_at_views`: what each view of
a point shows less what the stored colour model predicts for it, in stops
([core/reconstruction/colour-residual.md](core/reconstruction/colour-residual.md)).
`images` and `progress` are as `clear_inconsistent_colour` takes them, and
`points` is a sequence of point indexes, or `None` for every point.

It returns a dict of read-only arrays with one entry per observation of the
points asked for, in the order of `points` and each point's in track order, so
with `points=None` entry `i` is observation `i`: `observation_indexes`,
`point_indexes`, `image_indexes`, `level_stops`, `chroma_stops`, `stops_rgb`
(`(N, 3)`), `level_uncertainty_stops`, `chroma_uncertainty_stops`,
`read_texels`, `view_counts`, and `no_residual_reasons`, a `uint8` code
indexing the list `no_residual_reason_names`, 255 for a view that has a
residual. The figures in stops are `float32`, NaN for a view with no residual,
and the indexes and counts `uint32`, a count `0` there.

A colour model with no calibrated image, a reconstruction with no inline
keypoints and a point past the reconstruction's raise `ValueError` before a
list of images is built into pyramids (`can_read_colour_residuals`). A
cancelled `Progress` raises `InterruptedError` and a photograph that cannot be
read `RuntimeError` (the core's `ColourResidualError` goes through
`kernel_err`).

## Signal handlers during a run

Every binding that takes `progress` runs Python's signal handlers while its
run goes with the GIL released, so that Ctrl+C stops it. It runs through
`progress::run` ([run.rs](../crates/sfmtool-py/src/progress/run.rs)), which
runs the handlers as
[python-progress.md § "Cancellation and Ctrl+C"](python-progress.md#cancellation-and-ctrlc)
says, with or without a `Progress`:

- **Every 50 ms from the calling thread** (`Watch::Polled`), while the run
  goes on a thread of its own, for the runs whose work is on the rayon pool,
  whose workers cannot run the handlers, or that report nothing for long
  stretches: `sfmtool.bench.fill_surface_gaps`
  ([fill-surface-gaps.md](core/bench/fill-surface-gaps.md)),
  `sfmtool.bench.build_patch_cover`
  ([patch-cover.md](core/bench/patch-cover.md)),
  `sfmtool.ops.run` and the function of each op
  ([ops.md](ops.md#the-surfaces)),
  `sfmtool.geometry.bundle_adjust_point_subset_at_focals`, whose focals are
  adjusted on the pool
  ([point-subset-adjustment.md](core/geometry/point-subset-adjustment.md)),
  `bundle_adjust_point_subset`, whose passes resect stuck images on the
  pool,
  `sfmtool.geometry.resect_stuck_images`, whose images are resected on the
  pool, and `bundle_adjust_in_passes`, which resects them in each pass
  ([bundle-adjustment.md](core/geometry/bundle-adjustment.md#bindings)),
  `sfmtool.geometry.refine_image_poses`, whose images are refined on the
  pool ([image-pose-refinement.md](core/geometry/image-pose-refinement.md#python-bindings)),
  `sfmtool.geometry.bundle_adjust_image_subset`, whose passes resect stuck
  images and whose other images are refined on the pool
  ([image-subset-adjustment.md](core/geometry/image-subset-adjustment.md#python-bindings)),
  `sfmtool.geometry.choose_spread_image_subset`, whose observations are read
  on the pool (the same section),
  `sfmtool.geometry.bundle_adjust_image_subset_consensus`, which runs those
  runs in turn and triangulates on the pool
  ([image-subset-consensus.md](core/geometry/image-subset-consensus.md#python-bindings)),
  `clean_workspace`
  ([ws-clean-command.md](cli/workspace/ws-clean-command.md#interface)),
  `PhotographCache.build_mipmaps`, `check_mipmaps`, `prune_mipmaps` and
  `ImagePyramidSet.read` ([photographs.rs](../crates/sfmtool-py/src/photographs.rs)),
  `sfmtool.matching.background_floor_clusters` and `clusters_to_pair_matches`
  ([track-cluster-matching.md](core/features/track-cluster-matching.md#python)),
  `sfmtool.flow.compute_optical_flow`, `compute_optical_flow_with_init` and
  `compute_optical_flow_timed`, which can go hundreds of milliseconds between two
  reports
  ([optical-flow.md](core/features/optical-flow.md#python-bindings)),
  the patch kernels `sfmtool.matching.refine_cluster_patches`
  ([cluster-patch-refinement.md](core/patch/cluster-patch-refinement.md)) and
  `PatchCloud.select_views`, `localize_keypoints`, `refine_keypoints`,
  `validate_member_coherence`, `render_bitmaps` and `read_observations`,
  each of which counts what it has finished (`clusters` or `patches`) about
  every hundredth of the way and checks for cancellation before each cluster
  or patch, `sfmtool.patches.spawn_candidate_tracks`
  ([candidate-track-spawning.md](core/patch/candidate-track-spawning.md)),
  which reports nothing and checks for cancellation before each candidate
  of its localization and its refinement, `sfmtool.patches.refine_photometric_ransac`
  ([photometric-subsets-ransac.md](core/spherical/photometric-subsets-ransac.md))
  and `render_consensus_atlas`
  ([tile-batched-consensus-atlas.md](core/spherical/tile-batched-consensus-atlas.md)),
  which count the `tiles` they have finished and check for cancellation
  before each tile or batch, `PerSphericalTileSourceStack.build_rotation_only`
  ([per-spherical-tile-source-stack.md](core/spherical/per-spherical-tile-source-stack.md)),
  which counts the `sources` it has warped and checks for cancellation
  before each source, and a read of the photograph
  cache, `read_level`, `read_tile` or `read_region`, that the cache cannot
  answer from what it holds: one that may make a mipmap, decode the
  photograph whole, or wait while another thread does either in the same
  cache. So do `constellation_query` and `constellation_at_pixel` of
  `sfmtool.spatial.KdForest` and `LazyKdForest` and
  `sfmtool.bench.search_descriptors`, whose index batch runs on the pool and
  whose fits report nothing until each ends
  ([kdf-constellation-query.md](core/features/kdf-constellation-query.md#python-bindings)),
  `DemoScene.render`,
  `reconstruction` and `write_workspace`, which render on the rayon pool,
  and `SfmrReconstruction.read_texel_agreement`, `render_patch_surfaces`,
  `drop_patch_surfaces` and `save`, which read, render or gather image
  readings on it.
- **At each event reported from the calling thread** (`Watch::AtEvents`), or
  every 50 ms when the `Progress` has an `on_event` handler and the run goes
  on a thread of its own: `sfmtool.analysis.pick_images`
  ([pick-images.md](core/analysis/pick-images.md)), `upgrade_workspace`,
  `PatchCloud.from_reconstruction` and `from_tracks`
  ([patch-cloud.md](core/patch/patch-cloud.md)),
  `SfmrReconstruction.to_patch_surfaces`, `select_point_subset`,
  `filter_observations_by_mask`, `find_image_file_hashes`,
  `point_or_bearing_scores`, `inspect_point`,
  `classify_points_at_infinity`, `find_points_at_infinity`,
  `reprojection_noise` and `reprojection_noise_px`,
  `sfmtool.reconstruction.select_point_subset_of_tracks`,
  `sfmtool.geometry.grow_reconstruction`
  ([grow-reconstruction.md](core/geometry/grow-reconstruction.md)),
  `resect_images_most_correspondences_first`
  ([most-correspondences-first-resection.md](core/geometry/most-correspondences-first-resection.md)),
  `bundle_adjust_solve`
  ([bundle-adjustment.md](core/geometry/bundle-adjustment.md#bindings)),
  `covisible_image_pairs`, `homography_rotation_edges`, `ray_rotation_edges`,
  `average_rotations` and `fit_rotation_only`
  ([rotation-only-start.md](core/geometry/rotation-only-start.md)),
  `average_translations` and `direction_reading`
  ([translation-averaging.md](core/geometry/translation-averaging.md)),
  `rotation_init`
  ([rotation-init.md](core/geometry/rotation-init.md)),
  `NamedImageLists.resolve`
  ([named-image-lists.md](workspace/named-image-lists.md)), the normal steps
  `sfmtool.bench.grown_plane_normal` and `masked_plane_normal`
  ([editable-track.md](core/bench/editable-track.md)),
  `sfmtool.fileio.read_sift`, `read_sift_partial`, `write_sift` and
  `verify_sift` ([sift-file-format.md](formats/sift-file-format.md#implementations)),
  which count the archive's `entry`s,
  and a read of the photograph cache that it answers from the tiles or mipmap
  files it holds
  ([python-progress.md § "How a binding takes it"](python-progress.md#how-a-binding-takes-it)).

A run on a thread of its own runs the handlers once before the thread
starts, so a signal already pending stops it before it does any work.

A handler that raises (`KeyboardInterrupt` for Ctrl+C) sets the run's cancel
flag, and its exception is raised once the run has returned, whatever the run
returned. A handler can raise after the run's last check of the flag, so the
run ends without being cancelled, or fails for another reason; the signal
would be lost if its exception were raised only in place of a cancellation. A
run cancelled through its `Progress` raises `InterruptedError`. A binding
that takes no `progress` runs no handler, so a Ctrl+C during one reaches
Python once it returns.

## Format errors

The readers, writers and verifiers of the `.sfmr`, `.sfmr-patch.json`,
`.sift`, `.matches`, `.camrig` and `.kdf` formats raise one exception class
for each error variant, whichever format it came from. That covers the
`fileio` functions, the `SiftFile` and `MatchesFile` handles,
`SiftWriteQueue`, `SfmrReconstruction.load`, `from_data`, `save`,
`bench.save_patch`, `bench.save_point_patch`, `bench.load_patch`,
`bench.load_patch_on_bench`, `SphericalTileRig.read_camrig` and
`write_camrig`, and the `.sift` reads of
`bench.NearbyTrackSources`. Each format crate's error enum has the same
shared variants, and
[`format_errors.rs`](../crates/sfmtool-py/src/format_errors.rs) maps them, with
the variants one format adds, such as `.sift`'s `InvalidMetadata` and
`OtherExtraction` and the `VersionNoLongerRead` of `.sfmr`, `.matches`, `.sift` and `.camrig`; the
`.kdf` bindings map the variants only `.kdf` has in
[`fileio/kdf.rs`](../crates/sfmtool-py/src/fileio/kdf.rs) and hand the
shared ones to the same table. The `InFile` of the six formats, which
adds the path of the file to another error, is classified as that error is, so
every message about a file of those formats that does not read names it
([archive-io-crate.md § Naming the file in an error](formats/archive-io-crate.md#naming-the-file-in-an-error)). The split is by
who is at fault:

| Error | On a read or verify | On a write |
|-------|---------------------|------------|
| A filesystem call failed (`Io`, `IoPath`) | `OSError`, as the subclass for its kind: `FileNotFoundError` for a missing file, `PermissionError`, `FileExistsError`, `NotADirectoryError`, … | the same |
| Memory ran out (`Io`, `IoPath` of kind `OutOfMemory`), as when an entry is compressed or decompressed | `MemoryError`, which is not an `OSError` | the same |
| The ZIP container or a JSON entry could not be parsed or written (`Zip`, `Json`) | `OSError` | `OSError` |
| The data breaks a rule of the format (`InvalidFormat`, `ShapeMismatch`, `.sift`'s `InvalidMetadata` and its `OtherExtraction`, for a file that is not the one a reconstruction was built from, the `VersionNoLongerRead` of `.sfmr`, `.matches`, `.sift` and `.camrig`, `.kdf`'s `Integrity`) | `OSError`: the file is damaged | `ValueError`: the caller's data cannot be stored |
| The call asks for something the data cannot give, or passes an option out of range (`.kdf`'s `InvalidQuery`, `InvalidOptions` and `ScalarType`) | `ValueError` | `ValueError` |
| The call stopped because its `Progress` was cancelled (the `Cancelled` of `.sift` and `.sfmr`) | `InterruptedError` | `InterruptedError` |

Every format's verifier, `verify_<fmt>`, returns `(is_valid, errors)`:
`(True, [])` for a file that passes, and `(False, [reason, …])` for one whose
bytes do not match the digests it records or that breaks a rule of the
format. It raises, as the table says, only for a file it cannot check at all:
one that is missing or is not a ZIP archive, or one missing an entry it must
read or holding one that does not decode, which is how damaged compressed
bytes usually show.

A write here also covers building an in-memory value from the caller's data,
such as the constellation query's resident sources, and checking it before a
write, as `write_sift` and `SiftWriteQueue.submit` do with
`validate_sift_data` and the strict metadata parses, so that a rejected
`.sift` write raises `ValueError` before anything is written. A `.sift`
reader ignores a metadata key the format does not define, but raises
`InvalidMetadata`, as `OSError`, for a file whose `image_to_gray` or readings
break the format's rules
([sift-file-format.md § "Implementations"](formats/sift-file-format.md#implementations)). The `.kdf`
bindings raise three classes for errors only they have: `MemoryError` for a
budget that cannot hold what was asked for, `FileNotFoundError` for a missing SIFT source,
and `InterruptedError` for a cancelled write
([lazy-kdforest-query.md](core/features/lazy-kdforest-query.md)). A check a
binding makes on its arguments before it calls the format crate raises
`TypeError`, `KeyError` or `ValueError` as the binding says.
[`test_format_errors_rust_bindings.py`](../tests/rust_bindings/fileio/test_format_errors_rust_bindings.py)
triggers each variant that can be reached through each format's readers,
verifier and writers, and through `SiftWriteQueue`, `SfmrReconstruction`,
`SphericalTileRig` and `NearbyTrackSources`; no test triggers a `Zip` or
`Json` error on a write. The `.kdf` cases are in
[`test_kdf_rust_bindings.py`](../tests/rust_bindings/spatial/test_kdf_rust_bindings.py).

## Submodules

Paths in the *Source* column are relative to
[`crates/sfmtool-py/src/`](../crates/sfmtool-py/src/lib.rs).

### `geometry`

| Source | Exposes | Spec |
|--------|---------|------|
| [geometry/camera_intrinsics.rs](../crates/sfmtool-py/src/geometry/camera_intrinsics.rs) | `CameraIntrinsics`, with `CameraIntrinsics.refit` and `CameraIntrinsics.parameter_names`, and `camera_model_parameter_names` | [camera-model-registry.md](core/camera/camera-model-registry.md) (§ "Python" for the parameter names), [sfmtool-camera-models.md](formats/sfmtool-camera-models.md); `refit` in [refit-camera-intrinsics.md](core/camera/refit-camera-intrinsics.md) |
| [geometry/rot_quaternion.rs](../crates/sfmtool-py/src/geometry/rot_quaternion.rs), [rigid_transform.rs](../crates/sfmtool-py/src/geometry/rigid_transform.rs), [se3_transform.rs](../crates/sfmtool-py/src/geometry/se3_transform.rs) | `RotQuaternion`, `RigidTransform`, `Se3Transform` | none |
| [geometry/convention.rs](../crates/sfmtool-py/src/geometry/convention.rs) | `poses_colmap_to_canonical`, `poses_canonical_to_colmap`, `relative_poses_conjugate_s`, `flip_camera_poses_s`, `world_rotate_w`, `world_rotate_w_inverse` | [sfmr-file-format.md](formats/sfmr-file-format.md) (coordinate conventions) |
| [geometry/absolute_pose.rs](../crates/sfmtool-py/src/geometry/absolute_pose.rs), [pose_refine.rs](../crates/sfmtool-py/src/geometry/pose_refine.rs) | `p3p_solve`, `estimate_absolute_pose`, `refine_absolute_pose` | [absolute-pose.md](core/geometry/absolute-pose.md) |
| [geometry/affine_factorization.rs](../crates/sfmtool-py/src/geometry/affine_factorization.rs) | `factorize_affine`, `AffineFactorization`, `MetricHypothesis` | [affine-factorization.md](core/geometry/affine-factorization.md) |
| [geometry/epipolar_estimation.rs](../crates/sfmtool-py/src/geometry/epipolar_estimation.rs) | `estimate_fundamental`, `focal_from_fundamental` | [epipolar-estimation.md](core/geometry/epipolar-estimation.md) |
| [geometry/homography_estimation.rs](../crates/sfmtool-py/src/geometry/homography_estimation.rs), [focal_vote.rs](../crates/sfmtool-py/src/geometry/focal_vote.rs) | `estimate_homography`, `focal_vote` | [focal-vote.md](core/geometry/focal-vote.md) |
| [geometry/estimate_intrinsics.rs](../crates/sfmtool-py/src/geometry/estimate_intrinsics.rs) | `estimate_intrinsics` | [estimate-intrinsics.md](core/geometry/estimate-intrinsics.md) |
| [geometry/reprojection.rs](../crates/sfmtool-py/src/geometry/reprojection.rs) | `reprojection_residuals`, `inlier_fraction` | [reprojection-residuals.md](core/geometry/reprojection-residuals.md) |
| [geometry/resect_pose.rs](../crates/sfmtool-py/src/geometry/resect_pose.rs) | `resect_pose` | [absolute-pose.md](core/geometry/absolute-pose.md) § "Resect a pose" |
| [geometry/resect_translation.rs](../crates/sfmtool-py/src/geometry/resect_translation.rs) | `resect_translation` | [rotation-locked-resection.md](core/geometry/rotation-locked-resection.md) |
| [geometry/rotation_init.rs](../crates/sfmtool-py/src/geometry/rotation_init.rs) | `rotation_init`, with `progress`, returning a dict whose `"outcome"` is `"posed"` with the core or names why none was posed, with a `"reason"` | [rotation-init.md](core/geometry/rotation-init.md) |
| [geometry/rotation_only.rs](../crates/sfmtool-py/src/geometry/rotation_only.rs) | `covisible_image_pairs` (with `progress`), the candidate rules `rotation_edge_candidates_by_displacement` and `rotation_edge_candidates_by_shared_clusters`, which take the pair table's arrays and return the picked pairs with the floors they were held to, `homography_rotation_edges` and `ray_rotation_edges`, which take the pairs to try, `average_rotations` (with optional per-edge `weights`) and `fit_rotation_only`, each edge builder and the last two with `progress` | [rotation-only-start.md](core/geometry/rotation-only-start.md) |
| [geometry/bundle_adjust_inclusion.rs](../crates/sfmtool-py/src/geometry/bundle_adjust_inclusion.rs), [bundle_adjust_in_passes.rs](../crates/sfmtool-py/src/geometry/bundle_adjust_in_passes.rs), and [bundle_adjust.rs](../crates/sfmtool-py/src/geometry/bundle_adjust.rs) for the arguments and result they share with the kernel, which has no binding of its own | `bundle_adjust_solve`, `Inclusion`, `OBSERVATION_INCLUSION_NAMES`, `POINT_INCLUSION_NAMES`, `IMAGE_CLASS_NAMES`, `median_noise`, `MedianNoise`, `classify_images`, `decide_mismatches`, `decide_tracks`, `resect_stuck_images`, `bundle_adjust_in_passes` | [bundle-adjustment.md § Bindings](core/geometry/bundle-adjustment.md#bindings) |
| [geometry/baseline_direction.rs](../crates/sfmtool-py/src/geometry/baseline_direction.rs) | `baseline_directions` | [baseline-direction.md](core/geometry/baseline-direction.md) |
| [geometry/reconstruction_growth.rs](../crates/sfmtool-py/src/geometry/reconstruction_growth.rs), [point_subset_adjustment.rs](../crates/sfmtool-py/src/geometry/point_subset_adjustment.rs), [point_subset_adjustment_at_focals.rs](../crates/sfmtool-py/src/geometry/point_subset_adjustment_at_focals.rs), [most_correspondences_first.rs](../crates/sfmtool-py/src/geometry/most_correspondences_first.rs), [resect_images.rs](../crates/sfmtool-py/src/geometry/resect_images.rs) | `grow_reconstruction`, `count_observations_of_finite_points`, `gather_image_correspondences`, `pose_inlier_fraction`, `triangulate_unplaced_points`, `resect_images_most_correspondences_first`, `bundle_adjust_point_subset`, `bundle_adjust_point_subset_at_focals`, `resect_images_batch`, `resect_images` | [reconstruction-growth.md](core/geometry/reconstruction-growth.md), [growth-steps.md](core/geometry/growth-steps.md), [most-correspondences-first-resection.md](core/geometry/most-correspondences-first-resection.md), [point-subset-adjustment.md](core/geometry/point-subset-adjustment.md), [batch-resection.md](core/geometry/batch-resection.md), [grow-reconstruction.md](core/geometry/grow-reconstruction.md) |
| [geometry/image_pose_refinement.rs](../crates/sfmtool-py/src/geometry/image_pose_refinement.rs) | `refine_image_poses`, with `progress` | [image-pose-refinement.md](core/geometry/image-pose-refinement.md) |
| [geometry/image_subset_adjustment.rs](../crates/sfmtool-py/src/geometry/image_subset_adjustment.rs) | `bundle_adjust_image_subset`, `choose_spread_image_subset`, each with `progress` | [image-subset-adjustment.md](core/geometry/image-subset-adjustment.md) |
| [geometry/image_subset_consensus.rs](../crates/sfmtool-py/src/geometry/image_subset_consensus.rs) | `bundle_adjust_image_subset_consensus`, with `progress` | [image-subset-consensus.md](core/geometry/image-subset-consensus.md) |
| [geometry/pose_verification.rs](../crates/sfmtool-py/src/geometry/pose_verification.rs) | `verify_poses`, `repair_poses` | [pose-verification.md](core/geometry/pose-verification.md) |
| [geometry/relative_pose.rs](../crates/sfmtool-py/src/geometry/relative_pose.rs) | `estimate_essential_rays`, `fit_ray_rotation` | [relative-pose.md](core/geometry/relative-pose.md) |
| [geometry/translation_averaging.rs](../crates/sfmtool-py/src/geometry/translation_averaging.rs) | `average_translations` and `direction_reading` (each with `progress`), `relative_lengths`, `orientation_reading` and their solver constants | [translation-averaging.md](core/geometry/translation-averaging.md) |

### `fileio`

| Source | Exposes | Spec |
|--------|---------|------|
| [fileio/sfmr.rs](../crates/sfmtool-py/src/fileio/sfmr.rs) | `read_sfmr`, `read_sfmr_metadata`, `read_sfmr_content_hash`, `write_sfmr`, `verify_sfmr`, `POINT_CONSTRAINT_NAMES`, `LENGTH_UNIT_NAMES`; `write_sfmr` takes the keys `read_sfmr` returns and refuses any other with `ValueError` ([sfmr-file-format.md § Implementations](formats/sfmr-file-format.md#implementations)); the dict carries the `.sfmr` version 18 patch surface as `patch_height_codes_y_x` and `patch_visibility_y_x_bits`, given together or both `None`, and the colour model (version 19, with the response from version 20 and the colour test from version 21) as `colour_model`, a dict of the section's ten columns and its `calibration` record, absent or `None` on a write for the identity model, with the view-direction terms (version 21) as `point_view_direction_coefficients` and `point_view_direction_status` beside it, and the annotations (the distances and the edges) as `annotations`, a dict of kinds or `None` ([stored-annotations.md](core/reconstruction/stored-annotations.md#python-bindings)) | [sfmr-file-format.md](formats/sfmr-file-format.md) (§ "Patch surface"); `POINT_CONSTRAINT_NAMES` in [bundle-adjustment.md](core/geometry/bundle-adjustment.md) |
| [fileio/sift.rs](../crates/sfmtool-py/src/fileio/sift.rs) | `read_sift`, `read_sift_metadata`, `read_sift_partial`, `write_sift`, `verify_sift`, each but `read_sift_metadata` with `progress=None`, a `sfmtool.progress.Progress` receiving the count of `entry`s (§ "Signal handlers during a run"), `SiftFile`, whose `read_*` methods take the same keyword `progress=None` for a call that reads the file, `SiftWriteQueue`, whose `progress=None`, given when it is made, cancels its pending saves and receives from each wait the count of files saved, as `file` | [sift-file-format.md](formats/sift-file-format.md); `SiftWriteQueue` in [sift-command.md](cli/image-feature/sift-command.md#extraction-orchestration-pipelining) |
| [fileio/matches.rs](../crates/sfmtool-py/src/fileio/matches.rs), [matches_file.rs](../crates/sfmtool-py/src/fileio/matches_file.rs) | `read_matches`, `read_matches_metadata`, `write_matches`, `write_clusters_matches`, `verify_matches`, `MatchesFile` | [matches-file-format.md](formats/matches-file-format.md) |
| [fileio/camrig.rs](../crates/sfmtool-py/src/fileio/camrig.rs) | `read_camrig`, `read_camrig_metadata`, `write_camrig`, `verify_camrig`, and the image-pattern helpers `validate_camrig_pattern`, `camrig_pattern_to_glob`, `camrig_pattern_matches`, `camrig_pattern_matches_any_padding`, `camrig_pattern_frame_index` | [camrig-file-format.md](formats/camrig-file-format.md) |
| [fileio/kdf.rs](../crates/sfmtool-py/src/fileio/kdf.rs) | `read_kdf` (a `.kdf` loaded whole as a `KdForest`, whose `progress=None` receives the count of tree chunks and descriptor blocks read, as `block`), `read_kdf_metadata` (the metadata and each section's size, from the JSON entries and the ZIP directory alone), `write_kdf` (from a `KdForest`), `verify_kdf`, whose `progress=None` receives the count of blocks whose digests were checked, as `block`, and then of trees walked, as `tree`, and `verify_sift_sources`, which checks the `.sift` files a `.kdf`'s provenance names and returns a dict of what it checked, and whose `progress=None` receives the count of images checked, as `image` | [kdf-file-format.md](formats/kdf-file-format.md), [lazy-kdforest-query.md](core/features/lazy-kdforest-query.md) |
| [fileio/sfmr_patch.rs](../crates/sfmtool-py/src/fileio/sfmr_patch.rs) | `read_sfmr_patch`, `read_sfmr_patch_metadata`, `write_sfmr_patch`, `verify_sfmr_patch`; the dict is columnar, one array per per-observation value | [sfmr-patch-file-format.md](formats/sfmr-patch-file-format.md) |
| [fileio/colmap_binary.rs](../crates/sfmtool-py/src/fileio/colmap_binary.rs), [colmap_db.rs](../crates/sfmtool-py/src/fileio/colmap_db.rs) | `read_colmap_binary`, `write_colmap_binary`, `write_colmap_db`, `read_colmap_db_matches`, `COLMAP_CAMERA_MODEL_NAMES`, `COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES` | [colmap-interop.md](formats/colmap-interop.md); the two tuples of names in [camera-model-registry.md § "Python"](core/camera/camera-model-registry.md#python) |
| [fileio/image.rs](../crates/sfmtool-py/src/fileio/image.rs) | `image_dimensions`, `image_has_alpha`, `image_extension_problem`, `read_image_rgb`, `read_image_rgba`, `write_image_rgb`, `write_image_rgba`, `write_image_from_hdr`, `HDR_TO_SRGB_RECIPE`, `HDR_TO_SRGB_RECIPE_VERSION`, `HDR_EXPOSURE_STOPS_LIMIT` | [reading-and-writing-images.md](core/camera/reading-and-writing-images.md); `write_image_from_hdr` and the three constants in [hdr-to-srgb.md](core/camera/hdr-to-srgb.md) |
| [fileio/web_export.rs](../crates/sfmtool-py/src/fileio/web_export.rs) | `write_web_export(recon, out_dir, *, …, cache=None)`, reading the photographs through the `PhotographCache` it is given, or a cache of the default budget it makes for the call | [web-export-command.md](cli/visualization/web-export-command.md) |

### `sift`

| Source | Exposes | Spec |
|--------|---------|------|
| [sift/extract.rs](../crates/sfmtool-py/src/sift/extract.rs) | `extract_sift`, `detect_sift_keypoints`, `describe_keypoints`, `affine_shapes_from_similarity` | [sift.md](core/features/sift.md) |
| [sift/files.rs](../crates/sfmtool-py/src/sift/files.rs) | `build_sift_files`, `default_concurrent_images`, `xxh128_of_file` | [sift.md](core/features/sift.md) § "Building `.sift` files" |
| [sift/image_readings.rs](../crates/sfmtool-py/src/sift/image_readings.rs) | `ImageToGray`, `ImageReadings`, `image_readings_from_rgb` | [sift.md](core/features/sift.md) § "Image-to-gray conversion", [sift-file-format.md](formats/sift-file-format.md) |

### `reconstruction`

| Source | Exposes | Spec |
|--------|---------|------|
| [reconstruction/sfmr_reconstruction.rs](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs) | `SfmrReconstruction` | [sfmr-file-format.md](formats/sfmr-file-format.md) |
| | `SfmrReconstruction.to_embedded_patches` | [sift-to-patch-reconstruction.md](core/patch/sift-to-patch-reconstruction.md) |
| | `SfmrReconstruction.triangulation_diagnostics` | [batch-triangulation-api.md](core/reconstruction/batch-triangulation-api.md) |
| | `SfmrReconstruction.find_points_at_infinity` | [find-points-at-infinity.md](cli/reconstruction/xform/find-points-at-infinity.md) |
| | `SfmrReconstruction.point_view_direction_coefficients`, `point_view_direction_status` | [colour-model.md](core/reconstruction/colour-model.md) (§ "The view-direction terms"); § "The colour model" above |
| | `SfmrReconstruction.colour_model`, `calibrate_colour_model`, `calibrate_uncalibrated_images`, `drop_colour_model`, with the dicts and settings in [colour_model.rs](../crates/sfmtool-py/src/colour_model.rs) | [colour-model.md](core/reconstruction/colour-model.md); § "The colour model" above |
| | `SfmrReconstruction.clear_inconsistent_colour`, `clear_inconsistent_colour_refusal`, with the report and settings in [inconsistent_colour.rs](../crates/sfmtool-py/src/inconsistent_colour.rs) | [clear-inconsistent-colour.md](core/reconstruction/clear-inconsistent-colour.md); § "Clearing inconsistent colour" above |
| | `SfmrReconstruction.colour_residuals`, with the dict in [inconsistent_colour.rs](../crates/sfmtool-py/src/inconsistent_colour.rs) | [colour-residual.md](core/reconstruction/colour-residual.md); § "Colour residuals" above |
| [reconstruction/edited.rs](../crates/sfmtool-py/src/reconstruction/edited.rs) | `EditedReconstruction`, `PointMap` | [edited-reconstruction.md](core/reconstruction/edited-reconstruction.md) |
| | `EditedReconstruction.bundle_adjust` | [bundle-adjust.md](core/reconstruction/bundle-adjust.md) |
| | `EditedReconstruction.move_camera` | [move-camera.md](core/reconstruction/move-camera.md) |
| | `EditedReconstruction.resect_image_in_place` | [resect-image.md](gui/edits/resect-image.md) |
| [reconstruction/bundle_adjust.rs](../crates/sfmtool-py/src/reconstruction/bundle_adjust.rs) | `focal_is_releasable`, `distortion_is_releasable` | [bundle-adjust.md](core/reconstruction/bundle-adjust.md) |
| [reconstruction/add_image_to_tracks.rs](../crates/sfmtool-py/src/reconstruction/add_image_to_tracks.rs) | `EditedReconstruction.add_image_to_tracks` | [add-image-to-tracks.md](core/reconstruction/add-image-to-tracks.md) |
| [reconstruction/switch_camera_model.rs](../crates/sfmtool-py/src/reconstruction/switch_camera_model.rs) | the `switch_camera_model` method of both reconstruction classes, `SfmrReconstruction.outermost_keypoints` | [switch-camera-model.md](core/reconstruction/switch-camera-model.md), [outermost-keypoint.md](core/reconstruction/outermost-keypoint.md) |
| [reconstruction/measurement_endpoint.rs](../crates/sfmtool-py/src/reconstruction/measurement_endpoint.rs) | `SfmrReconstruction.resolve_measurement_endpoint`, `SfmrReconstruction.resolve_distance_measurements`, `SfmrReconstruction.measurement_endpoint_views`, `SfmrReconstruction.resolve_edge_vertex`, `SfmrReconstruction.resolve_edge_annotations` | [measurement-endpoint.md](core/reconstruction/measurement-endpoint.md) |
| [reconstruction/measurement_scale.rs](../crates/sfmtool-py/src/reconstruction/measurement_scale.rs) | `SfmrReconstruction.distance_measurement_scale` | [measurement-scale.md](core/reconstruction/measurement-scale.md) |
| [reconstruction/drop_image_adjustments.rs](../crates/sfmtool-py/src/reconstruction/drop_image_adjustments.rs) | `SfmrReconstruction.drop_image_adjustments`, `SfmrReconstruction.varied_image_adjustments` | [drop-image-adjustments.md](core/reconstruction/drop-image-adjustments.md); `varied_image_adjustments` in [switch-camera-model.md](core/reconstruction/switch-camera-model.md) |
| [reconstruction/add_images.rs](../crates/sfmtool-py/src/reconstruction/add_images.rs) | `SfmrReconstruction.add_images` | [add-images.md](core/reconstruction/add-images.md) |
| [annotations.rs](../crates/sfmtool-py/src/annotations.rs) | the dict form of the annotations, taken by `read_sfmr`, `write_sfmr`, `SfmrReconstruction.from_data` and `clone_with_changes(annotations=...)`; the getter `SfmrReconstruction.annotations` and the counts `annotation_distance_count`, `annotation_edge_count` and `edge_vertex_count` are in [sfmr_reconstruction.rs](../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs) | [stored-annotations.md](core/reconstruction/stored-annotations.md) |
| [reconstruction/sort_images.rs](../crates/sfmtool-py/src/reconstruction/sort_images.rs) | `SfmrReconstruction.sort_images_by_name` | [sort-images.md](core/reconstruction/sort-images.md) |
| [reconstruction/triangulate_points.rs](../crates/sfmtool-py/src/reconstruction/triangulate_points.rs) | `triangulate_points`, `VERDICT_CODES` | [triangulation-rules.md](core/reconstruction/triangulation-rules.md) |
| [reconstruction/demo_scene.rs](../crates/sfmtool-py/src/reconstruction/demo_scene.rs) | `DemoScene` | [demo-scene.md](drafts/demo-scene.md) § "Python binding" |
| [reconstruction/range_expr.rs](../crates/sfmtool-py/src/reconstruction/range_expr.rs) | `RangeExpr` | none (its grammar is used in [inspect-command.md](cli/reconstruction/inspect-command.md) and [to-colmap-bin-command.md](cli/colmap-interop/to-colmap-bin-command.md)) |
| [reconstruction/point_subset.rs](../crates/sfmtool-py/src/reconstruction/point_subset.rs) | `SfmrReconstruction.select_point_subset`, `select_point_subset_of_tracks`, `SfmrReconstruction.filter_observations_by_mask` | [point-subset.md](core/reconstruction/point-subset.md) |
| [reconstruction/read_texel_agreement.rs](../crates/sfmtool-py/src/reconstruction/read_texel_agreement.rs) | `SfmrReconstruction.read_texel_agreement` | [texel-agreement-reading.md](core/patch/texel-agreement-reading.md) |
| [reconstruction/render_patch_surfaces.rs](../crates/sfmtool-py/src/reconstruction/render_patch_surfaces.rs) | `SfmrReconstruction.render_patch_surfaces` | [patch-cloud.md § Rendering measured surfaces into a photograph](core/patch/patch-cloud.md#rendering-measured-surfaces-into-a-photograph) |

### `patches`

| Source | Exposes | Spec |
|--------|---------|------|
| [patches/oriented_patch.rs](../crates/sfmtool-py/src/patches/oriented_patch.rs), [cloud.rs](../crates/sfmtool-py/src/patches/cloud.rs), [views.rs](../crates/sfmtool-py/src/patches/views.rs), [render_bitmaps.rs](../crates/sfmtool-py/src/patches/render_bitmaps.rs) | `OrientedPatch`, `PatchCloud`, whose `from_reconstruction` and `from_tracks` take `progress=None`, a `sfmtool.progress.Progress` receiving the build's phases (§ "Signal handlers during a run"), `CameraViews`, `ImagePyramidSet` and `ImagePyramidSet.read(recon_or_paths, workspace_dir=None, cache=None, progress=None)`, which reads a reconstruction's photographs or a list of paths through a `PhotographCache` (`get_photographs` in [photographs.rs](../crates/sfmtool-py/src/photographs.rs), over `PhotographCache::get_many`), holding no pixel, a `CameraViews` raising `TypeError`, `PatchCloud.render_bitmaps` | [patch-cloud.md](core/patch/patch-cloud.md) |
| [patches/view_tile.rs](../crates/sfmtool-py/src/patches/view_tile.rs) | `OrientedPatch.render_view_tile`: one view's `R×R` tile with its coverage, clipped share, viewing angle and tilt direction, flat or, with `surface=`, through a measured patch's surface (`render_observation_tile`) | [reference-view.md](core/patch/reference-view.md) |
| [patches/bitmap_surface.rs](../crates/sfmtool-py/src/patches/bitmap_surface.rs) | `BitmapSurface`, with `of_observation`, `of_new_observation`, `resolution`, `heights`, `visible` and `shows_samples` | [patch-cloud.md § Through a patch surface](core/patch/patch-cloud.md#through-a-patch-surface) |
| [patches/select_views.rs](../crates/sfmtool-py/src/patches/select_views.rs) | `PatchCloud.select_views`; it, `localize_keypoints`, `refine_keypoints`, `validate_member_coherence`, `render_bitmaps` and `read_observations` each take `progress=None`, a `sfmtool.progress.Progress` receiving the count of `patches` done (§ "Signal handlers during a run") | [patch-view-selection.md](core/patch/patch-view-selection.md) |
| [patches/localize_keypoints.rs](../crates/sfmtool-py/src/patches/localize_keypoints.rs) | `PatchCloud.localize_keypoints` | [patch-keypoint-localization.md](core/patch/patch-keypoint-localization.md) |
| [patches/refine_keypoints.rs](../crates/sfmtool-py/src/patches/refine_keypoints.rs) | `PatchCloud.refine_keypoints` | [keypoint-subpixel-refinement.md](core/patch/keypoint-subpixel-refinement.md) |
| [patches/member_coherence.rs](../crates/sfmtool-py/src/patches/member_coherence.rs) | `PatchCloud.validate_member_coherence` | [member-coherence-validation.md](core/patch/member-coherence-validation.md) |
| [patches/spawn.rs](../crates/sfmtool-py/src/patches/spawn.rs) | `spawn_candidate_tracks`, whose `progress=None`, a `sfmtool.progress.Progress`, stops it when cancelled and receives nothing (§ "Signal handlers during a run") | [candidate-track-spawning.md](core/patch/candidate-track-spawning.md) |
| [patches/self_similarity.rs](../crates/sfmtool-py/src/patches/self_similarity.rs), [mod.rs](../crates/sfmtool-py/src/patches/mod.rs) | `zncc_self_similarity_parts`, `zncc_self_similarity_parts_stack`, `DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS` | [zncc-self-similarity-radius.md](core/patch/zncc-self-similarity-radius.md) |
| [patches/blur_matched.rs](../crates/sfmtool-py/src/patches/blur_matched.rs) | `assess_blur`, `blur_sigma_to_reach`, `blur_to_length`, `score_against_bitmap` | [blur-matched-zncc.md](core/patch/blur-matched-zncc.md) |
| [patches/mod.rs](../crates/sfmtool-py/src/patches/mod.rs) | `DEFAULT_ANISOTROPIC_THRESHOLD` | [image-warping.md](core/camera/image-warping.md) § "Choosing the sampler per view" |
| [patches/photometric_ransac.rs](../crates/sfmtool-py/src/patches/photometric_ransac.rs) | `refine_photometric_ransac`, whose `progress=None`, a `sfmtool.progress.Progress`, receives its `primary RANSAC` and `secondary RANSAC` phases and stops it when cancelled (§ "Signal handlers during a run"), `RansacPhotometricOutput` | [photometric-subsets-ransac.md](core/spherical/photometric-subsets-ransac.md) |
| [patches/consensus_atlas.rs](../crates/sfmtool-py/src/patches/consensus_atlas.rs) | `render_consensus_atlas`, whose `progress=None`, a `sfmtool.progress.Progress`, receives its count of `tiles` and stops it when cancelled (§ "Signal handlers during a run") | [tile-batched-consensus-atlas.md](core/spherical/tile-batched-consensus-atlas.md) |

### `bench`

| Source | Exposes | Spec |
|--------|---------|------|
| [bench.rs](../crates/sfmtool-py/src/bench.rs) | `Bench`, `EditableTrack`, and the track steps `create_track`, `create_cluster`, `add_observation`, `sight_observation`, `shape_observation`, the verdict steps (`set_verdict`, `pin_verdict`, `unpin_verdict`, `apply_thresholds`), `set_reference`, the patch steps (`translate_patch`, `translate_patch_to_pixel`, `tilt_patch`, `spin_patch`, `resize_patch`, `resize_patch_to_pixel`), `search_descriptors`, `search_geometry`, `evaluate`, `fit`, `set_stage`, `split`, `duplicate`, `commit` | [bench.md](core/bench/bench.md), [editable-track.md](core/bench/editable-track.md) |
| [bench/patch_file.rs](../crates/sfmtool-py/src/bench/patch_file.rs) | `save_patch`, `save_point_patch`, `load_patch`, `load_patch_on_bench` | [patch-file.md](core/bench/patch-file.md) |
| [bench/measurement.rs](../crates/sfmtool-py/src/bench/measurement.rs) | `EditableMeasurement`, `put_measurement`, `commit_measurement` | [editable-measurement.md](core/bench/editable-measurement.md) |
| [bench/annotation.rs](../crates/sfmtool-py/src/bench/annotation.rs) | `EditableAnnotation`, `put_annotation`, `start_edge`, `default_edge_label`, the edge steps (`add_edge_vertex`, `set_edge_vertex`, `set_edge_vertex_tangent`, `set_edge_vertex_sides`, `set_edge_sides`, `reverse_edge`, `remove_edge_vertex`, `set_annotation_label`), `offer_edge_vertex_tangent`, `commit_annotation` | [editable-annotation.md](core/bench/editable-annotation.md) |
| [bench/normal.rs](../crates/sfmtool-py/src/bench/normal.rs) | the normal step `grown_plane_normal`, and the report dict of both normal steps | [grown-plane-normal.md](core/bench/grown-plane-normal.md) § "Python binding" |
| [bench/masked_plane_normal.rs](../crates/sfmtool-py/src/bench/masked_plane_normal.rs) | the normal step `masked_plane_normal` | [masked-plane-normal.md](core/bench/masked-plane-normal.md) § "Python binding" |
| [bench/track_at_pixel.rs](../crates/sfmtool-py/src/bench/track_at_pixel.rs) | `build_track_at_pixel`, `TrackAtPixelSources`, `TrackAtPixelError` | [track-at-pixel.md](core/bench/track-at-pixel.md) |
| [bench/nearby.rs](../crates/sfmtool-py/src/bench/nearby.rs) | `NearbyTrackSources`, whose `progress=None` receives the count of `.sift` files read, as `image`, `nearby_points`, `nearby_cluster_tracks`, `guided_matches`, `constellation_seeds` | [nearby-sources.md](core/bench/nearby-sources.md) |
| [bench/nearby_tracks.rs](../crates/sfmtool-py/src/bench/nearby_tracks.rs) | `find_nearby_tracks` | [nearby-tracks.md](core/bench/nearby-tracks.md) |
| [bench/range.rs](../crates/sfmtool-py/src/bench/range.rs) | `distance_range`, `camera_spread`, `classify_range` | [distance-range.md](core/bench/distance-range.md) |
| [bench/refit_points.rs](../crates/sfmtool-py/src/bench/refit_points.rs) | `refit_points` | [refit-points.md](core/bench/refit-points.md) |
| [bench/fill_surface_gaps.rs](../crates/sfmtool-py/src/bench/fill_surface_gaps.rs) | `fill_surface_gaps` | [fill-surface-gaps.md](core/bench/fill-surface-gaps.md) § "Python binding" |
| [bench/patch_cover.rs](../crates/sfmtool-py/src/bench/patch_cover.rs) | `build_patch_cover` | [patch-cover.md](core/bench/patch-cover.md) § "Python binding" |
| [bench/layers.rs](../crates/sfmtool-py/src/bench/layers.rs) | `depth_layers` | [depth-layers.md](core/bench/depth-layers.md) |
| [bench/far_field.rs](../crates/sfmtool-py/src/bench/far_field.rs), [patch_read.rs](../crates/sfmtool-py/src/bench/patch_read.rs) | `far_field_sweep`, `read_patch_along_ray` | [far-field-sweep.md](core/bench/far-field-sweep.md) |

### `ops`

| Source | Exposes | Spec |
|--------|---------|------|
| [ops.rs](../crates/sfmtool-py/src/ops.rs), [ops/photographs.rs](../crates/sfmtool-py/src/ops/photographs.rs), [ops/functions.rs](../crates/sfmtool-py/src/ops/functions.rs) | `run`, which runs a registered op by its id, reading the photographs and finding, or building where it is missing, the workspace's SIFT index and cluster patches that the run at its settings reads, and returns an `OpRun`, `OpRefusedError`, the `ValueError` it raises for what the op refuses, `OPS`, `op_info`, `op_help`, `parse_op_text`, and a function per op that `run` runs, made from the registry and named by the op's id, such as `prune_covered_observations`, which takes the op's settings as keywords | [ops.md](ops.md) § "The surfaces" |

### `matching`

| Source | Exposes | Spec |
|--------|---------|------|
| [matching/descriptor.rs](../crates/sfmtool-py/src/matching/descriptor.rs), [image.rs](../crates/sfmtool-py/src/matching/image.rs), [sweep.rs](../crates/sfmtool-py/src/matching/sweep.rs) | `descriptor_distance`, `find_best_descriptor_match`, `match_candidates_by_descriptor`, `match_image_pair`, `match_image_pairs_batch`, the `*_sweep*` and `polar_mutual_best_match*` functions | [descriptor-matching.md](core/features/descriptor-matching.md) |
| [matching/sequential.rs](../crates/sfmtool-py/src/matching/sequential.rs) | `sequential_image_pairs`: the image pairs `sfm match --sequential` matches, over frames in sequence order | [match-command.md](cli/image-feature/match-command.md#sequential-matching) |
| [matching/cluster.rs](../crates/sfmtool-py/src/matching/cluster.rs) | `background_floor_clusters`, whose `progress=None` receives the phases `forest build`, `neighbour search` and `clustering`, `background_floor_clusters_kdf`, `clusters_to_pair_matches`, whose `progress=None` receives the count of `clusters` expanded, `refine_cluster_patches`, whose `images` is a list of arrays or an `ImagePyramidSet`, and whose `progress=None`, a `sfmtool.progress.Progress`, receives the count of `clusters` refined (§ "Signal handlers during a run") | [track-cluster-matching.md](core/features/track-cluster-matching.md), [cluster-patch-refinement.md](core/patch/cluster-patch-refinement.md) |
| [matching/covisibility.rs](../crates/sfmtool-py/src/matching/covisibility.rs) | `ClusterCovisibility`, `SeedImageGroup`, `ClusterCovisibilitySeedImageGroups` | [cluster-covisibility.md](core/features/cluster-covisibility.md), [covisibility-selection.md](core/features/covisibility-selection.md) |

### `analysis`

| Source | Exposes | Spec |
|--------|---------|------|
| [analysis/core.rs](../crates/sfmtool-py/src/analysis/core.rs) | `estimate_alignment` | [reconstruction-alignment.md](core/analysis/reconstruction-alignment.md) |
| | `find_point_correspondences`, `find_point_correspondences_by_coordinate`, `merge_points_and_tracks`, `merge_distance_annotations`, `merge_edge_annotations` | [point-correspondence.md](core/reconstruction/point-correspondence.md) |
| | `compute_narrow_track_mask` | [batch-triangulation-api.md](core/reconstruction/batch-triangulation-api.md) |
| [analysis/triangulation.rs](../crates/sfmtool-py/src/analysis/triangulation.rs), [point_or_bearing.rs](../crates/sfmtool-py/src/analysis/point_or_bearing.rs) | `triangulate_batch`, `fit_point_and_bearing_batch`, `bearing_score_batch`, `observed_rays` and the triangulation default constants | [batch-triangulation-api.md](core/reconstruction/batch-triangulation-api.md) |
| [analysis/epipolar.rs](../crates/sfmtool-py/src/analysis/epipolar.rs) | `epipolar_curves` | [epipolar-curves.md](core/camera/epipolar-curves.md) |
| [analysis/image_pair_graph.rs](../crates/sfmtool-py/src/analysis/image_pair_graph.rs) | `compute_camera_directions`, `build_covisibility_pairs`, `build_frustum_intersection_pairs` | [image-pair-graph.md](core/analysis/image-pair-graph.md) |
| [analysis/image_pairing.rs](../crates/sfmtool-py/src/analysis/image_pairing.rs) | `pair_images` | [reconstruction-alignment.md](core/analysis/reconstruction-alignment.md#pairing-the-images-image_pairingrs) |
| [analysis/align_by_points.rs](../crates/sfmtool-py/src/analysis/align_by_points.rs) | `align_by_points`, whose `progress=None` is a `sfmtool.progress.Progress` | [reconstruction-alignment.md](core/analysis/reconstruction-alignment.md#python-surface-and-cli-parameterization) |
| [analysis/keypoint_reach.rs](../crates/sfmtool-py/src/analysis/keypoint_reach.rs) | `keypoint_pairs_within_reach` | [keypoint-reach.md](core/analysis/keypoint-reach.md) |
| [analysis/covered_by_finer.rs](../crates/sfmtool-py/src/analysis/covered_by_finer.rs) | `covered_by_finer` | [covered-by-finer.md](core/analysis/covered-by-finer.md) |
| [analysis/observation_adjacency.rs](../crates/sfmtool-py/src/analysis/observation_adjacency.rs) | `build_observation_adjacency` | [observation-adjacency-graph.md](core/analysis/observation-adjacency-graph.md) |
| [analysis/observation_coverage.rs](../crates/sfmtool-py/src/analysis/observation_coverage.rs) | `ObservationCoverage` | [observation-coverage.md](core/analysis/observation-coverage.md) |
| [analysis/source_clusters.rs](../crates/sfmtool-py/src/analysis/source_clusters.rs), [cluster_radii.rs](../crates/sfmtool-py/src/analysis/cluster_radii.rs) | `source_clusters`, `assign_bands`, `cluster_radii`, `coarsest_cluster_ids` | [source-clusters.md](core/analysis/source-clusters.md) |
| [analysis/adjacency_surfel_normals.rs](../crates/sfmtool-py/src/analysis/adjacency_surfel_normals.rs) | `estimate_adjacency_surfel_normals` | [adjacency-surfel-normals.md](core/analysis/adjacency-surfel-normals.md) |
| [analysis/cell_plane_normals.rs](../crates/sfmtool-py/src/analysis/cell_plane_normals.rs) | `cell_plane_normals` | [cell-plane-normals.md](core/patch/cell-plane-normals.md) |
| [analysis/cluster_census.rs](../crates/sfmtool-py/src/analysis/cluster_census.rs) | `cluster_census` | [cluster-census.md](core/analysis/cluster-census.md) |
| [analysis/track_table.rs](../crates/sfmtool-py/src/analysis/track_table.rs) | `track_table` | [track-table.md](core/analysis/track-table.md) |
| [analysis/pick_images.rs](../crates/sfmtool-py/src/analysis/pick_images.rs) | `FrameFeatures`, whose `from_sift` takes `progress=None` for its read of the `.sift` file, `match_frame_pair` | [frame-pair-matching.md](core/analysis/frame-pair-matching.md) |
| | `pick_images`, `CaptureImage`, `CaptureFrame`, `CaptureSequence` | [pick-images.md](core/analysis/pick-images.md) |

### `flow`

| Source | Exposes | Spec |
|--------|---------|------|
| [flow/optical.rs](../crates/sfmtool-py/src/flow/optical.rs) | `compute_optical_flow`, `compute_optical_flow_with_init` and `compute_optical_flow_timed`, whose `progress=None`, a `sfmtool.progress.Progress`, receives the count of `pixels` solved and stops them when cancelled (§ "Signal handlers during a run"), `compose_flow`, `advect_points`, `gpu_available`, `matcher_image_to_gray` | [optical-flow.md](core/features/optical-flow.md), [gpu-optical-flow.md](core/features/gpu-optical-flow.md) |
| [flow/warp.rs](../crates/sfmtool-py/src/flow/warp.rs) | `WarpMap`, whose `remap_bilinear(image, *, image_index=None)` samples an array or one photograph of an `ImagePyramidSet` at full resolution (`render_source_tile` with the bilinear sampler) and whose `from_patch(patch, camera, cam_from_world, resolution, *, surface=None)` maps the patch's grid flat or through a `BitmapSurface` (`WarpMap::from_patch_surface`), and `ImagePyramid` | [image-warping.md](core/camera/image-warping.md); `from_patch` in [patch-cloud.md](core/patch/patch-cloud.md#through-a-patch-surface) |

### `spatial`

| Source | Exposes | Spec |
|--------|---------|------|
| [spatial/kdtree.rs](../crates/sfmtool-py/src/spatial/kdtree.rs) | `KdTree2d`, `KdTree3d` | [point-cloud-index.md](core/spatial/point-cloud-index.md) |
| [spatial/kdforest.rs](../crates/sfmtool-py/src/spatial/kdforest.rs) | `KdForest` | [randomized-kdtree-forest.md](core/features/randomized-kdtree-forest.md) |
| [spatial/kdf.rs](../crates/sfmtool-py/src/spatial/kdf.rs) | `LazyKdForest`, a `.kdf` opened for file-backed queries; the file's I/O is in `fileio` | [kdf-file-format.md](formats/kdf-file-format.md), [lazy-kdforest-query.md](core/features/lazy-kdforest-query.md) |
| [spatial/constellation_query.rs](../crates/sfmtool-py/src/spatial/constellation_query.rs) | `radius_for_feature_count` | [kdf-constellation-query.md](core/features/kdf-constellation-query.md) |

### `spherical`

| Source | Exposes | Spec |
|--------|---------|------|
| [spherical/tile_rig.rs](../crates/sfmtool-py/src/spherical/tile_rig.rs), [sphere_points.rs](../crates/sfmtool-py/src/spherical/sphere_points.rs) | `SphericalTileRig`, `evenly_distributed_sphere_points` | [spherical-tiles-rig.md](core/spherical/spherical-tiles-rig.md) |
| [spherical/tile_source_stack.rs](../crates/sfmtool-py/src/spherical/tile_source_stack.rs) | `PerSphericalTileSourceStack`, whose `build_rotation_only` takes `progress=None`, a `sfmtool.progress.Progress`, which receives its count of `sources` and stops it when cancelled (§ "Signal handlers during a run") | [per-spherical-tile-source-stack.md](core/spherical/per-spherical-tile-source-stack.md) |

### `explorer`

| Source | Exposes | Spec |
|--------|---------|------|
| [explorer.rs](../crates/sfmtool-py/src/explorer.rs) | `tool_catalog`, `validate_tool_call`: the SfM Explorer's MCP tool catalog and the parse its `tools/call` runs; `DEFAULT_MCP_PORT`, the port its `--mcp` binds when given no number | [explorer-call-command.md](cli/automation/explorer-call-command.md) |

### `workspace`

| Source | Exposes | Spec |
|--------|---------|------|
| [workspace.rs](../crates/sfmtool-py/src/workspace.rs) | `NamedImageLists`, `NamedImageListMember`, `NamedImageListSlice`, `is_named_image_list_name`, `split_named_image_list_value`, `NAMED_IMAGE_LISTS_FILE_NAME`; `number_from_filename`, `file_number_span`: the number of a numbered file and the span of its digits in the file's name, the number `-r` selects images by; `image_name_order`: the indexes of a list of image names in the image name order; `tool_image_to_gray`, `recorded_image_to_gray`, `WORKSPACE_VERSION`: each feature tool's grey conversion and the one a record states; `feature_prefix_dir`: the features folder named from a record's options, the one implementation every Python writer calls; `feature_type_for_tool`: the `feature_type` a workspace records for a tool, the one implementation every Python writer calls; `find_workspace_for_path`: the upward search for a path's workspace; `sfmtool_workspace_marker`, `write_sfmtool_workspace_marker`: the text of a new `sfmtool` workspace's `.sfm-workspace.json` and its one writer, which `init_workspace` and `get_default_sfmtool_feature_options` call; `new_workspace_mipmap_options`: the `mipmap_options` object a new workspace records, which `init_workspace` writes for the `colmap` and `opencv` tools; `read_mipmap_options(workspace_dir)`: a workspace's object as a dict of its two qualities and its `gamma` (the string `"sRGB"` or a float, `"sRGB"` when the object has none), `new_workspace_mipmap_options()`' when its file has none, the retired `out_of_core_long_side` ignored, `OSError` for a file that cannot be read and `ValueError` for an invalid object, which `sfm undistort` copies into its output workspace; `upgrade_workspace`: the upgrade of a workspace's files to the current versions, which `sfm ws upgrade` calls; `clean_workspace`: the run that deletes the files of a workspace's cache directories that nothing uses, which `sfm ws clean` calls; `PHOTOGRAPH_EXTENSIONS`: the extensions of a photograph's file name, a tuple of lower-case extensions with their leading `.`; `search_boundary_of(dir, searched)`, `search_boundary_of_match(root, pattern, relative_path)`: the nested workspace or marked directory a file is left out with, as `(directory, reason)`, or `None`; `NOT_PHOTOGRAPHS_MARKER`: the name of the file that marks a directory; `WorkspaceCache(workspace_dir, photographs=None, build_missing=True)`: the cache that `sfmtool.ops` takes as `cache`, with the attributes `workspace_dir`, `photographs` (a `PhotographCache`) and `build_missing` | [named-image-lists.md](workspace/named-image-lists.md), [workspace.md](workspace/workspace.md), [workspace.md § Which files are photographs](workspace/workspace.md#which-files-are-photographs), [archive-io-crate.md](formats/archive-io-crate.md#image-name-order), [ws-upgrade-command.md](cli/workspace/ws-upgrade-command.md#interface), [ws-clean-command.md](cli/workspace/ws-clean-command.md#interface), [mipmaps.md](core/camera/mipmaps.md#the-workspace-setting), [workspace-cache.md](core/workspace/workspace-cache.md#python-binding) |

### `photographs`

| Source | Exposes | Spec |
|--------|---------|------|
| [photographs.rs](../crates/sfmtool-py/src/photographs.rs) | `PhotographCache`: the photograph cache, made with its byte and build budgets (`None` the core defaults, a negative one `ValueError`); `layout(path, *, progress=None)`, a frozen `PhotographLayout` (`width`, `height`, `out_of_core`, `levels`, `level_sizes`, `stored_levels`, `region_readable`, `None` in core, and `tile_size`) through `PhotographCache::read_layout`, making no mipmap, on a thread of its own, a `Progress` receiving the phase `read original` when the original is read for its region test, and Ctrl+C raising `KeyboardInterrupt`; `read_level(path, level)`, `read_tile(path, level, col, row)` and `read_region(path, level, x0, y0, x1, y1)`, each with `progress=None`, the pixels every kernel samples as read-only C-contiguous `(H, W, 3)` `uint8` arrays, through `PhotographCache::read_level`, `read_tile` and `read_region`, making a missing or stale mipmap first, on a thread of its own unless the cache answers the read from what it holds, a `sfmtool.progress.Progress` receiving its build's phases `decode`, `reduce` and `encode` and the value `mipmaps_made` (1), and Ctrl+C raising `KeyboardInterrupt` (§ "Signal handlers during a run"); a level, tile or rectangle the photograph does not have, an empty rectangle and a negative index raising `ValueError`, a missing file `FileNotFoundError`, an unreadable or too large one `OSError`, and an invalid `mipmap_options` or a file changed during a read `RuntimeError`, each naming the file; `build_mipmaps(paths, *, progress=None)`, which makes the mipmaps of the out-of-core photographs among `paths` through `PhotographCache::build_mipmaps`, decoding no photograph in core, and returns a dict of the paths `made`, `current` and `in_core` and the `(path, message)` pairs `failed`, a `Progress` receiving the count of `images` answered and the value `mipmaps_made`, and Ctrl+C stopping the builds as `KeyboardInterrupt`; and `stats()`, a dict of `entries`, `bytes`, `budget_bytes`, `hits`, `misses`, `decodes`, `photographs_decoded`, `build_budget_bytes`, `build_reserved_bytes` and `mipmaps_made`. `sfm sift --extract` calls `build_mipmaps` once its `.sift` files are written ([sift-command.md § Mipmaps](cli/image-feature/sift-command.md#mipmaps)). `check_mipmaps(paths, *, progress=None)`: `sfmtool_core::camera::mipmap::check_mipmaps`, a dict of the paths `current`, `missing` and `in_core` and the `(path, message)` pairs `stale` and `failed`, writing nothing; `prune_mipmaps(paths, *, dry_run=False, progress=None)`: `prune_mipmaps`, which deletes the orphan files of the mipmap directories under `paths` (none in a dry run) and returns a dict of `orphans` and `failed` (`(path, why)` pairs), `kept`, `other_files`, `links` and `outside_workspaces`; each with a `Progress` receiving the count of `images` checked or `files` judged, and Ctrl+C raising `KeyboardInterrupt`. `sfm ws mipmaps` calls the three | [photograph-cache.md](core/camera/photograph-cache.md), [mipmaps.md](core/camera/mipmaps.md), [ws-mipmaps-command.md](cli/workspace/ws-mipmaps-command.md#interface) |

Python gets the machinery the viewer has: the tiers, the mipmaps, the slots,
the build budget, the tiles and the view-region pyramids are core, and only
drawing tiles as textures and the viewer's *Build mipmaps* task are the
viewer's own. Core keeps no global state, so every count, slot and tile
belongs to one `PhotographCache`, and there is no implicit process-wide
cache: a binding that reads photographs from their files (`ImagePyramidSet.read`,
`write_web_export`) takes `cache=`, and without it makes a cache of the
default budgets for that call or set, so a script that wants reuse across
calls holds one cache and passes it. The submodule is its own rather than
part of `fileio`, whose names are the I/O of sfmtool's file formats, which
mip level files are not
([mipmaps.md § "What is written in one"](core/camera/mipmaps.md#what-is-written-in-one)),
or of `patches`, whose names are the patch kernels'.

### `progress`

| Source | Exposes | Spec |
|--------|---------|------|
| [progress.rs](../crates/sfmtool-py/src/progress.rs), [progress/event.rs](../crates/sfmtool-py/src/progress/event.rs), [progress/collected.rs](../crates/sfmtool-py/src/progress/collected.rs), [progress/run.rs](../crates/sfmtool-py/src/progress/run.rs) | `Progress(on_event=None, *, detailed=False)`, the binding of the whole Rust `Progress`: its reporting methods (`phase`, `detail_phase`, `message`, `set_status_message`, `count`, `set_fraction`, `value`, `wants`), its children (`split`, `split_evenly`, `silenced`, `tapped`, `forward`, `detailed`), its cancel flag (`cancel`, `is_cancelled`, `check_cancel`) and `collected()`; `Phase`, a phase as a context manager and a subclass of `Progress`, with `note`, `abandon` and `is_recording`; `Event`, a complex enum with a class per variant of Rust's `Event`; `Collected`, one reading of what the operation's collector kept, with `count()`, `counts()`, `fraction()`, `status()`, `values()` and `phases()`, and the `Count`, `StageCount` and `LoggedPhase` they return. `run` in `run.rs` is how a binding runs its core call under one; § "Signal handlers during a run" lists the bindings that take one | [python-progress.md](python-progress.md) |
| [progress/replay.rs](../crates/sfmtool-py/src/progress/replay.rs) | `_replay(scripts, progress=None, *, on_pool=False, watch="events", noop_sink=False)`, internal test support: reports each script through `run`, as a binding's core call would | [python-progress.md](python-progress.md#test-support) |
| [progress/kernel_err_cases.rs](../crates/sfmtool-py/src/progress/kernel_err_cases.rs) | `_kernel_err_cases()`, internal test support: the exception `kernel_err` makes of each way each core error type it takes reports a cancel, a failed photograph read or a refusal of the input, and those `op_err` makes of an op's output that `sfmtool.ops.run` cannot return and of a photograph that failed while an op rendered from it | [python-progress.md](python-progress.md#test-support) |

## Keeping the index current

[`tests/test_python_bindings_index.py`](../tests/test_python_bindings_index.py)
fails when a source file under `crates/sfmtool-py/src/` declares a
`#[pyclass]`, `#[pyfunction]` or `#[pymethods]` item and this page does not link
it, so a new binding file has to be given a row here.
