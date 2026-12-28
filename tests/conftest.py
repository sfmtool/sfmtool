# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes
import functools
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from sfmtool._workspace import init_workspace
from sfmtool.workspace import NOT_PHOTOGRAPHS_MARKER

if TYPE_CHECKING:
    from sfmtool.reconstruction import SfmrReconstruction

TEST_DATA_DIR = Path(__file__).parent.parent / "test-data"
SEOUL_BULL_DIR = TEST_DATA_DIR / "images" / "seoul_bull_sculpture"
SEOUL_BULL_GROUND_TRUTH = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v01.sfmr"

# The version 1 workspace record `sfm ws init --feature-tool sfmtool` wrote
# before version 2, which test-data's workspace files held until `sfm ws
# upgrade` converted them. Its `feature_prefix_dir` is the hash of the other
# keys, as a version 1 writer computed it.
SFMTOOL_VERSION_1_WORKSPACE = {
    "version": 1,
    "feature_tool": "sfmtool",
    "feature_type": "sift-sfmtool",
    "feature_options": {
        "octave_layers": 3,
        "sigma": 1.6,
        "blur_radius_factor": 2.25,
        "input_sigma": 0.5,
        "double_image": True,
        "contrast_threshold": 0.0067,
        "edge_threshold": 10.0,
        "max_num_features": 8192,
        "orientation_bins": 36,
        "peak_ratio": 0.8,
        "descriptor_width": 4,
        "descriptor_bins": 8,
        "descriptor_magnification": 3.0,
        "descriptor_clamp": 0.2,
        "gray_formula": "0.2126*R + 0.7152*G + 0.0722*B",
    },
    "feature_prefix_dir": "features/sift-sfmtool-3dcd2b2f8c892d12c3ffe28cedce19c9",
}

# Sharding. CI's test-linux-python job runs the suite in shards that run side
# by side, each with SFMTOOL_TEST_SHARD=k/N, and the hook below deselects every
# test not in shard k. Unset, the hook does nothing. A module's tests all go to
# one shard, so its module- and class-scoped fixtures are built in one shard
# only.
SHARD_ENV = "SFMTOOL_TEST_SHARD"

# The ten modules that took the most time on a 31-minute run of
# test-linux-python under coverage, with the seconds that their tests' setup,
# call and teardown phases of 10 s or more took there. Together they took about
# half the four workers' time, so with a hash alone one of three shards got
# 1.8 times the time of another. They are placed first, slowest first, each on
# the shard with the least of their time so far; every other module goes by a
# hash of its path. That put the slowest shard 7% above the three's mean on that
# run and on a 10-minute one. A module renamed out of this list, or one whose
# time has changed, still runs in exactly one shard: the list only moves time
# between shards. Refresh it from a CI run's `--durations` list when the
# shards' times drift apart.
SLOW_MODULE_SECONDS = {
    "tests/patch/test_cluster_patches.py": 597,
    "tests/patch/test_embed_patches_command.py": 573,
    "tests/test_estimate_intrinsics.py": 512,
    "tests/xform/test_stored_references.py": 467,
    "tests/xform/test_refine_normals.py": 467,
    "tests/xform/test_observation_readings_writers.py": 381,
    "tests/test_pick_images_command.py": 310,
    "tests/rust_bindings/ops/test_refine_all_normals_rust_bindings.py": 192,
    "tests/test_solve.py": 184,
    "tests/matching/test_cluster_matching.py": 174,
}


def parse_shard(value: str) -> tuple[int, int]:
    """Parse a ``k/N`` shard setting into ``(k, N)``, with ``1 <= k <= N``.

    Raises ``ValueError`` for anything else."""
    index, sep, count = value.strip().partition("/")
    if not sep or not index.isdecimal() or not count.isdecimal():
        raise ValueError(f"{SHARD_ENV} must be k/N, as in 2/3, not {value!r}")
    k, n = int(index), int(count)
    if not 1 <= k <= n:
        raise ValueError(f"{SHARD_ENV}={value!r} needs 1 <= k <= N")
    return k, n


@functools.cache
def _slow_module_shards(count: int) -> dict[str, int]:
    """Shard each of :data:`SLOW_MODULE_SECONDS`'s modules, slowest first,
    to the shard with the least time so far, the lowest-numbered on a tie."""
    load = [0.0] * count
    shards = {}
    for module, seconds in sorted(
        SLOW_MODULE_SECONDS.items(), key=lambda kv: (-kv[1], kv[0])
    ):
        shard = min(range(count), key=lambda i: (load[i], i))
        load[shard] += seconds
        shards[module] = shard + 1
    return shards


def shard_of(module: str, count: int) -> int:
    """The shard, from 1 to ``count``, that runs the tests of ``module``, a
    test file's path relative to the repository root with ``/`` separators
    (the part of a pytest node id before ``::``)."""
    shard = _slow_module_shards(count).get(module)
    if shard is not None:
        return shard
    digest = hashlib.sha256(module.encode()).digest()
    return 1 + int.from_bytes(digest[:8], "big") % count


def _shard_setting() -> tuple[int, int] | None:
    value = os.environ.get(SHARD_ENV)
    return parse_shard(value) if value else None


def pytest_configure(config):
    # Checked here, where it stops the run before any xdist worker starts,
    # rather than only in the workers' collection.
    try:
        _shard_setting()
    except ValueError as error:
        raise pytest.UsageError(str(error)) from None


def pytest_collection_modifyitems(config, items):
    setting = _shard_setting()
    if setting is None:
        return
    shard, count = setting
    selected, deselected = [], []
    for item in items:
        module = item.nodeid.split("::", 1)[0]
        (selected if shard_of(module, count) == shard else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


class _Token:
    """An object that can be weakly referenced."""


def _sigint_setter() -> Callable[[object], int]:
    """``PyErr_SetInterruptEx(SIGINT)`` as a weakref callback, which sets a
    SIGINT pending from C when the object it watches is dropped."""
    set_interrupt = ctypes.pythonapi.PyErr_SetInterruptEx
    # The weakref passes itself to its callback, so the C function is called
    # with a second argument, which it ignores: the 64-bit calling conventions
    # pass both in registers.
    set_interrupt.argtypes = [ctypes.c_int, ctypes.py_object]
    set_interrupt.restype = ctypes.c_int
    return functools.partial(set_interrupt, signal.SIGINT)


@contextlib.contextmanager
def _sigint_as_called(name: str, act: Callable[[], None]) -> Iterator[list[str]]:
    """Set a SIGINT pending just as the C function or method called ``name``
    is entered, while the block runs, under a SIGINT handler that calls
    ``act`` once the binding runs the signal handlers, and yield how that
    call ended, as the profile hook saw it: ``"c_exception"`` when it raised
    and ``"c_return"`` when it returned. The previous handler is restored
    whatever happens.

    The SIGINT is set from C (``PyErr_SetInterruptEx``) by the weakref
    callback of a token dropped in the hook, so no Python code runs between
    it and the call. The handler then runs at the binding's first check of
    the signals, in the frame the call was made from, unless the binding
    runs Python code before that, such as the check of numpy's version that
    rust-numpy makes the first time a process hands it an array. That code
    runs the handler in a frame of its own, before the binding has checked
    the cancel or started its call, so there the handler sets the SIGINT
    pending again, from C as its last act so that it does not run again
    before it returns, and ``act`` waits for the binding's check. Once the
    call has ended the handler calls ``act`` wherever it runs."""
    rearm = _sigint_setter()
    caller = None
    ended: list[str] = []

    def handler(signum, frame):
        if caller is None or ended or frame is caller:
            act()
            return
        token = _Token()
        ref = weakref.ref(token, rearm)  # noqa: F841
        del token

    def profile(frame, event, arg):
        nonlocal caller
        if getattr(arg, "__name__", None) != name:
            return
        if event in ("c_return", "c_exception"):
            ended.append(event)
        elif event == "c_call":
            caller = frame
            token = _Token()
            ref = weakref.ref(token, rearm)  # noqa: F841
            del token

    previous = signal.signal(signal.SIGINT, handler)
    try:
        sys.setprofile(profile)
        try:
            yield ended
        finally:
            sys.setprofile(None)
    finally:
        signal.signal(signal.SIGINT, previous)


def _interrupt() -> None:
    """Raise ``KeyboardInterrupt``, as Python's own SIGINT handler does."""
    raise KeyboardInterrupt


def ctrl_c_as_called(name: str, call: Callable[[], object]) -> list[str]:
    """Run ``call`` with a SIGINT set pending just as the C function or
    method called ``name`` is entered, under a SIGINT handler that raises
    ``KeyboardInterrupt`` as Python's own does, and return how that call
    ended, as the profile hook saw it: ``["c_exception"]`` when the binding
    raised the handler's ``KeyboardInterrupt`` itself, and ``["c_return"]``
    when it returned without running the handler, which then raises once the
    call has ended.

    The handler raises at the binding's first check of the signals
    (:func:`_sigint_as_called`). ``call`` raises ``KeyboardInterrupt``
    either way, and the test fails when it does not."""
    with _sigint_as_called(name, _interrupt) as ended:
        with pytest.raises(KeyboardInterrupt):
            call()
    return ended


def cancel_as_called(name: str, progress, call: Callable[[], object]) -> list[str]:
    """Run ``call`` with a SIGINT set pending just as the C function or
    method called ``name`` is entered, under a SIGINT handler that cancels
    ``progress`` and returns, and return how that call ended, as the profile
    hook saw it. The test fails unless ``call`` raises ``InterruptedError``.

    The handler raises nothing, so the binding ends with what its call
    returned, which is the call's own answer to the cancel. That makes the
    cancel land at a known point, unlike a cancel from ``on_event``, which
    the calling thread delivers only after the event, while the call goes
    on. The handler cancels at the binding's first check of the signals
    (:func:`_sigint_as_called`), after its check of the cancel, so a binding
    that refused a cancelled ``Progress`` before its call does not pass for
    one whose call heeds the cancel. A binding whose call runs on the calling
    thread (``Watch::AtEvents`` with no ``on_event``) runs the handler at its
    first event, so the cancel lands while the call runs. One whose call
    runs on a thread of its own (``Watch::Polled``) runs it once before
    starting the call, which then starts with the cancel already set."""
    with _sigint_as_called(name, progress.cancel) as ended:
        with pytest.raises(InterruptedError):
            call()
    return ended


def file_bytes(root: Path) -> dict[str, bytes]:
    """The bytes of every file below ``root``, by its path relative to it."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


def picture_bytes(root: Path) -> dict[str, bytes]:
    """``file_bytes`` of ``root``, a directory a command filled with pictures,
    without the file that marks it, which must be there."""
    files = file_bytes(root)
    assert files.pop(NOT_PHOTOGRAPHS_MARKER)
    return files


def ignores_letter_case(directory: Path) -> bool:
    """Whether the file system of ``directory`` takes two names that differ only
    in letter case for one."""
    (directory / "case_probe").touch()
    return (directory / "CASE_PROBE").exists()


def link_directory(target: Path, link: Path) -> None:
    """A directory link at ``link``: a junction on Windows, which needs no
    privilege, and a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def relabel_camrig(
    path: Path,
    version: int,
    camera_model: str | None = None,
    parameters: dict | None = None,
) -> None:
    """Rewrite the `.camrig` file at ``path`` with ``metadata.json`` at
    ``version``, with ``camera_model`` every camera named that, and beside it
    with ``parameters`` every camera holding those. The reader
    does not check the content hashes, so an older writer's file is made this
    way."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(path) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    metadata["version"] = version
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    if camera_model is not None:
        cameras = json.loads(zstd.decompress(entries["cameras/metadata.json.zst"]))
        for camera in cameras:
            camera["model"] = camera_model
            if parameters is not None:
                camera["parameters"] = parameters
        entries["cameras/metadata.json.zst"] = zstd.compress(
            json.dumps(cameras).encode()
        )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as out:
        for name, raw in entries.items():
            out.writestr(name, raw)


def rewrite_sfmr_as_version_16_without_keypoints(src: Path, dst: Path) -> Path:
    """Copy the current-version ``sift_files`` `.sfmr` at ``src`` to ``dst`` as
    a version 16 file written without ``tracks/keypoints_xy``, which version
    16 allowed: the entry left out, ``has_keypoints_xy`` false, no patch
    surface keys in ``points3d/metadata.json`` and no ``colour_model/``
    section or hash key (version 16 defines none of them) and
    ``metadata.json`` at version 16. The readers do not check the content
    hashes, so they are left as they are."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(src) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    assert metadata["feature_source"] == "sift_files"
    metadata["version"] = 16
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    tracks = json.loads(zstd.decompress(entries["tracks/metadata.json.zst"]))
    tracks["has_keypoints_xy"] = False
    entries["tracks/metadata.json.zst"] = zstd.compress(json.dumps(tracks).encode())
    points3d = json.loads(zstd.decompress(entries["points3d/metadata.json.zst"]))
    points3d.pop("has_patch_surface", None)
    points3d.pop("patch_surface_resolution", None)
    entries["points3d/metadata.json.zst"] = zstd.compress(json.dumps(points3d).encode())
    hashes = json.loads(zstd.decompress(entries["content_hash.json.zst"]))
    hashes.pop("colour_model_xxh128", None)
    entries["content_hash.json.zst"] = zstd.compress(json.dumps(hashes).encode())
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as out:
        for name, raw in entries.items():
            if not name.startswith(("tracks/keypoints_xy.", "colour_model/")):
                out.writestr(name, raw)
    return dst


def points_with_a_patch_surface(data: dict) -> np.ndarray:
    """Per point of a ``read_sfmr`` dict, whether it has a patch surface: a
    non-zero ``u`` whose ``u x v`` gives a normal, the rule
    `sfmr-file-format.md` § "Points at infinity and points with no patch
    surface" states. A point with no patch surface is unmeasured and stores
    zero rows in the height and visibility arrays."""
    u, v = data["patch_u_halfvec_xyz"], data["patch_v_halfvec_xyz"]
    with np.errstate(all="ignore"):
        n = np.cross(u, v).astype(np.float32)
        length = np.sqrt((n * n).sum(axis=1))
        normal = n / length[:, None]
    return (
        (u != 0).any(axis=1)
        & np.isfinite(length)
        & (length > 0)
        & np.isfinite(normal).all(axis=1)
    )


def mixed_patch_surface(
    data: dict, r: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A patch surface for the points and observations of a ``read_sfmr``
    dict at resolution ``r`` (at least 3) with measured and unmeasured
    points. Every fourth point with a patch surface (the fourth, the eighth,
    ...) is unmeasured, with the default rows: every code ``0`` and every bit
    ``1``. Every other point with a patch surface is measured, with rows that
    are not the default: a finite one holds heights set from the texel index,
    each excludes its corner texel, and each observation's bits leave out
    every third included texel, set from its row. A point with no patch
    surface is unmeasured with zero rows. Returns the ``(N, r, r)`` int8
    heights, the packed ``(M, ceil(r * r / 8))`` bits and the ``(N,)`` uint8
    statuses, ``1`` measured and ``0`` unmeasured."""
    xyzw = data["positions_xyzw"]
    n_pts = xyzw.shape[0]
    has = points_with_a_patch_surface(data)
    unmeasured = np.zeros(n_pts, dtype=bool)
    unmeasured[np.flatnonzero(has)[3::4]] = True
    measured = has & ~unmeasured
    codes = (np.arange(r * r) * 5 % 61 - 30).astype(np.int8).reshape(r, r)
    heights = np.zeros((n_pts, r, r), dtype=np.int8)
    heights[measured & (xyzw[:, 3] != 0.0)] = codes
    heights[measured, 0, 0] = -128
    included = (heights != -128).reshape(n_pts, r * r) & has[:, None]
    texels = included[data["point_indexes"]]
    rows = np.arange(texels.shape[0])[:, None] + np.arange(r * r)[None, :]
    texels &= (rows % 3 != 0) | unmeasured[data["point_indexes"]][:, None]
    bits = np.packbits(texels, axis=1, bitorder="little")
    return heights, bits, measured.astype(np.uint8)


def rewrite_sift_as_version_1(path: Path) -> None:
    """Rewrite the version 2 `.sift` file at ``path`` as a version 1 writer
    wrote it: ``metadata.json`` at version 1 without the readings, and the
    conversion recorded as a ``gray_formula``. The readers do not check the
    content hashes, so they are left as they are."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(path) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    metadata["version"] = 1
    del metadata["sharpness"]
    del metadata["gradient_structure_tensor_xx_yy_xy"]
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    tool = json.loads(zstd.decompress(entries["feature_tool_metadata.json.zst"]))
    options = tool["feature_options"]
    options["gray_formula"] = options.pop("image_to_gray")["formula"]
    entries["feature_tool_metadata.json.zst"] = zstd.compress(json.dumps(tool).encode())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as out:
        for name, raw in entries.items():
            out.writestr(name, raw)


def record_feature_tool(sfmr: Path, tool: str) -> None:
    """Rewrite the ``.sfmr`` file at ``sfmr`` to record the feature tool ``tool``
    in its workspace definition. The readers do not check the content hashes, so
    they are left as they are."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(sfmr) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    metadata["workspace"]["contents"]["feature_tool"] = tool
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    with zipfile.ZipFile(sfmr, "w", zipfile.ZIP_STORED) as out:
        for name, raw in entries.items():
            out.writestr(name, raw)


def write_version_1_workspace_file(workspace: Path) -> Path:
    """Write :data:`SFMTOOL_VERSION_1_WORKSPACE` as ``workspace``'s
    ``.sfm-workspace.json`` and return its path."""
    path = Path(workspace) / ".sfm-workspace.json"
    path.write_text(json.dumps(SFMTOOL_VERSION_1_WORKSPACE, indent=2))
    return path


@pytest.fixture
def sample_sift_data():
    """Sample version 2 SIFT data (metadata and numpy arrays) for roundtrip
    tests."""
    feature_count = 100
    feature_tool_metadata = {
        "feature_tool": "pytest",
        "feature_type": "sift",
        "feature_options": {"image_to_gray": {"formula": "G", "quantize_bits": 8}},
    }
    metadata = {
        "version": 2,
        "image_name": "test.jpg",
        "image_file_xxh128": "a" * 32,
        "image_file_size": 12345,
        "image_width": 1920,
        "image_height": 1080,
        "feature_count": feature_count,
        "sharpness": 0.0041206,
        "gradient_structure_tensor_xx_yy_xy": [0.00093114, 0.00071402, -0.00008351],
    }
    rng = np.random.default_rng(seed=42)
    position = rng.random((feature_count, 2), dtype=np.float32) * np.array(
        [1920, 1080], dtype=np.float32
    )
    affine_shape = rng.random((feature_count, 2, 2), dtype=np.float32) - 0.5
    descriptor = rng.integers(0, 255, (feature_count, 128), dtype=np.uint8)
    thumbnail = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)

    return (
        feature_tool_metadata,
        metadata,
        position,
        affine_shape,
        descriptor,
        thumbnail,
    )


@pytest.fixture
def isolated_seoul_bull_image(tmp_path_factory) -> Path:
    """Fixture that provides a .jpg file isolated in a directory for testing."""
    input_img_path = (
        TEST_DATA_DIR
        / "images"
        / "seoul_bull_sculpture"
        / "seoul_bull_sculpture_01.jpg"
    )
    tmp_path = tmp_path_factory.mktemp("test_image")
    img_path = tmp_path / "test_image.jpg"
    shutil.copy(input_img_path, img_path)
    return img_path


@pytest.fixture
def isolated_seoul_bull_17_images(tmp_path_factory) -> list[Path]:
    """Fixture that provides 17 .jpg files isolated in a directory for testing.

    Also copies the dataset's `camera_config.json` so any solve/match commands
    pick up the calibrated intrinsics committed alongside the images.
    """
    data_dir = TEST_DATA_DIR / "images" / "seoul_bull_sculpture"
    image_files = sorted(data_dir.glob("seoul_bull_sculpture_*.jpg"))
    assert len(image_files) == 17
    tmp_path = tmp_path_factory.mktemp("test_17_images")

    img_paths = []
    for img_file in image_files:
        dest_path = tmp_path / img_file.name
        shutil.copy(img_file, dest_path)
        img_paths.append(dest_path)

    shutil.copy(data_dir / "camera_config.json", tmp_path / "camera_config.json")

    return img_paths


def _largest_recon(output_sfm_file: Path):
    """Return ``(path, image_count)`` for the biggest recon a solve wrote.

    A solve can split into several sub-reconstructions; ``run_*_sfm`` writes the
    first to ``output_sfm_file`` and the rest to ``{stem}-N.sfmr`` siblings, and
    returns only the first — which is not always the most complete one. Pick the
    one that registered the most images.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    candidates = sorted(output_sfm_file.parent.glob(f"{output_sfm_file.stem}*.sfmr"))
    best_path, best_count = None, -1
    for path in candidates:
        count = SfmrReconstruction.load(path).image_count
        if count > best_count:
            best_path, best_count = path, count
    return best_path, best_count


# Runs one solve in a child interpreter. Exit 10 is the solver's own report of a
# degenerate solve (a ``RuntimeError``); any other Python exception exits 1.
_CHILD_SOLVE = """
import json, sys, traceback
args = json.loads(sys.argv[1])
if args.pop("solver") == "global":
    from sfmtool._global_sfm import run_global_sfm as solve
else:
    from sfmtool._incremental_sfm import run_incremental_sfm as solve
try:
    solve(args.pop("image_paths"), args.pop("workspace_dir"), args.pop("colmap_dir"), **args)
except RuntimeError:
    traceback.print_exc()
    sys.exit(10)
"""


def _solve_in_child(
    solver: str,
    image_paths: list[Path],
    workspace_dir: Path,
    colmap_dir: Path,
    **kwargs,
) -> None:
    """Run ``run_global_sfm`` or ``run_incremental_sfm`` in a child process.

    COLMAP reports some failures by aborting the process (CI has seen
    ``homography_matrix.cc:167 Check failed: cam_rays1.size() >= 4`` on the
    kerry_park rig), and an abort in the test process takes the whole pytest
    worker down with it, which no retry loop can catch. Run in a child, the same
    abort is an exit code. ``solver`` is ``"global"`` or ``"incremental"``; the
    other arguments are passed through, with paths as strings.

    Raises ``RuntimeError`` when the attempt is worth retrying -- the solver
    reported a degenerate solve, or the child died without a Python exception --
    and ``ChildProcessError`` for any other Python exception, which is a defect
    rather than bad luck.
    """
    args = {
        "solver": solver,
        "image_paths": [str(p) for p in image_paths],
        "workspace_dir": str(workspace_dir),
        "colmap_dir": str(colmap_dir),
        **{k: str(v) if isinstance(v, Path) else v for k, v in kwargs.items()},
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHILD_SOLVE, json.dumps(args)], check=False
    )
    if result.returncode == 0:
        return
    if result.returncode == 1:
        raise ChildProcessError(
            f"the {solver} solve raised an unexpected error (see its traceback above)"
        )
    if result.returncode == 10:
        raise RuntimeError(f"the {solver} solve was degenerate")
    raise RuntimeError(
        f"the {solver} solve process died with exit code {result.returncode}"
    )


def _solve_with_retries(
    solve_fn: Callable[[int], Path],
    *,
    colmap_dir: Path,
    output_sfm_file: Path,
    stash_path: Path,
    max_attempts: int,
    rank: Callable[["SfmrReconstruction"], object],
    accept: Callable[["SfmrReconstruction"], bool],
    random_seed: int = 42,
):
    """Re-roll ``solve_fn`` until it yields an acceptable solve, keeping the best.

    A solve can come back degenerate for some seeds — every image registered
    but few or no points triangulated, a ``RuntimeError`` ("No 3D points
    found"), or a COLMAP abort, which :func:`_solve_in_child` turns into a
    ``RuntimeError``. The session-scoped fixtures re-roll rather than flake the
    suite. Each attempt starts from a removed ``colmap_dir`` and no stale
    ``{stem}*.sfmr`` siblings, and attempt ``n`` (from 1) solves with seed
    ``random_seed + n - 1``. Each retry needs a seed of its own: with no seed,
    COLMAP does not draw a random one but starts every run from the same
    default seed, so retries without one repeat the same solve, apart from
    thread-scheduling noise, and cannot get past a degenerate one.

    ``solve_fn(seed)`` runs one solve and returns the ``.sfmr`` path it chose.
    ``rank`` maps that reconstruction to a sort key, or to ``None`` for an attempt
    not worth keeping at all; the best-ranked attempt so far is stashed at
    ``stash_path`` (which must not match the ``{stem}*.sfmr`` glob, or the next
    attempt's cleanup would delete it). ``accept`` decides whether to stop early.

    Returns ``(best_path, best_key, accepted)``: ``best_path`` is ``stash_path``,
    or ``None`` if no attempt ever ranked. What an unranked or unaccepted outcome
    means is the caller's to decide — some floors are hard failures and some are
    merely a reason to keep rolling. :func:`_canonicalize_best` finishes the job
    for a caller that is happy with what came back.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    best_path, best_key = None, None
    accepted = False
    for attempt in range(1, max_attempts + 1):
        if colmap_dir.exists():
            shutil.rmtree(colmap_dir)
        for stale in output_sfm_file.parent.glob(f"{output_sfm_file.stem}*.sfmr"):
            stale.unlink()
        seed = random_seed + attempt - 1
        try:
            path = solve_fn(seed)
        except RuntimeError:
            # A degenerate solve is just another attempt to rank below the rest,
            # not a fixture failure. Retry with the next seed.
            continue
        recon = SfmrReconstruction.load(path)
        key = rank(recon)
        if key is not None and (best_key is None or key > best_key):
            best_key = key
            # Stash the best so far; the next attempt clears the output dir.
            shutil.copy(path, stash_path)
            best_path = stash_path
        if accept(recon):
            accepted = True
            break
    return best_path, best_key, accepted


def _canonicalize_best(best_path: Path, output_sfm_file: Path) -> None:
    """Leave the chosen reconstruction at ``output_sfm_file`` and nothing else.

    Clears the solve's ``{stem}*.sfmr`` siblings, moves the stash
    :func:`_solve_with_retries` kept into place, and removes the stash.
    """
    for stale in output_sfm_file.parent.glob(f"{output_sfm_file.stem}*.sfmr"):
        stale.unlink()
    shutil.copy(best_path, output_sfm_file)
    best_path.unlink()


def _rotate_by_quaternion(
    quat_wxyz: np.ndarray, vectors: np.ndarray, *, inverse: bool = False
) -> np.ndarray:
    """Rotate each row of ``vectors`` by the parallel unit wxyz quaternion.

    Uses the optimized unit-quaternion form ``v' = v + 2w(u×v) + 2u×(u×v)``,
    which needs no 3x3 matrix. ``inverse=True`` applies the conjugate ``(w, -u)``
    — the camera-to-world rotation, given the world-to-camera quaternions a
    reconstruction stores.
    """
    w = quat_wxyz[:, :1]
    u = -quat_wxyz[:, 1:] if inverse else quat_wxyz[:, 1:]
    t = 2.0 * np.cross(u, vectors)
    return vectors + w * t + np.cross(u, t)


def _drop_camera_coincident_points(sfmr_path: Path) -> None:
    """Drop finite points that triangulated onto their observing camera centres.

    A near-zero-baseline two-view track can collapse onto the cameras, leaving a
    point whose ray distance ``d = ‖X − C‖`` is ~0 in *every* view. Such a point
    is a triangulation artifact with no surface element:
    ``PatchExtent::FeatureSize`` sizes a patch as ``σ·d/f`` and skips
    observations with ``d ≤ 1e-6``, so a point degenerate in all views cannot be
    sized and ``PatchCloud.from_reconstruction`` errors. The global mapper
    emits such a point only occasionally, which flakes the fisheye patch-cloud
    tests; dropping it here keeps every fixture reconstruction clean. A no-op (no resave) for the
    usual case where no point is camera-coincident.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    recon = SfmrReconstruction.load(sfmr_path)
    pos = np.asarray(recon.positions)
    if len(pos) == 0:
        return
    quat = np.asarray(recon.quaternions_wxyz)
    trans = np.asarray(recon.translations)
    tii = np.asarray(recon.track_image_indexes)
    tpid = np.asarray(recon.track_point_indexes)
    at_inf = np.asarray(recon.point_is_at_infinity)

    # Per-observation ray distance d = ‖R(q)·X + t‖ in the camera frame.
    cam_pt = _rotate_by_quaternion(quat[tii], pos[tpid]) + trans[tii]
    d = np.linalg.norm(cam_pt, axis=1)

    # Keep a point if any observation is non-degenerate (matches the FeatureSize
    # d > 1e-6 gate). Points at infinity have no ray distance and are always kept.
    max_d = np.full(len(pos), -np.inf)
    np.maximum.at(max_d, tpid, d)
    keep = at_inf | (max_d > 1e-6)
    if keep.all():
        return
    filtered = recon.filter_points_by_mask(keep)
    filtered.save(sfmr_path, "drop-camera-coincident-points")


def _cluster_match_workspace(
    workspace_dir: Path,
    image_paths: list[Path],
    *,
    max_num_features: int | None = None,
    cluster_d: int = 10,
) -> Path:
    """Initialize a workspace, extract SIFT and cluster-match it; return the file.

    The deterministic front half of every fixture build: ``sfm ws init`` with the
    sfmtool SIFT backend, then ``sfm match --cluster`` (which extracts any missing
    ``.sift`` files first) to ``matches/recon-clusters.matches``. Neither step
    touches COLMAP.
    """
    from sfmtool.feature_match._run import _run_matching

    init_workspace(
        workspace_dir, feature_tool="sfmtool", max_num_features=max_num_features
    )

    clusters_file = workspace_dir / "matches" / "recon-clusters.matches"
    # _run_matching extracts any missing .sift files before matching.
    _run_matching(
        [Path(p) for p in image_paths],
        workspace_dir,
        matching_method="cluster",
        max_feature_count=None,
        output_path=str(clusters_file),
        camera_model=None,
        cluster_d=cluster_d,
    )
    return clusters_file


def build_cluster_reconstruction(
    workspace_dir: Path,
    image_paths: list[Path],
    output_sfm_file: Path,
    *,
    max_num_features: int | None = None,
    cluster_d: int = 10,
    incremental: bool = True,
    random_seed: int = 42,
    expected_image_count: int | None = None,
    min_point_count: int = 0,
    max_attempts: int = 6,
) -> Path:
    """Solve a ``.sfmr`` the way the dataset scripts now do.

    Mirrors ``scripts/init_dataset_*.sh``: initialize the workspace with the
    sfmtool SIFT backend, run background-floor track-cluster matching
    (``sfm match --cluster``) to a clusters ``.matches`` file, derive the
    verified pairwise+TVG file the mapper reads (``sfm match --derive-pairs``),
    then solve from that. Matching runs once; only the (cheap) solve is
    retried. Each solve can split
    into several sub-reconstructions, so the most complete one is selected and
    canonicalized to ``output_sfm_file``. When ``expected_image_count`` and/or
    ``min_point_count`` are set the solve is re-run, with the next seed
    (``random_seed``, ``random_seed + 1``, ...), for up to ``max_attempts``
    attempts until that many images register *and* that many points
    triangulate, keeping the best (most images, then most points) attempt seen. A complete-but-sparse
    solve — all images registered but few points — is a degenerate result, so
    ``min_point_count`` lets a caller insist on a substantive point cloud rather
    than accepting the first attempt that merely registers every image.
    """
    from sfmtool.feature_match._derive_pairs import _run_derive_pairs

    clusters_file = _cluster_match_workspace(
        workspace_dir,
        image_paths,
        max_num_features=max_num_features,
        cluster_d=cluster_d,
    )

    matches_dir = workspace_dir / "tvg-matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    matches_file = matches_dir / "recon.matches"
    _run_derive_pairs(clusters_file, output_path=str(matches_file))

    colmap_dir = workspace_dir / "colmap"
    output_sfm_file = Path(output_sfm_file)

    def _attempt(seed: int) -> Path:
        _solve_in_child(
            "incremental" if incremental else "global",
            [],
            workspace_dir,
            colmap_dir,
            matches_file=matches_file,
            random_seed=seed,
            output_sfm_file=output_sfm_file,
        )
        # A solve can split; the most complete sub-reconstruction is the attempt.
        path, _count = _largest_recon(output_sfm_file)
        return path

    def _accept(recon: "SfmrReconstruction") -> bool:
        images_ok = (
            expected_image_count is None or recon.image_count >= expected_image_count
        )
        return images_ok and recon.point_count >= min_point_count

    best_path, _best_key, _accepted = _solve_with_retries(
        _attempt,
        colmap_dir=colmap_dir,
        output_sfm_file=output_sfm_file,
        stash_path=output_sfm_file.parent / f"_best{output_sfm_file.suffix}",
        max_attempts=max_attempts,
        # Rank attempts by (image_count, point_count): prefer a fully registered
        # reconstruction, and among those the densest. This keeps retrying past a
        # complete-but-sparse solve until a substantive one shows up.
        rank=lambda recon: (recon.image_count, recon.point_count),
        accept=_accept,
        random_seed=random_seed,
    )

    if best_path is None:
        raise RuntimeError(
            f"every one of {max_attempts} solve attempts on {workspace_dir} was "
            "degenerate (the solver raised each time); no reconstruction to keep."
        )
    # Canonicalize: the chosen reconstruction lives at output_sfm_file alone.
    _canonicalize_best(best_path, output_sfm_file)
    # Strip the occasional degenerate point that collapsed onto its cameras, so
    # FeatureSize patch sizing (and any other ray-distance consumer) is robust.
    _drop_camera_coincident_points(output_sfm_file)
    return output_sfm_file


def _reference_image_for(workspace_name: str, reference_names: list[str]) -> int:
    """The index of the reference image that ``workspace_name`` is a copy of.

    A reference's image names are relative to its own workspace, and a fixture
    workspace may nest the same files one level deeper (seoul_bull's
    ``seoul_bull_sculpture_01.jpg`` is ``test_17_image/seoul_bull_sculpture_01.jpg``
    in the fixture). So the match is the reference name that ``workspace_name``
    ends with, path component by component; a bare basename would not do, since
    kerry_park's two sensors share theirs (``fisheye_left/frame_01.jpg`` and
    ``fisheye_right/frame_01.jpg``). Raises ``KeyError`` unless exactly one matches.
    """
    parts = Path(workspace_name).parts
    found = [
        i
        for i, name in enumerate(reference_names)
        if parts[-len(Path(name).parts) :] == Path(name).parts
    ]
    if len(found) != 1:
        raise KeyError(
            f"{workspace_name!r} matches {len(found)} reference images, not one"
        )
    return found[0]


def _triangulate_clusters_at_poses(
    clusters: dict,
    reference: "SfmrReconstruction",
    *,
    bar_px: float,
    min_angle_deg: float,
    min_views: int,
    max_rounds: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate a clusters ``.matches`` dict at ``reference``'s fixed geometry.

    Each cluster is a candidate track. Its members are mapped onto
    ``reference``'s images by name (see :func:`_reference_image_for`), and the
    tracks are solved with ``triangulate_points`` from each member's world ray
    through its own image's camera and pose, under the angular floor and the
    cheirality rule. Each
    round then keeps, per track, the members that reproject within ``bar_px``
    of the solved point, at most one per image (the closest), and drops any
    track left with fewer than ``min_views`` images; the survivors are solved
    again. The member set only ever shrinks, so the loop stops at the
    first round that changes nothing, where every kept observation is within the
    bar of the point solved from exactly those observations.

    Returns ``(positions, point_indexes, image_indexes, feature_indexes, uv)``:
    ``(P, 3)`` finite positions, then per-observation arrays sorted by point and
    then image, with image indexes into ``reference``'s image order.
    """
    from sfmtool.reconstruction import VERDICT_CODES, triangulate_points

    cameras = reference.cameras
    camera_of_image = np.asarray(reference.camera_indexes, dtype=np.int64)
    quats = np.asarray(reference.quaternions_wxyz, dtype=np.float64)
    trans = np.asarray(reference.translations, dtype=np.float64)

    matches_to_reference = np.array(
        [
            _reference_image_for(n, reference.image_names)
            for n in clusters["image_names"]
        ],
        dtype=np.int64,
    )

    starts = np.asarray(clusters["cluster_starts"], dtype=np.int64)
    cluster_count = len(starts) - 1
    member_cluster = np.repeat(np.arange(cluster_count), np.diff(starts))
    member_image = matches_to_reference[np.asarray(clusters["member_images"])]
    member_feature = np.asarray(clusters["member_features"], dtype=np.int64)
    member_uv = np.asarray(clusters["member_positions"], dtype=np.float64)

    # Every member's world ray and camera centre, through its own image's camera.
    member_camera = camera_of_image[member_image]
    member_ray = np.empty((len(member_uv), 3))
    for c, camera in enumerate(cameras):
        sel = np.flatnonzero(member_camera == c)
        if len(sel):
            member_ray[sel] = np.asarray(
                camera.pixel_to_ray_batch(np.ascontiguousarray(member_uv[sel]))
            )
    member_ray = _rotate_by_quaternion(quats[member_image], member_ray, inverse=True)
    member_centre = -_rotate_by_quaternion(
        quats[member_image], trans[member_image], inverse=True
    )

    finite_code = VERDICT_CODES["finite"]
    active = np.ones(len(member_cluster), dtype=bool)
    for _round in range(max_rounds):
        # Members are stored grouped by cluster, so the active ones are CSR-ready.
        offsets = np.zeros(cluster_count + 1, dtype=np.int64)
        np.cumsum(
            np.bincount(member_cluster[active], minlength=cluster_count),
            out=offsets[1:],
        )
        out = triangulate_points(
            dirs=np.ascontiguousarray(member_ray[active]),
            centres=np.ascontiguousarray(member_centre[active]),
            offsets=offsets,
            floor_rad=np.deg2rad(min_angle_deg),
            cheirality=True,
        )
        xyz = np.asarray(out["xyzw"])[:, :3]
        solved = np.asarray(out["verdicts"]) == finite_code

        # Reproject every still-active member through its image's pose.
        idx = np.flatnonzero(active & solved[member_cluster])
        img = member_image[idx]
        cam_pt = (
            _rotate_by_quaternion(quats[img], xyz[member_cluster[idx]]) + trans[img]
        )
        # Canonical cameras look down -Z: a member at z >= 0 is behind its camera.
        in_front = cam_pt[:, 2] < 0.0
        rays = cam_pt / np.linalg.norm(cam_pt, axis=1, keepdims=True)
        pred = np.full((len(idx), 2), np.nan)
        for c, camera in enumerate(cameras):
            sel = np.flatnonzero(member_camera[idx] == c)
            if len(sel):
                pred[sel] = np.asarray(
                    camera.ray_to_pixel_batch(np.ascontiguousarray(rays[sel]))
                )
        err = np.linalg.norm(pred - member_uv[idx], axis=1)
        ok = in_front & np.isfinite(err) & (err <= bar_px)
        idx, err = idx[ok], err[ok]

        # One member per (track, image): the closest; ties break on member order.
        order = np.lexsort((idx, err, member_image[idx], member_cluster[idx]))
        idx = idx[order]
        key = member_cluster[idx] * len(quats) + member_image[idx]
        _, first = np.unique(key, return_index=True)
        idx = idx[first]

        # A track needs `min_views` images to stay a track.
        views = np.bincount(member_cluster[idx], minlength=cluster_count)
        idx = idx[views[member_cluster[idx]] >= min_views]

        new_active = np.zeros_like(active)
        new_active[idx] = True
        if np.array_equal(new_active, active):
            break
        active = new_active
    else:
        raise RuntimeError(
            f"cluster triangulation did not settle in {max_rounds} rounds"
        )

    kept = np.flatnonzero(active)
    kept = kept[np.lexsort((member_image[kept], member_cluster[kept]))]
    point_clusters, point_indexes = np.unique(member_cluster[kept], return_inverse=True)
    return (
        xyz[point_clusters],
        point_indexes,
        member_image[kept],
        member_feature[kept],
        member_uv[kept],
    )


def _mean_colors_at(
    image_paths: list[Path], image_indexes, point_indexes, uv, point_count
):
    """Per-point mean RGB of each observation's pixel, as ``(P, 3)`` uint8."""
    from sfmtool.fileio import read_image_rgb

    sums = np.zeros((point_count, 3), dtype=np.float64)
    for i, path in enumerate(image_paths):
        sel = np.flatnonzero(image_indexes == i)
        if len(sel) == 0:
            continue
        rgb = read_image_rgb(path)
        h, w = rgb.shape[:2]
        col = np.clip(np.floor(uv[sel, 0]).astype(np.int64), 0, w - 1)
        row = np.clip(np.floor(uv[sel, 1]).astype(np.int64), 0, h - 1)
        np.add.at(sums, point_indexes[sel], rgb[row, col].astype(np.float64))
    counts = np.bincount(point_indexes, minlength=point_count)[:, None]
    return np.round(sums / np.maximum(counts, 1)).astype(np.uint8)


def build_reconstruction_at_poses(
    workspace_dir: Path,
    image_paths: list[Path],
    reference_sfmr: Path,
    output_sfm_file: Path,
    *,
    cluster_d: int = 10,
    bar_px: float = 2.0,
    min_angle_deg: float = 1.0,
    min_views: int = 3,
) -> Path:
    """Build a SIFT-backed ``.sfmr`` at a reference's cameras and poses, no solve.

    Runs the same workspace setup and cluster matching as
    :func:`build_cluster_reconstruction`, then, instead of deriving pairs and
    running a mapper, triangulates the cluster tracks at ``reference_sfmr``'s
    fixed intrinsics and image poses (see :func:`_triangulate_clusters_at_poses`
    for the gating). Every step is deterministic, so the same inputs build the
    same reconstruction every time.

    The output is an ordinary ``sift_files`` reconstruction: its observations
    index the workspace's ``.sift`` files, and its images are those of
    ``image_paths``, in the reference's order (matched by name, see
    :func:`_reference_image_for`). Its cameras, camera indexes, poses and rig
    are the reference's verbatim, cut down to those images when ``image_paths``
    is a subset of the reference, and it carries the reference's
    ``world_space_unit``. Only finite points are written; a track too thin to
    place is dropped rather than kept as a point at infinity.

    ``min_views`` defaults to 3 because two-view tracks are most of what the
    cluster matches triangulate at fixed poses and the least checked: any pair
    within ``bar_px`` of each other places a point, with no third view to
    reject a wrong match. On seoul_bull, keeping them gives 2486 points, 1692
    of them two-view; dropping them leaves 794, near the 957 points the solved
    fixture this replaced carried (it had 50 two-view tracks). The embed-patches
    tests' time scales with the point count: with 794 points they take a third
    of what they took with 2486.
    """
    from sfmtool.fileio import read_matches
    from sfmtool.reconstruction import SfmrReconstruction
    from sfmtool.colmap.io import (
        _build_sfmr_data_dict,
        _resolve_workspace_and_sift,
        build_metadata,
        finite_positions_xyzw,
    )

    reference = SfmrReconstruction.load(reference_sfmr)
    # The reference cut down to the images this workspace holds.
    workspace_dir = Path(workspace_dir)
    used = sorted(
        _reference_image_for(
            Path(p).resolve().relative_to(workspace_dir.resolve()).as_posix(),
            reference.image_names,
        )
        for p in image_paths
    )
    if len(used) != reference.image_count:
        reference = reference.subset_by_image_indices(np.asarray(used, dtype=np.uint32))
    clusters_file = _cluster_match_workspace(
        workspace_dir, image_paths, cluster_d=cluster_d
    )
    clusters = read_matches(clusters_file)
    positions, point_indexes, image_indexes, feature_indexes, uv = (
        _triangulate_clusters_at_poses(
            clusters,
            reference,
            bar_px=bar_px,
            min_angle_deg=min_angle_deg,
            min_views=min_views,
        )
    )
    point_count = len(positions)
    if point_count == 0:
        raise RuntimeError(f"no cluster track of {clusters_file} triangulated")

    # The reference's image order, spelled as the workspace-relative names the
    # matches file records.
    # The features the clusters were matched on, which the file records.
    features = clusters["metadata"]["workspace"]["contents"]
    by_reference_image = {
        _reference_image_for(n, reference.image_names): n
        for n in clusters["image_names"]
    }
    workspace_names = [by_reference_image[i] for i in range(reference.image_count)]
    (
        workspace_dir,
        resolved_names,
        feature_tool_hashes,
        sift_content_hashes,
        thumbnails,
        image_readings,
    ) = _resolve_workspace_and_sift(workspace_names, workspace_dir, features)

    colors = _mean_colors_at(
        [workspace_dir / n for n in resolved_names],
        image_indexes,
        point_indexes,
        uv,
        point_count,
    )
    output_sfm_file = Path(output_sfm_file)
    metadata = build_metadata(
        workspace_dir=workspace_dir,
        output_path=output_sfm_file,
        workspace_config=features,
        operation="triangulate_at_reference_poses",
        tool_name="sfmtool",
        tool_options={
            "reference": reference_sfmr.name,
            "cluster_d": cluster_d,
            "bar_px": bar_px,
            "min_angle_deg": min_angle_deg,
            "min_views": min_views,
        },
        image_count=reference.image_count,
        point_count=point_count,
        observation_count=len(point_indexes),
        camera_count=reference.camera_count,
        world_space_unit=reference.world_space_unit,
    )
    data = _build_sfmr_data_dict(
        cameras=list(reference.cameras),
        image_names=resolved_names,
        camera_indexes=np.asarray(reference.camera_indexes),
        quaternions_wxyz=np.asarray(reference.quaternions_wxyz),
        translations_xyz=np.asarray(reference.translations),
        positions_xyzw=finite_positions_xyzw(positions),
        colors_rgb=colors,
        # from_data recomputes these from the .sift files.
        reprojection_errors=np.zeros(point_count, dtype=np.float32),
        track_image_indexes=image_indexes,
        track_feature_indexes=feature_indexes,
        point_indexes=point_indexes,
        observation_counts=np.bincount(point_indexes, minlength=point_count),
        feature_tool_hashes=feature_tool_hashes,
        sift_content_hashes=sift_content_hashes,
        thumbnails=thumbnails,
        metadata=metadata,
        rig_frame_data=reference.rig_frame_data,
        image_readings=image_readings,
    )
    recon = SfmrReconstruction.from_data(workspace_dir, data)
    recon.save(output_sfm_file)
    return output_sfm_file


@pytest.fixture
def seoul_bull_ground_truth_sfmr(tmp_path_factory) -> Path:
    """Per-test copy of the checked-in seoul_bull ground-truth ``.sfmr``.

    The reference reconstruction of all 17 images (one SIMPLE_RADIAL camera,
    metres, some points at infinity), copied with its ``.sfm-workspace.json``
    marker and its 17 images into a fresh tmp dir so it loads as-is and
    resolves its workspace there. Its features are embedded patches (no
    ``.sift`` files, so ``track_feature_indexes`` is ``None``). For a
    SIFT-backed workspace at the same poses use :func:`seoul_bull_workspace`.
    """
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_ground_truth")
    shutil.copy(SEOUL_BULL_GROUND_TRUTH, workspace_dir / SEOUL_BULL_GROUND_TRUTH.name)
    marker = SEOUL_BULL_DIR / ".sfm-workspace.json"
    shutil.copy(marker, workspace_dir / marker.name)
    for image in SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"):
        shutil.copy(image, workspace_dir / image.name)
    return workspace_dir / SEOUL_BULL_GROUND_TRUTH.name


@pytest.fixture(scope="session")
def seoul_bull_workspace_once(tmp_path_factory) -> Path:
    """Session-scoped fixture: a SIFT-backed 17-image workspace at ground-truth poses.

    Images sit in ``test_17_image/`` with ``camera_config.json`` at the
    workspace root, beside sfmtool SIFT and a clusters ``.matches`` under
    ``matches/``. There is no solve; the
    cluster tracks are triangulated at the checked-in ground truth's camera and
    poses (:func:`build_reconstruction_at_poses`), so every build gives the same
    reconstruction. Returns the ``seoul_bull.sfmr`` path, an ordinary
    ``sift_files`` reconstruction with all 17 images registered, finite points
    seen in at least three images, in metres.
    """
    image_files = sorted(SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"))
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_workspace")
    image_dir = workspace_dir / "test_17_image"
    image_dir.mkdir()

    img_paths = []
    for img_file in image_files:
        dest_path = image_dir / img_file.name
        shutil.copy(img_file, dest_path)
        img_paths.append(dest_path)
    # At the workspace root, so a test that copies just the image directory
    # starts with an unconfigured workspace.
    shutil.copy(
        SEOUL_BULL_DIR / "camera_config.json", workspace_dir / "camera_config.json"
    )

    return build_reconstruction_at_poses(
        workspace_dir,
        img_paths,
        SEOUL_BULL_GROUND_TRUTH,
        workspace_dir / "seoul_bull.sfmr",
    )


def built_from_sift_files_on_disk(recon):
    """``recon`` recording the content hashes of the ``.sift`` files now on
    disk, for a test that rewrote some and keeps their feature order."""
    from sfmtool.fileio import read_sift_metadata
    from sfmtool.sift.file import get_sift_path_from_recon

    hashes = [
        read_sift_metadata(str(get_sift_path_from_recon(recon, name)))["content_hash"]
        for name in recon.image_names
    ]
    return recon.clone_with_changes(
        sift_content_hashes=[bytes.fromhex(h["content_xxh128"]) for h in hashes]
    )


@pytest.fixture
def seoul_bull_workspace(seoul_bull_workspace_once: Path, tmp_path_factory) -> Path:
    """Per-test isolation of :func:`seoul_bull_workspace_once`'s whole workspace."""
    source_workspace_dir = seoul_bull_workspace_once.parent
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_workspace")
    shutil.copytree(source_workspace_dir, workspace_dir, dirs_exist_ok=True)
    return workspace_dir / seoul_bull_workspace_once.name


# The factor the out-of-core fixtures enlarge the Seoul bull's 270 x 480
# photographs by: 1080 x 1920, over the 1536 px side above which a photograph
# in a workspace is read from its mipmap.
OUT_OF_CORE_SCALE = 4


def _scaled_cameras(cameras, factor: int) -> list:
    """``cameras`` for photographs ``factor`` times larger: the size, the
    focal lengths and the principal point scaled, every other parameter (the
    distortion, which works on normalized coordinates) kept."""
    from sfmtool.geometry import CameraIntrinsics

    scaled = []
    for camera in cameras:
        d = camera.to_dict()
        d["width"] *= factor
        d["height"] *= factor
        d["parameters"] = {
            k: v * factor if k.startswith(("focal_length", "principal_point")) else v
            for k, v in d["parameters"].items()
        }
        scaled.append(CameraIntrinsics.from_dict(d))
    return scaled


def _enlarge_photograph(path: Path, factor: int) -> None:
    """Rewrite the photograph at ``path`` ``factor`` times larger on each
    side, bilinearly."""
    import cv2

    image = cv2.imread(str(path))
    height, width = image.shape[:2]
    enlarged = cv2.resize(
        image, (width * factor, height * factor), interpolation=cv2.INTER_LINEAR
    )
    cv2.imwrite(str(path), enlarged)


def enlarge_embedded_reconstruction(sfmr_path: Path, factor: int) -> Path:
    """Enlarge, in place, the photographs of the ``embedded_patches``
    reconstruction at ``sfmr_path`` by ``factor``, and rewrite the file for
    them: its cameras, its keypoints and its photographs' hashes. Its points
    and patches, in world space, are unchanged."""
    from sfmtool.reconstruction import SfmrReconstruction
    from sfmtool.sift import xxh128_of_file

    recon = SfmrReconstruction.load(sfmr_path)
    paths = [Path(recon.workspace_dir) / name for name in recon.image_names]
    for path in paths:
        _enlarge_photograph(path, factor)
    recon.clone_with_changes(
        cameras=_scaled_cameras(recon.cameras, factor),
        keypoints_xy=np.asarray(recon.keypoints_xy, dtype=np.float32) * factor,
        image_file_hashes=[bytes.fromhex(xxh128_of_file(p)) for p in paths],
    ).save(str(sfmr_path), operation="enlarge photographs")
    return sfmr_path


def enlarge_sift_workspace(sfmr_path: Path, factor: int) -> Path:
    """Enlarge, in place, the photographs of the ``sift_files`` reconstruction
    at ``sfmr_path``, a :func:`seoul_bull_workspace_once` copy, by ``factor``,
    and rewrite what records them for the larger photographs: each ``.sift``
    file (its keypoints, affine shapes, size, hash and readings), the
    clusters ``.matches`` under ``matches/`` (its members' positions and
    affine shapes, image sizes and ``.sift`` hashes), and the ``.sfmr`` (its
    cameras, keypoints, ``.sift`` hashes and readings). Each feature keeps its
    descriptor and its place, so every track stays the same."""
    from sfmtool.fileio import (
        SiftFile,
        read_image_rgb,
        read_matches,
        read_sift,
        write_matches,
        write_sift,
    )
    from sfmtool.reconstruction import SfmrReconstruction
    from sfmtool.sift import image_readings_from_rgb
    from sfmtool.sift import xxh128_of_file
    from sfmtool.workspace import recorded_image_to_gray

    workspace_dir = sfmr_path.parent
    recon = SfmrReconstruction.load(sfmr_path)
    config = json.loads((workspace_dir / ".sfm-workspace.json").read_text())
    image_to_gray = recorded_image_to_gray(
        config["feature_tool"], config["feature_options"]
    )
    sift_hashes = {}
    sharpness = []
    tensors = []
    for name in recon.image_names:
        path = workspace_dir / name
        _enlarge_photograph(path, factor)
        readings = image_readings_from_rgb(read_image_rgb(path), image_to_gray)
        sharpness.append(readings.sharpness)
        tensors.append(list(readings.gradient_structure_tensor_xx_yy_xy))
        sift_path = path.parent / config["feature_prefix_dir"] / (path.name + ".sift")
        sift = read_sift(sift_path)
        metadata = dict(sift["metadata"])
        metadata.update(
            image_file_xxh128=xxh128_of_file(path),
            image_file_size=path.stat().st_size,
            image_width=metadata["image_width"] * factor,
            image_height=metadata["image_height"] * factor,
            sharpness=readings.sharpness,
            gradient_structure_tensor_xx_yy_xy=list(
                readings.gradient_structure_tensor_xx_yy_xy
            ),
        )
        write_sift(
            sift_path,
            {
                "feature_tool_metadata": sift["feature_tool_metadata"],
                "metadata": metadata,
                "positions_xy": sift["positions_xy"] * factor,
                "affine_shapes": sift["affine_shapes"] * factor,
                "descriptors": sift["descriptors"],
                "thumbnail_y_x_rgb": sift["thumbnail_y_x_rgb"],
            },
        )
        with SiftFile(sift_path) as reader:
            sift_hashes[name] = bytes.fromhex(reader.content_hash["content_xxh128"])

    for matches_path in (workspace_dir / "matches").glob("*.matches"):
        matches = read_matches(matches_path)
        by_name = {Path(name).name: sift_hashes[name] for name in recon.image_names}
        matches["sift_content_hashes"] = [
            by_name[Path(name).name] for name in matches["image_names"]
        ]
        matches["image_dims"] = matches["image_dims"] * factor
        matches["member_positions"] = matches["member_positions"] * factor
        matches["member_affine_shapes"] = matches["member_affine_shapes"] * factor
        write_matches(matches_path, matches)

    recon.clone_with_changes(
        cameras=_scaled_cameras(recon.cameras, factor),
        keypoints_xy=np.asarray(recon.keypoints_xy, dtype=np.float32) * factor,
        sift_content_hashes=[sift_hashes[name] for name in recon.image_names],
        image_to_gray=image_to_gray.to_dict(),
        sharpness=np.asarray(sharpness, dtype=np.float32),
        gradient_structure_tensors_xx_yy_xy=np.asarray(tensors, dtype=np.float32),
    ).save(str(sfmr_path), operation="enlarge photographs")
    return sfmr_path


@pytest.fixture(scope="session")
def seoul_bull_out_of_core_once(
    seoul_bull_workspace_once: Path, tmp_path_factory
) -> Path:
    """Session-scoped: :func:`seoul_bull_workspace_once` with its photographs
    enlarged to 1080 x 1920 (:func:`enlarge_sift_workspace`), so every one is
    out of core. Returns its ``seoul_bull.sfmr``."""
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_out_of_core")
    shutil.copytree(seoul_bull_workspace_once.parent, workspace_dir, dirs_exist_ok=True)
    return enlarge_sift_workspace(
        workspace_dir / seoul_bull_workspace_once.name, OUT_OF_CORE_SCALE
    )


@pytest.fixture
def seoul_bull_out_of_core(seoul_bull_out_of_core_once: Path, tmp_path_factory) -> Path:
    """Per-test copy of :func:`seoul_bull_out_of_core_once`'s whole workspace,
    which has no mipmap made yet."""
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_out_of_core")
    shutil.copytree(
        seoul_bull_out_of_core_once.parent, workspace_dir, dirs_exist_ok=True
    )
    return workspace_dir / seoul_bull_out_of_core_once.name


@pytest.fixture(scope="session")
def seoul_bull_ground_truth_out_of_core_once(tmp_path_factory) -> Path:
    """Session-scoped: the checked-in seoul_bull ground truth with its
    photographs enlarged to 1080 x 1920 (:func:`enlarge_embedded_reconstruction`),
    so every one is out of core."""
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_ground_truth_out_of_core")
    shutil.copy(SEOUL_BULL_GROUND_TRUTH, workspace_dir / SEOUL_BULL_GROUND_TRUTH.name)
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", workspace_dir)
    for image in SEOUL_BULL_DIR.glob("seoul_bull_sculpture_*.jpg"):
        shutil.copy(image, workspace_dir / image.name)
    return enlarge_embedded_reconstruction(
        workspace_dir / SEOUL_BULL_GROUND_TRUTH.name, OUT_OF_CORE_SCALE
    )


@pytest.fixture
def seoul_bull_ground_truth_out_of_core(
    seoul_bull_ground_truth_out_of_core_once: Path, tmp_path_factory
) -> Path:
    """Per-test copy of :func:`seoul_bull_ground_truth_out_of_core_once`."""
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_ground_truth_out_of_core")
    shutil.copytree(
        seoul_bull_ground_truth_out_of_core_once.parent,
        workspace_dir,
        dirs_exist_ok=True,
    )
    return workspace_dir / seoul_bull_ground_truth_out_of_core_once.name


@pytest.fixture
def seoul_bull_sfmr_only(seoul_bull_workspace_once: Path, tmp_path_factory) -> Path:
    """Per-test copy of *only* :func:`seoul_bull_workspace_once`'s ``.sfmr``.

    The workspace marker comes along with it.

    For tests that just ``SfmrReconstruction.load`` the reconstruction and read
    its geometry (or apply geometry-only transforms / alignment), copying the
    whole workspace (17 images, every ``.sift`` file and the match cache) is
    wasted I/O. This copies the single ``.sfmr`` plus the ``.sfm-workspace.json``
    marker into an isolated tmp dir, so the reconstruction resolves its
    workspace to *that* dir (not the shared session workspace) and any
    source-image or ``.sift`` access fails loudly. Tests that need the source
    images or ``.sift`` files must use the full :func:`seoul_bull_workspace`.
    """
    src = seoul_bull_workspace_once
    workspace_dir = tmp_path_factory.mktemp("seoul_bull_sfmr_only")
    shutil.copy(src, workspace_dir / src.name)
    marker = src.parent / ".sfm-workspace.json"
    if marker.exists():
        shutil.copy(marker, workspace_dir / marker.name)
    return workspace_dir / src.name


@pytest.fixture
def seoul_bull_v16_without_keypoints(seoul_bull_sfmr_only: Path) -> Path:
    """:func:`seoul_bull_sfmr_only` rewritten as a version 16 file without
    ``tracks/keypoints_xy``. Its workspace holds no ``.sift`` files, so a load
    cannot build the column and gives a ``sift_files`` reconstruction that
    carries none, which a save refuses to write."""
    return rewrite_sfmr_as_version_16_without_keypoints(
        seoul_bull_sfmr_only, seoul_bull_sfmr_only.with_name("v16_no_keypoints.sfmr")
    )


@pytest.fixture(scope="session")
def demo_scene():
    """Session-scoped: the default demo scene, ``DemoScene.render()``.

    A cube on a textured ground, photographed by five cameras of a known
    pinhole, with no solve: its points, patch frames, keypoints and its one
    distance measurement (the cube's 1 m edge) are exact, and its photographs
    are the renders the value's bitmaps and readings were computed from. See
    ``specs/drafts/demo-scene.md``. Read it; it has nothing to modify.
    """
    from sfmtool.reconstruction import DemoScene

    return DemoScene.render()


@pytest.fixture(scope="session")
def demo_workspace_once(demo_scene, tmp_path_factory) -> Path:
    """Session-scoped: :func:`demo_scene`'s workspace, written once.

    Returns the ``demo.sfmr`` path at the workspace root, beside the marker and
    ``images/demo_0.jpg`` ... ``images/demo_4.jpg``: an ``embedded_patches``
    reconstruction in metres, with patch bitmaps, image readings and the
    measurement. Read it; a test that writes into the workspace or changes its
    files uses :func:`demo_workspace`.
    """
    return demo_scene.write_workspace(
        tmp_path_factory.mktemp("demo_workspace") / "workspace"
    )


@pytest.fixture
def demo_workspace(demo_workspace_once: Path, tmp_path_factory) -> Path:
    """Per-test copy of :func:`demo_workspace_once`'s whole workspace."""
    workspace_dir = tmp_path_factory.mktemp("demo_workspace")
    shutil.copytree(demo_workspace_once.parent, workspace_dir, dirs_exist_ok=True)
    return workspace_dir / demo_workspace_once.name


# The step of :func:`every_nth_point`'s subset for the tests that run a whole
# ``embed_patches`` or normal refinement on the seoul_bull workspace or ground
# truth: the workspace's 792 points become 99 and the ground truth's 280 become
# 35, and a run costs about an eighth as much. Those passes treat
# each point on its own, so each test checks on the subset that the events it
# covers still happen.
SEOUL_BULL_POINT_STEP = 8


def every_nth_point(
    recon: "SfmrReconstruction", step: int, *, keep=()
) -> "SfmrReconstruction":
    """``recon`` with points ``0, step, 2 * step, ...`` and those in ``keep``,
    in their order, with all of its images."""
    mask = np.arange(recon.point_count) % step == 0
    mask[list(keep)] = True
    return recon.filter_points_by_mask(mask)


def refine_all_normals(
    recon, images=None, *, normal=None, point_indexes=None, progress=None
):
    """Run the op Refine All Normals on ``recon``, and return the refined
    reconstruction and the op's values.

    ``normal`` is the normal op's id, or a dict of the op and its settings;
    ``images`` the photographs, read from the workspace where left out."""
    from sfmtool import ops
    from sfmtool.reconstruction import EditedReconstruction

    params = {}
    if normal is not None:
        params["normal"] = {"op": normal} if isinstance(normal, str) else normal
    if point_indexes is not None:
        params["point_indexes"] = point_indexes
    done = ops.run(
        "refine_all_normals",
        EditedReconstruction(recon),
        params,
        images=images,
        progress=progress,
    )
    return done.reconstruction.materialize()[0], done.values


def with_shortened_tracks(
    recon: "SfmrReconstruction",
    points: int = 6,
    shortened: int = 3,
    min_observations: int = 8,
) -> tuple["SfmrReconstruction", list[int]]:
    """The first ``points`` points of ``recon`` that have at least
    ``min_observations`` observations, with all of its images, and the last observation taken out
    of the tracks of the first ``shortened`` of them; and the image each of
    those observations was in, per shortened point.

    The input of the tests of expanding track views: a run over it has an
    image to add to each shortened track, the one taken out, where the
    geometry admits it and the track's thresholds take it in. A run costs
    hundredths of a second on these few points.
    """
    counts = np.asarray(recon.observation_counts)
    keep = np.zeros(recon.point_count, dtype=bool)
    keep[np.flatnonzero(counts >= min_observations)[:points]] = True
    assert keep.sum() == points
    few = recon.filter_points_by_mask(keep)
    track_points = np.asarray(few.track_point_indexes)
    track_images = np.asarray(few.track_image_indexes)
    keep_observation = np.ones(len(track_points), dtype=bool)
    removed = []
    for point in range(shortened):
        row = np.flatnonzero(track_points == point)[-1]
        keep_observation[row] = False
        removed.append(int(track_images[row]))
    return (
        few.filter_observations_by_mask(np.ones(points, dtype=bool), keep_observation),
        removed,
    )


def sift_index_path(recon: "SfmrReconstruction") -> Path:
    """Where a run looks for the SIFT index of the images of ``recon``, computed
    here from the record that specs/gui/sift-index.md gives and not by the code
    under test. Every image has a ``.sift`` file, and the images are in the image
    name order."""
    import json

    import xxhash

    from sfmtool.fileio import read_sift_metadata
    from sfmtool.sift.file import get_sift_path_for_image

    workspace = Path(recon.workspace_dir)
    config = json.loads((workspace / ".sfm-workspace.json").read_text())
    images = []
    for name in recon.image_names:
        metadata = read_sift_metadata(get_sift_path_for_image(workspace / name))
        images.append([name, metadata["content_hash"]["content_xxh128"]])
    record = {
        "feature_prefix_dir": config["feature_prefix_dir"],
        "images": images,
        "kdf_version": 4,
    }
    text = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
    key = xxhash.xxh3_128_hexdigest(text.encode())
    return workspace / ".sfm-sift-indexes" / f"{key}.kdf"


KERRY_PARK_DIR = TEST_DATA_DIR / "images" / "kerry_park"
KERRY_PARK_GROUND_TRUTH = KERRY_PARK_DIR / "kerry_park_ground_truth_v01.sfmr"
KERRY_PARK_FRAME_COUNT = 24
KERRY_PARK_SENSORS = ("fisheye_left", "fisheye_right")
# The reconstruction fixtures don't need all 24 frames. The kerry_park capture is
# from a video, so a contiguous prefix preserves the frame-to-frame
# covisibility chain (adjacent same-sensor frames share ~28 points on average,
# decaying past a gap of ~3) while the two back-to-back fisheyes stay tied
# together by their cross-sensor-at-different-frames overlap. An 8-frame prefix
# (16 images) still solves complete and well-conditioned (all images
# registered, both cameras, ~300 points, sub-pixel error) at a fraction of the
# matching/solve cost. Disk-parsing/resolution fixtures still see all 24 frames.
KERRY_PARK_PREFIX_FRAME_COUNT = 8
# The left-lens frames after that prefix that the ``.camrig`` reconstruction
# fixture solves as single images beside the rig frames.
KERRY_PARK_SOLO_FRAME_COUNT = 4

# Two patch tests assert a property of the kerry_park reconstruction that a
# legitimate reconstruction can lack. Each floor below is a guarantee that
# kerry_park_workspace_once checks, so those tests measure the algorithm rather
# than what the fixture happened to hold; the counts behind them are read off
# the reconstruction's own arrays, with no patch cloud and no images. The
# fixture is built at the ground truth's poses and is the same every time, so a
# floor fails only when matching or triangulation changes.
#
# (The fixture writes finite points only. A test that needs points at
# infinity makes them itself; see
# test_patch_view_selection.py::test_select_views_infinity_admitted_are_in_front.)
#
# Points the rig can see past 90 deg off axis, for
# test_patch_view_selection.py::test_select_views_admitted_points_are_in_front_of_camera,
# which needs at least one *admitted* view out there. See
# :func:`points_with_past_90_candidate` for why this counts candidates rather
# than observations. (Ten sample solves gave 115 to 259; the floor only has to
# leave the test's 150-point sample a real pool to draw from.)
MIN_PAST_90_CANDIDATE_POINTS = 40
# Points whose track spans a real range of viewing angles, for
# test_patch_keypoint_localization.py::test_localize_keypoints_grazing_cutoff_drops_views:
# a strict min_grazing_cos can only drop a view that is oblique to the patch
# normal, and on an all-narrow-baseline reconstruction there is none to drop.
# These are scarce -- a survey of 20 solves gave 7 to 14 of ~300 points -- which
# is exactly why that test cannot sample the cloud at large.
MIN_OBLIQUE_POINTS = 5
# "Oblique" = an observation ray more than this far from the point's mean viewing
# direction. min_grazing_cos = 0.99 in the grazing test cuts at ~8.1 deg, so 10
# deg leaves the guarantee strictly inside what that cutoff drops.
OBLIQUE_ANGLE_DEG = 10.0


def assert_references_name_track_observations(
    recon, min_picked_share: float = 0.5
) -> np.ndarray:
    """Check a reconstruction's ``reference_observations`` column and return it.

    Each entry must be ``-1`` or the index of an observation within the point's
    own track (``0 <= k < observation_counts[p]``), and at least
    ``min_picked_share`` of the points must name one. The stored bitmap of a
    point that names one is that observation's tile (see
    ``specs/core/patch/reference-view.md`` § "The stored bitmap").
    """
    refs = recon.reference_observations
    assert refs is not None, "a reconstruction with bitmaps records their references"
    refs = np.asarray(refs)
    counts = np.asarray(recon.observation_counts)
    assert refs.shape == (recon.point_count,)
    assert np.all(refs >= -1)
    assert np.all(refs < counts), "a reference names an observation past its track"
    picked = float(np.mean(refs >= 0))
    assert picked >= min_picked_share, f"only {picked:.0%} of points name a reference"
    return refs


def without_odd_finite_frames(data: dict) -> dict:
    """``data`` with the patch frame of every other finite point cleared, so
    that those points keep the normals the dict gives rather than deriving
    them from a frame."""
    u = data["patch_u_halfvec_xyz"].copy()
    v = data["patch_v_halfvec_xyz"].copy()
    odd = np.flatnonzero(data["positions_xyzw"][:, 3] != 0.0)[1::2]
    u[odd] = 0.0
    v[odd] = 0.0
    return dict(data, patch_u_halfvec_xyz=u, patch_v_halfvec_xyz=v)


def per_point_reprojection_error_stats(recon) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, rms)`` of each point's per-observation reprojection errors.

    Measured from the keypoints ``recon`` holds through
    ``compute_observation_reprojection_errors``; an observation the camera
    cannot image (NaN) is left out, and a point with none left gets ``0.0``,
    as ``recompute_point_errors`` stores it.
    """
    n = recon.point_count
    sums = np.zeros(n)
    squares = np.zeros(n)
    counts = np.zeros(n)
    track_images = np.asarray(recon.track_image_indexes)
    track_points = np.asarray(recon.track_point_indexes)
    embedded = recon.feature_source == "embedded_patches"
    features = None if embedded else np.asarray(recon.track_feature_indexes)
    for image in range(recon.image_count):
        rows = np.asarray(recon.compute_observation_reprojection_errors(image))
        if rows.size == 0:
            continue
        ids = rows[:, 0].astype(np.int64)
        errors = rows[:, 1].astype(np.float64)
        if embedded:
            points = track_points[ids]
        else:
            mine = track_images == image
            by_feature = dict(zip(features[mine].tolist(), track_points[mine].tolist()))
            points = np.array([by_feature[f] for f in ids.tolist()], dtype=np.int64)
        ok = ~np.isnan(errors)
        np.add.at(sums, points[ok], errors[ok])
        np.add.at(squares, points[ok], errors[ok] ** 2)
        np.add.at(counts, points[ok], 1)
    seen = counts > 0
    mean = np.where(seen, sums / np.maximum(counts, 1), 0.0)
    rms = np.where(seen, np.sqrt(squares / np.maximum(counts, 1)), 0.0)
    return mean, rms


def points_with_past_90_candidate(recon) -> set[int]:
    """Finite points that some image sees past 90 deg off its optical axis.

    A *candidate* (point, image) pair, not an observation: no track observation
    of the kerry_park solve sits past 90 deg -- the matcher finds nothing that far
    into the fisheye periphery -- yet view selection admits views beyond the
    track, and those are what reach it. So the predicate asks, of every point and
    every image: is the point behind the 90 deg plane (canonical cameras look down
    -Z, so camera-frame ``z >= 0``) and does the camera model still project it
    inside the frame? Points at infinity are excluded; the infinity form of that
    visibility is its own test.
    """
    pos = np.asarray(recon.positions, dtype=np.float64)
    quat = np.asarray(recon.quaternions_wxyz, dtype=np.float64)
    trans = np.asarray(recon.translations, dtype=np.float64)
    cameras = recon.cameras
    camera_index = np.asarray(recon.camera_indexes)
    finite_ids = np.nonzero(~np.asarray(recon.point_is_at_infinity))[0]
    image_count = recon.image_count
    if len(finite_ids) == 0 or image_count == 0:
        return set()

    # Every (point, image) pair at once: x_cam = R·X + t.
    point_of = np.repeat(finite_ids, image_count)
    image_of = np.tile(np.arange(image_count), len(finite_ids))
    x_cam = _rotate_by_quaternion(quat[image_of], pos[point_of]) + trans[image_of]

    out: set[int] = set()
    for pair in np.nonzero(x_cam[:, 2] >= 0.0)[0]:
        pid = int(point_of[pair])
        if pid in out:
            continue
        cam = cameras[int(camera_index[image_of[pair]])]
        px = cam.ray_to_pixel(x_cam[pair].tolist())
        if px is not None and 0.0 <= px[0] < cam.width and 0.0 <= px[1] < cam.height:
            out.add(pid)
    return out


def points_with_oblique_view(
    recon, min_angle_deg: float = OBLIQUE_ANGLE_DEG
) -> set[int]:
    """Finite points observed from more than ``min_angle_deg`` off their mean ray.

    Unit rays from the camera centres to the point, their normalized sum as the
    point's mean viewing direction (what ``normal="mean_viewing"`` hands the
    patch), and the widest angle any ray of the track makes with it. Only such a
    point owns a view that a grazing-angle cutoff can drop.
    """
    pos = np.asarray(recon.positions, dtype=np.float64)
    quat = np.asarray(recon.quaternions_wxyz, dtype=np.float64)
    trans = np.asarray(recon.translations, dtype=np.float64)
    at_infinity = np.asarray(recon.point_is_at_infinity)
    obs_image = np.asarray(recon.track_image_indexes)
    obs_point = np.asarray(recon.track_point_indexes)
    if len(pos) == 0 or len(obs_point) == 0:
        return set()

    # A point at infinity has a direction in the camera frame, not a position.
    finite = ~at_infinity[obs_point]
    image_idx, point_idx = obs_image[finite], obs_point[finite]
    x_cam = _rotate_by_quaternion(quat[image_idx], pos[point_idx]) + trans[image_idx]
    distance = np.linalg.norm(x_cam, axis=1)
    usable = distance > 1e-12
    image_idx, point_idx = image_idx[usable], point_idx[usable]
    # World-space unit ray from the camera centre to the point: X - C = Rᵀ·x_cam.
    ray = _rotate_by_quaternion(
        quat[image_idx], x_cam[usable] / distance[usable, None], inverse=True
    )

    mean_dir = np.zeros_like(pos)
    np.add.at(mean_dir, point_idx, ray)
    norm = np.linalg.norm(mean_dir, axis=1)
    has_mean = norm > 1e-12
    mean_dir[has_mean] /= norm[has_mean, None]

    cos = np.einsum("ij,ij->i", ray, mean_dir[point_idx])
    oblique = has_mean[point_idx] & (cos < np.cos(np.radians(min_angle_deg)))
    return {int(p) for p in point_idx[oblique]}


def kerry_park_missing_guarantee(recon) -> str | None:
    """Which ``MIN_*`` guarantee above ``recon`` falls short of, or ``None``.

    Each check is a count over the reconstruction's own arrays.
    """
    past_90 = len(points_with_past_90_candidate(recon))
    if past_90 < MIN_PAST_90_CANDIDATE_POINTS:
        return (
            f"points visible past 90 deg off a camera's axis: {past_90} "
            f"(>= {MIN_PAST_90_CANDIDATE_POINTS} required)"
        )
    oblique = len(points_with_oblique_view(recon))
    if oblique < MIN_OBLIQUE_POINTS:
        return (
            f"points observed more than {OBLIQUE_ANGLE_DEG:g} deg off their mean "
            f"viewing direction: {oblique} (>= {MIN_OBLIQUE_POINTS} required)"
        )
    return None


def _copy_kerry_park_into(workspace_dir: Path) -> None:
    """Copy the kerry_park rig images + ``kerry_park.camrig`` into ``workspace_dir``.

    Preserves the ``fisheye_left/`` / ``fisheye_right/`` subdirectory layout
    so the sensor image patterns of the multi-sensor ``kerry_park.camrig``
    match the images.
    """
    for sensor in KERRY_PARK_SENSORS:
        src_dir = KERRY_PARK_DIR / sensor
        dst_dir = workspace_dir / sensor
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img in sorted(src_dir.glob("frame_*.jpg")):
            shutil.copy(img, dst_dir / img.name)
    shutil.copy(
        KERRY_PARK_DIR / "kerry_park.camrig", workspace_dir / "kerry_park.camrig"
    )


@pytest.fixture
def isolated_kerry_park_camrig(tmp_path_factory) -> Path:
    """Function-scoped: all 48 kerry_park rig images + ``kerry_park.camrig``.

    Yields the workspace directory. Layout under it::

        <workspace>/
          kerry_park.camrig
          fisheye_left/frame_01.jpg ... frame_24.jpg
          fisheye_right/frame_01.jpg ... frame_24.jpg
    """
    workspace_dir = tmp_path_factory.mktemp("kerry_park_camrig")
    _copy_kerry_park_into(workspace_dir)
    return workspace_dir


@pytest.fixture
def kerry_park_ground_truth_sfmr(tmp_path_factory) -> Path:
    """Per-test copy of the checked-in kerry_park ground-truth ``.sfmr``.

    The reference reconstruction of all 48 images (24 rig frames, two
    SFMTOOL_FISHEYE cameras, metres, some points at infinity), copied with its
    ``.sfm-workspace.json`` marker and its 48 images into a fresh tmp dir so it
    loads as-is and resolves its workspace there. Its features are embedded
    patches (no ``.sift`` files). For a SIFT-backed workspace at the same
    poses use :func:`kerry_park_workspace`.
    """
    workspace_dir = tmp_path_factory.mktemp("kerry_park_ground_truth")
    shutil.copy(KERRY_PARK_GROUND_TRUTH, workspace_dir / KERRY_PARK_GROUND_TRUTH.name)
    marker = KERRY_PARK_DIR / ".sfm-workspace.json"
    shutil.copy(marker, workspace_dir / marker.name)
    for sensor in ("fisheye_left", "fisheye_right"):
        (workspace_dir / sensor).mkdir()
        for image in (KERRY_PARK_DIR / sensor).glob("*.jpg"):
            shutil.copy(image, workspace_dir / sensor / image.name)
    return workspace_dir / KERRY_PARK_GROUND_TRUTH.name


@pytest.fixture(scope="session")
def kerry_park_workspace_once(tmp_path_factory) -> Path:
    """Session-scoped: a SIFT-backed kerry_park workspace at ground-truth poses.

    All 48 images and ``kerry_park.camrig`` are copied in, and the reconstruction
    covers the 8-frame prefix (``KERRY_PARK_PREFIX_FRAME_COUNT`` x 2 sensors = 16
    images). There is no solve: sfmtool SIFT and cluster matching run on those
    images and the tracks are triangulated at the checked-in ground truth's
    cameras and poses (:func:`build_reconstruction_at_poses`), so every build
    gives the same reconstruction. It carries the ground truth's rig, both
    SFMTOOL_FISHEYE cameras and finite points seen in at least three images, in
    metres, and the fixture checks the ``MIN_*`` guarantees the patch tests
    depend on.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    workspace_dir = tmp_path_factory.mktemp("kerry_park_sfmr")
    _copy_kerry_park_into(workspace_dir)

    image_paths: list[Path] = []
    for sensor in KERRY_PARK_SENSORS:
        frames = sorted((workspace_dir / sensor).glob("frame_*.jpg"))
        image_paths.extend(frames[:KERRY_PARK_PREFIX_FRAME_COUNT])

    sfmr_path = build_reconstruction_at_poses(
        workspace_dir,
        image_paths,
        KERRY_PARK_GROUND_TRUTH,
        workspace_dir / "kerry_park.sfmr",
    )
    shortfall = kerry_park_missing_guarantee(SfmrReconstruction.load(sfmr_path))
    if shortfall is not None:
        raise RuntimeError(f"the kerry_park fixture lacks {shortfall}")
    return sfmr_path


@pytest.fixture
def kerry_park_workspace(kerry_park_workspace_once: Path, tmp_path_factory) -> Path:
    """Per-test isolation of :func:`kerry_park_workspace_once`'s whole workspace."""
    source_workspace_dir = kerry_park_workspace_once.parent
    workspace_dir = tmp_path_factory.mktemp("kerry_park_sfmr")
    shutil.copytree(source_workspace_dir, workspace_dir, dirs_exist_ok=True)
    return workspace_dir / kerry_park_workspace_once.name


@pytest.fixture(scope="session")
def kerry_park_solve_once(tmp_path_factory) -> Path:
    """Session-scoped: a global solve of the kerry_park rig described by
    ``kerry_park.camrig``. Read it; do not modify it.

    Mirrors ``scripts/init_dataset_kerry_park.sh``: sfmtool SIFT + track-cluster
    matching + global SfM (COLMAP's global mapper) with fixed seeds, on the
    8-frame prefix (``KERRY_PARK_PREFIX_FRAME_COUNT`` x 2 sensors = 16
    images). Only the tests of the solve itself use this; everything else uses
    :func:`kerry_park_workspace`, which needs no solve. The fixture fails fast
    rather than handing a partial reconstruction to the tests.
    """
    from sfmtool.reconstruction import SfmrReconstruction

    workspace_dir = tmp_path_factory.mktemp("kerry_park_solve")
    _copy_kerry_park_into(workspace_dir)

    image_paths: list[Path] = []
    for sensor in KERRY_PARK_SENSORS:
        frames = sorted((workspace_dir / sensor).glob("frame_*.jpg"))
        image_paths.extend(frames[:KERRY_PARK_PREFIX_FRAME_COUNT])

    expected_count = len(KERRY_PARK_SENSORS) * KERRY_PARK_PREFIX_FRAME_COUNT
    output_sfm_file = workspace_dir / "kerry_park.sfmr"
    # The 8-frame back-to-back fisheye solve is sparse for some seeds: an
    # attempt can register all 16 images yet triangulate very few points (CI
    # has seen ~80), where most seeds give 200-300. Insist on a substantive
    # point cloud (well above the test's >= 150 floor, leaving margin for the
    # trailing camera-coincident point drop) and retry with seeds 42, 43, ...
    # for it, keeping the densest complete attempt.
    max_attempts = 10
    sfmr_path = build_cluster_reconstruction(
        workspace_dir,
        image_paths,
        output_sfm_file,
        incremental=False,
        random_seed=42,
        expected_image_count=expected_count,
        min_point_count=200,
        max_attempts=max_attempts,
    )

    recon = SfmrReconstruction.load(sfmr_path)
    if recon.image_count != expected_count:
        raise RuntimeError(
            f"kerry_park global solve registered {recon.image_count}/"
            f"{expected_count} images (all {expected_count} required)."
        )
    if recon.point_count < 150:
        raise RuntimeError(
            f"kerry_park global solve triangulated only {recon.point_count} "
            f"points after {max_attempts} attempts (>= 150 required); the back-to-back "
            f"fisheye geometry produced a degenerate, near-empty reconstruction."
        )
    return sfmr_path


@pytest.fixture(scope="session")
def kerry_park_camrig_workspace_once(tmp_path_factory) -> Path:
    """Session-scoped: build a .sfmr reconstruction from the kerry_park rig,
    with the rig described by a multi-sensor ``kerry_park.camrig``, beside
    single images.

    The rig images are the 8-frame prefix of both lenses (16 images). The next
    ``KERRY_PARK_SOLO_FRAME_COUNT`` frames of the left lens are moved to
    ``solo/``, where no sensor pattern of the rig matches them, under a
    single-sensor ``solo/solo.camrig`` holding the left lens's camera, so the
    solve mixes rig frames with frames of single images.

    Unlike :func:`kerry_park_solve_once`, this fixture solves
    straight from the images through the ``_setup_for_sfm`` rig-aware path
    (``run_global_sfm(matching_mode="cluster")``), which sets up the multi-sensor
    ``.camrig`` and then runs the background-floor cluster matcher with the same
    same-frame exclusion the exhaustive path uses. The back-to-back fisheye
    geometry makes same-frame matches spurious; dropping those same-frame pairs is
    what lets the faster cluster matcher replace exhaustive here without
    degenerating the solve, while retaining coverage of the from-images rig-aware
    solve path.
    """
    from sfmtool.fileio import read_camrig, write_camrig

    workspace_dir = tmp_path_factory.mktemp("kerry_park_camrig_sfmr")
    _copy_kerry_park_into(workspace_dir)
    init_workspace(workspace_dir, feature_tool="sfmtool", max_num_features=2000)

    image_paths: list[Path] = []
    for sensor in KERRY_PARK_SENSORS:
        frames = sorted((workspace_dir / sensor).glob("frame_*.jpg"))
        image_paths.extend(frames[:KERRY_PARK_PREFIX_FRAME_COUNT])

    solo_dir = workspace_dir / "solo"
    solo_dir.mkdir()
    first = KERRY_PARK_PREFIX_FRAME_COUNT + 1
    for n in range(first, first + KERRY_PARK_SOLO_FRAME_COUNT):
        name = f"frame_{n:02d}.jpg"
        (workspace_dir / KERRY_PARK_SENSORS[0] / name).rename(solo_dir / name)
        image_paths.append(solo_dir / name)
    rig = read_camrig(str(workspace_dir / "kerry_park.camrig"))
    write_camrig(
        path=str(solo_dir / "solo.camrig"),
        name="solo",
        rig_type="generic",
        cameras=[rig["cameras"][rig["camera_indexes"][0]]],
        sensor_image_patterns=["frame_%02d.jpg"],
        camera_indexes=[0],
        quaternions_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        translations_xyz=np.zeros((1, 3)),
    )

    output_sfm_file = workspace_dir / "kerry_park.sfmr"
    colmap_dir = workspace_dir / "colmap"
    expected_count = (
        len(KERRY_PARK_SENSORS) * KERRY_PARK_PREFIX_FRAME_COUNT
        + KERRY_PARK_SOLO_FRAME_COUNT
    )

    # For some seeds the back-to-back fisheye geometry yields a degenerate solve
    # — all frames register but few/no points triangulate (``run_global_sfm``
    # raises "No 3D points found" in the extreme). Retry with seeds 42, 43, ...,
    # keeping the densest complete result and holding out for a substantive
    # point cloud, rather than flaking the suite.
    max_attempts = 10

    def _attempt(seed: int) -> Path:
        _solve_in_child(
            "global",
            image_paths,
            workspace_dir,
            colmap_dir,
            output_sfm_file=output_sfm_file,
            random_seed=seed,
            matching_mode="cluster",
        )
        # The primary reconstruction claims the requested output path.
        return output_sfm_file

    best_stash, best_points, _accepted = _solve_with_retries(
        _attempt,
        colmap_dir=colmap_dir,
        output_sfm_file=output_sfm_file,
        stash_path=output_sfm_file.with_name("_best_camrig.sfmr"),
        max_attempts=max_attempts,
        # An incomplete solve is not worth keeping at all here; among the
        # complete ones, the densest wins.
        rank=lambda recon: (
            recon.point_count if recon.image_count == expected_count else None
        ),
        accept=lambda recon: (
            recon.image_count == expected_count and recon.point_count >= 200
        ),
    )

    if best_stash is None:
        raise RuntimeError(
            f"kerry_park .camrig global solve produced no complete reconstruction "
            f"in {max_attempts} attempts (all {expected_count} images required)."
        )
    if best_points < 150:
        raise RuntimeError(
            f"kerry_park .camrig global solve triangulated only {best_points} "
            f"points in {max_attempts} attempts (>= 150 required); the back-to-back "
            f"fisheye geometry produced a degenerate, near-empty reconstruction."
        )
    _canonicalize_best(best_stash, output_sfm_file)
    return output_sfm_file


@pytest.fixture
def kerry_park_camrig_workspace(
    kerry_park_camrig_workspace_once: Path, tmp_path_factory
) -> Path:
    """Per-test isolation of the kerry_park ``.camrig`` .sfmr reconstruction."""
    source_workspace_dir = kerry_park_camrig_workspace_once.parent
    workspace_dir = tmp_path_factory.mktemp("kerry_park_camrig_sfmr")
    shutil.copytree(source_workspace_dir, workspace_dir, dirs_exist_ok=True)
    return workspace_dir / kerry_park_camrig_workspace_once.name
