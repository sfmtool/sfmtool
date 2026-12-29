# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The exception each format error raises, for each file format.

The `.sfmr`, `.sift`, `.matches`, `.camrig` and `.sfmr-patch.json` bindings
map their errors through one table (`crates/sfmtool-py/src/format_errors.rs`): an I/O failure is
an `OSError` of the subclass for its kind, a file that cannot be parsed is an
`OSError`, data a writer was handed that breaks a rule of the format is a
`ValueError`, and a `.sfmr` that holds something this build cannot apply is a
`ValueError`. These tests trigger each variant through each format's readers
(`SiftFile` and `MatchesFile` among them), verifier and writers (`write_sift`,
`SiftWriteQueue`, `write_matches`, `write_clusters_matches`, `write_sfmr`,
`write_camrig`), through `SfmrReconstruction`'s `load`, `from_data` and
`save`, through `SphericalTileRig`'s `.camrig` reader and writer, through
the `.sift` reads of `bench.NearbyTrackSources`, and through the patch file's
readers, verifier and writer and `bench.save_point_patch` and
`bench.load_patch`. The `.kdf` cases are in
`spatial/test_kdf_rust_bindings.py`, but for the test that every error about a
damaged file names it, which covers all six formats here.
"""

import json
import shutil
import zipfile
from compression import zstd

import numpy as np
import pytest

from sfmtool.fileio import (
    read_camrig,
    read_camrig_metadata,
    read_kdf,
    read_kdf_metadata,
    read_matches,
    read_matches_metadata,
    read_sfmr,
    read_sfmr_content_hash,
    read_sfmr_metadata,
    read_sift,
    read_sift_metadata,
    read_sift_partial,
    read_sfmr_patch,
    read_sfmr_patch_metadata,
    verify_camrig,
    verify_kdf,
    verify_matches,
    verify_sfmr,
    verify_sift,
    verify_sfmr_patch,
    write_camrig,
    write_clusters_matches,
    write_matches,
    write_sfmr,
    write_sift,
    write_sfmr_patch,
    MatchesFile,
    SiftFile,
    SiftWriteQueue,
)
from sfmtool import bench
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.spatial import LazyKdForest
from sfmtool.spherical import SphericalTileRig

from tests.rust_bindings.fileio.test_matches_file_rust_bindings import _pairwise_dict
from tests.rust_bindings.fileio.test_write_clusters_matches_rust_bindings import (
    _clusters_kwargs,
)
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

_SFMR = SEOUL_BULL_GROUND_TRUTH


def _sfmr_dict() -> dict:
    """The ground truth's dict."""
    return read_sfmr(str(_SFMR))


_CAMERA = {
    "model": "PINHOLE",
    "width": 10,
    "height": 10,
    "parameters": {
        "focal_length_x": 5.0,
        "focal_length_y": 5.0,
        "principal_point_x": 5.0,
        "principal_point_y": 5.0,
    },
}


def _sift_dict(n=10):
    rng = np.random.default_rng(0)
    return {
        "feature_tool_metadata": {
            "feature_tool": "pytest",
            "feature_type": "sift",
            "feature_options": {"image_to_gray": {"formula": "G"}},
        },
        "metadata": {
            "version": 2,
            "image_name": "t.jpg",
            "image_file_xxh128": "a" * 32,
            "image_file_size": 1,
            "image_width": 100,
            "image_height": 100,
            "feature_count": n,
            "sharpness": 0.0,
            "gradient_structure_tensor_xx_yy_xy": [0.0, 0.0, 0.0],
        },
        "positions_xy": rng.random((n, 2), dtype=np.float32),
        "affine_shapes": rng.random((n, 2, 2), dtype=np.float32),
        "descriptors": rng.integers(0, 255, (n, 128), dtype=np.uint8),
        "thumbnail_y_x_rgb": rng.integers(0, 255, (128, 128, 3), dtype=np.uint8),
    }


def _write_camrig(path, cameras=(_CAMERA,)):
    write_camrig(
        str(path),
        "rig",
        "generic",
        list(cameras),
        [],
        [0],
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.zeros((1, 3)),
    )


def _make_file(fmt, tmp_path):
    """A valid file of format `fmt` in `tmp_path`."""
    path = tmp_path / f"valid.{fmt}"
    if fmt == "sfmr":
        shutil.copy(_SFMR, path)
    elif fmt == "sift":
        write_sift(str(path), _sift_dict(), 3)
    elif fmt == "matches":
        write_matches(str(path), _pairwise_dict())
    else:
        _write_camrig(path)
    return path


def _rewrite_metadata(path, out, edit):
    """Copy `path` to `out` with `metadata.json.zst` replaced by `edit(bytes)`."""
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "metadata.json.zst":
                data = zstd.compress(edit(zstd.decompress(data)))
            dst.writestr(info, data)
    return out


def _bump_json(field, value):
    def edit(raw):
        metadata = json.loads(raw)
        metadata[field] = value
        return json.dumps(metadata).encode()

    return edit


# Each format's readers and its verifier. A verifier reports a damaged file in
# its result where it can, so it is only checked for the failures it raises on.
_READERS = {
    "sfmr": [read_sfmr, read_sfmr_metadata, read_sfmr_content_hash],
    "sift": [
        read_sift,
        read_sift_metadata,
        lambda p: read_sift_partial(p, 1),
        SiftFile,
    ],
    "matches": [read_matches, read_matches_metadata, MatchesFile],
    "camrig": [read_camrig, read_camrig_metadata],
}
_VERIFIERS = {
    "sfmr": verify_sfmr,
    "sift": verify_sift,
    "matches": verify_matches,
    "camrig": verify_camrig,
}
# A metadata edit the full reader refuses as `InvalidFormat` or `ShapeMismatch`.
_INVALID_METADATA = {
    "sfmr": _bump_json("version", 999),
    "sift": _bump_json("version", 999),
    "matches": _bump_json("version", 999),
    "camrig": _bump_json("camera_count", 3),
}
_FORMATS = sorted(_READERS)
# What creating a file under a path whose parent is a file raises: the
# operating system names it NotADirectoryError on Linux and macOS and
# FileNotFoundError ("path not found") on Windows. Either is the OSError
# subclass for the kind, which a plain OSError is not.
_NO_DIRECTORY = (NotADirectoryError, FileNotFoundError)


@pytest.mark.parametrize("fmt", _FORMATS)
def test_a_missing_file_is_a_file_not_found_error(fmt, tmp_path):
    missing = str(tmp_path / f"missing.{fmt}")
    for call in [*_READERS[fmt], _VERIFIERS[fmt]]:
        with pytest.raises(FileNotFoundError, match="missing"):
            call(missing)


@pytest.mark.parametrize("fmt", _FORMATS)
def test_a_file_that_is_not_a_zip_is_an_os_error(fmt, tmp_path):
    junk = tmp_path / f"junk.{fmt}"
    junk.write_bytes(b"definitely not a zip archive")
    for call in [*_READERS[fmt], _VERIFIERS[fmt]]:
        with pytest.raises(OSError, match="ZIP error") as info:
            call(str(junk))
        assert type(info.value) is OSError


@pytest.mark.parametrize("fmt", _FORMATS)
def test_metadata_that_is_not_json_is_an_os_error(fmt, tmp_path):
    bad = _rewrite_metadata(
        _make_file(fmt, tmp_path), tmp_path / f"bad.{fmt}", lambda _: b"{not json"
    )
    for call in _READERS[fmt]:
        if call is read_sfmr_content_hash:
            continue  # reads only content_hash.json.zst
        with pytest.raises(OSError, match="JSON error") as info:
            call(str(bad))
        assert type(info.value) is OSError


@pytest.mark.parametrize("fmt", _FORMATS)
def test_a_file_that_breaks_a_format_rule_is_an_os_error(fmt, tmp_path):
    bad = _rewrite_metadata(
        _make_file(fmt, tmp_path), tmp_path / f"bad.{fmt}", _INVALID_METADATA[fmt]
    )
    full_reader = _READERS[fmt][0]
    with pytest.raises(OSError, match="Invalid format|Shape mismatch") as info:
        full_reader(str(bad))
    assert type(info.value) is OSError


def _zip_of(path, entries):
    """Write a ZIP archive holding `entries`, name to stored bytes."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, stored in entries.items():
            archive.writestr(name, stored)


def _cut_short(path):
    _zip_of(path, {"metadata.json.zst": zstd.compress(b"{}")})
    path.write_bytes(path.read_bytes()[:-10])


# Ways a file can be damaged, each written at the path it is given.
_DAMAGE = {
    "absent": lambda path: None,
    "empty": lambda path: path.write_bytes(b""),
    "not an archive": lambda path: path.write_bytes(b"definitely not a zip archive"),
    "cut short": _cut_short,
    "no metadata": lambda path: _zip_of(path, {"other": b""}),
    "metadata that is not JSON": lambda path: _zip_of(
        path, {"metadata.json.zst": zstd.compress(b"{not json")}
    ),
    "metadata that does not decompress": lambda path: _zip_of(
        path, {"metadata.json.zst": b"not zstd"}
    ),
    "an empty JSON object": lambda path: path.write_bytes(b"{}"),
}
_NAMING_READERS = {
    **_READERS,
    "sfmr": [*_READERS["sfmr"], SfmrReconstruction.load],
    "camrig": [*_READERS["camrig"], SphericalTileRig.read_camrig],
    "kdf": [read_kdf, read_kdf_metadata, LazyKdForest],
    "sfmr-patch.json": [
        read_sfmr_patch,
        read_sfmr_patch_metadata,
        lambda path: bench.load_patch(
            EditedReconstruction(SfmrReconstruction.load(str(_SFMR))), path
        ),
    ],
}


@pytest.mark.parametrize("damage", _DAMAGE)
@pytest.mark.parametrize("fmt", sorted(_NAMING_READERS))
def test_an_error_about_a_damaged_file_names_it_once(fmt, damage, tmp_path):
    path = tmp_path / f"damaged.{fmt}"
    _DAMAGE[damage](path)
    calls = [*_NAMING_READERS[fmt]]
    if fmt == "sfmr-patch.json":
        # Its verifier reports a text that breaks the format in its result.
        if damage == "absent":
            calls.append(verify_sfmr_patch)
    # The `.kdf` verifier reports a missing entry in its result.
    elif (fmt, damage) != ("kdf", "no metadata"):
        calls.append({**_VERIFIERS, "kdf": verify_kdf}[fmt])
    for call in calls:
        with pytest.raises(OSError) as info:
            call(str(path))
        assert str(info.value).count(str(path)) == 1, (call, str(info.value))


def test_a_reconstruction_that_finds_no_workspace_names_its_file_once(tmp_path):
    path = tmp_path / "alone.sfmr"
    shutil.copy(_SFMR, path)
    with pytest.raises(OSError, match="Could not resolve workspace directory") as info:
        SfmrReconstruction.load(str(path))
    assert str(info.value).count(str(path)) == 1, str(info.value)


def test_a_camrig_that_is_no_tile_rig_is_a_value_error_naming_it(tmp_path):
    path = tmp_path / "other.camrig"
    _write_camrig(path)
    with pytest.raises(ValueError, match="rig_type is ") as info:
        SphericalTileRig.read_camrig(str(path))
    assert str(info.value).count(str(path)) == 1, str(info.value)


def test_data_a_writer_cannot_store_is_a_value_error(tmp_path):
    # Shape mismatch: three descriptors for ten features.
    sift = _sift_dict()
    sift["descriptors"] = sift["descriptors"][:3]
    with pytest.raises(ValueError, match="Shape mismatch"):
        write_sift(str(tmp_path / "bad.sift"), sift, 3)

    # The batch writer checks the data in submit and raises the same
    # exception there, before anything is spawned.
    queue = SiftWriteQueue()
    with pytest.raises(ValueError, match="Shape mismatch"):
        queue.submit(str(tmp_path / "queued.sift"), sift)
    assert queue.pending_count == 0

    # Invalid metadata: `feature_options` that is not a JSON object, and a
    # metadata key the format does not define.
    sift = _sift_dict()
    sift["feature_tool_metadata"]["feature_options"] = []
    with pytest.raises(ValueError, match="Invalid metadata"):
        write_sift(str(tmp_path / "bad.sift"), sift, 3)
    sift = _sift_dict()
    sift["metadata"]["extra_field"] = 1
    with pytest.raises(ValueError, match="Invalid metadata"):
        SiftWriteQueue().submit(str(tmp_path / "bad.sift"), sift)

    # Invalid format: a `.sift` version this build does not write.
    sift = _sift_dict()
    sift["metadata"]["version"] = 999
    with pytest.raises(ValueError, match="Invalid format"):
        write_sift(str(tmp_path / "bad.sift"), sift, 3)
    assert not (tmp_path / "bad.sift").exists()

    # Invalid format: a rig with no cameras.
    with pytest.raises(ValueError, match="Invalid format"):
        _write_camrig(tmp_path / "bad.camrig", cameras=())

    # Shape mismatch: a match count the match table does not hold.
    matches = _pairwise_dict()
    matches["metadata"]["match_count"] = 7
    with pytest.raises(ValueError, match="Shape mismatch"):
        write_matches(str(tmp_path / "bad.matches"), matches)

    # Invalid format: a cluster member past its image's feature count.
    clusters = _clusters_kwargs()
    clusters["member_features"][1] = 150
    with pytest.raises(ValueError, match="Invalid format"):
        write_clusters_matches(tmp_path / "bad_clusters.matches", **clusters)

    # Shape mismatch: a points table shorter than its metadata says.
    sfmr = _sfmr_dict()
    sfmr["metadata"]["point_count"] += 1
    with pytest.raises(ValueError, match="Shape mismatch"):
        write_sfmr(str(tmp_path / "bad.sfmr"), sfmr, skip_recompute_depth_stats=True)


def test_a_write_the_filesystem_refuses_is_an_os_error(tmp_path):
    # The parent of each output path is a file, so creating the output, or
    # the parent directory for writers that create it, fails.
    parent = tmp_path / "a_file"
    parent.write_bytes(b"")
    with pytest.raises(_NO_DIRECTORY):
        write_sift(str(parent / "out.sift"), _sift_dict(), 3)
    with pytest.raises(_NO_DIRECTORY):
        _write_camrig(parent / "out.camrig")
    with pytest.raises(FileExistsError):
        write_matches(str(parent / "out.matches"), _pairwise_dict())
    with pytest.raises(FileExistsError):
        write_clusters_matches(parent / "out_clusters.matches", **_clusters_kwargs())
    with pytest.raises(FileExistsError):
        write_sfmr(
            str(parent / "out.sfmr"),
            _sfmr_dict(),
            skip_recompute_depth_stats=True,
        )

    # The batch writer raises the failed save's error from the wait for it.
    queue = SiftWriteQueue()
    queue.submit(str(parent / "queued.sift"), _sift_dict())
    with pytest.raises(_NO_DIRECTORY):
        queue.join()


def test_a_sift_file_whose_columns_cannot_be_read_is_an_os_error(tmp_path):
    # The metadata reads, so the file opens, but its feature count names
    # column entries the archive does not hold, so the first column read
    # fails.
    bad = _rewrite_metadata(
        _make_file("sift", tmp_path),
        tmp_path / "bad.sift",
        _bump_json("feature_count", 11),
    )
    sift = SiftFile(str(bad))
    for read in [sift.read_positions, lambda: sift.read_descriptors(count=1)]:
        with pytest.raises(OSError) as info:
            read()
        assert type(info.value) is OSError


def test_a_missing_reconstruction_is_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        SfmrReconstruction.load(str(tmp_path / "missing.sfmr"))


def test_rolling_shutter_rates_on_another_model_break_a_format_rule(tmp_path):
    # The format defines rolling-shutter rates on SFMTOOL_PINHOLE alone, so
    # non-zero rates on the ground truth's SIMPLE_RADIAL camera break one of
    # its rules: data a writer cannot store is a `ValueError`, and a file
    # that holds them is an `OSError`, as for any other broken rule.
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    data = _sfmr_dict()
    assert {camera.model for camera in data["cameras"]} == {"SIMPLE_RADIAL"}
    image_count = len(data["image_names"])
    data["per_image_adjustments"] = [["rolling_shutter"] for _ in data["cameras"]]
    data["rolling_shutter_scanlines"] = ["ROWS"] * len(data["cameras"])
    data["rolling_shutter_rates_xyz"] = np.full((image_count, 3), 1e-3)
    message = "only an SFMTOOL_PINHOLE camera's images may carry non-zero"
    with pytest.raises(ValueError, match=message) as info:
        write_sfmr(
            str(tmp_path / "rolling.sfmr"), data, skip_recompute_depth_stats=True
        )
    assert type(info.value) is ValueError
    with pytest.raises(ValueError, match=message):
        SfmrReconstruction.from_data(tmp_path, data)

    # Zero rates there are no rolling shutter and are written; the same file
    # with non-zero rates put into its column is refused when read.
    data["rolling_shutter_rates_xyz"] = np.zeros((image_count, 3))
    good = tmp_path / "zero.sfmr"
    write_sfmr(str(good), data, skip_recompute_depth_stats=True)
    bad = tmp_path / "rates.sfmr"
    rates = np.full((image_count, 3), 1e-3, dtype="<f8").tobytes()
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(bad, "w") as dst:
        for entry in src.infolist():
            raw = src.read(entry)
            if entry.filename.startswith("images/rolling_shutter_rates_xyz."):
                raw = zstd.compress(rates)
            dst.writestr(entry, raw)
    with pytest.raises(OSError, match=message) as info:
        read_sfmr(str(bad))
    assert type(info.value) is OSError


def test_a_save_the_filesystem_refuses_is_an_os_error(tmp_path):
    parent = tmp_path / "a_file"
    parent.write_bytes(b"")
    recon = SfmrReconstruction.load(str(_SFMR))
    with pytest.raises(FileExistsError):
        recon.save(str(parent / "out.sfmr"))


def test_a_tile_rig_camrig_error_goes_through_the_table(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        SphericalTileRig.read_camrig(str(tmp_path / "missing.camrig"))
    junk = tmp_path / "junk.camrig"
    junk.write_bytes(b"definitely not a zip archive")
    with pytest.raises(OSError, match="ZIP error") as info:
        SphericalTileRig.read_camrig(str(junk))
    assert type(info.value) is OSError

    parent = tmp_path / "a_file"
    parent.write_bytes(b"")
    rig = SphericalTileRig(n=20, arc_per_pixel=2 * np.pi / 128, seed=1)
    with pytest.raises(_NO_DIRECTORY):
        rig.write_camrig(str(parent / "out.camrig"))


def test_a_missing_sift_for_the_nearby_sources_is_a_file_not_found_error(tmp_path):
    edited = EditedReconstruction(SfmrReconstruction.load(str(_SFMR)))
    missing = tmp_path / "missing.sift"
    with pytest.raises(FileNotFoundError, match="missing.sift"):
        bench.NearbyTrackSources(edited, sift=[str(missing)] * edited.image_count)


def test_a_patch_file_error_goes_through_the_table(tmp_path):
    """A `.sfmr-patch.json` file is one JSON text, not a ZIP archive, so it
    has no ZIP error; its other variants raise as the archive formats' do,
    through its readers, its verifier, its writer and `bench.save_point_patch`
    and `bench.load_patch`.
    """
    recon = SfmrReconstruction.load(str(_SFMR))
    edited = EditedReconstruction(recon)
    good = tmp_path / "good.sfmr-patch.json"
    bench.save_point_patch(edited, 0, str(good))
    readers = [
        read_sfmr_patch,
        read_sfmr_patch_metadata,
        lambda path: bench.load_patch(edited, path),
    ]

    missing = str(tmp_path / "missing.sfmr-patch.json")
    for call in [*readers, verify_sfmr_patch]:
        with pytest.raises(FileNotFoundError, match="missing"):
            call(missing)

    junk = tmp_path / "junk.sfmr-patch.json"
    junk.write_text("{not json")
    for call in readers:
        with pytest.raises(OSError, match="JSON error") as info:
            call(str(junk))
        assert type(info.value) is OSError

    value = json.loads(good.read_text())
    value["reference_observation"] = 99
    bad = tmp_path / "bad.sfmr-patch.json"
    bad.write_text(json.dumps(value))
    for call in readers:
        with pytest.raises(OSError, match="Invalid format") as info:
            call(str(bad))
        assert type(info.value) is OSError

    data = read_sfmr_patch(str(good))
    data["reference_observation"] = 99
    with pytest.raises(ValueError, match="Invalid format"):
        write_sfmr_patch(str(tmp_path / "never.sfmr-patch.json"), data)

    parent = tmp_path / "a_file"
    parent.write_bytes(b"")
    out = str(parent / "out.sfmr-patch.json")
    for write in [
        lambda: write_sfmr_patch(out, read_sfmr_patch(str(good))),
        lambda: bench.save_point_patch(edited, 0, out),
    ]:
        with pytest.raises(_NO_DIRECTORY) as info:
            write()
        assert str(info.value).count(out) == 1, str(info.value)
