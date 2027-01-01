# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The parent of each patch, `patch_parent_point_indexes`, through the
bindings: the file dicts, the getter and `clone_with_changes`, an overlay's
edits, `sfm inspect` and `sfm ws upgrade`."""

import json
import shutil
import zipfile
from compression import zstd
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_sfmr, verify_sfmr, write_sfmr
from sfmtool.patches import PatchCloud
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction

_NONE = 0xFFFFFFFF
_KEY = "patch_parent_point_indexes"


def _chain(point_count: int) -> np.ndarray:
    """Points 1, 2 and 3 each a part of the one before, and no other link."""
    parents = np.full(point_count, _NONE, dtype=np.uint32)
    parents[1:4] = [0, 1, 2]
    return parents


@pytest.fixture
def source(seoul_bull_ground_truth_sfmr, tmp_path) -> Path:
    """The ground truth in a workspace of the test's own."""
    marker = seoul_bull_ground_truth_sfmr.parent / ".sfm-workspace.json"
    shutil.copy(marker, tmp_path / marker.name)
    return Path(shutil.copy(seoul_bull_ground_truth_sfmr, tmp_path / "source.sfmr"))


@pytest.fixture
def linked(source) -> SfmrReconstruction:
    """The ground truth with the links of `_chain`."""
    recon = SfmrReconstruction.load(source)
    assert read_sfmr(source)["patch_u_halfvec_xyz"][:4].any(axis=1).all()
    return recon.clone_with_changes(**{_KEY: _chain(recon.point_count)})


def test_the_column_goes_through_a_file_and_the_file_dicts(linked, source, tmp_path):
    parents = _chain(linked.point_count)
    path = tmp_path / "linked.sfmr"
    linked.save(path)
    assert verify_sfmr(path) == (True, [])
    data = read_sfmr(path)
    assert data[_KEY].dtype == np.uint32
    np.testing.assert_array_equal(data[_KEY], parents)
    np.testing.assert_array_equal(
        SfmrReconstruction.load(path).patch_parent_point_indexes, parents
    )

    out = tmp_path / "dict.sfmr"
    write_sfmr(out, data)
    np.testing.assert_array_equal(read_sfmr(out)[_KEY], parents)
    # A dict with the frame and no column, or `None`, has no links.
    for without in (
        {k: v for k, v in data.items() if k != _KEY},
        {**data, _KEY: None},
    ):
        write_sfmr(out, without)
        assert (read_sfmr(out)[_KEY] == _NONE).all()

    parents[0] = 3
    with pytest.raises(ValueError, match="its own ancestor"):
        write_sfmr(out, {**data, _KEY: parents})
    with pytest.raises(TypeError, match=_KEY):
        write_sfmr(out, {**data, _KEY: parents.astype(np.int64)})


def test_clone_with_changes_sets_checks_and_carries_the_links(linked):
    parents = _chain(linked.point_count)
    n = linked.point_count
    np.testing.assert_array_equal(linked.patch_parent_point_indexes, parents)

    for bad, message in [
        ({1: n}, "nor the index of one of the"),
        ({0: 3}, "its own ancestor"),
        ({4: 4}, "its own ancestor"),
    ]:
        wrong = parents.copy()
        for row, parent in bad.items():
            wrong[row] = parent
        with pytest.raises(ValueError, match=message):
            linked.clone_with_changes(**{_KEY: wrong})
    with pytest.raises(ValueError, match="patch_parent_point_indexes len"):
        linked.clone_with_changes(**{_KEY: parents[:-1]})
    with pytest.raises(ValueError, match="rather than None"):
        linked.clone_with_changes(**{_KEY: None})

    # The same points keep their links; a shorter value keeps those of the
    # points it names, and has none where it names none.
    moved = linked.clone_with_changes(positions=linked.positions_xyzw + [0, 0, 0.5, 0])
    np.testing.assert_array_equal(moved.patch_parent_point_indexes, parents)
    kept = linked.filter_points_by_mask(np.isin(np.arange(n), [0, 2, 3]))
    assert kept.patch_parent_point_indexes.tolist() == [_NONE, 0, 1]

    # The same three points, in another order.
    sources = np.array([3, 0, 2], dtype=np.int64)
    cloud = PatchCloud.from_reconstruction(
        kept, normal="mean_viewing", extent="fixed", extent_value=0.05
    )
    shorter = dict(
        positions=linked.positions_xyzw[sources],
        colors=linked.colors[sources],
        patches=cloud,
        patch_bitmaps=None,
        track_image_indexes=np.zeros(3, dtype=np.uint32),
        track_feature_indexes=np.zeros(3, dtype=np.uint32),
        track_point_indexes=np.arange(3, dtype=np.uint32),
        keypoints_xy=np.ones((3, 2), dtype=np.float32),
    )
    named = linked.clone_with_changes(source_point_indexes=sources, **shorter)
    assert named.patch_parent_point_indexes.tolist() == [2, _NONE, 1]
    unnamed = linked.clone_with_changes(**shorter)
    assert unnamed.patch_parent_point_indexes.tolist() == [_NONE] * 3


def test_the_column_comes_and_goes_with_the_patch_frame(seoul_bull_sfmr_only):
    """A `sift_files` value has none until it is given a patch frame, and has
    none once the frame is dropped."""
    bare = SfmrReconstruction.load(seoul_bull_sfmr_only)
    assert bare.feature_source == "sift_files"
    assert bare.patch_parent_point_indexes is None
    assert read_sfmr(seoul_bull_sfmr_only)[_KEY] is None
    none = np.full(bare.point_count, _NONE, dtype=np.uint32)
    with pytest.raises(ValueError, match="requires patch frames"):
        bare.clone_with_changes(**{_KEY: none})

    cloud = PatchCloud.from_reconstruction(
        bare, normal="mean_viewing", extent="fixed", extent_value=0.05
    )
    framed = bare.clone_with_changes(patches=cloud)
    np.testing.assert_array_equal(framed.patch_parent_point_indexes, none)
    out = seoul_bull_sfmr_only.parent / "framed.sfmr"
    framed.save(out)
    data = read_sfmr(out)
    assert data["metadata"]["feature_source"] == "sift_files"
    np.testing.assert_array_equal(data[_KEY], none)

    assert framed.clone_with_changes(patches=None).patch_parent_point_indexes is None


def test_an_overlay_moves_the_links_with_its_points(linked):
    edited = EditedReconstruction(linked)
    edited.delete_point(1)
    edited.replace_point(2, edited.point(2))
    value, _, _ = edited.materialize()
    assert value.patch_parent_point_indexes[:3].tolist() == [_NONE, 0, 1]
    assert (value.patch_parent_point_indexes[3:] == _NONE).all()


def test_inspect_counts_the_patches_with_a_parent(linked, source, tmp_path):
    path = tmp_path / "linked.sfmr"
    linked.save(path)
    for args in ([], ["--verbose"]):
        for file, count in ((path, "3"), (source, None)):
            result = CliRunner().invoke(main, ["inspect", *args, str(file)])
            assert result.exit_code == 0, result.output
            rows = [
                line.split()[-1]
                for line in result.output.splitlines()
                if "Patches with a parent" in line
            ]
            assert rows == ([count] if count else [])


def test_ws_upgrade_gives_a_version_22_file_the_column(linked, tmp_path, source):
    """A version 22 file reads with no links, and `sfm ws upgrade` writes it
    at version 23 with the column."""
    source.unlink()
    path = tmp_path / "old.sfmr"
    linked.save(path)
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    (name,) = [n for n in entries if n.startswith(f"points3d/{_KEY}.")]
    del entries[name]
    metadata = json.loads(zstd.decompress(entries["metadata.json.zst"]))
    metadata["version"] = 22
    entries["metadata.json.zst"] = zstd.compress(json.dumps(metadata).encode())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for entry, raw in entries.items():
            archive.writestr(entry, raw)
    assert (read_sfmr(path)[_KEY] == _NONE).all()

    result = CliRunner().invoke(main, ["ws", "upgrade", str(tmp_path)], input="y\n")
    assert result.exit_code == 0, result.output
    data = read_sfmr(path)
    assert data["metadata"]["version"] == 23
    assert (data[_KEY] == _NONE).all()
    assert verify_sfmr(path) == (True, [])
    with zipfile.ZipFile(path) as archive:
        assert name in archive.namelist()
