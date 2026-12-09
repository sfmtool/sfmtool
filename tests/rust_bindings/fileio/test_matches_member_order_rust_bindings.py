# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`MatchesFile.canonical_member_order` and `cluster_member_count_rank` against
the numpy rules they replace, on the cluster files of the seoul_bull
workspace."""

from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import MatchesFile, read_matches, write_matches

ABSENT = np.iinfo(np.uint32).max


def _reference_member_order(
    cluster_starts, member_images, positions, reference_members
):
    """The numpy rule `canonical_member_order` reproduces: one `np.lexsort`
    over cluster, not-the-reference, image, x and y."""
    starts = np.asarray(cluster_starts, dtype=np.int64)
    n = int(starts[-1]) if len(starts) else 0
    cl = np.repeat(np.arange(len(starts) - 1, dtype=np.int64), np.diff(starts))
    img = np.asarray(member_images, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64).reshape(n, 2)
    refs = np.asarray(reference_members, dtype=np.int64)
    refs = refs[(refs >= 0) & (refs < n)]
    not_ref = np.ones(n, bool)
    not_ref[refs] = False
    return np.lexsort((pos[:, 1], pos[:, 0], img, not_ref, cl))


def _reference_member_count_rank(cluster_starts):
    """The numpy rule `cluster_member_count_rank` reproduces: member count
    descending, cluster index ascending among equal counts."""
    sizes = np.diff(np.asarray(cluster_starts, dtype=np.int64))
    n = len(sizes)
    order = np.lexsort((np.arange(n), -sizes))
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    return rank


def _assert_equals_reference(handle: MatchesFile) -> np.ndarray:
    """Assert both readings of `handle` equal the numpy rules exactly, dtype
    included, and return the member order."""
    references = (
        handle.reference_members
        if handle.has_cluster_patches
        else np.full(handle.cluster_count, ABSENT, dtype=np.uint32)
    )
    expected_order = _reference_member_order(
        handle.cluster_starts,
        handle.member_images,
        handle.member_positions(),
        references,
    )
    order = handle.canonical_member_order()
    assert order.dtype == expected_order.dtype == np.int64
    npt.assert_array_equal(order, expected_order)

    expected_rank = _reference_member_count_rank(handle.cluster_starts)
    rank = handle.cluster_member_count_rank()
    assert rank.dtype == expected_rank.dtype == np.int64
    npt.assert_array_equal(rank, expected_rank)
    return order


@pytest.fixture(scope="module")
def clusters_path(seoul_bull_workspace_once: Path) -> Path:
    """The clusters file `sfm match --cluster` wrote in the session's
    seoul_bull workspace. Read, never written."""
    return seoul_bull_workspace_once.parent / "matches" / "recon-clusters.matches"


@pytest.fixture(scope="module")
def cluster_patches_path(clusters_path: Path, tmp_path_factory) -> Path:
    """`clusters_path` refined by `sfm cluster-patches`, so its clusters carry
    reference members and member statuses."""
    out = tmp_path_factory.mktemp("member_order") / "cluster-patches.matches"
    # --resolution 16 keeps the refinement cheap; the orders read only the
    # positions, the images and the reference members it writes.
    result = CliRunner().invoke(
        main,
        [
            "cluster-patches",
            "-i",
            str(clusters_path),
            "--resolution",
            "16",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    return out


def test_orders_equal_the_numpy_rules_on_cluster_patches(cluster_patches_path):
    mf = MatchesFile(cluster_patches_path)

    # The selection a consumer loads: reference and kept members.
    selection = mf.select_clusters(min_span=2)
    order = _assert_equals_reference(selection)
    # The reference is first in every cluster, and it is not first in the
    # file's own order everywhere, so an identity permutation would fail.
    starts = np.asarray(selection.cluster_starts)[:-1]
    npt.assert_array_equal(order[starts], selection.reference_members)
    assert (order != np.arange(len(order))).any()
    rank = selection.cluster_member_count_rank()
    npt.assert_array_equal(np.sort(rank), np.arange(selection.cluster_count))
    assert (rank != np.arange(len(rank))).any()

    # Every status: the members the refinement rejected are rows too. (The
    # matcher puts one member per image in a cluster, so the position keys
    # decide nothing here; the ties test below is where they do.)
    everything = mf.select_clusters(accepted_statuses=list(range(7)))
    assert everything.member_count > selection.member_count
    _assert_equals_reference(everything)

    # An image restriction drops some references, whose clusters then order
    # by image and position alone.
    restricted = mf.select_clusters(restrict_images=mf.image_names[::2])
    assert (np.asarray(restricted.reference_members) == ABSENT).any()
    assert (np.asarray(restricted.reference_members) != ABSENT).any()
    _assert_equals_reference(restricted)

    # The file itself, unrefinable clusters included.
    _assert_equals_reference(mf)


def test_orders_equal_the_numpy_rules_on_ties_and_signed_zeros(clusters_path, tmp_path):
    """The matcher's file rewritten so that every key ties somewhere: three
    images, x on a 128 px lattice whose zeros alternate in sign, y on a 64 px
    lattice."""
    data = read_matches(clusters_path)
    assert not data["has_cluster_patches"]
    k = np.arange(len(data["member_images"]))
    data["member_images"] = (data["member_images"] // 6).astype(np.uint32)
    data["feature_counts"] = np.full_like(
        data["feature_counts"], data["feature_counts"].max()
    )
    positions = data["member_positions"].copy()
    x = np.round(positions[:, 0] / 128) * 128
    x[(x == 0) & (k % 2 == 1)] = -0.0
    positions[:, 0] = x
    positions[:, 1] = np.round(positions[:, 1] / 64) * 64
    data["member_positions"] = positions
    path = tmp_path / "ties.matches"
    write_matches(path, data)

    mf = MatchesFile(path)
    stored = np.asarray(mf.member_positions())
    assert np.signbit(stored[stored[:, 0] == 0, 0]).any()
    assert not np.signbit(stored[stored[:, 0] == 0, 0]).all()
    order = _assert_equals_reference(mf)
    # Rows equal on image, x and y exist inside one cluster, and they keep
    # file order.
    cluster = np.repeat(np.arange(mf.cluster_count), np.diff(mf.cluster_starts))
    keys = np.column_stack(
        [cluster, np.asarray(mf.member_images)[order], stored[order]]
    )
    tied = (keys[1:] == keys[:-1]).all(axis=1)
    assert tied.any()
    assert (order[1:][tied] > order[:-1][tied]).all()


def test_canonical_rows_do_not_depend_on_file_member_order(
    cluster_patches_path, tmp_path
):
    """Shuffling the members inside every cluster of the file leaves each
    member-parallel array, read in canonical order, unchanged."""
    data = read_matches(cluster_patches_path)
    starts = data["cluster_starts"].astype(np.int64)
    rng = np.random.default_rng(0)
    shuffle = np.concatenate(
        [lo + rng.permutation(hi - lo) for lo, hi in zip(starts[:-1], starts[1:])]
    )
    member_columns = [
        "member_images",
        "member_features",
        "member_positions",
        "member_affine_shapes",
        "member_status",
        "member_zncc",
        "member_shift_px",
        "member_consistency_residual",
    ]
    for name in member_columns:
        assert len(data[name]) == len(shuffle)
        data[name] = np.ascontiguousarray(data[name][shuffle])
    new_index = np.empty(len(shuffle), dtype=np.int64)
    new_index[shuffle] = np.arange(len(shuffle))
    references = data["reference_members"]
    present = references != ABSENT
    references = references.copy()
    references[present] = new_index[references[present]]
    data["reference_members"] = references
    path = tmp_path / "shuffled.matches"
    write_matches(path, data)

    original = MatchesFile(cluster_patches_path).select_clusters()
    shuffled = MatchesFile(path).select_clusters()
    # The two selections list their members differently.
    assert not np.array_equal(original.member_features, shuffled.member_features)
    order_a = original.canonical_member_order()
    order_b = shuffled.canonical_member_order()
    for read in (
        lambda h: h.member_images,
        lambda h: h.member_features,
        lambda h: h.member_positions(),
        lambda h: h.member_affine_shapes(),
        lambda h: h.member_status,
    ):
        npt.assert_array_equal(read(original)[order_a], read(shuffled)[order_b])
    npt.assert_array_equal(original.cluster_starts, shuffled.cluster_starts)
    npt.assert_array_equal(
        original.cluster_member_count_rank(), shuffled.cluster_member_count_rank()
    )


def test_orders_reject_a_pairwise_file(tmp_path):
    path = tmp_path / "pairwise.matches"
    write_matches(
        path,
        {
            "metadata": {
                "version": 4,
                "matching_method": "sequential",
                "matching_tool": "sfmtool",
                "matching_tool_version": "0.2",
                "matching_options": {},
                "workspace": {
                    "absolute_path": "/tmp/workspace",
                    "relative_path": "..",
                    "contents": {
                        "feature_tool": "sfmtool",
                        "feature_type": "sift",
                        "feature_options": {},
                        "feature_prefix_dir": "features/sift-sfmtool-abc123",
                    },
                },
                "timestamp": "2026-07-09T10:00:00Z",
                "image_count": 2,
                "image_pair_count": 1,
                "match_count": 1,
                "has_two_view_geometries": False,
            },
            "image_names": ["a.jpg", "b.jpg"],
            "feature_tool_hashes": [b"\x00" * 16] * 2,
            "sift_content_hashes": [b"\x01" * 16] * 2,
            "feature_counts": np.array([1, 1], dtype=np.uint32),
            "image_dims": np.array([[640, 480], [640, 480]], dtype=np.uint32),
            "image_index_pairs": np.array([[0, 1]], dtype=np.uint32),
            "match_counts": np.array([1], dtype=np.uint32),
            "match_feature_indexes": np.array([[0, 0]], dtype=np.uint32),
            "match_descriptor_distances": np.array([100.0], dtype=np.float32),
            "has_two_view_geometries": False,
        },
    )
    mf = MatchesFile(path)
    with pytest.raises(ValueError, match="canonical_member_order requires the cluster"):
        mf.canonical_member_order()
    with pytest.raises(
        ValueError, match="cluster_member_count_rank requires the cluster"
    ):
        mf.cluster_member_count_rank()
