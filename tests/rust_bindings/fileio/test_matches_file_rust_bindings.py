# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `MatchesFile` handle binding: single-parse array access,
file-level cluster selection (`select_clusters`), and `save` round-trips."""

import zipfile

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool.fileio import (
    MatchesFile,
    read_matches,
    verify_matches,
    write_clusters_matches,
    write_matches,
)

UNREFINABLE = np.iinfo(np.uint32).max


def _cluster_patch_dict() -> dict:
    """4 images, 3 clusters, 8 members.

    Cluster 0 = members 0..3 on images (0, 1, 2): reference 0, kept, kept.
    Cluster 1 = members 3..5 on images (1, 2): unrefinable.
    Cluster 2 = members 5..8 on images (2, 3, 0): reference 5, kept, kept.
    """
    # The backbone's geometry -- one position and one shape per member. This
    # fixture is a cluster-patches output, so the members the cascade measured
    # carry its answer; members 3 and 4 were never fitted and keep the
    # detections they came in with (distinct values, so a mix-up shows).
    statuses = np.array([0, 1, 1, 5, 5, 0, 1, 1], dtype=np.uint8)
    member_positions = np.array(
        [[10.0 + k, 20.0 + k] for k in range(8)], dtype=np.float32
    )
    member_affine_shapes = np.array(
        [[[1.1, 0.05], [0.02, 0.9]] for _ in range(8)], dtype=np.float32
    )
    # A cluster's reference member carries `S_ref`, its own detector affine
    # shape -- non-singular and deliberately not the identity.
    for ref in (0, 5):
        member_affine_shapes[ref] = [[2.0, 0.5], [0.25, 1.5]]
    return {
        "metadata": {
            "version": 4,
            "matching_method": "cluster",
            "matching_tool": "sfmtool",
            "matching_tool_version": "0.2",
            "matching_options": {"d": 8},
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
            "image_count": 4,
            "cluster_count": 3,
            "cluster_member_count": 8,
            "has_two_view_geometries": False,
            "has_clusters": True,
            "has_cluster_patches": True,
        },
        "image_names": [f"frames/frame_{j:03d}.jpg" for j in range(4)],
        "feature_tool_hashes": [b"\x00" * 16] * 4,
        "sift_content_hashes": [b"\x01" * 16] * 4,
        "feature_counts": np.array([100, 150, 200, 120], dtype=np.uint32),
        "image_dims": np.array(
            [[640, 480], [640, 480], [1024, 768], [800, 600]], dtype=np.uint32
        ),
        "has_clusters": True,
        "cluster_starts": np.array([0, 3, 5, 8], dtype=np.uint32),
        "member_images": np.array([0, 1, 2, 1, 2, 2, 3, 0], dtype=np.uint32),
        "member_features": np.array([0, 1, 2, 5, 10, 11, 12, 13], dtype=np.uint32),
        "member_positions": member_positions,
        "member_affine_shapes": member_affine_shapes,
        "matcher_options": {"d": 8, "min_size": 2},
        "has_cluster_patches": True,
        "reference_members": np.array([0, UNREFINABLE, 5], dtype=np.uint32),
        "member_status": statuses,
        "member_zncc": np.array(
            [1.0, 0.9, 0.8, np.nan, np.nan, 1.0, 0.95, 0.88], dtype=np.float32
        ),
        "member_shift_px": np.array(
            [0.0, 1.0, 2.0, np.nan, np.nan, 0.0, 0.5, 0.6], dtype=np.float32
        ),
        "member_consistency_residual": np.array(
            [0.10, 0.20, 0.30, np.nan, np.nan, 0.15, np.nan, 0.35], dtype=np.float32
        ),
        "refine_options": {"patch_size": 12.0, "resolution": 15},
        "has_two_view_geometries": False,
    }


def _pairwise_dict() -> dict:
    """2 images, 1 pair, 1 match -- the pairwise backbone, no clusters."""
    return {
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
    }


@pytest.fixture
def matches_path(tmp_path):
    path = tmp_path / "clusters-patches.matches"
    write_matches(path, _cluster_patch_dict())
    return path


@pytest.fixture
def pairwise_path(tmp_path):
    path = tmp_path / "pairwise.matches"
    write_matches(path, _pairwise_dict())
    return path


def test_counts_match_the_arrays(matches_path):
    mf = MatchesFile(matches_path)

    assert mf.image_count == len(mf.image_names)
    assert mf.cluster_count == len(mf.cluster_starts) - 1
    assert mf.member_count == len(mf.member_images)
    assert (mf.image_count, mf.cluster_count, mf.member_count) == (4, 3, 8)


def test_counts_follow_a_selection(matches_path):
    mf = MatchesFile(matches_path)

    # A derived handle reports the SELECTION's counts, not the source's:
    # image 0 is restricted away, cluster 1 drops as unrefinable, and the two
    # survivors keep two members each.
    sel = mf.select_clusters(min_span=2, restrict_images=mf.image_names[1:])
    assert sel.image_count == len(sel.image_names) == 3
    assert sel.cluster_count == len(sel.cluster_starts) - 1 == 2
    assert sel.member_count == len(sel.member_images) == 4

    # And a second derivation off the first tracks it down again.
    inner = sel.select_clusters(restrict_cluster_ids=[1])
    assert inner.cluster_count == 1
    assert inner.member_count == 2


def test_shared_image_dims(tmp_path, pairwise_path):
    # The fixture's images differ in resolution, so the file states no single
    # one -- and the refusal names the first image to disagree rather than
    # handing back dims[0].  (The dims-less refusal belongs to version <= 3
    # files, which the writer cannot produce; it is pinned in the
    # sfmtool-matches-format unit tests.)
    src = _cluster_patch_dict()
    path = tmp_path / "mixed.matches"
    write_matches(path, src)
    mf = MatchesFile(path)
    for name in ("image_width", "image_height"):
        with pytest.raises(ValueError, match="frames/frame_002.jpg is 1024x768"):
            getattr(mf, name)

    # One resolution across the table, and both getters read it.
    src["image_dims"] = np.tile(np.array([640, 480], dtype=np.uint32), (4, 1))
    uniform = tmp_path / "uniform.matches"
    write_matches(uniform, src)
    uni = MatchesFile(uniform)
    assert (uni.image_width, uni.image_height) == (640, 480)

    # A pairwise file is not excluded -- the image table is universal.
    pw = MatchesFile(pairwise_path)
    assert (pw.image_width, pw.image_height) == (640, 480)


def test_cluster_counts_reject_a_pairwise_file(pairwise_path):
    mf = MatchesFile(pairwise_path)

    # The image table is universal; the cluster counts share cluster_starts'
    # gate.
    assert mf.image_count == 2
    assert not mf.has_clusters
    for name in ("cluster_starts", "cluster_count", "member_count"):
        with pytest.raises(ValueError, match="pairwise backbone"):
            getattr(mf, name)


def test_accessors_match_source_arrays(matches_path):
    src = _cluster_patch_dict()
    mf = MatchesFile(matches_path)

    assert mf.has_clusters and mf.has_cluster_patches
    assert mf.image_names == src["image_names"]
    npt.assert_array_equal(mf.image_dims, src["image_dims"])
    npt.assert_array_equal(mf.feature_counts, src["feature_counts"])
    npt.assert_array_equal(mf.cluster_starts, src["cluster_starts"])
    npt.assert_array_equal(mf.member_images, src["member_images"])
    npt.assert_array_equal(mf.member_features, src["member_features"])
    npt.assert_array_equal(mf.reference_members, src["reference_members"])
    npt.assert_array_equal(mf.member_status, src["member_status"])
    npt.assert_array_equal(mf.member_zncc, src["member_zncc"])
    npt.assert_array_equal(
        mf.member_consistency_residual, src["member_consistency_residual"]
    )
    assert mf.matcher_options == src["matcher_options"]
    assert mf.refine_options == src["refine_options"]
    assert mf.metadata["cluster_count"] == 3
    assert len(mf.content_xxh128) == 32

    # The geometry accessors read the backbone, at its stored float32; every
    # row carries a real value, and member_status says what it means.
    npt.assert_array_equal(mf.member_positions(), src["member_positions"])
    npt.assert_array_equal(mf.member_affine_shapes(), src["member_affine_shapes"])
    assert mf.member_positions().dtype == np.float32
    assert mf.member_affine_shapes().dtype == np.float32
    assert np.isfinite(mf.member_positions()).all()

    # The shapes are ABSOLUTE; the reference->member warp comes back by
    # inverting the cluster's own reference member's.
    shapes = np.asarray(mf.member_affine_shapes(), dtype=np.float64)
    s_ref = shapes[int(mf.reference_members[0])]
    w = shapes[1] @ np.linalg.inv(s_ref)
    npt.assert_allclose(w @ s_ref, shapes[1], atol=1e-12)
    # refine_radius halves the full patch edge; worst consistency is the
    # per-cluster max finite residual (inf when none).
    assert mf.refine_radius == 6.0
    npt.assert_array_equal(
        mf.cluster_worst_consistency(),
        np.array([np.float32(0.30), np.inf, np.float32(0.35)], dtype=np.float64),
    )


def test_select_clusters_restriction_and_save(matches_path, tmp_path):
    mf = MatchesFile(matches_path)
    names = mf.image_names

    # Restrict away image 0: cluster 0 survives on images (1, 2) with its
    # reference (on image 0) absent -> sentinel; cluster 1 is dropped at the
    # source (unrefinable); cluster 2 survives on images (2, 3) with its
    # reference kept.
    sel = mf.select_clusters(min_span=2, restrict_images=names[1:])
    assert sel.image_names == names[1:]
    npt.assert_array_equal(sel.cluster_starts, [0, 2, 4])
    npt.assert_array_equal(sel.member_images, [0, 1, 1, 2])
    npt.assert_array_equal(sel.member_features, [1, 2, 11, 12])
    npt.assert_array_equal(sel.reference_members, [UNREFINABLE, 2])
    npt.assert_array_equal(sel.member_status, [1, 1, 0, 1])
    provenance = sel.metadata["matching_options"]["cluster_selection"]
    assert provenance["source_content_xxh128"] == mf.content_xxh128
    assert provenance["accepted_statuses"] == ["reference", "kept"]

    # The selection saves as a complete, verifiable .matches file and reads
    # back identically.
    out = tmp_path / "selected.matches"
    sel.save(out)
    valid, errors = verify_matches(out)
    assert valid, errors
    reread = MatchesFile(out)
    npt.assert_array_equal(reread.cluster_starts, sel.cluster_starts)
    npt.assert_array_equal(reread.member_positions(), sel.member_positions())
    npt.assert_array_equal(reread.member_affine_shapes(), sel.member_affine_shapes())
    npt.assert_array_equal(reread.reference_members, sel.reference_members)


def test_select_clusters_restrict_cluster_ids(matches_path, tmp_path):
    mf = MatchesFile(matches_path)

    # Cluster-id restriction: only source cluster 2 is requested (cluster 1 is
    # dropped at the source anyway, being unrefinable).  The image table is
    # untouched — the id axis does not shape it.
    sel = mf.select_clusters(min_span=2, restrict_cluster_ids=[2])
    assert sel.image_names == mf.image_names
    npt.assert_array_equal(sel.cluster_starts, [0, 3])
    npt.assert_array_equal(sel.member_images, [2, 3, 0])
    npt.assert_array_equal(sel.member_features, [11, 12, 13])
    npt.assert_array_equal(sel.reference_members, [0])
    provenance = sel.metadata["matching_options"]["cluster_selection"]
    assert provenance["restrict_cluster_ids"] == [2]

    # Composition with the image axis: each applies its own.
    both = mf.select_clusters(
        min_span=2,
        restrict_images=mf.image_names[1:],
        restrict_cluster_ids=[0, 2],
    )
    npt.assert_array_equal(both.cluster_starts, [0, 2, 4])
    npt.assert_array_equal(both.member_images, [0, 1, 1, 2])
    npt.assert_array_equal(both.reference_members, [UNREFINABLE, 2])
    assert both.image_names == mf.image_names[1:]

    # Requesting every id changes nothing but the provenance key, and a
    # selection that does not request the axis writes the same bytes as before
    # the option existed (the key is simply absent).
    all_ids = mf.select_clusters(min_span=2, restrict_cluster_ids=[0, 1, 2])
    plain = mf.select_clusters(min_span=2)
    npt.assert_array_equal(all_ids.cluster_starts, plain.cluster_starts)
    npt.assert_array_equal(all_ids.member_features, plain.member_features)
    assert (
        "restrict_cluster_ids"
        not in (plain.metadata["matching_options"]["cluster_selection"])
    )
    a, b = tmp_path / "plain.matches", tmp_path / "none.matches"
    plain.save(a)
    mf.select_clusters(min_span=2, restrict_cluster_ids=None).save(b)
    assert a.read_bytes() == b.read_bytes()

    # A saved id-restricted selection verifies and re-reads.
    out = tmp_path / "restricted.matches"
    sel.save(out)
    valid, errors = verify_matches(out)
    assert valid, errors
    npt.assert_array_equal(MatchesFile(out).member_features, sel.member_features)


def test_select_clusters_restrict_cluster_ids_from_an_array(matches_path):
    mf = MatchesFile(matches_path)

    # The uint32 array `analysis.coarsest_cluster_ids` hands back restricts to
    # exactly what the same ids as a list restrict to.
    from_list = mf.select_clusters(restrict_cluster_ids=[0, 2])
    from_array = mf.select_clusters(
        restrict_cluster_ids=np.array([0, 2], dtype=np.uint32)
    )
    npt.assert_array_equal(from_array.cluster_starts, from_list.cluster_starts)
    npt.assert_array_equal(from_array.member_images, from_list.member_images)
    npt.assert_array_equal(from_array.member_features, from_list.member_features)
    npt.assert_array_equal(from_array.reference_members, from_list.reference_members)
    npt.assert_array_equal(from_array.member_status, from_list.member_status)
    provenance = from_array.metadata["matching_options"]["cluster_selection"]
    assert provenance["restrict_cluster_ids"] == [0, 2]

    # A strided view of a uint32 array reads the elements it names, not the
    # buffer under it.
    strided = mf.select_clusters(
        restrict_cluster_ids=np.array([0, 1, 2], dtype=np.uint32)[::2]
    )
    npt.assert_array_equal(strided.member_features, from_list.member_features)

    # Any other integer dtype, and a plain sequence of numpy scalars, go
    # through element-wise extraction to the same place.
    for ids in (
        np.array([0, 2], dtype=np.int64),
        np.array([0, 2], dtype=np.int32),
        [np.uint32(0), np.uint32(2)],
        (0, 2),
    ):
        other = mf.select_clusters(restrict_cluster_ids=ids)
        npt.assert_array_equal(other.member_features, from_list.member_features)

    # An empty selection is still the requested set, not "no restriction".
    empty = mf.select_clusters(restrict_cluster_ids=np.array([], dtype=np.uint32))
    npt.assert_array_equal(empty.cluster_starts, [0])


def test_select_clusters_errors(matches_path):
    mf = MatchesFile(matches_path)
    with pytest.raises(ValueError, match="min_span"):
        mf.select_clusters(min_span=1)
    with pytest.raises(ValueError, match="not in the source image table"):
        mf.select_clusters(restrict_images=["frames/nope.jpg"])
    with pytest.raises(ValueError, match="ClusterMemberStatus"):
        mf.select_clusters(accepted_statuses=["bogus"])
    # The file has 3 clusters, so id 3 names none of them.
    with pytest.raises(ValueError, match="restrict_cluster_ids id 3"):
        mf.select_clusters(restrict_cluster_ids=[3])
    # A value no uint32 holds is refused where it is extracted, not wrapped.
    with pytest.raises(OverflowError):
        mf.select_clusters(restrict_cluster_ids=[-1])
    with pytest.raises(OverflowError):
        mf.select_clusters(restrict_cluster_ids=np.array([-1], dtype=np.int64))
    with pytest.raises(TypeError):
        mf.select_clusters(restrict_cluster_ids=np.array([0.0, 2.0]))
    # Statuses accept ints and names interchangeably.
    by_int = mf.select_clusters(accepted_statuses=[0, 1])
    by_name = mf.select_clusters(accepted_statuses=["reference", "kept"])
    npt.assert_array_equal(by_int.cluster_starts, by_name.cluster_starts)


# sfmtool_matches_format::ClusterCellStatus discriminants and legend.
CELL_FITTED = 0
CELL_REFUSED_ZNCC = 2
CELL_NOT_ATTEMPTED = 3
CELL_STATUS_NAMES = [
    "fitted",
    "refused_curvature",
    "refused_zncc",
    "not_attempted",
    "refused_bound",
    "refused_outlier",
]


def _member_cells(member_count: int, kept: list[int]) -> dict:
    """Per-cell columns with readings on the `kept` members only."""
    shift = np.full((member_count, 3, 3, 2), np.nan, dtype=np.float32)
    zncc = np.full((member_count, 3, 3), np.nan, dtype=np.float32)
    status = np.full((member_count, 3, 3), CELL_NOT_ATTEMPTED, dtype=np.uint8)
    iterations = np.zeros(member_count, dtype=np.uint8)
    for k, m in enumerate(kept):
        status[m] = CELL_FITTED
        status[m, 1, 2] = CELL_REFUSED_ZNCC
        shift[m] = np.linspace(-0.5, 0.5, 18, dtype=np.float32).reshape(3, 3, 2) + k
        zncc[m] = np.linspace(0.6, 0.98, 9, dtype=np.float32).reshape(3, 3)
        iterations[m] = 2 + k
    return {
        "member_cell_shift_px": shift,
        "member_cell_zncc": zncc,
        "member_cell_status": status,
        "member_cell_iterations": iterations,
    }


def _stored_cluster_patches_metadata(path) -> dict:
    """The `cluster_patches/metadata.json` of a file, read from the archive."""
    import json
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(path) as archive:
        raw = archive.read("cluster_patches/metadata.json.zst")
    return json.loads(zstd.decompress(raw))


def test_member_cells_round_trip(tmp_path):
    data = _cluster_patch_dict()
    cells = _member_cells(8, kept=[1, 2, 6, 7])
    data.update(cells)
    path = tmp_path / "cells.matches"
    write_matches(path, data)

    valid, errors = verify_matches(path)
    assert valid, errors
    # The legend is stated beside the column, in the canonical order.
    cp_meta = _stored_cluster_patches_metadata(path)
    assert cp_meta["member_cell_status_names"] == CELL_STATUS_NAMES

    mf = MatchesFile(path)
    assert mf.metadata["version"] == 10
    assert mf.has_member_cells
    assert mf.member_cell_status_names == CELL_STATUS_NAMES
    assert mf.member_cell_shift_px.shape == (8, 3, 3, 2)
    assert mf.member_cell_shift_px.dtype == np.float32
    assert mf.member_cell_zncc.shape == (8, 3, 3)
    assert mf.member_cell_status.dtype == np.uint8
    assert mf.member_cell_iterations.shape == (8,)
    npt.assert_array_equal(mf.member_cell_shift_px, cells["member_cell_shift_px"])
    npt.assert_array_equal(mf.member_cell_zncc, cells["member_cell_zncc"])
    npt.assert_array_equal(mf.member_cell_status, cells["member_cell_status"])
    npt.assert_array_equal(mf.member_cell_iterations, cells["member_cell_iterations"])

    # A selection keeps each member's cells, and a save states the legend again.
    sel = mf.select_clusters()
    assert sel.has_member_cells
    assert sel.member_cell_status.shape == (len(sel.member_status), 3, 3)
    saved = tmp_path / "selected.matches"
    sel.save(saved)
    assert verify_matches(saved)[0]
    assert (
        _stored_cluster_patches_metadata(saved)["member_cell_status_names"]
        == CELL_STATUS_NAMES
    )
    npt.assert_array_equal(
        MatchesFile(saved).member_cell_status, sel.member_cell_status
    )


def test_file_without_member_cells(matches_path):
    mf = MatchesFile(matches_path)
    assert not mf.has_member_cells
    assert mf.member_cell_shift_px is None
    assert mf.member_cell_zncc is None
    assert mf.member_cell_status is None
    assert mf.member_cell_status_names is None
    assert mf.member_cell_iterations is None
    assert "member_cell_status_names" not in _stored_cluster_patches_metadata(
        matches_path
    )


def test_member_cells_written_together_or_not_at_all(tmp_path):
    data = _cluster_patch_dict()
    cells = _member_cells(8, kept=[1, 2, 6, 7])
    del cells["member_cell_zncc"]
    data.update(cells)
    with pytest.raises(ValueError, match="member_cell_zncc"):
        write_matches(tmp_path / "partial.matches", data)


def test_member_cells_wrong_dtype_names_the_key(tmp_path):
    data = _cluster_patch_dict()
    cells = _member_cells(8, kept=[1, 2])
    cells["member_cell_status"] = cells["member_cell_status"].astype(np.int32)
    data.update(cells)
    with pytest.raises(TypeError, match="member_cell_status must be a .* uint8"):
        write_matches(tmp_path / "bad_dtype.matches", data)


def test_member_cells_zncc_rejected_on_a_member_not_kept(tmp_path):
    data = _cluster_patch_dict()
    cells = _member_cells(8, kept=[1])
    # Member 3 is not_evaluated, so its ZNCCs must be NaN.
    cells["member_cell_zncc"][3, 0, 0] = 0.5
    data.update(cells)
    with pytest.raises(ValueError, match=r"member_cell_zncc\[3\]\[0\]\[0\] is 0.5"):
        write_matches(tmp_path / "bad_zncc.matches", data)


def test_member_cells_without_cluster_patches_raise(pairwise_path):
    # Like the section's other getters, the cell getters raise on a file with
    # no cluster_patches/ section; only has_member_cells answers.
    mf = MatchesFile(pairwise_path)
    assert not mf.has_member_cells
    for name in (
        "member_cell_shift_px",
        "member_cell_zncc",
        "member_cell_status",
        "member_cell_status_names",
        "member_cell_iterations",
        "member_status",
    ):
        with pytest.raises(ValueError, match="no cluster_patches/ section"):
            getattr(mf, name)


def test_member_cells_rejected_on_a_member_not_kept(tmp_path):
    data = _cluster_patch_dict()
    # Member 3 is not_evaluated, so it carries no cell readings.
    data.update(_member_cells(8, kept=[1, 3]))
    with pytest.raises(ValueError, match="member 3 is not_evaluated, not kept"):
        write_matches(tmp_path / "bad.matches", data)


def _clusters_file(path, image_count: int, cluster_starts, member_images):
    """Write a clusters file over `image_count` images with the given backbone.

    Each member is feature 0 of its image, so only the backbone itself can
    break a rule.
    """
    member_count = len(member_images)
    write_clusters_matches(
        path,
        matching_method="cluster",
        matching_tool="sfmtool",
        matching_tool_version="0.3",
        matching_options={},
        workspace=_pairwise_dict()["metadata"]["workspace"],
        timestamp="2026-11-13T10:00:00Z",
        image_names=[f"frames/frame_{j:03d}.jpg" for j in range(image_count)],
        feature_tool_hashes=[b"\x00" * 16] * image_count,
        sift_content_hashes=[b"\x01" * 16] * image_count,
        feature_counts=np.full(image_count, 100, dtype=np.uint32),
        image_dims=np.full((image_count, 2), [640, 480], dtype=np.uint32),
        cluster_starts=np.array(cluster_starts, dtype=np.uint32),
        member_images=np.array(member_images, dtype=np.uint32),
        member_features=np.zeros(member_count, dtype=np.uint32),
        member_positions=np.ones((member_count, 2), dtype=np.float32),
        member_affine_shapes=np.tile(np.eye(2, dtype=np.float32), (member_count, 1, 1)),
        matcher_options={},
    )
    return path


@pytest.mark.parametrize(
    ("donor_images", "donor_starts", "donor_members", "entry", "message"),
    [
        # Cluster 1 runs from member 3 to 9 of 5.
        (
            3,
            [0, 3, 9],
            [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "clusters/cluster_starts.3.uint32.zst",
            "cluster_starts final value 9 != member count 5",
        ),
        # Member 4 is on image 7 of 3.
        (
            8,
            [0, 3, 5],
            [0, 1, 2, 0, 7],
            "clusters/member_images.5.uint32.zst",
            r"member_images\[4\] = 7 >= image_count 3",
        ),
    ],
)
def test_a_corrupt_cluster_backbone_is_refused_on_open(
    tmp_path, donor_images, donor_starts, donor_members, entry, message
):
    """Bytes `write_matches` would refuse are refused when the file is read.

    The damaged entry comes from a valid file whose entry of the same name
    holds the other values (the archive stores each entry's compressed bytes
    as they are, so `zipfile` moves them verbatim). Before the reader checked
    these rules the file opened, and `select_clusters` then raised
    `PanicException` indexing past the members or the image list.
    """
    base = _clusters_file(tmp_path / "base.matches", 3, [0, 3, 5], [0, 1, 2, 0, 2])
    donor = _clusters_file(
        tmp_path / "donor.matches", donor_images, donor_starts, donor_members
    )
    damaged = tmp_path / "damaged.matches"
    with zipfile.ZipFile(donor) as zf:
        payload = zf.read(entry)
    with zipfile.ZipFile(base) as src, zipfile.ZipFile(damaged, "w") as out:
        for info in src.infolist():
            out.writestr(
                info, payload if info.filename == entry else src.read(info.filename)
            )

    MatchesFile(base).select_clusters(restrict_images=["frames/frame_000.jpg"])
    with pytest.raises(OSError, match=message):
        MatchesFile(damaged)
    with pytest.raises(OSError, match=message):
        read_matches(damaged)
