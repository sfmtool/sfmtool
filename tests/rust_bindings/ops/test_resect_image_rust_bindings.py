# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Resect Image from ``sfmtool.ops``: its function builds the cluster patches the
workspace is missing and gives what
``EditedReconstruction.resect_image_in_place`` gives with that file, and its
refusals and failures are the exceptions ``sfmtool.ops.run`` documents."""

import shutil

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.workspace import WorkspaceCache
from tests.conftest import SEOUL_BULL_DIR, record_feature_tool

SOLVE = "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr"
# Enough images for a resection, and few to extract features from.
IMAGES = 6
IMAGE = 2


@pytest.fixture
def solve(tmp_path):
    """The checked-in solve, cut to its first images, in a workspace that holds
    their photographs alone."""
    shutil.copy(SEOUL_BULL_DIR / SOLVE, tmp_path)
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    recon = SfmrReconstruction.load(str(tmp_path / SOLVE))
    recon = recon.subset_by_image_indices(np.arange(IMAGES, dtype=np.uint32), True)
    for name in recon.image_names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name)
    return EditedReconstruction(recon)


def test_the_function_builds_the_cluster_patches_and_resects(solve, tmp_path):
    entered = []

    def collect(event):
        if isinstance(event, Event.Enter) and event.depth == 0:
            entered.append(event.phase)

    done = ops.resect_image(
        solve, image_index=IMAGE, progress=Progress(on_event=collect)
    )
    assert entered == [
        "find the cluster patches",
        "build SIFT features",
        "build SIFT index",
        "build cluster patches",
        "resect",
        "row map",
    ]
    (patches,) = (tmp_path / ".sfm-cluster-patches").glob("*.matches")
    expected, report = solve.resect_image_in_place(
        IMAGE, cluster_patches_path=str(patches)
    )
    out, reference = (r.materialize()[0] for r in (done.reconstruction, expected))
    for column in ("quaternions_wxyz", "translations", "positions_xyzw"):
        np.testing.assert_array_equal(getattr(out, column), getattr(reference, column))
    assert report["cluster_correspondences"] > 0
    report.pop("refused")
    assert done.values == report
    assert done.label("bull").startswith("Resected seoul_bull_sculpture_03.jpg (bull)")


def test_refusals_and_failures(solve):
    with pytest.raises(ops.OpRefusedError, match="^`image_index`: no image is given"):
        ops.resect_image(solve)
    with pytest.raises(ops.OpRefusedError, match="6 images and no image 6"):
        ops.resect_image(solve, image_index=IMAGES)
    cache = WorkspaceCache(solve.materialize()[0].workspace_dir, build_missing=False)
    with pytest.raises(ValueError, match="no cluster patches.*not built") as raised:
        ops.resect_image(solve, image_index=IMAGE, cache=cache)
    assert type(raised.value) is ValueError


def test_features_of_another_tool_are_a_failure(solve, tmp_path):
    """On a solve that records ``colmap``, none of whose ``.sift`` files are there."""
    path = tmp_path / "of_colmap.sfmr"
    solve.materialize()[0].save(str(path), operation="test subset")
    record_feature_tool(path, "colmap")
    before = sorted(tmp_path.rglob("*"))
    recon = EditedReconstruction(SfmrReconstruction.load(str(path)))
    with pytest.raises(
        ValueError, match="feature tool 'colmap'.*Switch SIFT"
    ) as raised:
        ops.resect_image(recon, image_index=IMAGE)
    assert type(raised.value) is ValueError
    assert sorted(tmp_path.rglob("*")) == before
