# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixtures shared by the binding tests of more than one submodule."""

import shutil

import pytest

from sfmtool.reconstruction import SfmrReconstruction


@pytest.fixture(scope="session")
def embedded_base(seoul_bull_workspace_once, tmp_path_factory):
    """The seoul_bull reconstruction converted to embedded patches, built once
    from a copy of the session workspace of its own.

    Each test wraps it in a new ``EditedReconstruction``, which takes a copy of
    it, so no edit a test makes reaches another test.
    """
    workspace_dir = tmp_path_factory.mktemp("embedded_base")
    shutil.copytree(seoul_bull_workspace_once.parent, workspace_dir, dirs_exist_ok=True)
    recon = SfmrReconstruction.load(workspace_dir / seoul_bull_workspace_once.name)
    return recon.to_embedded_patches()
