# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""``WorkspaceCache``, the cache that ``sfmtool.ops`` takes. What the runs read
through it is tested with them, in ``tests/rust_bindings/ops/``."""

from pathlib import Path

import pytest

from sfmtool.photographs import PhotographCache
from sfmtool.workspace import WorkspaceCache


def test_a_cache_says_what_it_was_made_with(tmp_path):
    cache = WorkspaceCache(tmp_path)
    assert Path(cache.workspace_dir) == tmp_path
    assert cache.build_missing is True
    assert isinstance(cache.photographs, PhotographCache)
    assert cache.photographs is cache.photographs

    photographs = PhotographCache(budget_bytes=5)
    cache = WorkspaceCache(str(tmp_path), photographs=photographs, build_missing=False)
    assert cache.photographs is photographs
    assert cache.build_missing is False
    assert repr(cache).endswith(", build_missing=False)")


def test_what_is_no_photograph_cache_is_refused(tmp_path):
    with pytest.raises(TypeError, match="'PhotographCache'"):
        WorkspaceCache(tmp_path, photographs=WorkspaceCache(tmp_path))
