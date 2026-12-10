# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The selection behind ``SFMTOOL_TEST_SHARD``, which splits the suite into
the shards of CI's test-linux-python job."""

from pathlib import Path

import pytest

from .conftest import SLOW_MODULE_SECONDS, parse_shard, shard_of

REPO = Path(__file__).parent.parent


def _test_modules() -> list[str]:
    return sorted(
        p.relative_to(REPO).as_posix() for p in REPO.glob("tests/**/test_*.py")
    )


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_the_shards_partition_the_modules(count):
    modules = _test_modules() + ["tests/a_module_not_in_the_tree.py"]
    shards = {
        k: [m for m in modules if shard_of(m, count) == k] for k in range(1, count + 1)
    }
    # Each module is in exactly one shard, and every shard has some.
    assert sorted(m for members in shards.values() for m in members) == sorted(modules)
    assert all(shards.values())


@pytest.mark.parametrize(
    ("module", "count", "expected"),
    [
        ("tests/test_test_shards.py", 3, 3),
        ("tests/test_test_shards.py", 4, 2),
        ("tests/test_cli.py", 4, 3),
    ],
)
def test_a_module_s_shard_does_not_change_between_runs(module, count, expected):
    # Pinned, so a shard taken from something that differs between processes,
    # such as Python's salted hash(), fails here rather than giving each CI
    # job and each xdist worker a partition of its own.
    assert shard_of(module, count) == expected


def test_the_slow_modules_exist_and_are_spread_evenly():
    modules = set(_test_modules())
    assert set(SLOW_MODULE_SECONDS) <= modules
    load = [0.0, 0.0, 0.0]
    for module, seconds in SLOW_MODULE_SECONDS.items():
        load[shard_of(module, 3) - 1] += seconds
    # Placed slowest first on the least-loaded shard, no shard's slow modules
    # take more than the slowest module's time beyond another's.
    assert max(load) - min(load) <= max(SLOW_MODULE_SECONDS.values())


@pytest.mark.parametrize(
    ("value", "expected"), [("1/3", (1, 3)), ("3/3", (3, 3)), (" 2/4 ", (2, 4))]
)
def test_a_shard_setting_parses(value, expected):
    assert parse_shard(value) == expected


@pytest.mark.parametrize("value", ["", "3", "0/3", "4/3", "1/0", "a/3", "1/3/5"])
def test_a_bad_shard_setting_is_refused(value):
    with pytest.raises(ValueError, match="SFMTOOL_TEST_SHARD"):
        parse_shard(value)
