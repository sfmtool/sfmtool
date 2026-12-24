# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.ops`."""

import sfmtool._sfmtool.ops as extension_ops
import sfmtool.ops

_EXPECTED = {
    "OPS",
    "OpRefusedError",
    "OpRun",
    "op_help",
    "op_info",
    "parse_op_text",
    "run",
}


def test_all_ops_bindings_registered():
    """`_sfmtool.ops` registers these names and no other, and the public
    module holds the same objects."""
    assert set(extension_ops.__all__) == _EXPECTED
    for name in _EXPECTED:
        assert getattr(sfmtool.ops, name) is getattr(extension_ops, name)


def test_ops_submodule_public_name():
    """The submodule reports its public `__name__` so binding objects'
    `__module__` reads `sfmtool.ops`."""
    assert extension_ops.__name__ == "sfmtool.ops"
    assert extension_ops.OpRun.__module__ == "sfmtool.ops"
    assert extension_ops.OpRefusedError.__module__ == "sfmtool.ops"
    assert extension_ops.run.__module__ == "sfmtool.ops"
