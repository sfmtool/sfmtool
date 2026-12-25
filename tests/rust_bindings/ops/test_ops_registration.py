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
    "sift_index_path",
}


def test_all_ops_bindings_registered():
    """`_sfmtool.ops` registers these names, functions named by an op's id and
    no other, and the public module holds the same objects."""
    # An op of one of these names would replace the binding.
    assert not _EXPECTED & set(extension_ops.OPS)
    names = extension_ops.__all__
    assert len(names) == len(set(names))
    assert _EXPECTED <= set(names) <= _EXPECTED | set(extension_ops.OPS)
    for name in names:
        assert getattr(sfmtool.ops, name) is getattr(extension_ops, name)


def test_ops_submodule_public_name():
    """The submodule reports its public `__name__` so binding objects'
    `__module__` reads `sfmtool.ops`."""
    assert extension_ops.__name__ == "sfmtool.ops"
    assert extension_ops.OpRun.__module__ == "sfmtool.ops"
    assert extension_ops.OpRefusedError.__module__ == "sfmtool.ops"
    assert extension_ops.run.__module__ == "sfmtool.ops"
