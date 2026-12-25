# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Operations by id: `run` runs an op of the registry on a reconstruction,
`OPS` lists the ids, `op_info` and `op_help` say what one does and which
settings it takes, `parse_op_text` reads settings as a command line
writes them, and `sift_index_path` names the SIFT index file of a `.sfmr`.
Each op that `run` runs is also a function named by its id, such as
`prune_covered_observations`, that takes the settings as keywords.

This module is the public home of the `sfmtool._sfmtool.ops` bindings.
"""

from ._sfmtool.ops import *  # noqa: F401, F403
from ._sfmtool.ops import __all__  # noqa: F401
