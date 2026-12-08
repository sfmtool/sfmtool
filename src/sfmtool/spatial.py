# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Spatial indexes: `KdTree2d`, `KdTree3d`, `KdForest` and `LazyKdForest`,
a `.kdf` file opened for queries.

This module is the public home of the `sfmtool._sfmtool.spatial` bindings. The
`.kdf` file's own I/O (`write_kdf`, `read_kdf`, `read_kdf_metadata`,
`verify_kdf` and `verify_sift_sources`) is in `sfmtool.fileio`.
"""

from ._sfmtool.spatial import *  # noqa: F401, F403
from ._sfmtool.spatial import __all__  # noqa: F401
