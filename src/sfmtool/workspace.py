# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""A workspace's named image lists: `NamedImageLists`, which reads and checks
the workspace's `.sfm-named-image-lists.json` and resolves one list to its
members, `NamedImageListSlice`, which takes part of a resolved list by
position, `split_named_image_list_value`, and `is_named_image_list_name`;
`find_workspace_for_path`, the upward search for the workspace a path is in;
`search_boundary_of` and `search_boundary_of_match`, which tell the directories
a search for photographs leaves out, a nested workspace and one that holds the
marker `NOT_PHOTOGRAPHS_MARKER`;
`number_from_filename` and `file_number_span`, the number of a numbered file
and where its digits are in the file's name, and `image_name_order`, the
order image names are sorted in;
the rules of the feature options a workspace records: `feature_prefix_dir`,
which names the features folder for them, `feature_type_for_tool`, which
names the `feature_type` a workspace records for a tool,
`recorded_image_to_gray` and `tool_image_to_gray`;
`sfmtool_workspace_marker` and `write_sfmtool_workspace_marker`, the text of
a new `sfmtool` workspace's `.sfm-workspace.json` and its one writer;
`new_workspace_mipmap_options`, the `mipmap_options` object a new workspace
records, and `read_mipmap_options`, which reads a workspace's object;
`upgrade_workspace`, which brings a workspace's files to the
current versions; `clean_workspace`, which deletes the files of a workspace's
cache directories that nothing uses; `WorkspaceCache`, which keeps what the ops read from a
workspace's files for the next call; and `PHOTOGRAPH_EXTENSIONS`, the extensions of a
photograph's file name.

This module is the public home of the `sfmtool._sfmtool.workspace` bindings.
"""

from ._sfmtool.workspace import *  # noqa: F401, F403
from ._sfmtool.workspace import __all__  # noqa: F401
