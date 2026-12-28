// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The files in a workspace root that configure the workspace as a whole.
//!
//! [`named_image_lists`] reads and validates `.sfm-named-image-lists.json`,
//! the named sets of the workspace's images, and resolves one list to the
//! workspace's image files or to a reconstruction's image names.
//! [`feature_options`] holds the rules of the feature options a
//! `.sfm-workspace.json` records: each feature tool's grey conversion and the
//! name of the folder a new record's `.sift` files go in. [`mipmap_options`] reads and
//! validates the file's `mipmap_options` object ([`read_mipmap_options`]).
//! [`find_workspace_for_path`], the
//! upward search for `.sfm-workspace.json`, is `sfmtool-archive-io`'s, re-exported
//! here; reading the rest of that file is the caller's (see `specs/workspace/workspace.md`).
//! [`file_number_span`], the rule a workspace image file's number is read by,
//! the image name order ([`compare_image_names`], [`image_name_order`]) and
//! the split of a name into the parts it compares ([`image_name_parts`]) are
//! `sfmtool-archive-io`'s too, re-exported here.
//! [`upgrade`] brings a version 2 workspace's files to the current file
//! versions: [`upgrade_workspace`].
//! [`clean`] deletes the files of a workspace's cache directories that nothing
//! uses: [`clean_workspace`].
//! [`cache`] holds what has been loaded from a workspace's files:
//! [`cache::WorkspaceCache`].
//! [`marker`] writes a new `sfmtool` workspace's `.sfm-workspace.json`
//! ([`write_sfmtool_workspace_marker`]).
//! [`photograph_files`] holds the rule for which files are photographs by
//! the extension of their name, [`PHOTOGRAPH_EXTENSIONS`], with
//! [`is_photograph_file_name`]. [`search_boundary`] holds the rule for the
//! directories a search for photographs leaves out, a nested workspace and one
//! marked with [`NOT_PHOTOGRAPHS_MARKER`]: [`search_boundary_of`] and
//! [`search_boundary_of_match`].

pub mod cache;
pub mod clean;
pub mod feature_options;
pub mod marker;
pub mod mipmap_options;
pub mod named_image_lists;
pub mod photograph_files;
pub mod search_boundary;
mod tree;
pub mod upgrade;

pub use sfmtool_archive_io::{
    compare_image_names, file_number_span, find_workspace_for_path, image_name_order,
    image_name_parts, ImageNameParts,
};

pub use clean::{
    clean_workspace, CacheFileKind, CleanOutcome, CleanWorkspaceError, CleanWorkspaceOptions,
    CleanWorkspaceReport, CleanedFile, FileProblem,
};
pub use feature_options::{
    feature_prefix_dir, feature_type_for_tool, has_image_to_gray, recorded_image_to_gray,
    tool_image_to_gray, FeatureOptionsError, COLMAP_TOOL, OPENCV_TOOL, SFMTOOL_TOOL,
    UNDISTORT_TOOL, WORKSPACE_LAST_RELEASE_READING_VERSION_1, WORKSPACE_VERSION,
};
pub use marker::{
    sfmtool_workspace_marker, write_sfmtool_workspace_marker, SfmtoolWorkspaceOptions,
    NEW_WORKSPACE_DOUBLE_IMAGE_BELOW_LONG_SIDE,
};
pub use mipmap_options::{
    mipmap_options_json, parse_mipmap_options, read_mipmap_options, InvalidMipmapOptions,
    WorkspaceConfigError, NEW_WORKSPACE_MIPMAP_OPTIONS,
};
pub use named_image_lists::{
    is_named_image_list_name, split_named_image_list_value, DuplicateMatch, LeftOutFile,
    NamedImageList, NamedImageListEntry, NamedImageListMember, NamedImageListSlice,
    NamedImageListSliceError, NamedImageLists, NamedImageListsError, ResolvedNamedImageList,
    NAMED_IMAGE_LISTS_FILE_NAME, NAMED_IMAGE_LISTS_VERSION, WORKSPACE_FILE_NAME,
};
pub use photograph_files::{is_photograph_file_name, PHOTOGRAPH_EXTENSIONS};
pub use search_boundary::{
    search_boundary_of, search_boundary_of_match, SearchBoundary, SearchBoundaryKind,
    NOT_PHOTOGRAPHS_MARKER,
};
pub use upgrade::{
    upgrade_workspace, UpgradeFileKind, UpgradeOutcome, UpgradeWorkspaceError,
    UpgradeWorkspaceOptions, UpgradeWorkspaceReport, UpgradedFile,
};
