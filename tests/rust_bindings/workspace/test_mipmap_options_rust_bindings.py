# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The bindings `read_mipmap_options` and `new_workspace_mipmap_options`:
what each returns, and the exceptions the reader raises. Every invalid object
is tested in Rust (`crates/sfmtool-core/src/workspace/mipmap_options.rs`)."""

import json

import pytest

from sfmtool.workspace import new_workspace_mipmap_options, read_mipmap_options


def _workspace(tmp_path, **config):
    (tmp_path / ".sfm-workspace.json").write_text(json.dumps({"version": 2, **config}))
    return tmp_path


def test_the_new_workspace_s_object_holds_the_two_qualities_and_the_gamma():
    expected = {
        "jpeg_quality": 95,
        "full_resolution_jpeg_quality": 95,
        "gamma": "sRGB",
    }
    assert new_workspace_mipmap_options() == expected
    assert list(new_workspace_mipmap_options()) == list(expected)


def test_a_workspace_without_the_object_reads_the_new_workspace_s_qualities(
    tmp_path,
):
    root = _workspace(tmp_path)
    assert read_mipmap_options(root) == new_workspace_mipmap_options()


@pytest.mark.parametrize("given, read", [({}, "sRGB"), ({"gamma": 2.2}, 2.2)])
def test_the_object_is_read_and_its_retired_threshold_ignored(tmp_path, given, read):
    root = _workspace(
        tmp_path,
        mipmap_options={
            "out_of_core_long_side": 4096,
            "jpeg_quality": 80,
            "full_resolution_jpeg_quality": 98,
            **given,
        },
    )
    options = read_mipmap_options(root)
    expected = {
        "jpeg_quality": 80,
        "full_resolution_jpeg_quality": 98,
        "gamma": read,
    }
    assert options == expected
    assert list(options) == list(expected)


def test_the_errors_of_the_reader(tmp_path):
    with pytest.raises(OSError):
        read_mipmap_options(tmp_path)
    root = _workspace(tmp_path, mipmap_options={"jpeg_quality": 95})
    with pytest.raises(
        ValueError, match="mipmap_options.full_resolution_jpeg_quality is missing"
    ):
        read_mipmap_options(root)
    root = _workspace(
        tmp_path,
        mipmap_options={**new_workspace_mipmap_options(), "gamma": 0.45},
    )
    with pytest.raises(ValueError, match="mipmap_options.gamma is 0.45"):
        read_mipmap_options(root)
