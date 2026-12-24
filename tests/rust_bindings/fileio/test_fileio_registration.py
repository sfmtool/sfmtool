# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.fileio`: every sfmtool file format has
its I/O there in one shape (specs/STANDARDS.md § "Every file format has the
same I/O shape")."""

import pytest

import sfmtool._sfmtool.fileio as fileio
import sfmtool._sfmtool.spatial as spatial

# The `<fmt>` of each format sfmtool defines, one per format crate.
_FORMATS = ("sfmr", "sfmr_patch", "sift", "matches", "camrig", "kdf")


@pytest.mark.parametrize("fmt", _FORMATS)
def test_every_format_has_the_four_io_functions(fmt):
    names = (f"read_{fmt}", f"read_{fmt}_metadata", f"write_{fmt}", f"verify_{fmt}")
    missing = [name for name in names if not callable(getattr(fileio, name, None))]
    assert not missing, f"missing from sfmtool.fileio: {missing}"


def test_kdf_io_is_not_also_on_spatial():
    """`.kdf` I/O lives only in `sfmtool.fileio`; `sfmtool.spatial` keeps the
    query objects."""
    names = ("write_kdf", "read_kdf", "verify_kdf", "verify_sift_sources")
    stray = [name for name in names if hasattr(spatial, name)]
    assert not stray, f"`.kdf` I/O still on sfmtool.spatial: {stray}"
    assert callable(fileio.verify_sift_sources)


def test_fileio_submodule_public_name():
    """The submodule reports its public `__name__`, so `from sfmtool.fileio
    import read_kdf` names the binding."""
    assert fileio.__name__ == "sfmtool.fileio"


def test_colmap_camera_model_names_registered():
    """The COLMAP camera models sfmtool translates, and those it does not, are
    public tuples of names."""
    for name in ("COLMAP_CAMERA_MODEL_NAMES", "COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES"):
        assert isinstance(getattr(fileio, name), tuple)
        assert name in fileio.__all__
