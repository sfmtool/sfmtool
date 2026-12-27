# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The photometric ``sfm xform`` steps read their photographs through one
photograph cache per run (``ImagePyramidSet.read``, or ``sfmtool.ops.run`` for a
step that runs an op), as the viewer reads them. See
``specs/cli/reconstruction/xform/xform-command.md``."""

from __future__ import annotations

import zipfile
from pathlib import Path

from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.reconstruction import SfmrReconstruction

from ..conftest import SEOUL_BULL_POINT_STEP, every_nth_point

# Every step that reads photographs, each with work to do: the conversion
# reads none and stores no bitmaps, which the second step renders, and the
# localizer drops the bitmaps the last step renders again. The normals are
# refined with the grown plane, the cheapest step: the transform reads the
# photographs the same way whichever step it runs.
_STEPS = [
    "--to-embedded-patches",
    "--add-patch-bitmaps",
    "resolution=16",
    "--refine-normals",
    "grown_plane_normal",
    "--localize-keypoints",
    "resolution=16",
    "--refine-keypoints",
    "resolution=16",
]


def _subset(seoul_bull_workspace: Path) -> Path:
    """Every eighth point of the workspace's reconstruction, saved beside it."""
    path = seoul_bull_workspace.with_name("subset.sfmr")
    every_nth_point(
        SfmrReconstruction.load(seoul_bull_workspace), SEOUL_BULL_POINT_STEP
    ).save(str(path), operation="test subset")
    return path


def _entries(path: Path) -> dict[str, bytes]:
    """Every entry of a ``.sfmr`` but its write record, whose timestamp
    differs between two saves of one value."""
    with zipfile.ZipFile(path) as archive:
        return {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "written.json.zst"
        }


def test_xform_through_the_photograph_cache_writes_the_file_the_arrays_gave(
    seoul_bull_workspace: Path, monkeypatch, tmp_path: Path
):
    """In core, the steps reading their photographs through
    `ImagePyramidSet.read` or `ops.run` write the same file, byte for byte, as
    from `read_image_rgb` arrays; and the run's steps share one
    cache, which decodes each photograph once."""
    import sfmtool.patches as patches_module
    from sfmtool.fileio import read_image_rgb
    from sfmtool.xform import _op

    src = _subset(seoul_bull_workspace)
    runner = CliRunner()
    through_cache = runner.invoke(
        main, ["xform", str(src), str(tmp_path / "cache.sfmr"), *_STEPS]
    )
    assert through_cache.exit_code == 0, through_cache.output
    # Four steps read the 17 photographs, through one cache.
    assert "Photographs: 17 whole decodes, 0 mipmaps made" in through_cache.output
    assert "The cache decoded" not in through_cache.output

    class _Arrays:
        """The photographs as whole arrays."""

        @staticmethod
        def read(recon, cache=None, progress=None):
            workspace_dir = Path(recon.workspace_dir)
            return [read_image_rgb(workspace_dir / name) for name in recon.image_names]

    run = _op.run

    def run_on_arrays(op_id, edited, params, *, cache, progress):
        images = _Arrays.read(edited.materialize()[0])
        return run(
            op_id,
            edited,
            params,
            images=images,
            progress=progress,
        )

    monkeypatch.setattr(patches_module, "ImagePyramidSet", _Arrays)
    monkeypatch.setattr(_op, "run", run_on_arrays)
    from_arrays = runner.invoke(
        main, ["xform", str(src), str(tmp_path / "arrays.sfmr"), *_STEPS]
    )
    assert from_arrays.exit_code == 0, from_arrays.output
    # The arrays reached the kernels: the run's cache was asked for nothing.
    assert "Photographs:" not in from_arrays.output

    assert _entries(tmp_path / "cache.sfmr") == _entries(tmp_path / "arrays.sfmr")


def test_xform_reads_out_of_core_photographs_from_their_mipmaps(
    seoul_bull_out_of_core: Path,
):
    """Photographs over 1536 px in a workspace are out of core: the run makes
    each one's mipmap once, for its first step that reads photographs, every
    step reads it, and none is decoded whole. The workspace's 17 photographs
    are enlarged to 1080 x 1920 for it."""
    src = _subset(seoul_bull_out_of_core)
    out = seoul_bull_out_of_core.parent / "out-of-core.sfmr"

    result = CliRunner().invoke(main, ["xform", str(src), str(out), *_STEPS])

    assert result.exit_code == 0, result.output
    assert "Photographs: 0 whole decodes, 17 mipmaps made" in result.output
    assert "The cache decoded" not in result.output
    assert SfmrReconstruction.load(out).patch_bitmaps is not None


def test_the_steps_of_a_run_share_one_workspace_cache(
    seoul_bull_workspace: Path, monkeypatch, capsys
):
    """Every op step is passed the run's workspace cache, whichever op it runs,
    and a step of another kind that reads photographs its photograph cache. A
    chain that asks for no photograph prints no line about them."""
    from sfmtool.workspace import WorkspaceCache
    from sfmtool.xform import OpTransform, _op, apply_transforms

    recon = SfmrReconstruction.load(seoul_bull_workspace).to_embedded_patches()
    passed = []

    class _Reads:
        reads_photographs = True

        def apply(self, recon, cache=None):
            passed.append(cache)
            return recon

        def description(self):
            return "read photographs"

    run = _op.run

    def noted(*args, cache, **kwargs):
        passed.append(cache)
        return run(*args, cache=cache, **kwargs)

    monkeypatch.setattr(_op, "run", noted)
    prune = OpTransform("prune_covered_observations")
    apply_transforms(recon, [prune, _Reads(), prune])

    first, photographs, last = passed
    assert isinstance(first, WorkspaceCache)
    assert Path(first.workspace_dir).samefile(recon.workspace_dir)
    assert last is first
    assert photographs is first.photographs
    assert "Photographs:" not in capsys.readouterr().out
